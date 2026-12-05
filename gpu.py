"""Compile the two kernels using NVRTC shipped with PyTorch. Launch on its current stream."""
import ctypes as C
from pathlib import Path
import numpy as np
import torch
from codec import pack

ptr = C.c_void_p
integer = C.c_int

def check(status):
    if status:
        raise RuntimeError(f'CUDA API returned {status}')

class Kernels:
    def __init__(self, files=('decode.cu', 'vector.cu'), names=('product', 'restore', 'vector_product'), options=()):
        torch.cuda.init()
        torch.empty(1, device='cuda')
        lib = Path(torch.__file__).parent / 'lib'
        self.compiler = nv = C.WinDLL(str(lib / 'nvrtc64_120_0.dll'))
        self.driver = cu = C.WinDLL('nvcuda.dll')
        program = ptr()
        source = b'\n'.join(Path(__file__).with_name(f).read_bytes() for f in files)
        check(nv.nvrtcCreateProgram(C.byref(program), source, b'decode.cu', 0, None, None))
        arch = 'compute_%d%d' % torch.cuda.get_device_capability()
        options = (f'--gpu-architecture={arch}', *options)
        flags = (C.c_char_p * len(options))(*(option.encode() for option in options))
        status = nv.nvrtcCompileProgram(program, len(options), flags)
        if status:
            size = C.c_size_t()
            nv.nvrtcGetProgramLogSize(program, C.byref(size))
            log = C.create_string_buffer(size.value)
            nv.nvrtcGetProgramLog(program, log)
            raise RuntimeError(log.value.decode())
        size = C.c_size_t()
        check(nv.nvrtcGetPTXSize(program, C.byref(size)))
        ptx = C.create_string_buffer(size.value)
        check(nv.nvrtcGetPTX(program, ptx))
        check(nv.nvrtcDestroyProgram(C.byref(program)))
        self.module = ptr()
        check(cu.cuModuleLoadData(C.byref(self.module), ptx))
        self.functions = {}
        for name in names:
            fn = ptr()
            check(cu.cuModuleGetFunction(C.byref(fn), self.module, name.encode()))
            self.functions[name] = fn

    def launch(self, name, grid, threads, *args):
        values = [ptr(a.data_ptr()) if isinstance(a, torch.Tensor) else integer(a) for a in args]
        params = (ptr * len(args))(*(C.addressof(a) for a in values))
        check(self.driver.cuLaunchKernel(self.functions[name], *grid, 1, threads, 1, 1, 0,
              ptr(torch.cuda.current_stream().cuda_stream), params, None))


class PackedLinear(torch.nn.Module):
    def __init__(self, linear, kernels, kernel='product', dense_prefill=False):
        super().__init__()
        self.rows, self.cols = linear.weight.shape
        assert linear.bias is None and self.cols % 32 == 0
        assert linear.weight.dtype == torch.bfloat16
        bits = linear.weight.detach().cpu().view(torch.uint16)
        header, payload = pack(bits.numpy())
        self.register_buffer('header', torch.from_numpy(header).cuda())
        self.register_buffer('payload', torch.from_numpy(payload).cuda())
        self.kernels = kernels
        self.kernel = kernel
        self.dense_prefill = dense_prefill
        recovered = torch.empty(bits.shape, device='cuda', dtype=torch.uint16)
        kernels.launch('restore', ((bits.numel()+255)//256, 1), 256,
                       self.header, self.payload, recovered, bits.numel())
        if not np.array_equal(recovered.cpu().numpy(), bits.numpy()):
            raise ValueError('GPU weight reconstruction mismatch')

    def forward(self, x):
        x = x.contiguous()
        if self.dense_prefill and x.numel() > self.cols:
            weight = x.new_empty((self.rows, self.cols))
            self.kernels.launch('restore', ((weight.numel()+255)//256, 1), 256,
                                self.header, self.payload, weight, weight.numel())
            return torch.nn.functional.linear(x, weight)
        y = x.new_empty((*x.shape[:-1], self.rows))
        self.kernels.launch(self.kernel, (self.rows, x.numel()//self.cols), 128,
                            self.header, self.payload, x, y, self.rows, self.cols)
        return y


