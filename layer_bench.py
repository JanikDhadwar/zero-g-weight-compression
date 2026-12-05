"""Rotate through all 36 real 4B MLP down projections to exceed the on-chip cache."""
import os, json, statistics
from pathlib import Path
os.environ['CUDA_CACHE_PATH'] = str(Path('cuda-cache').resolve())
import torch
from safetensors import safe_open
from gpu import Kernels, PackedLinear

@torch.inference_mode()
def run():
    k = Kernels()
    index = json.loads(Path('qwen4b/model.safetensors.index.json').read_text())['weight_map']
    keys = sorted(n for n in index if n.endswith('mlp.down_proj.weight'))
    dense, packed = [], []
    for n in keys:
        with safe_open(Path('qwen4b')/index[n],framework='pt') as f:
            w = f.get_tensor(n)
        layer = torch.nn.Linear(w.shape[1], w.shape[0],bias=False,device='meta',dtype=w.dtype)
        layer.weight = torch.nn.Parameter(w,requires_grad=False)
        packed.append(PackedLinear(layer,k))
        dense.append(layer.cuda())
    torch.manual_seed(17)
    x = torch.randn((1,w.shape[1]),device='cuda',dtype=torch.bfloat16)
    graphs, error = {}, {}
    ref = torch.stack([m(x).float() for m in dense])
    for name in ['dense','product','vector_product']:
        layers = dense if name=='dense' else packed
        for m in packed: m.kernel = name
        trial = torch.stack([m(x).float() for m in layers])
        error[name] = dict(max_abs=(trial-ref).abs().max().item(),
                           relative_rms=((trial-ref).norm()/ref.norm()).item())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for m in layers: m(x)
        graphs[name] = graph
    for graph in graphs.values(): graph.replay()
    torch.cuda.synchronize()
    timings = {name:[] for name in graphs}
    names = list(graphs)
    for rep in range(12):
        for name in names[rep%3:]+names[:rep%3]:
            start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(4): graphs[name].replay()
            end.record()
            end.synchronize()
            timings[name].append(start.elapsed_time(end)/4)
    result=dict(shape=list(w.shape),layers=len(keys),matrix_sweep_ms=timings,
                median_ms={n:statistics.median(t) for n,t in timings.items()},error=error)
    Path('qwen4b-layer-benchmark.json').write_text(json.dumps(result,indent=2))
    print(result['median_ms'])
run()

