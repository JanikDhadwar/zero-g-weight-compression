"""Paired interpretations of a 12-bit quartet code, selected by empirical frequency."""
import numpy as np
import torch


def candidates(r):
    digits = r.astype(np.uint16)
    direct = (digits < 8).all(axis=1)
    # One tail ranks 8..14, all three donors rank 0..3.
    tail = digits >= 8
    possible = (tail.sum(axis=1) == 1) & ((digits <= 3) | (tail & (digits <= 14))).all(axis=1)
    code = np.zeros(len(r), dtype=np.uint16)
    for j in range(4):
        code |= (digits[:, j] & 7) << (3*j)
    rows = np.flatnonzero(possible)
    if len(rows):
        t = np.argmax(tail[rows],axis=1)
        high = digits[rows,t] - 7
        alias = np.zeros(len(rows),dtype=np.uint16)
        valid = np.ones(len(rows),dtype=bool)
        for j in range(4):
            # Reading left to right, skip the marker when assigning donor bits.
            ordinal = np.maximum(0, j - (t < j).astype(int))
            d = digits[rows,j] | (((high >> ordinal) & 1).astype('u2') << 2)
            valid &= (t == j) | (d < 7)
            alias |= np.where(t==j, 7, d).astype('u2') << (3*j)
        code[rows] = alias
        possible[rows] = valid
    return code, direct & (code < 4032), possible & (code < 4032)


def pack(words, compact=False):
    assert words.dtype == np.uint16 and words.size % 8 == 0
    w = words.reshape(-1,4)
    exp = ((w >> 7) & 255).astype('u1')
    palette = np.argsort(-np.bincount(exp.ravel(),minlength=256),kind='stable').astype('u1')
    rank = np.empty(256,dtype='u1')
    rank[palette] = np.arange(256,dtype='u1')
    base = np.zeros(4096,dtype='i8')
    loan = base.copy()
    for start in range(0,len(w),131072):
        code, direct, possible = candidates(rank[exp[start:start+131072]])
        base += np.bincount(code[direct],minlength=4096)
        loan += np.bincount(code[possible],minlength=4096)
    use_loan = loan > base
    codes = np.empty(len(w),dtype='<u2')
    spills = np.empty(len(w),dtype=bool)
    for a in range(0,len(w),131072):
        sl = slice(a,a+131072)
        code, direct, possible = candidates(rank[exp[sl]])
        spills[sl] = ~((direct & ~use_loan[code]) | (possible & use_loan[code]))
        codes[sl] = code
    # The reserved prefix 111111 gives 64 exception addresses per 64-quartet page.
    padding = (-len(w)) % 64
    flags = np.pad(spills,(0,padding)).reshape(-1,64)
    count = flags.sum(axis=1)
    directory = (np.cumsum(count)-count).astype('<u4')
    offsets = np.cumsum(flags,axis=1,dtype='u1').ravel()[:len(w)]
    codes[spills] = 4032 + offsets[spills].astype('u2') - 1
    exceptions = exp[spills].copy().view('<u4').ravel()
    sm = ((w >> 8 & 128) | (w & 127)).astype('u1').view('<u4').ravel()
    high = ((codes[::2] >> 8) | (codes[1::2] >> 8 << 4)).astype('u1')
    stats = dict(quartets=len(w),direct_spills=int(len(w)-base.sum()),spills=int(spills.sum()),
                 borrowed=int(loan[use_loan].sum()),displaced=int(base[use_loan].sum()))
    if compact:
        choices = np.packbits(use_loan,bitorder='little').view('<u4')
        table = np.concatenate((choices,palette[:16].view('<u4')))
    else:
        table = np.zeros(4096,dtype='<u4')
        for c in range(4032):
            digits = [(c >> (3*j)) & 7 for j in range(4)]
            if use_loan[c]:
                t = digits.index(7)
                donors = [j for j in range(4) if j != t]
                digits[t] = 7 + sum((digits[j] >> 2) << i for i,j in enumerate(donors))
                for j in donors: digits[j] &= 3
            table[c] = sum(int(palette[d]) << (8*j) for j,d in enumerate(digits))
    return (sm,codes.astype('u1'),high,table,directory,exceptions),stats


class BorrowLinear(torch.nn.Module):
    def __init__(self,linear,kernels,compact=False):
        super().__init__()
        assert linear.bias is None and linear.weight.dtype == torch.bfloat16
        self.rows,self.cols = linear.weight.shape
        assert self.cols % 8 == 0
        bits = linear.weight.detach().cpu().view(torch.uint16).numpy()
        arrays,self.stats = pack(bits,compact)
        self.kernels = kernels
        for name,arr in zip(('sm','low','high','table','directory','exceptions'),arrays):
            self.register_buffer(name,torch.from_numpy(arr).cuda())
        restored = self.restore()
        if not np.array_equal(restored.view(torch.uint16).cpu().numpy(),bits):
            raise ValueError('GPU reconstruction mismatch')

    def args(self):
        return self.sm,self.low,self.high,self.table,self.directory,self.exceptions

    def restore(self):
        out = torch.empty((self.rows,self.cols),device=self.sm.device,dtype=torch.bfloat16)
        self.kernels.launch('unpack4',((out.numel()//4+255)//256,1),256,*self.args(),out,out.numel()//4)
        return out

    def forward(self,x):
        if x.numel() != self.cols:
            return torch.nn.functional.linear(x,self.restore())
        out = x.new_empty((*x.shape[:-1],self.rows))
        self.kernels.launch('dot4',(self.rows,1),128,*self.args(),x.contiguous(),out,self.cols)
        return out

