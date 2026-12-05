"""Size controls for every transformer projection in the middle block of each model."""
from pathlib import Path
import json
import numpy as np
from safetensors import safe_open
import torch
from borrow import pack


def readback(arrays):
    sm,low,high,table,base,raw = arrays
    codes = low.astype('u2')
    codes[::2] |= (high.astype('u2') & 15)<<8
    codes[1::2] |= (high.astype('u2') >> 4)<<8
    decoded = np.zeros(len(codes),dtype='<u4')
    main = codes < 4032
    decoded[main] = table[codes[main]]
    q = np.flatnonzero(~main)
    decoded[q] = raw[base[q//64] + (codes[q]&63)]
    e = decoded.view('u1').astype('u2')
    s = sm.view('u1').astype('u2')
    return ((s & 128)<<8) | (e<<7) | (s&127)


def control(words):
    arrays,stats = pack(words)
    assert np.array_equal(readback(arrays),words.ravel())
    sm,lo,hi,table,directory,spills = arrays
    regular = sm.nbytes + lo.nbytes + hi.nbytes + directory.nbytes
    e = ((words.reshape(-1,4) >> 7)&255).astype('u1').view('<u4').ravel()
    patterns,inverse,counts = np.unique(e,return_counts=True,return_inverse=True)
    order = np.argsort(-counts,kind='stable')[:4032]
    dictionary = patterns[order]
    encoding = np.full(len(patterns),4032,dtype='<u2')
    encoding[order] = np.arange(len(order),dtype='u2')
    code = encoding[inverse]
    mask = code==4032
    literal = e[mask]
    # Same page directory, four-byte literals, and reserved set of 64 exception codes.
    flags = np.pad(mask,(0,(-len(mask))%64)).reshape(-1,64)
    totals=flags.sum(axis=1)
    base=(totals.cumsum()-totals).astype('<u4')
    off=flags.cumsum(axis=1,dtype='u1').ravel()[:len(mask)]
    code[mask]+=off[mask].astype('u2')-1
    control_arrays=(sm,code.astype('u1'),((code[::2]>>8)|(code[1::2]>>8<<4)).astype('u1'),dictionary,base,literal)
    assert np.array_equal(readback(control_arrays),words.ravel())
    return dict(weights=words.size,direct_bytes=regular+8+4*stats['direct_spills'],
                compact_bytes=regular+528+spills.nbytes,
                expanded_bytes=sum(a.nbytes for a in arrays),
                dictionary_bytes=sum(a.nbytes for a in control_arrays),**stats)


def main():
    # Shuffle every possible BF16 bit pattern, including zeros, subnormals, and NaN payloads.
    rng=np.random.default_rng(314)
    bits=rng.permutation(np.arange(65536,dtype='u2'))
    assert np.array_equal(readback(pack(bits)[0]),bits)
    rows=[]
    for directory,block in [('model',15),('qwen4b',18)]:
        for shard in sorted(Path(directory).glob('*.safetensors')):
            with safe_open(shard,framework='pt') as f:
                for key in f.keys():
                    if key.startswith(f'model.layers.{block}.') and key.endswith('_proj.weight'):
                        w=f.get_tensor(key).view(torch.uint16).numpy()
                        rows.append(dict(model=directory,tensor=key,**control(w)))
    assert len(rows)==14
    Path('borrow-controls.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__': main()

