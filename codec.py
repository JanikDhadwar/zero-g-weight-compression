"""Little-endian BF16 packed in independently readable groups of 32."""
import numpy as np


def pack(words):
    groups = np.ascontiguousarray(words, dtype='<u2').reshape(-1, 32)
    exp = ((groups >> 7) & 255).astype('u1')
    low = np.where(exp == 0, 255, exp).min(axis=1)
    high = exp.max(axis=1)
    compact = high.astype('i2') - low <= 14
    sizes = np.where(compact, 48, 64)
    starts = sizes.cumsum() - sizes
    if starts[-1] // 16 >= (1 << 23):
        raise ValueError('Tensor exceeds offset field')
    headers = ((starts // 16 << 9) | (compact.astype('i8') << 8) | low).astype('<u4')
    data = np.empty(sizes.sum(), dtype='u1')
    # Scatter in chunks to bound scratch memory on large layers.
    for a in range(0, len(groups), 8192):
        sl = slice(a, a + 8192)
        mask = compact[sl]
        w, e = groups[sl][mask], exp[sl][mask]
        code = np.where(e == 0, 15, e - low[sl][mask, None]).astype('u1')
        sm = ((w >> 8 & 128) | (w & 127)).astype('u1')
        short = np.concatenate((sm, code[:, :16] | code[:, 16:] << 4), axis=1)
        for keep, table in ((mask, short), (~mask, groups[sl][~mask].view('u1'))):
            data[starts[sl][keep, None] + np.arange(table.shape[1])] = table
    return headers, data

