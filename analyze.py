"""Measure byte streams tensor by tensor in the pinned SmolLM2 checkpoint."""
from collections import Counter
import hashlib, json, struct, zlib
from pathlib import Path
import numpy as np

p = Path('model/model.safetensors')
with p.open('rb') as f:
    header_size = struct.unpack('<Q',f.read(8))[0]
    header = json.loads(f.read(header_size))
raw = np.memmap(p, dtype='u1', mode='r', offset=8+header_size)
totals = Counter()
hist = np.zeros(256, dtype='i8')
pairhist = np.zeros(256, dtype='i8')
patterns = np.zeros(65536, dtype='i8')
for name, info in header.items():
    if name == '__metadata__': continue
    assert info['dtype'] == 'BF16'
    a,b = info['data_offsets']
    w = raw[a:b].view('<u2')
    e = ((w >> 7) & 255).astype('u1')
    sm = ((w >> 8 & 128) | (w & 127)).astype('u1')
    hist += np.bincount(e,minlength=256)
    pairhist += np.bincount(sm,minlength=256)
    patterns += np.bincount(w,minlength=65536)
    totals['raw'] += b-a
    def trial(key, stream):
        stream = stream.tobytes()
        encoded = zlib.compress(stream, 3)
        assert zlib.decompress(encoded) == stream
        totals[key] += len(encoded)
    trial('deflate_raw',w)
    trial('split_sign_mantissa',sm)
    trial('split_exponent',e)
    delta = np.bitwise_xor(e, np.roll(e,1))
    delta[0] = e[0]
    trial('xor_exponent',delta)
    assert np.array_equal(np.bitwise_xor.accumulate(delta),e)
    restored = ((sm.astype('u2') & 128) << 8) | (e.astype('u2') << 7) | (sm & 127)
    assert np.array_equal(w,restored)
def entropy(h):
    prob = h[h>0]/h.sum()
    return float(-np.dot(prob,np.log2(prob)))
result = dict(bytes=totals,distinct_words=int(np.count_nonzero(patterns)),weights=int(hist.sum()),
              exponent_entropy=entropy(hist),sign_mantissa_entropy=entropy(pairhist),
              word_entropy=entropy(patterns),exponent_counts=hist.tolist(),
              sha256=hashlib.sha256(p.read_bytes()).hexdigest())
Path('weight-analysis.json').write_text(json.dumps(result,indent=2))
print(totals)

