"""Render the results section of BORROWING.md from raw benchmark files."""
import json
from pathlib import Path

def read(name):
    return json.loads(Path(name+'.json').read_text())

rows = ['## Measured results on the RTX 4070', '',
        'Peak memory is live PyTorch allocation during short-context inference. It includes temporary dense weights during prefill. Timings exclude packing and initial verification. The fresh dense run followed the expanded run for each model. These sequential desktop measurements give no guarantee about other batch sizes, context lengths, or GPU models.', '',
        '| Model | Decoder | Peak GiB | Median tokens/s | Five-run range | Matching greedy prefix |',
        '|---|---|---:|---:|---:|---:|']
for model,label in [('model','SmolLM2-135M'),('qwen4b','Qwen3-4B')]:
    ref=read(model+'-dense-fresh')['generated_ids']
    for mode in ['dense-fresh','borrow','compact']:
        d=read(model+'-'+mode)
        rates=d['decode_tokens_per_s']
        prefix=next((i for i,(a,b) in enumerate(zip(ref,d['generated_ids'])) if a!=b),len(ref))
        rows.append(f"| {label} | {mode} | {d['peak_decode_bytes']/2**30:.3f} | {d['median']:.2f} | {min(rates):.2f}–{max(rates):.2f} | {prefix}/{len(ref)} |")

d=read('qwen4b-compact')
s=d['borrow_stats']
kept=s['direct_spills']-s['spills']
assert kept==s['borrowed']-s['displaced']
rows.extend(['',f"Qwen3-4B packed {d['packed_weights']:,} projection weights. The direct encoding required {s['direct_spills']:,} verbatim quartets. Borrowing rescued {s['borrowed']:,} and displaced {s['displaced']:,}, leaving {s['spills']:,} exceptions. The net saving was {4*kept/2**20:.2f} MiB of exception bytes. Accounting for the 528-byte compact table versus an 8-byte direct palette on 252 matrices leaves {(4*kept-252*(528-8))/2**20:.2f} MiB attributable to the borrowing rule. Most of the total saving versus BF16 comes from the underlying exponent packing.",'',
'| Seven middle-block matrices aggregated | Direct bytes | Compact borrowing bytes | Frequency dictionary bytes |','|---|---:|---:|---:|'])
controls=read('borrow-controls')
for model in ['model','qwen4b']:
    subset=[r for r in controls if r['model']==model]
    totals=[sum(r[k] for r in subset) for k in ['direct_bytes','compact_bytes','dictionary_bytes']]
    rows.append(f"| {model} | {totals[0]:,} | {totals[1]:,} | {totals[2]:,} |")
rows.extend(['','The compact format edged the frequency dictionary by 7,748 bytes on the selected SmolLM2 block. The dictionary used 2,034,888 fewer bytes on the selected Qwen block. These are storage comparisons. The generic dictionary was round-trip tested on CPU and was not timed for full-model inference.','',
'The saved raw JSON includes prompts, output token IDs, short-passage scores, per-run timings and exception counts. Four-passage scores use multi-token prefill and therefore exercise the dense multiply. The generated token prefix tests the fused single-token path. The Qwen continuation diverged after the twentieth matching token despite exact weights. The quality sample is too small to measure general capability.',''])
path=Path('BORROWING.md')
doc=path.read_text(encoding='utf-8')
doc=doc.split('## Measured results on the RTX 4070')[0].rstrip()+'\n\n'+'\n'.join(rows)
path.write_text(doc,encoding='utf-8')

