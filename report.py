"""Render the experiment report from the saved measurements."""
from pathlib import Path
import json, statistics
def read(name): return json.loads(Path(name+'.json').read_text())
def gib(b): return b/(1024**3)
def median(values): return statistics.median(values)
def agree(a,b): return sum(x==y for x,y in zip(a,b))
lines = ["# Project Zero-G on the RTX 4070", "",
"## Full-model inference", "",
"These are batch-one, greedy, short-context runs with the original BF16 checkpoints. Each row is the median of five 24-step cached decode runs after warmup. The prefill produces a first token outside the timer. Peak GPU allocation includes the short prefill, weights, activations, and KV cache. It measures live PyTorch allocations. The Windows display, driver context, and allocator reservations consume additional VRAM.", "",
"| Model | Path | Resident GiB | Peak GiB | Median tokens/s | Range | Mean NLL¹ | Top-1 agreement¹ | Matching continuation prefix |",
"|---|---|---:|---:|---:|---:|---:|---:|---:|"]
for folder,label in [('model','SmolLM2-135M'),('qwen4b','Qwen3-4B')]:
    base = read(folder+'-dense')
    for mode in ['dense','packed','vector']:
        d=read(folder+'-'+mode)
        rates=d['decode_tokens_per_s']
        prefix=next((i for i,(a,b) in enumerate(zip(d['generated_ids'],base['generated_ids'])) if a!=b),25)
        lines.append(f"| {label} | {mode} | {gib(d['resident_bytes']):.3f} | {gib(d['peak_decode_bytes']):.3f} | {d['median']:.2f} | {min(rates):.2f}–{max(rates):.2f} | {d['nll_nats']:.4f} | {agree(d['teacher_forced_top1'],base['teacher_forced_top1'])}/{d['target_count']} | {prefix}/25 |")
lines += ["","¹ Teacher-forced next-token predictions on four short English passages, scored in one forward pass per passage. Negative log likelihood (NLL) is in natural-log units per token. Lower is better. These small samples can reveal differences and cannot establish general accuracy.","",
"## Weight bits and archive compression",""]
w=read('weight-analysis')
v=w['bytes']
lines += [f"SmolLM2 has {w['weights']:,} stored BF16 words and {w['distinct_words']:,} distinct bit patterns. The empirical marginal entropy was {w['exponent_entropy']:.3f} bits for the 8-bit exponent and {w['sign_mantissa_entropy']:.3f} for the sign and seven mantissa bits together. Whole-word entropy was {w['word_entropy']:.3f} bits per weight. These are histogram measurements, not an achieved random-access encoding size.","",
"| Reversible representation | Tensor payload bytes | Reduction |","|---|---:|---:|"]
for label,n in [('Original BF16',v['raw']),('DEFLATE level 3 on raw bytes',v['deflate_raw']),('DEFLATE on separate exponent and sign/mantissa streams',v['split_exponent']+v['split_sign_mantissa']),('Same split with adjacent-exponent XOR prediction',v['xor_exponent']+v['split_sign_mantissa'])]:
    lines.append(f"| {label} | {n:,} | {100*(1-n/v['raw']):.2f}% |")
lines += ["","Each stream was compressed and decompressed independently per tensor. The script checked byte identity, inverted XOR and reconstructed the original words. The totals exclude tensor names, shapes and outer file headers. XOR increased archive size. The split archive is a disk measurement and was never used as the live GPU representation.","",
"## GPU representation and verification","",
"Pack groups of 32 consecutive BF16 weights. Each compact group stores 32 sign/mantissa bytes and 16 bytes of exponent nibbles. A 4-byte group header holds the local base exponent, format flag, and payload offset. Nibbles 0–14 encode offsets and nibble 15 encodes exponent zero. Groups outside that range store their original 64 bytes with the same header. Both kernels reconstruct words in registers, accumulate products in FP32, and round to BF16. The vector kernel reads four weights per thread. Embeddings, tied output heads, and normalization weights stay dense.",""]
for f,name in [('model','SmolLM2'),('qwen4b','Qwen3')]:
    d=read(f+'-packed')
    lines.append(f"- {name} packed {d['packed_weights']:,} weights into {d['packed_bytes']:,} bytes including group headers, or {8*d['packed_bytes']/d['packed_weights']:.3f} bits per packed weight.")
lines += ["","Every packed matrix was reconstructed on the GPU and compared bit for bit against its source tensor before timing. Different floating-point reduction orders can still change logits and generated tokens. Exponent compression has prior art, including [DFloat11](https://github.com/LeanModels/DFloat11). This experiment compares a local fixed-block implementation against standard dense PyTorch.","",
"## Where the fused kernel helped",""]
l=read('qwen4b-layer-benchmark')
m=l['median_ms']
lines += [f"One CUDA graph replay applied all {l['layers']} real {l['shape'][0]} × {l['shape'][1]} Qwen down projections to the same input vector. Across 12 rotating-order rounds (four replays per timing), median GPU time was {m['dense']:.3f} ms dense, {m['product']:.3f} ms scalar-packed, and {m['vector_product']:.3f} ms vector-packed. The vector kernel cut GPU time by {100*(1-m['vector_product']/m['dense']):.1f}% on this shape. The sweep exceeds the GPU cache and excludes language-model scheduling. Raw timings and numerical error are in qwen4b-layer-benchmark.json.","",
"## Selective packing on the full 4B model","",
"Only the 36 MLP down projections use the vector kernel during single-token decode. Multi-token prefill restores one matrix at a time and uses the standard dense multiply. Four fresh processes ran in dense, selective, selective, dense order. Each timed five 64-step runs after one warmup.","",
"| Run | Median tokens/s | Min–max | Peak GiB | Matching continuation prefix |","|---|---:|---:|---:|---:|"]
for run in ['dense-a','selective-a','selective-b','dense-b']:
    d=read('qwen4b-'+run)
    rates=d['decode_tokens_per_s']
    ref=read('qwen4b-dense-a')['generated_ids']
    prefix=next((i for i,(a,b) in enumerate(zip(ref,d['generated_ids'])) if a!=b),len(ref))
    lines.append(f"| {run} | {median(rates):.2f} | {min(rates):.2f}–{max(rates):.2f} | {gib(d['peak_decode_bytes']):.3f} | {prefix}/{len(ref)} |")
lines += ["","## Quality on the single-token path and longer prefill",""]
base=read('qwen4b-dense-quality')
for mode in ['dense','selective']:
    d=read('qwen4b-'+mode+'-quality')
    lines.append(f"- {mode.capitalize()} scored {d['nll_nats']:.5f} mean NLL across {d['targets']} teacher-forced cached next-token steps in six fixed passages. Top-1 agreement with dense was {agree(base['top1'],d['top1'])}/{d['targets']}. A separate 256-token prefill took {d['median_prefill_ms']:.2f} ms median over seven runs and peaked at {gib(d['prefill_peak_bytes']):.3f} GiB of live allocations.")
lines += ["","## Reproduction and limits","",
"Windows 11 Pro Insider Preview build 26340, Intel Core i5-13600KF (14 cores, 20 logical processors), 32 GB installed system memory, NVIDIA GeForce RTX 4070 with 12,282 MiB reported by the driver, driver 621.40 under WDDM. About 1,607 MiB of device memory was already in use during initial inspection. Python 3.12.10, PyTorch 2.8.0+cu128 and Transformers 4.55.4. NVRTC from the project-local PyTorch wheel compiled for the installed GPU. No system compiler, CUDA toolkit installation or system setting change was needed.","",
"Run PowerShell from this folder. The existing environment and checkpoints are ready. To recreate them, run the setup script first. Setup checks SHA-256 hashes and pins both model revisions. All four weight-file hashes were also checked against the publishers’ LFS metadata.","",
"```powershell",r".\setup.ps1",r".\reproduce.ps1",r".\.venv\Scripts\python report.py","```","",
"The reproduction script writes fresh measurement JSON files with the same names. Raw per-run speeds, token IDs, prompts, and losses are preserved in the JSON. Setup installs packages only into the project environment. The two model sources are [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2) and [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c).","",
"The end-to-end timings include Python, Transformers, dynamic KV-cache management and greedy token selection. Packing time is outside inference timing. Desktop GPU clocks and other applications were left as found. Short-context, batch-one results do not establish long-context throughput, batch scaling, semantic equivalence, or performance in a production inference engine.",""]
dense = read('qwen4b-dense')
packed = read('qwen4b-packed')
saved = gib(dense['peak_decode_bytes'] - packed['peak_decode_bytes'])
speed_cost = 100 * (1 - packed['median'] / dense['median'])
lines[2:2] = [f"On this RTX 4070, packing Qwen3-4B transformer projections saved {saved:.2f} GiB of peak live GPU allocation with exact weight reconstruction. Median single-token decode throughput fell {speed_cost:.1f}%. The vector kernel accelerated one family of matrix shapes, but neither full nor selective packing demonstrated speed parity for the complete model.", ""]
Path('REPORT.md').write_text('\n'.join(lines),encoding='utf-8')

