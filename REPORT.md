# Project Zero-G on the RTX 4070

On this RTX 4070, packing Qwen3-4B transformer projections saved 1.28 GiB of peak live GPU allocation with exact weight reconstruction. Median single-token decode throughput fell 6.3%. The vector kernel accelerated one family of matrix shapes, but neither full nor selective packing demonstrated speed parity for the complete model.

## Full-model inference

These are batch-one, greedy, short-context runs with the original BF16 checkpoints. Each row is the median of five 24-step cached decode runs after warmup. The prefill produces a first token outside the timer. Peak GPU allocation includes the short prefill, weights, activations, and KV cache. It measures live PyTorch allocations. The Windows display, driver context, and allocator reservations consume additional VRAM.

| Model | Path | Resident GiB | Peak GiB | Median tokens/s | Range | Mean NLL¹ | Top-1 agreement¹ | Matching continuation prefix |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| SmolLM2-135M | dense | 0.251 | 0.260 | 43.41 | 40.89–45.01 | 3.0102 | 46/46 | 25/25 |
| SmolLM2-135M | packed | 0.220 | 0.229 | 38.76 | 37.41–41.81 | 3.0255 | 44/46 | 13/25 |
| SmolLM2-135M | vector | 0.220 | 0.229 | 39.75 | 36.89–42.61 | 3.0197 | 45/46 | 25/25 |
| Qwen3-4B | dense | 7.545 | 7.561 | 28.71 | 24.84–29.83 | 2.8565 | 48/48 | 25/25 |
| Qwen3-4B | packed | 6.261 | 6.278 | 26.89 | 24.66–28.52 | 2.8556 | 47/48 | 25/25 |
| Qwen3-4B | vector | 6.261 | 6.278 | 25.45 | 23.99–26.72 | 2.8758 | 47/48 | 25/25 |

¹ Teacher-forced next-token predictions on four short English passages, scored in one forward pass per passage. Negative log likelihood (NLL) is in natural-log units per token. Lower is better. These small samples can reveal differences and cannot establish general accuracy.

## Weight bits and archive compression

SmolLM2 has 134,515,008 stored BF16 words and 6,121 distinct bit patterns. The empirical marginal entropy was 2.660 bits for the 8-bit exponent and 7.972 for the sign and seven mantissa bits together. Whole-word entropy was 10.595 bits per weight. These are histogram measurements, not an achieved random-access encoding size.

| Reversible representation | Tensor payload bytes | Reduction |
|---|---:|---:|
| Original BF16 | 269,030,016 | 0.00% |
| DEFLATE level 3 on raw bytes | 215,704,724 | 19.82% |
| DEFLATE on separate exponent and sign/mantissa streams | 190,243,283 | 29.29% |
| Same split with adjacent-exponent XOR prediction | 195,297,067 | 27.41% |

Each stream was compressed and decompressed independently per tensor. The script checked byte identity, inverted XOR and reconstructed the original words. The totals exclude tensor names, shapes and outer file headers. XOR increased archive size. The split archive is a disk measurement and was never used as the live GPU representation.

## GPU representation and verification

Pack groups of 32 consecutive BF16 weights. Each compact group stores 32 sign/mantissa bytes and 16 bytes of exponent nibbles. A 4-byte group header holds the local base exponent, format flag, and payload offset. Nibbles 0–14 encode offsets and nibble 15 encodes exponent zero. Groups outside that range store their original 64 bytes with the same header. Both kernels reconstruct words in registers, accumulate products in FP32, and round to BF16. The vector kernel reads four weights per thread. Embeddings, tied output heads, and normalization weights stay dense.

- SmolLM2 packed 106,168,320 weights into 172,672,544 bytes including group headers, or 13.011 bits per packed weight.
- Qwen3 packed 3,633,315,840 weights into 5,909,185,792 bytes including group headers, or 13.011 bits per packed weight.

Every packed matrix was reconstructed on the GPU and compared bit for bit against its source tensor before timing. Different floating-point reduction orders can still change logits and generated tokens. Exponent compression has prior art, including [DFloat11](https://github.com/LeanModels/DFloat11). This experiment compares a local fixed-block implementation against standard dense PyTorch.

## Where the fused kernel helped

One CUDA graph replay applied all 36 real 2560 × 9728 Qwen down projections to the same input vector. Across 12 rotating-order rounds (four replays per timing), median GPU time was 3.979 ms dense, 4.806 ms scalar-packed, and 3.460 ms vector-packed. The vector kernel cut GPU time by 13.0% on this shape. The sweep exceeds the GPU cache and excludes language-model scheduling. Raw timings and numerical error are in qwen4b-layer-benchmark.json.

## Selective packing on the full 4B model

Only the 36 MLP down projections use the vector kernel during single-token decode. Multi-token prefill restores one matrix at a time and uses the standard dense multiply. Four fresh processes ran in dense, selective, selective, dense order. Each timed five 64-step runs after one warmup.

| Run | Median tokens/s | Min–max | Peak GiB | Matching continuation prefix |
|---|---:|---:|---:|---:|
| dense-a | 28.19 | 27.51–29.79 | 7.569 | 65/65 |
| selective-a | 25.86 | 24.21–27.44 | 7.276 | 65/65 |
| selective-b | 27.54 | 26.72–29.30 | 7.276 | 65/65 |
| dense-b | 27.98 | 27.34–29.37 | 7.569 | 65/65 |

## Quality on the single-token path and longer prefill

- Dense scored 3.87557 mean NLL across 185 teacher-forced cached next-token steps in six fixed passages. Top-1 agreement with dense was 185/185. A separate 256-token prefill took 55.22 ms median over seven runs and peaked at 7.633 GiB of live allocations.
- Selective scored 3.87173 mean NLL across 185 teacher-forced cached next-token steps in six fixed passages. Top-1 agreement with dense was 182/185. A separate 256-token prefill took 68.61 ms median over seven runs and peaked at 7.321 GiB of live allocations.

## Reproduction and limits

Windows 11 Pro Insider Preview build 26340, Intel Core i5-13600KF (14 cores, 20 logical processors), 32 GB installed system memory, NVIDIA GeForce RTX 4070 with 12,282 MiB reported by the driver, driver 621.40 under WDDM. About 1,607 MiB of device memory was already in use during initial inspection. Python 3.12.10, PyTorch 2.8.0+cu128 and Transformers 4.55.4. NVRTC from the project-local PyTorch wheel compiled for the installed GPU. No system compiler, CUDA toolkit installation or system setting change was needed.

Run PowerShell from this folder. The existing environment and checkpoints are ready. To recreate them, run the setup script first. Setup checks SHA-256 hashes and pins both model revisions. All four weight-file hashes were also checked against the publishers’ LFS metadata.

```powershell
.\setup.ps1
.\reproduce.ps1
.\.venv\Scripts\python report.py
```

The reproduction script writes fresh measurement JSON files with the same names. Raw per-run speeds, token IDs, prompts, and losses are preserved in the JSON. Setup installs packages only into the project environment. The two model sources are [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2) and [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c).

The end-to-end timings include Python, Transformers, dynamic KV-cache management and greedy token selection. Packing time is outside inference timing. Desktop GPU clocks and other applications were left as found. Short-context, batch-one results do not establish long-context throughput, batch scaling, semantic equivalence, or performance in a production inference engine.
