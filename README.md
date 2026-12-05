# Zero-G weight compression

A four-weight exponent code reduced peak Qwen3-4B inference allocation from 7.56 to 5.72 GiB on an RTX 4070, with median decode throughput of 25.38 versus 28.29 tokens/s. Every packed weight reconstructed exactly. The borrowing rule contributed 75.4 MiB of the savings over a direct three-bit palette.

## Reproduce

On Windows with Python 3.12 and an NVIDIA GPU, run `.\setup.ps1` in PowerShell to create the local environment and fetch the pinned public model files. Then follow the commands under **Reproduce on this PC** below. GPU timings exclude packing. Independent replications and references to earlier implementations of the same rule are welcome in Issues.
## Four-weight exponent borrowing

Four consecutive BF16 weights share one 12-bit exponent code. The four sign/mantissa bytes are stored verbatim. Each matrix has its own frequency ranking of exponent values. The encoder can assign some of the same 12-bit codes two candidate meanings, then choose the more frequent meaning in that matrix.

## Worked example

Consider a code whose four 3-bit digits, in weight order, are **7, 4, 1, 2**. The ordinary interpretation uses exponent ranks 7, 4, 1, 2. In the alternative interpretation, the 7 marks the unusual exponent. The other digits keep their two low bits for their own ranks, giving 0, 1, 2. Their three high bits, read in weight order with the first bit least significant, encode 1. The marked weight uses rank 7 + 1 = 8. The code therefore represents either **[7, 4, 1, 2]** or **[8, 0, 1, 2]**. The per-matrix choice fixes just one interpretation. Every occurrence of the losing quartet goes to a verbatim exception path. A tie keeps the ordinary interpretation.

The encoder permits exactly one marker and assigns distinct donated bits to the other positions. A donor may have rank 3 when its donated bit is zero. A donated one would turn its code into a second 7 and is disallowed. This makes a chosen alternative unambiguous. Uncommon values that do not satisfy the rule are still representable.

## Storage and execution

- Four sign/mantissa bytes and 12 code bits per quartet give 11 bits per weight before overhead. Two codes share a byte of upper nibbles.
- Codes 4032–4095 address an exception within a page of 64 quartets. Each page stores its starting exception offset in four bytes. An exception stores four original exponent bytes. Even a page with 64 exceptions fits.
- The expanded GPU decoder uses a 16 KiB table per matrix to map a 12-bit code to four exponents. The compact decoder stores 512 choice bytes plus a 16-byte exponent palette and calculates the mapping when needed.
- A single-token CUDA kernel reconstructs four original words per thread and accumulates products in FP32. Multi-token inputs restore a transient matrix and use the standard BF16 multiply. Different accumulation orders can change outputs even when every stored weight is exact.
- Each full-model run verifies every compressed matrix against its original BF16 bytes on the GPU before timing. Embeddings, the tied output head, and normalization parameters use their original representation.

## Related work and scope of the idea

ZipServ already compresses exponent patterns and fuses decompression with multiplication. NyoomFloat12 also puts information from neighboring BF16 values into shared storage. DINT uses dictionary codes for integer sequences. Those broad ideas precede this experiment. The specific hypothesis tested here is that choosing between a direct quartet and a three-donor tail interpretation can reduce exception storage with just one decision bit per code. The sources reviewed did not establish an earlier identical rule. This is a candidate design, with no claim of first invention. [ZipServ](https://doi.org/10.1145/3779212.3790250) · [NyoomFloat12](https://openreview.net/pdf?id=yYFj1E1mSZ) · [DINT](https://iris.unive.it/retrieve/5f0f59c4-7542-4e6c-85c9-d05a85c1175b/WSDM2019.pdf)

## Reproduce on this PC

From the Zero-G folder, run each command sequentially in PowerShell. Each inference command uses one warmup and five timed, 24-step, batch-one greedy decode runs. The fresh dense result is written separately from the earlier project baseline.

```powershell
$env:ZG_STEPS = '24'
$env:ZG_QUALITY = '0'
foreach ($d in 'model','qwen4b') {
    $env:ZG_TAG = '-fresh'
    .\.venv\Scripts\python bench.py $d dense
    $env:ZG_TAG = ''
    .\.venv\Scripts\python bench.py $d borrow
    .\.venv\Scripts\python bench.py $d compact
}
.\.venv\Scripts\python borrow_controls.py
```

The controls compare all seven attention and MLP projections in the middle transformer block of each model. They include a direct eight-rank palette, the borrowing format, and a dictionary that assigns the 4,032 available ordinary codes to the most frequent actual exponent quartets in that matrix. Dictionary and expanded borrowing data are encoded and reconstructed. Direct sizes are calculated from actual exception counts with an eight-byte palette. All sizes include directories and code tables.

## Measured results on the RTX 4070

Peak memory is live PyTorch allocation during short-context inference. It includes temporary dense weights during prefill. Timings exclude packing and initial verification. The fresh dense run followed the expanded run for each model. These sequential desktop measurements give no guarantee about other batch sizes, context lengths, or GPU models.

| Model | Decoder | Peak GiB | Median tokens/s | Five-run range | Matching greedy prefix |
|---|---|---:|---:|---:|---:|
| SmolLM2-135M | dense-fresh | 0.260 | 39.44 | 38.68–40.26 | 25/25 |
| SmolLM2-135M | borrow | 0.208 | 37.02 | 35.61–37.18 | 17/25 |
| SmolLM2-135M | compact | 0.205 | 36.33 | 35.87–37.40 | 17/25 |
| Qwen3-4B | dense-fresh | 7.561 | 28.29 | 25.51–28.66 | 25/25 |
| Qwen3-4B | borrow | 5.722 | 25.16 | 24.58–26.18 | 20/25 |
| Qwen3-4B | compact | 5.718 | 25.38 | 24.86–25.91 | 20/25 |

Qwen3-4B packed 3,633,315,840 projection weights. The direct encoding required 68,843,820 verbatim quartets. Borrowing rescued 27,774,305 and displaced 7,977,690, leaving 49,047,205 exceptions. The net saving was 75.52 MiB of exception bytes. Accounting for the 528-byte compact table versus an 8-byte direct palette on 252 matrices leaves 75.39 MiB attributable to the borrowing rule. Most of the total saving versus BF16 comes from the underlying exponent packing.

| Seven middle-block matrices aggregated | Direct bytes | Compact borrowing bytes | Frequency dictionary bytes |
|---|---:|---:|---:|
| model | 5,191,612 | 5,112,580 | 5,120,328 |
| qwen4b | 147,670,328 | 145,219,104 | 143,184,216 |

The compact format edged the frequency dictionary by 7,748 bytes on the selected SmolLM2 block. The dictionary used 2,034,888 fewer bytes on the selected Qwen block. These are storage comparisons. The generic dictionary was round-trip tested on CPU and was not timed for full-model inference.

The saved raw JSON includes prompts, output token IDs, short-passage scores, per-run timings and exception counts. Four-passage scores use multi-token prefill and therefore exercise the dense multiply. The generated token prefix tests the fused single-token path. The Qwen continuation diverged after the twentieth matching token despite exact weights. The quality sample is too small to measure general capability.

