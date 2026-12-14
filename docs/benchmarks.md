# Benchmarks

This file is the record of every measured speed, accuracy and memory figure for the engine. It
is append-only: a record is never edited after it is written, and new records go at the bottom,
in date order. When a later measurement shows an earlier one was wrong, add a new record that
says so and names the earlier one.

The numbers come from `parakeet-runtime --corpus` (real-time factor, WER, memory on a clip
list), `--cpu-bench` (CPU kernels per encoder layer, with output checksums), `--gemm-bench` (GPU
Q8 GEMM per encoder shape) and `scripts/Run-Matrix.ps1` (the full device × language × length
matrix against NeMo-Speech.cpp). How to run them is in
[benchmarks-howto.md](benchmarks-howto.md).

The records up to 2026-11-23 were measured before the engine moved into this repository. Their
commits, marked LocalBuddy, belong to that earlier history and do not exist here; each number is
copied as its commit message or pull request states it. Records from then on name commits in this
repository.

RTF is the real-time factor: processing time ÷ audio length, so lower is faster. "Best of N" is
the best pass of N timed passes after one untimed warm-up.

## Adding a record

Append a section in this shape at the bottom of the file:

```markdown
## YYYY-MM-DD · <short title>

- **Machine:** <CPU>, <GPU(s)>, driver <version or "not recorded">, RAM <size or "not recorded">
- **Commit:** ParakeetRuntime `<sha>` (and the baseline's `<sha>` for an A/B)
- **Setup:** model <file>, audio <corpus and clip count>, device <cpu | gpu:<adapter>>,
  affinity <mask> / <threads> threads, <passes>

| | Before | After |
| --- | --- | --- |
| <metric> | <value> | <value> |

<Anything the numbers can't say: noise, caveats, identical transcripts.>
```

Write "not recorded" for anything you don't know, rather than guessing.

## 2026-11-21 · In-process engine against NeMo-Speech.cpp

- **Machine:** Intel Core Ultra 7 270K Plus; driver and RAM not recorded
- **Commit:** LocalBuddy `e25e383`
- **Setup:** Parakeet TDT 0.6B v3 Q8_0, FLEURS dev, CPU, 4 pinned cores; passes not recorded

| | LocalBuddy | NeMo-Speech.cpp |
| --- | --- | --- |
| WER Polish | 5.57% | 5.72% |
| WER English | 5.19% | 5.31% |

- Words differing between the engines: 0.23% (Polish) / 0.34% (English).
- RTF 0.087-0.089; Spike replay of 112 s: RTF 0.095, worst lag 1.2 s.
- Memory 0.82 GB after load, 1.53 GB peak, 1.12 GB after 147 clips.

## 2026-11-21 · Portable 128-bit path for CPUs without AVX2

- **Machine:** not recorded
- **Commit:** LocalBuddy `ff8db07`
- **Setup:** CPU with `DOTNET_EnableAVX2=0`, 4 cores; 11 Polish clips for the transcript check

| | Before (plain loops) | After (128-bit vectors) |
| --- | --- | --- |
| RTF without AVX2/FMA | 1.37 | 0.244 |

Text identical to the AVX2 path on 11 Polish clips.

## 2026-11-21 · GPU slice 1: encoder Q8_0 linear on Direct3D 12

- **Machine:** NVIDIA GeForce RTX 5070 Ti; CPU, driver and RAM not recorded
- **Commit:** LocalBuddy `0e961e8`
- **Setup:** FLEURS dev clips ≤ 20 s (147 Polish, 149 English), GPU, CPU pinned to cores 8-11
  (`0xF00`); passes not recorded

| | Polish (147) | English (149) |
| --- | --- | --- |
| RTF | 0.03206 (31.2x RT) | 0.03193 (31.3x RT) |
| WER | 5.65% (NeMo CPU 5.72%) | 5.25% (NeMo CPU 5.31%) |

Peak RAM 1002-1022 MB, peak VRAM 638 MB.

## 2026-11-21 · GPU slice 2: the whole Conformer encoder on the GPU

- **Machine:** NVIDIA GeForce RTX 5070 Ti; CPU, driver and RAM not recorded
- **Commit:** LocalBuddy `987694f`
- **Setup:** FLEURS dev clips ≤ 20 s (147 Polish, 149 English), GPU, affinity `0xF00`; passes not
  recorded

| | Polish (147) | English (149) |
| --- | --- | --- |
| Encoder time | 32.8s -> 4.33s (7.6x faster) | 35.3s -> 4.58s (7.7x faster) |
| RTF | 0.01104 (90.6x RT) | 0.01068 (93.7x RT) |
| WER | 5.65% (NeMo CPU 5.72%) | 5.25% (NeMo CPU 5.31%, Vulkan 5.44%) |

Peak RAM 1079-1093 MB, peak VRAM 676 MB.

## 2026-11-21 · GPU slice 3A: subsampling on the GPU, precomputed mel twiddles

- **Machine:** NVIDIA GeForce RTX 5070 Ti; CPU, driver and RAM not recorded
- **Commit:** LocalBuddy `2266135`
- **Setup:** FLEURS dev clips ≤ 20 s (147 Polish, 149 English), GPU, affinity `0xF00`; passes not
  recorded

| | Polish (147) | English (149) |
| --- | --- | --- |
| Subsampling + encoder | 10.21s -> 4.44s | 11.01s -> 4.73s |
| Mel | 1.28s -> 0.40s (3.2x faster) | 1.35s -> 0.42s |
| RTF | 0.00593 (168.7x RT) | 0.00565 (177.1x RT) |
| WER | 5.61% (NeMo CPU 5.72%) | 5.25% (NeMo CPU 5.31%, Vulkan 5.44%) |

Peak RAM 1081-1094 MB, peak VRAM 762 MB.

## 2026-11-21 · CPU baseline of the corpus benchmark against NeMo-Speech.cpp

- **Machine:** Intel Core Ultra 7 270K Plus; driver and RAM not recorded
- **Commit:** LocalBuddy `f93c997`
- **Setup:** FLEURS dev clips ≤ 20 s (147 Polish, 149 English), CPU pinned to cores 4-7 (`0xF0`),
  both engines on the same model and cores; one untimed warm-up, passes not recorded

| | NeMo-Speech.cpp | LocalBuddy |
| --- | --- | --- |
| WER Polish (147) | 5.72% | 5.57% |
| WER English (149) | 5.31% | 5.19% |
| RTF Polish / English | 0.148 / 0.140-0.144 | 0.088 / 0.089 |
| RTF without AVX2, Polish | - | 0.231 |
| Peak memory | 897-910 MB | 1.55 GB |

LocalBuddy's time: feed-forward 55%, attention 24%, convolution 12%, subsampling 5%; int8 matrix
products are 71% of it.

## 2026-11-21 · GPU slice 3C: TDT decoder loop on the GPU

- **Machine:** NVIDIA GeForce RTX 5070 Ti; CPU, driver and RAM not recorded
- **Commit:** LocalBuddy `b529e41`
- **Setup:** FLEURS dev clips ≤ 20 s (147 Polish, 149 English), GPU, affinity `0xF00`; passes not
  recorded

| | Polish (147) | English (149) |
| --- | --- | --- |
| RTF | 0.00410 (243.9x RT, 5.44s) | 0.00396 (252.4x RT, 5.68s) |
| NeMo-Speech.cpp Vulkan RTF | 0.00966 (2.36x slower) | 0.00843 (2.13x slower) |
| WER | 5.61% | 5.25% |

Peak RAM 1097-1130 MB, peak VRAM 797 MB.

## 2026-11-21 · CPU: int8 weights packed 8 rows at a time

- **Machine:** Intel Core Ultra 7 270K Plus; driver and RAM not recorded
- **Commit:** LocalBuddy `1c1aa4f`
- **Setup:** FLEURS dev clips ≤ 20 s, CPU pinned to cores 4-7; passes not recorded

| | Before | After |
| --- | --- | --- |
| RTF English, best path (AVX-VNNI-INT8) | 0.0886 | 0.0466 |
| RTF Polish, best path | 0.0882 | 0.0461 |
| RTF Polish, AVX-VNNI path | 0.0882 | 0.0505 |
| RTF Polish, AVX2-only path | 0.0884 | 0.0819 |
| int8 product time, English | 89.5 s | 29.6 s |
| WER Polish | 5.57% | 5.57% (same 144 errors) |
| WER English | 5.19% | 5.31% (NeMo-Speech.cpp: 5.31%) |
| English words differing from NeMo-Speech.cpp | 0.34% | 0.25% |
| Peak memory | 1.55 GB | 1.61 GB |

## 2026-11-21 · CPU: activations quantized with vectors

- **Machine:** not recorded (same pin, cores 4-7, as the `f93c997` baseline)
- **Commit:** LocalBuddy `48596a7`
- **Setup:** English corpus (FLEURS dev ≤ 20 s), CPU pinned to cores 4-7; passes not recorded

| | Before | After |
| --- | --- | --- |
| RTF English | 0.0466 | 0.0423 |

Transcripts byte-identical to the previous commit (WER 5.31%).

## 2026-11-21 · GPU slice 4: 32x32 float4 Q8 GEMM, float4 attention, streaming VRAM load

- **Machine:** NVIDIA GeForce RTX 5070 Ti; CPU, driver and RAM not recorded
- **Commit:** LocalBuddy `4bde618`
- **Setup:** FLEURS dev clips ≤ 20 s (147 Polish, 149 English), GPU, affinity `0xF00`; passes not
  recorded

| | Polish (147) | English (149) |
| --- | --- | --- |
| RTF | 0.00328 (305.3x RT, 4.34s) | 0.00313 (319.8x RT, 4.48s) |
| Speed-up over NeMo Vulkan | 2.95x | 2.70x |
| WER | 5.61% | 5.25% |

Load time 3.72s -> 1.79-1.87s. Peak RAM 1077-1092 MB, peak VRAM 797 MB.

## 2026-11-21 · CPU: SiLU and residual fused into the int8 store, rest of a layer vectorized

- **Machine:** not recorded (same pin, cores 4-7, as the `f93c997` baseline)
- **Commit:** LocalBuddy `3526f82`
- **Setup:** FLEURS dev clips ≤ 20 s, CPU pinned to cores 4-7; passes not recorded

| | Before | After |
| --- | --- | --- |
| RTF English | 0.0423 | 0.0324 |
| RTF Polish | 0.046 | 0.0325 |
| RTF Polish without AVX2 | 0.2314 | 0.2237 |
| Layer norm (output norm stage), English | 0.82 s | 0.08 s |
| WER English | 5.31% | 5.31% (NeMo-Speech.cpp 5.31%) |
| WER Polish | 5.57% | 5.68% (NeMo-Speech.cpp 5.72%) |

The Polish change is 6 borderline clips, 2 better and 4 worse. Without AVX2: WER Polish 5.65%.

## 2026-11-21 · CPU: model load without a memory map or double copies

- **Machine:** not recorded (same pin, cores 4-7, as the `f93c997` baseline)
- **Commit:** LocalBuddy `83140dc`
- **Setup:** English corpus (FLEURS dev ≤ 20 s), CPU pinned to cores 4-7; passes not recorded

| | Before | After |
| --- | --- | --- |
| Peak during load | 1,534 MB | 794 MB |
| Peak over the whole corpus | 1,621 MB (with corpus audio) | 1,220 MB (engine only) |

After load 793 MB. RTF 0.0324, transcripts byte-identical.

## 2026-11-21 · CPU: vectorized subsampling

- **Machine:** not recorded (same pin, cores 4-7, as the `f93c997` baseline)
- **Commit:** LocalBuddy `5d42885`
- **Setup:** FLEURS dev clips ≤ 20 s, CPU pinned to cores 4-7; passes not recorded

| | Before | After |
| --- | --- | --- |
| Subsampling, English | 6.0 s | 1.64 s |
| RTF English | 0.0324 | 0.0296 |
| RTF Polish | 0.0325 | 0.0294 |
| RTF Polish without AVX2 | 0.2237 | 0.2200 |
| Peak memory, English | 1,220 MB | 1,030 MB |
| WER English | 5.31% | 5.31% |
| WER Polish | 5.68% | 5.61% (8 clips flipped, 5 better, 3 worse) |
| WER Polish without AVX2 | 5.65% | 5.76% (NeMo-Speech.cpp 5.72%) |

## 2026-11-21 · GPU slice 5: log-mel spectrogram on the GPU

- **Machine:** NVIDIA GeForce RTX 5070 Ti; CPU, driver and RAM not recorded
- **Commit:** LocalBuddy `32bdee4`
- **Setup:** FLEURS dev clips ≤ 20 s (147 Polish, 149 English), affinity `0xF00`; passes not
  recorded

| | Polish (147) | English (149) |
| --- | --- | --- |
| GPU RTF | 0.00292 (343.0x RT, 3.86s) | 0.00281 (355.8x RT, 4.03s) |
| Speed-up over NeMo Vulkan | 3.31x | 3.00x |
| GPU WER | 5.61% | 5.25% |
| GPU disabled (CPU) RTF | 0.08577 (11.7x RT) | 0.08052 (12.4x RT) |
| GPU disabled (CPU) WER | 5.72% | 5.31% |

GPU memory: 1072-1078 MB peak RAM (392-398 MB steady), 706 MB load / 798 MB peak VRAM.

## 2026-11-21 · CPU: attention position table projected once at load

- **Machine:** not recorded (same pin, cores 4-7, as the `f93c997` baseline)
- **Commit:** LocalBuddy `3462be1`
- **Setup:** English corpus (FLEURS dev ≤ 20 s), CPU pinned to cores 4-7; passes not recorded

| | Before | After |
| --- | --- | --- |
| Attention | 13.2 s | 10.3 s |
| RTF | 0.0296 | 0.0275 |
| Peak memory | 1,030 MB | 1,093 MB |

Transcripts byte-identical. Memory after load +57 MB (2 MB per layer).

## 2026-11-21 · CPU: relative-position attention in register tiles

- **Machine:** not recorded (same pin, cores 4-7, as the `f93c997` baseline)
- **Commit:** LocalBuddy `586b696`
- **Setup:** English corpus (FLEURS dev ≤ 20 s), CPU pinned to cores 4-7; passes not recorded

| | Before | After |
| --- | --- | --- |
| Attention | 10.3 s | 7.15 s |
| RTF | 0.0275 | 0.0250 |
| Peak memory | 1,093 MB | 1,122 MB |
| WER | 5.31% | 5.38% (173 errors, NeMo-Speech.cpp 171) |
| Words differing from NeMo-Speech.cpp | 0.31% | 0.19% |

15 clips flipped, 6 better and 6 worse, on the same knife-edge words as before.

## 2026-11-21 · CPU: activation quantizing with NeMo-Speech.cpp's x86 rounding

- **Machine:** not recorded (same pin, cores 4-7, as the `f93c997` baseline)
- **Commit:** LocalBuddy `9fa03a6`
- **Setup:** FLEURS dev clips ≤ 20 s, CPU pinned to cores 4-7; passes not recorded

| | Previous commit | This commit |
| --- | --- | --- |
| RTF English / Polish | 0.0250 / - | 0.0247 / 0.0250 |
| WER English | 5.38% | 5.31% (NeMo-Speech.cpp 5.31%) |
| WER Polish | - | 5.76% (NeMo-Speech.cpp 5.72%; 5.61% two commits ago) |
| Words differing from the council's fp32 ORT transcripts, English | 19 | 16 (NeMo-Speech.cpp 17) |
| Same, Polish | - | 8 (NeMo-Speech.cpp 7) |

## 2026-11-21 · CPU: precomputed FFT twiddles, filterbank zero bins skipped

- **Machine:** not recorded (same pin, cores 4-7, as the `f93c997` baseline)
- **Commit:** LocalBuddy `ab9f707`
- **Setup:** English corpus (FLEURS dev ≤ 20 s), CPU pinned to cores 4-7; passes not recorded

| | Before | After |
| --- | --- | --- |
| Mel | 1.44 s | 0.34 s |
| RTF | 0.0247 | 0.0243 |

Transcripts byte-identical.

## 2026-11-21 · CPU: int8 tile of 3 activation rows by 16 weight rows

- **Machine:** not recorded (same pin, cores 4-7, as the `f93c997` baseline)
- **Commit:** LocalBuddy `c3f392e`
- **Setup:** English corpus (FLEURS dev ≤ 20 s), CPU pinned to cores 4-7; passes not recorded

| | Before | After |
| --- | --- | --- |
| RTF, AVX-VNNI-INT8 (this CPU) | 0.0243 | 0.0215 |
| RTF, AVX-VNNI path | 0.0293 | 0.0267 |
| RTF, AVX2-only path | 0.0574 | 0.0551 |
| Feed-forward, AVX-VNNI-INT8 | 19.9 s | 17.2 s |

Transcripts byte-identical.

## 2026-11-21 · CPU: int8 tile widened to 4 rows by 16 outputs

- **Machine:** not recorded (same pin, cores 4-7, as the `f93c997` baseline)
- **Commit:** LocalBuddy `9e17be9`
- **Setup:** English corpus (FLEURS dev ≤ 20 s), CPU pinned to cores 4-7; passes not recorded

| | 3 x 16 | 4 x 16 |
| --- | --- | --- |
| RTF, AVX-VNNI-INT8 (this CPU) | 0.0215 | 0.0208, repeat 0.0207 |
| RTF, AVX2-only path | 0.0551 | 0.0521 |
| Feed-forward, AVX-VNNI-INT8 | 17.2 s | 16.3-16.5 s |

Transcripts byte-identical.

## 2026-11-21 · CPU engine against NeMo-Speech.cpp, one session

- **Machine:** not recorded ("this desktop", same pin, cores 4-7, as the `f93c997` baseline)
- **Commit:** LocalBuddy `416143e`
- **Setup:** FLEURS dev clips ≤ 20 s, both engines measured in one session on cores 4-7 with the
  corpus benchmark; passes not recorded

| | NeMo-Speech.cpp | LocalBuddy |
| --- | --- | --- |
| RTF Polish / English | 0.148 / 0.140-0.144 | 0.0211 / 0.0207 |
| WER Polish | 5.72% (148) | 5.76% (149) |
| WER English | 5.31% (171) | 5.31% (171) |
| Words from fp32, Polish / English | 7 / 17 | 8 / 16 |
| Peak memory | 897-910 MB | 1.13 GB |
| No AVX2: RTF, WER Polish / English | - | 0.2007, 5.65% / 5.34% |

Depthwise taps through the shared transpose helper: English transcripts byte-identical, RTF
0.0211.

## 2026-11-21 · GPU backend hardened for several GPUs

- **Machine:** NVIDIA GeForce RTX 5070 Ti and Intel(R) Graphics; CPU, driver and RAM not recorded
- **Commit:** LocalBuddy `4e23b1a`
- **Setup:** FLEURS dev clips ≤ 20 s (147 Polish, 149 English), GPU; affinity and passes not
  recorded

| | Polish (147) | English (149) |
| --- | --- | --- |
| RTX 5070 Ti RTF | 0.00292 (342x RT) | 0.00282 (355x RT) |
| Intel(R) Graphics RTF | 0.04216 (23.7x RT) | 0.04160 (24.0x RT) |
| WER (both GPUs) | 5.61% | 5.25% |

296/296 identical transcripts between the GPUs. Intel iGPU long clips: 18 s, 36 s, 72 s (1/1
exact against CPU) and 145 s complete with no hangs or TDRs.

## 2026-11-22 · CPU kernels hardened after review; PR #2 summary

- **Machine:** not recorded (same pin, cores 4-7, as the `f93c997` baseline)
- **Commit:** LocalBuddy `bb3493c` (head of PR #2, perf/engine-cpu)
- **Setup:** FLEURS dev clips ≤ 20 s, CPU pinned to cores 4-7; NeMo-Speech.cpp `serve --device
  cpu` on the same model and cores; passes not recorded

From the commit message (English corpus):

| | Before | After |
| --- | --- | --- |
| RTF, AVX2 product path | 0.0521 | 0.0485 |
| RTF, default path | - | 0.0206 (WER 5.31%) |

Transcripts identical (149 on the AVX2 path).

From the PR #2 description, the branch's result against NeMo-Speech.cpp:

| | NeMo-Speech.cpp | LocalBuddy before | LocalBuddy now |
| --- | --- | --- | --- |
| RTF PL / EN | 0.148 / 0.142 | 1.7× / 1.6× faster | 0.0211 / 0.0206 (7.0× / 6.9× faster) |
| WER PL / EN | 5.72% / 5.31% | −0.15 / −0.12 | +0.04 / ±0.00 |
| Peak memory | 0.91 GB | +0.64 GB | +0.22 GB (1.13 GB) |
| AVX-VNNI path (EN) | | | 0.0254 (5.6×) |
| AVX2-only path (EN) | | | 0.0485 (2.9×) |
| No AVX2 (128-bit) | | | 0.2007 / 0.2006, WER 5.65% / 5.34% |

## 2026-11-22 · GPU backend merged with the CPU engine; PR #1 summary

- **Machine:** Intel Core Ultra 7 270K Plus with NVIDIA GeForce RTX 5070 Ti (16 GB) and Intel(R)
  Graphics (integrated); Windows 11 26200; driver and RAM not recorded
- **Commit:** LocalBuddy `51e4b07` (head of PR #1, perf/engine-gpu)
- **Setup:** FLEURS dev clips ≤ 20 s (147 Polish, 149 English), cores 4-7 (`0xF0`); CPU on 4
  cores, AVX-VNNI-INT8; passes not recorded

| Backend | PL RTF (× RT) | EN RTF (× RT) | PL / EN WER | Steady / peak RAM | Peak VRAM |
| --- | --- | --- | --- | --- | --- |
| RTX 5070 Ti | 0.00309 (323×) | 0.00297 (336×) | 5.61% / 5.25% | 411 MB / 414 MB | 798 MB |
| Intel(R) Graphics | 0.04213 (23.7×) | 0.04157 (24.1×) | 5.61% / 5.25% | 1.08 GB / 1.15 GB | 800 MB |
| LocalBuddy CPU | 0.0210 (47.6×) | 0.0206 (48.5×) | 5.76% / 5.31% | 850 MB / 1.13 GB | — |
| NeMo-Speech.cpp v0.2.0 `--device vulkan` (RTX 5070 Ti) | 0.00966 (103×) | 0.00843 (119×) | 5.53% / 5.44% | 122 MB / 774 MB | 941 MB |

- GPU peak RAM with the `RandomAccess` GGUF reader: 1.07 GB -> 414 MB on the RTX 5070 Ti,
  1.74 GB -> 1.15 GB on the Intel iGPU.
- CPU details: EN WER 5.31%, 0.34% vs `en-nemo.tsv` (11/3196 differ, 136/149 identical), peak
  1,093 MB; PL WER 5.76%, 0.27% vs `pl-nemo.tsv` (7/2577 differ, 139/147 identical), peak
  1,125 MB.
- 296/296 identical transcripts between the RTX 5070 Ti and the Intel iGPU.

## 2026-11-22 · One corpus benchmark for both engines on every device: smoke check

- **Machine:** NVIDIA GeForce RTX 5070 Ti and Intel iGPU; CPU, driver and RAM not recorded
- **Commit:** LocalBuddy `4670f47`
- **Setup:** first 5 English FLEURS clips, cores 4-7; passes not recorded

| Engine / device | RTF | GPU memory |
| --- | --- | --- |
| LocalBuddy CPU | 0.0294 | |
| LocalBuddy RTX | 0.0034 | 806 MB dedicated |
| LocalBuddy Intel | 0.0425 | 806 MB shared |
| NeMo-Speech.cpp CPU | 0.1246 | |
| NeMo-Speech.cpp Vulkan RTX | 0.0079 | 838 MB dedicated |

Text identical to `en-nemo.tsv` in every run except NeMo Vulkan (4/5, as before).

## 2026-11-22 · First full matrix against NeMo-Speech.cpp

- **Machine:** Intel Core Ultra 7 270K Plus with NVIDIA GeForce RTX 5070 Ti and Intel iGPU;
  driver and RAM not recorded
- **Commit:** not recorded; it ran after LocalBuddy `4670f47` (which added `Run-Matrix.ps1`) and
  before `c2c2769` (which compares against it)
- **Setup:** FLEURS Polish and English at ≤ 20 s, 60 s and 2 min; pin F0 (4 E-cores, see the
  `bf1b4a5` record); best of 2 passes. Source: PR #3's "Matrix before the speed-ups"

| Lang | Length | Device | NeMo RTF | LocalBuddy RTF | ×NeMo | WER NeMo / LB |
| --- | --- | --- | --- | --- | --- | --- |
| PL | ≤ 20 s | RTX / Intel / CPU | 0.00601 / 0.06982 / 0.14050 | 0.00300 / 0.04211 / 0.02068 | 2.00 / 1.66 / 6.79× | 5.53 / 5.61% (GPU), 5.72 / 5.76% (CPU) |
| PL | 60 s | RTX / Intel / CPU | 0.00558 / 0.05980 / 0.14840 | 0.00262 / 0.04453 / 0.02960 | 2.13 / 1.34 / 5.01× | 8.75–8.98% / 8.83–8.86% |
| PL | 2 min | RTX / Intel / CPU | 0.00564 / 0.06338 / 0.16572 | 0.00311 / 0.05475 / 0.06378* | 1.81 / 1.16 / 2.60×* | 10.08–10.24% / 9.84–9.92% |
| EN | ≤ 20 s | RTX / Intel / CPU | 0.00549 / 0.06490 / 0.14157 | 0.00292 / 0.04156 / 0.02045 | 1.88 / 1.56 / 6.92× | 5.31–5.44% / 5.25–5.31% |
| EN | 60 s | RTX / Intel / CPU | 0.00422 / 0.05410 / 0.14964 | 0.00252 / 0.04363 / 0.02902 | 1.67 / 1.24 / 5.16× | about 31%, model drops sentences after pauses |
| EN | 2 min | RTX / Intel / CPU | 0.00436 / 0.05729 / 0.16052 | 0.00302 / 0.05434 / 0.04416 | 1.44 / 1.05 / 3.63× | about 43%, same |

\* The PL 2-minute CPU run was disturbed by other load: a quiet re-check of 3 of those clips gave
0.044.

## 2026-11-22 · Quick A/B subset for Run-Matrix

- **Machine:** not recorded (CPU, Intel and RTX devices, as in the first matrix)
- **Commit:** LocalBuddy `c2c2769`
- **Setup:** Polish, 3 × 2 min + 30 clips ≤ 20 s, best of 3 passes; affinity not recorded
  (the matrix's pin then was F0)

| | CPU | Intel | RTX |
| --- | --- | --- | --- |
| 2 min | 0.0439 | 0.0543 | 0.00308 |
| ≤ 20 s | 0.0209 | 0.0423 | 0.00305 |

3.5 min for the set; passes within 1%; identical text to the matrix in every run.

## 2026-11-22 · Memory given back when a session ends

- **Machine:** not recorded
- **Commit:** LocalBuddy `6a0132d`
- **Setup:** `Spike --session-memory`: load, transcribe, dispose, engine still referenced, no
  forced GC from the caller; 3 sessions on CPU and on GPU

| | Before | After |
| --- | --- | --- |
| CPU, private memory after sessions 1 / 2 / 3 | 979 MB / 1.8 GB / 2.57 GB | 26 MB after every session |
| CPU Dispose | | 51-54 ms |
| GPU, 10 s after stop | 102-156 MB private, GC heap 76-80 MB kept | 27-29 MB private, GC heap 3 MB |
| GPU Dispose | | 32-37 ms |

## 2026-11-22 · CPU attention: 32 query rows per task

- **Machine:** not recorded
- **Commit:** LocalBuddy `c12c004`
- **Setup:** `pl_pl/long120` (2-minute Polish clips), `--limit 2`, `--affinity F0`; passes not
  recorded

| | Before | After |
| --- | --- | --- |
| Attention | 6.72 s | 4.24 s |
| RTF | 0.0444 | 0.0342 |
| Peak RAM | 1584 MB | 1425 MB |

Identical text 2/2.

## 2026-11-22 · GC pauses per corpus pass

- **Machine:** not recorded
- **Commit:** LocalBuddy `2f48b9e`
- **Setup:** long corpus passes; 2 `long120` clips for the GC check

Long-corpus passes differed by up to 40% (60 s: RTF 0.0296 vs 0.0420). GC pause time on 2
`long120` clips was 0.01 s, so garbage collection does not explain the gap.

## 2026-11-22 · CPU thread budgets and core pins

- **Machine:** not recorded (24 cores; P-cores are CPUs 0, 1, 10-13, 22, 23; mask F0 is E-cores)
- **Commit:** LocalBuddy `bf1b4a5`
- **Setup:** Polish subsets (3 × 2 min, 30 × ≤ 20 s), CPU, best of 2 passes; transcripts
  identical at every budget

| Pin / threads | RTF ≤ 20 s | RTF 2 min |
| --- | --- | --- |
| 4 E-cores, mask F0 (the benchmark's pin) | 0.0214 | 0.0391 |
| 4 E-cores, one cluster, 3C | 0.0222 | 0.0355 |
| no pin, 4 threads (the app then) | 0.0233 | 0.0310 |
| 4 P-cores, C03 | 0.0144 | 0.0257 |
| 8 P-cores, C03C03, 8 threads | 0.0109 | 0.0155 |
| all 24 cores, 8 threads | 0.0155 | 0.0155 |
| all 24 cores, 16 threads | 0.0140 | 0.0120 |

## 2026-11-22 · CPU: one thread per fast core, up to 8

- **Machine:** not recorded (same hybrid CPU as the `bf1b4a5` record)
- **Commit:** LocalBuddy `8122b32`
- **Setup:** Polish subsets (≤ 20 s and 2 min), CPU, best of 3 passes; transcripts identical
  everywhere

| Pin | Threads | RTF ≤ 20 s | RTF 2 min |
| --- | --- | --- | --- |
| no pin (the app), before | 4 | 0.0233 | 0.0310 |
| no pin (the app), now | 8 | 0.0124 | 0.0153 |
| C03 | 4 | 0.0145 | 0.0259 |
| F0 | 4 | 0.0207 | 0.0335 |

Unpinned passes vary 0.0124-0.0160. Benchmarks pin C03 (4 P-cores) from this commit on.

## 2026-11-22 · GPU attention tiled into 32x32 FlashAttention blocks

- **Machine:** Intel iGPU (and RTX 5070 Ti for the tests); CPU, driver and RAM not recorded
- **Commit:** LocalBuddy `4fbee57`
- **Setup:** 2 clips of `pl_pl/long120`, Intel iGPU; affinity and passes not recorded

| | Before | After |
| --- | --- | --- |
| Intel 2-clip RTF | 0.05502 | 0.04373 |
| Encoder | 12.80 s | 10.04 s |

0.00% difference, 2/2 identical text.

## 2026-11-22 · GPU decoder dispatches fused

- **Machine:** Intel iGPU and RTX 5070 Ti; CPU, driver and RAM not recorded
- **Commit:** LocalBuddy `1ed2dee`
- **Setup:** 2 clips of `pl_pl/long120`; affinity and passes not recorded

| | Intel | RTX |
| --- | --- | --- |
| 2-clip RTF | 0.04309 | 0.00219 |

0.00% difference, 2/2 identical text.

## 2026-11-22 · GPU decoder batches bounded by a time budget

- **Machine:** Intel Core Ultra 7 270K Plus with NVIDIA GeForce RTX 5070 Ti and Intel iGPU;
  driver and RAM not recorded
- **Commit:** LocalBuddy `3022ad7`
- **Setup:** the matrix's clips (≤ 20 s, 60 s, 2 min), GPU; pin and passes not recorded

| | ≤ 20 s | 60 s | 2 min | Identical transcripts |
| --- | --- | --- | --- | --- |
| RTX PL | 0.00277 | 0.00203 | 0.00211 | 147, 22, 11 |
| RTX EN | 0.00267 | 0.00198 | 0.00204 | 149, 23, 12 |
| Intel PL | 0.04136 | 0.03962 | 0.04298 | 147, 22, 11 |

Speed unchanged by the bound; transcripts identical to the matrix.

## 2026-11-22 · GPU Q8 GEMM: 64x64 tile above 96 rows

- **Machine:** Intel Core Ultra 7 270K Plus with NVIDIA GeForce RTX 5070 Ti and Intel(R)
  Graphics; driver and RAM not recorded
- **Commit:** LocalBuddy `b891d67`, against the build before it
- **Setup:** `Spike --gemm-bench` per encoder layer; corpus best of 3, pin C03, old build against
  new

GEMM bench, new kernel against the old:

| Frames | 25 | 96 | 250 | 1500 |
| --- | --- | --- | --- | --- |
| RTX 5070 Ti | 1.09x | 1.01x | 1.38x | 1.54x |
| Intel Graphics | 1.05x | 1.11x | 1.66x | 1.61x |

Corpus RTF (from PR #3, which gives every value the commit message abbreviates):

| Device | PL ≤ 20 s | PL 60 s | PL 2 min | EN 60 s | EN 2 min |
| --- | --- | --- | --- | --- | --- |
| RTX 5070 Ti | 0.00273 → 0.00256 (1.07×) | 0.00200 → 0.00145 (1.38×) | 0.00207 → 0.00154 (1.34×) | 0.00192 → 0.00135 (1.42×) | 0.00202 → 0.00147 (1.37×) |
| Intel iGPU | 0.04152 → 0.03056 (1.36×) | 0.03929 → 0.02745 (1.43×) | 0.04270 → 0.03057 (1.40×) | 0.03857 → 0.02663 (1.45×) | 0.04224 → 0.03020 (1.40×) |

- Transcripts identical on every clip; WER and VRAM unchanged.
- Model load 2.0 s -> 2.7 s (unpinned): FXC takes 2.5 s on the unrolled 64x64 kernel (0.36 s
  before).
- The commit's "Intel small kernel 0.94x -> 1.05x" is left out: `fc6b30d` says the 0.94x figure
  came from a per-row bounds check that was tried and dropped, not from the old kernel.

## 2026-11-22 · GEMM review fixes

- **Machine:** not recorded
- **Commit:** LocalBuddy `fc6b30d`
- **Setup:** GPU model load, unpinned

Load time unchanged: 2.73 s unpinned (2.0 s before `b891d67`). The GEMM bench now counts outputs
a variant never writes: a 128 tile on a 64 kernel reports 2,475,008 outputs not written, where it
had shown a false 1.92x win.

## 2026-11-23 · CPU: 3x faster activation quantizing, faster attention

- **Machine:** Intel Core Ultra 7 270K Plus (the main machine, per PR #3); driver and RAM not
  recorded
- **Commit:** LocalBuddy `95c8512`, against its parent
- **Setup:** CPU, 4 P-cores, affinity C03; `Spike --cpu-bench` per layer; corpus old build against
  new, 4 alternating rounds for ≤ 20 s

Kernel bench per layer:

| | Before | After |
| --- | --- | --- |
| T=250 | 14.00 ms | 11.44 ms (1.22x) |
| T=1500, before the attention changes | 102.5 ms | 96.9 ms |
| Attention alone, T=250 | 3.0 ms | 2.8 ms |
| Attention alone, T=1500 | 47.4 ms | 39.9 ms |
| Quantize, 8000 blocks, one thread | 565 us | 184-201 us |
| Attention per layer at 2 min, softmax max only | 47.3 ms | 45.0 ms |

Corpus RTF:

| | Before | After |
| --- | --- | --- |
| PL ≤ 20 s (30 clips), best | 0.01592 | 0.01378 (1.16x) |
| PL ≤ 20 s (30 clips), median | 0.01657 | 0.01391 (1.19x) |
| PL 2 min (3 clips) | 0.02629 | 0.02496 (1.05x) |
| EN 2 min (3 clips) | 0.02661 | 0.02529 (1.05x) |

Transcripts identical on every clip (30/30, 3/3, 3/3); every kernel's checksum unchanged. The
kernel bench ran with default tiering; see the `ca13477` record for what that means for its
quantize times.

## 2026-11-23 · Quantize review fixes

- **Machine:** Intel Core Ultra 7 270K Plus (the main machine, per PR #3); driver and RAM not
  recorded
- **Commit:** LocalBuddy `304b764`, against `95c8512`
- **Setup:** `Spike --cpu-bench`, 4 P-cores, 3 alternating rounds; default tiering

| | `95c8512` | `304b764` |
| --- | --- | --- |
| Quantize, ff in, T=250 (best) | 0.20 ms | 0.23 ms |
| Quantize, ff out, T=1500 (best) | 0.87 ms | 0.93 ms |

Within run-to-run noise; all 14 kernel checksums identical in every run. `ca13477` later found
that tiered bench runs time Tier0 code for Quantize, so these times are Tier0 times.

## 2026-11-23 · CPU bench with tiering off

- **Machine:** Intel Core Ultra 7 270K Plus (the main machine, per PR #3); driver and RAM not
  recorded
- **Commit:** LocalBuddy `ca13477`, against `95c8512`'s kernels
- **Setup:** `Spike --cpu-bench`, 4 P-cores, 3 alternating rounds, `DOTNET_TieredCompilation=0`

| | `95c8512` | `ca13477` |
| --- | --- | --- |
| Quantize, ff in, T=250 | 0.04-0.06 ms | 0.04-0.06 ms |
| Quantize, ff out, T=1500 | 0.86-0.88 ms | 0.87-0.90 ms |

T=250 kernels total: 13-14 ms with default tiering, 9.5 ms with tiering off.

All 13 kernel checksums identical in every run. With default tiering, Quantize stays at
instrumented Tier0 for the whole bench, so a tiered A/B showed a false 40% quantize slowdown; it
is not a result.

## 2026-11-23 · GPU: 64x64 GEMM compiled in the background; load time

- **Machine:** Intel Core Ultra 7 270K Plus with NVIDIA GeForce RTX 5070 Ti and Intel iGPU;
  driver and RAM not recorded
- **Commit:** LocalBuddy `953f41c` and its review fixes `19d2905`, against `3022ad7` (before the
  64x64 tile) and `ca13477`
- **Setup:** GPU model load, unpinned like the app, 3 rounds each; transcripts on 40 Polish and
  40 English clips up to 20 s per GPU

| Load time | `3022ad7` | `ca13477` | `953f41c` | `19d2905` |
| --- | --- | --- | --- | --- |
| RTX 5070 Ti | 2.01-2.02 s | 2.74-2.75 s | 1.90-1.92 s | 1.93-1.94 s |
| Intel iGPU | 1.99-2.00 s | 2.69-2.73 s | 2.30 s | 2.29-2.31 s |

- Starting the compile after the other pipelines left Intel at 2.29-2.30 s, so its remaining
  0.3 s is not this compile competing for the CPU.
- Transcripts identical to `ca13477`'s in 160/160, including clips that ran while the 64x64
  kernel still compiled.

## 2026-11-23 · Final matrix against NeMo-Speech.cpp

- **Machine:** Intel Core Ultra 7 270K Plus with NVIDIA GeForce RTX 5070 Ti and Intel iGPU;
  driver and RAM not recorded
- **Commit:** reported at LocalBuddy `19d2905` (head of PR #3); the exact build of each column is
  not recorded, but the CPU column ran before `95c8512`
- **Setup:** FLEURS Polish and English at ≤ 20 s, 60 s and 2 min; pin C03 (4 P-cores); passes not
  stated (`Run-Matrix.ps1` kept the best of 3 from `c2c2769` on). Source: PR #3's final matrix

LocalBuddy RTF, and in brackets NeMo-Speech.cpp RTF ÷ LocalBuddy RTF on the same device:

| | RTX 5070 Ti | Intel iGPU | CPU |
| --- | --- | --- | --- |
| PL ≤ 20 s | 0.00260 (2.3×) | 0.03054 (2.2×) | 0.01505 (4.2×) |
| PL 60 s | 0.00148 (3.1×) | 0.02745 (2.1×) | 0.02223 (4.1×) |
| PL 2 min | 0.00156 (3.1×) | 0.03076 (2.0×) | 0.02614 (3.9×) |
| EN ≤ 20 s | 0.00245 (2.1×) | 0.02971 (2.2×) | 0.01467 (4.3×) |
| EN 60 s | 0.00141 (2.6×) | 0.02684 (2.0×) | 0.02269 (4.2×) |
| EN 2 min | 0.00149 (2.5×) | 0.03002 (1.9×) | 0.02589 (4.2×) |

- WER on par with NeMo everywhere (within about 0.1–0.2 points).
- Model load: LocalBuddy CPU about 1.0 s; NeMo 0.55–1.6 s. GPU load is in the previous record.
- GPU transcripts identical to the matrix on every clip: RTX 364/364, Intel 180/180.

## 2026-11-23 · Figures that were kept in the engine's code comments

- **Machine:** as listed per row. "Inferred" means the source names only the core pin, not the CPU.
- **Commit:** LocalBuddy `19d2905`, the state that moved here. Each row names the commit that
  wrote the comment, found with `git blame`.
- **Setup:** as listed per row. These figures sat in code comments rather than in commit
  messages. They moved here when the comments were removed.

| Figure | Value | Source commit | Machine |
| --- | --- | --- | --- |
| Quantize when .NET `Half` conversion runs while 256-bit registers are live | about 4x slower | `95c8512` | Core Ultra 7 270K Plus |
| Attention keys in runs of key-column pairs instead of rows a width apart | score phase 11% faster at 2 min | `95c8512` | Core Ultra 7 270K Plus (inferred), affinity C03 |
| Attention prep head by head, without two integer divisions by dk per element | attention 10% faster at 20 s, 5% at 2 min | `95c8512` | Core Ultra 7 270K Plus (inferred), affinity C03 |
| One attention head's data per layer at 2 min | 2.5 MB (L2 is 2 MB per E-core, 3 MB per P-core) | `c12c004` | Core Ultra 7 270K Plus (inferred), affinity F0 |
| Block scores, 32 × T floats at 2 min | 210 KB | `c12c004` | any |
| Position table per layer at 2 min | 13 MB | `c12c004` | any |
| Positional projections computed at load for 251 frames (20 s) | 2 MB per layer | `3462be1` | any |
| Output of subsampling conv 0 for one 20 s utterance (no longer built on the CPU) | 65 MB | `5d42885` | any |
| CPU weights held as managed arrays | about 860 MB | `6a0132d` | any |
| Thread budget: 8 threads on 8 P-cores against the earlier fixed 4 threads | about 2x faster | `8122b32` | Core Ultra 7 270K Plus |
| Small Q8 GEMM tile, one bounds check per row instead of per four rows, 25 frames | RTX 1.26x (1.09x with the four-row check); Intel 0.94x (1.05x) | `fc6b30d` | RTX 5070 Ti, Intel Graphics |
| Partial unrolling of the GEMM k-loop | Intel 11% slower | `b891d67` | Intel Graphics |
| 64 × 64 tile slower than 32 × 32 up to 96 rows, faster from 128 rows | 96 rows ≈ 7.7 s of audio (encoder products), ≈ 3.9 s (positional projection, 2T − 1 rows) | `19d2905` | RTX 5070 Ti |
| Dispose or a failed load waiting for the background 64 × 64 compile | up to about 2.5 s | `19d2905` | RTX 5070 Ti |
| Variation between passes of long CPU matrix runs | up to 40% | `c2c2769` | Core Ultra 7 270K Plus |
| Windows GPU timeout (TDR) against the decoder submit budget in `DecodeBatchTests` | 2 s timeout, 350 ms test budget | `3022ad7` | any (Windows default) |

## 2026-11-23 · The move into ParakeetRuntime changed no transcript

- **Machine:** Intel Core Ultra 7 270K Plus, NVIDIA GeForce RTX 5070 Ti, driver not recorded, RAM not recorded
- **Commit:** ParakeetRuntime `4738960` (verbatim move) against the comment cleanup that follows it
- **Setup:** model `parakeet-tdt-0.6b-v3.q8_0.gguf`; FLEURS `pl_pl` and `en_us` `wav16`, first 20 clips ≤ 20 s
  each, plus `pl_pl` `long120`, first 2 clips; devices `gpu` (RTX 5070 Ti) and `cpu`; no affinity; 1 pass

| Run | Identical text | WER against the other build |
| --- | --- | --- |
| pl_pl ≤ 20 s, GPU | 20/20 | 0.00% |
| pl_pl ≤ 20 s, CPU | 20/20 | 0.00% |
| en_us ≤ 20 s, GPU | 20/20 | 0.00% |
| en_us ≤ 20 s, CPU | 20/20 | 0.00% |
| pl_pl 2 min, GPU | 2/2 | 0.00% |
| pl_pl 2 min, CPU | 2/2 | 0.00% |

The 93 tests also pass on both builds, and the two Q8 GEMM shaders compile to identical FXC
bytecode. No speed was measured for this record: these runs check transcripts only.

## 2026-11-23 · Corrections: machine attributions and the full GEMM tile table

- **Machine:** not applicable. This record corrects earlier records, which stay as they were written.
- **Commit:** the sources named below
- **Setup:** a check of every seeded record against its commit message and pull request

**Machine attributions.** The CPU named in these records is inferred, not stated by their source.
Read their **Machine** line as "inferred: Intel Core Ultra 7 270K Plus".

| Record | Why it's inferred |
| --- | --- |
| 2026-11-22 · First full matrix against NeMo-Speech.cpp | PR #3 names the GPUs and the pin, not the CPU. |
| 2026-11-22 · GPU decoder batches bounded by a time budget | `3022ad7` names no CPU. |
| 2026-11-22 · GPU Q8 GEMM: 64x64 tile above 96 rows | `b891d67` and PR #3 name no CPU. |
| 2026-11-23 · CPU: 3x faster activation quantizing, faster attention | `95c8512` says only "4 P-cores, affinity C03". |
| 2026-11-23 · Quantize review fixes | `304b764` names no CPU. |
| 2026-11-23 · CPU bench with tiering off | `ca13477` names no CPU. |
| 2026-11-23 · GPU: 64x64 GEMM compiled in the background; load time | `953f41c` names no CPU. |
| 2026-11-23 · Final matrix against NeMo-Speech.cpp | PR #3 names the GPUs and the pin, not the CPU. |
| 2026-11-23 · Figures that were kept in the engine's code comments: the rows for `95c8512`, `8122b32` and `c2c2769` | Their sources name no CPU. |

The inference rests on `Run-Matrix.ps1` at LocalBuddy `19d2905`, whose `C03` pin is "4 P-cores
of the Core Ultra 7 270K Plus (CPUs 0, 1, 10, 11)", and on PR #1, which names that machine. The
2026-11-22 record "CPU: one thread per fast core, up to 8" says "same hybrid CPU as the
`bf1b4a5` record". Neither source names the CPU there either. `8122b32` mentions an i7-11850H only
as an example of an 8-core laptop, not as the benchmark machine.

**Full GEMM tile table** from the `Q8Gemm.hlsl` comment at LocalBuddy `19d2905` (written in
`b891d67`, measured 2026-11-22). The 2026-11-22 GEMM record gives only part of it. The comment
names no CPU or driver. Values are speed-ups against the single 32 x 32 kernel used before, from
`--gemm-bench` with the encoder's per-layer shapes. "Frames" is the row count of most of the
layer's products.

| GPU | Kernel | 25 | 64 | 96 | 128 | 250 | 1500 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RTX 5070 Ti | small (32 x 32) | 1.09x | 1.03x | 1.01x | 1.01x | 1.02x | 1.00x |
| RTX 5070 Ti | large (64 x 64) | 0.82x | 0.86x | 0.95x | 1.03x | 1.38x | 1.54x |
| Intel Graphics | small (32 x 32) | 1.05x | 1.10x | 1.11x | 1.09x | 1.11x | 1.12x |
| Intel Graphics | large (64 x 64) | 0.88x | 1.54x | 1.29x | 1.65x | 1.66x | 1.61x |

## 2026-11-23 · WAV reading and conversion to 16 kHz mono

- **Machine:** Intel Core Ultra 7 270K Plus, NVIDIA GeForce RTX 5070 Ti, driver 610.88, 95 GB RAM
- **Commit:** the ParakeetRuntime commit that adds this record (the WAV reader), on top of `44b1ae8`
- **Setup:** `WavAudio.Read16KhzMono` against NAudio.Core 2.2.1 (`WaveFileReader`,
  `StereoToMonoSampleProvider`, `WdlResamplingSampleProvider`); model `parakeet-tdt-0.6b-v3.q8_0.gguf`
  on the RTX 5070 Ti; 30 FLEURS `en_us` clips, each converted to 48 kHz stereo float, 44.1 kHz stereo
  PCM16 and 8 kHz mono PCM16; a 600.64 s 48 kHz stereo PCM16 file; no affinity; 3 passes

| Measure | ParakeetRuntime | NAudio WDL |
| --- | --- | --- |
| 600.64 s, 48 kHz stereo PCM16 to 16 kHz mono | 283–486 ms | 503–599 ms |
| Managed memory allocated for that file | 36 MB (the 16 kHz result is 37 MB) | not measured |

| Clips | Identical transcripts, ParakeetRuntime vs NAudio WDL input |
| --- | --- |
| 48 kHz stereo float | 30/30 |
| 44.1 kHz stereo PCM16 | 30/30 |
| 8 kHz mono PCM16 | 25/30 |

At 8 kHz the two resamplers' upsampling filters differ, so 5 transcripts differ; WER was not compared.

## 2026-11-24 · Long audio: NVIDIA's PyTorch model, one call, and cutting at the quietest points

- **Machine:** Intel Core Ultra 7 270K Plus, NVIDIA GeForce RTX 5070 Ti, driver 610.88, 95 GB RAM
- **Commit:** the ParakeetRuntime commit that adds this record (`QuietestPointCutter`), on top of `f6c2b33`
- **Model:** `parakeet-tdt-0.6b-v3.q8_0.gguf` for ParakeetRuntime; NVIDIA's PyTorch checkpoint
  `nvidia/parakeet-tdt-0.6b-v3` in NeMo 3.0.0 with torch 2.11.0+cu128 for the reference
- **Audio:** FLEURS dev clips joined with 0.5 s of silence into files of about 60 s (`long60`:
  23 English, 22 Polish) and about 120 s (`long120`: 12 English, 11 Polish), different speakers in one
  file; the 150 English `wav16` clips for the single-clip row
- **ParakeetRuntime command:** `parakeet-runtime --corpus <list.txt> --reference <dev.tsv> --device gpu`,
  with `--cut` for the cut rows; no affinity; 1 pass
- **PyTorch:** `ASRModel.from_pretrained` and `transcribe` on the whole file, with full attention, and with
  `change_attention_model("rel_pos_local_attn", [256, 256])` as NVIDIA's model card suggests for long audio
- **Scoring:** words lower-cased, anything other than letters and digits separates words

| Audio | PyTorch, full attention | PyTorch, local attention | ParakeetRuntime, one call | ParakeetRuntime, cut |
| --- | --- | --- | --- | --- |
| English, single clips | 5.47% (178/3253) | not run | see 2026-11-23 | no cut (all ≤ 20 s) |
| English `long60` | 29.79% (948/3182) | 29.79% (948/3182) | 32.24% (1026/3182) | 6.19% (197/3182) |
| English `long120` | 44.76% (1456/3253) | 46.17% (1502/3253) | 43.38% (1411/3253) | 5.99% (195/3253) |
| Polish `long60` | 8.67% (229/2640) | not run | 8.86% (234/2640) | 6.02% (159/2640) |
| Polish `long120` | not run | not run | 9.92% (249/2509) | 6.14% (154/2509) |

- NVIDIA's own model loses whole sentences from these files too, so the loss in one call is the
  model's behaviour, not ParakeetRuntime's. Most English errors are deletions of 8 or more words in a row.
- The cut rows' transcripts are identical, file for file, to the council prototype's
  `quietest-20` runs (68/68 files); the one-call rows to its `whole-400` runs (68/68).
- GPU compute for the 1,488 s of English `long60`: 2.18 s in one call per file, 3.01 s cut.

## 2026-11-24 · Long audio on the CPU: one call and cut

- **Machine:** Intel Core Ultra 7 270K Plus, 95 GB RAM; int8 path AvxVnniInt8, 4 threads
- **Commit:** `4dcb752`
- **Model:** `parakeet-tdt-0.6b-v3.q8_0.gguf`
- **Audio:** the FLEURS `long60` and `long120` files of the 2026-11-24 long-audio record
- **Command:** `parakeet-runtime --corpus <list.txt> --reference <dev.tsv> --device cpu --affinity C03`,
  with `--cut` for the cut rows; 1 pass, one run at a time

| Audio | Seconds | One call: WER | One call: RTF | Cut: WER | Cut: RTF |
| --- | --- | --- | --- | --- | --- |
| English `long60` | 1487.7 | 30.80% (980/3182) | 0.01893 | 6.19% (197/3182) | 0.01417 |
| English `long120` | 1526.0 | 42.85% (1394/3253) | 0.02395 | 5.93% (193/3253) | 0.01444 |
| Polish `long60` | 1423.1 | 8.83% (233/2640) | 0.01962 | 5.91% (156/2640) | 0.01447 |
| Polish `long120` | 1361.1 | 9.84% (247/2509) | 0.02408 | 6.26% (157/2509) | 0.01478 |

- Cutting helps on the CPU as on the GPU, and the CPU is also 25–40% faster cut, because attention
  over a 20 s piece costs less than over the whole file.
- The CPU's cut transcripts differ from the GPU's in 0.34–0.42% of words (identical text in 4–13
  files per corpus); the int8 CPU path and the GPU's kernels round differently.

## 2026-11-25 · Matrix against NeMo-Speech.cpp on a laptop (i7-11850H, MX450, UHD)

- **Machine:** Intel Core i7-11850H (8 cores, 16 threads, AVX-512), 32 GB RAM, on mains power; NVIDIA GeForce
  MX450 2 GB (driver 596.71) and Intel UHD Graphics (driver 32.0.101.7088)
- **Commit:** `1078f4e` for `wav16`, `9ab9a2f` for `long60`, `ec70723` for `long120`; the engine is the same in all
  three (only the exe's page changed)
- **Model:** `parakeet-tdt-0.6b-v3.q8_0.gguf` for both engines; NeMo-Speech.cpp v0.3.0, Windows x86_64 Vulkan release
- **Audio:** rebuilt on this machine from FLEURS dev: the first 150 rows of each language's `dev.tsv`, float WAV
  converted to 16-bit; `long60` and `long120` join those clips in order with 0.5 s of silence until a file
  reaches 60 or 120 s (English 21 and 11 files, Polish 19 and 10). Not the same files as the desktop's corpus,
  so compare these rows only with each other.
- **Command:** `scripts/Run-Matrix.ps1` with `-Affinity 5500` (4 physical cores, no SMT siblings),
  `-LocalDevices gpu:MX450, gpu:Intel, cpu`, `-NemoDevices vulkan:0, vulkan:1`; 3 passes, best reported; whole
  files in one call (no `--cut`)

ParakeetRuntime RTF, and in brackets NeMo-Speech.cpp RTF ÷ ParakeetRuntime RTF on the same device:

| | CPU | MX450 | Intel UHD |
| --- | --- | --- | --- |
| EN ≤ 20 s | 0.05951 (3.42×) | 0.02592 (1.13×) | 0.09647 (0.99×) |
| PL ≤ 20 s | 0.05741 (3.46×) | 0.02419 (1.22×) | 0.09764 (0.94×) |
| EN 60 s | 0.07367 (2.78×) | 0.01930 (1.21×) | 0.09065 (0.93×) |
| PL 60 s | 0.07017 (2.97×) | 0.02136 (1.18×) | 0.09304 (0.94×) |
| EN 2 min | 0.10576 (2.20×) | 0.04666 (0.74×) | 0.10375 (0.92×) |
| PL 2 min | 0.11328 (2.35×) | 0.05128 (0.69×) | 0.10512 (1.01×) |

Word error rate, ParakeetRuntime / NeMo-Speech.cpp on the same device:

| | CPU | MX450 | Intel UHD |
| --- | --- | --- | --- |
| EN ≤ 20 s | 5.97% / 5.97% | 5.97% / 6.00% | 5.97% / 6.03% |
| PL ≤ 20 s | 6.68% / 6.72% | 6.64% / 6.64% | 6.64% / 6.56% |
| EN 60 s | 23.62% / 24.09% | **36.02%** / 22.78% | **36.02%** / 22.92% |
| PL 60 s | 7.80% / 7.88% | 7.88% / 7.84% | 7.88% / 7.72% |
| EN 2 min | 36.91% / 36.84% | **71.92%** / 35.64% | **71.92%** / 35.38% |
| PL 2 min | 10.33% / 10.33% | 10.29% / 10.37% | 10.29% / 10.37% |

- The bold rows come from one passage. On `en_us/long60/long60_006.wav` and `en_us/long120/long120_003.wav` both
  GPUs give the same transcript, which repeats "tamb" until the end of the file (460 words against the CPU's 104;
  1,199 against NeMo's 209). The GPU decoder's guard against emitting without advancing matches the CPU's, and
  the 60 s file is no longer than its neighbours, so the GPU encoder's output on that passage is the likely
  difference. Not yet traced.
- MX450, 2 min: ParakeetRuntime is slower than NeMo (0.69–0.74×). It peaked at 1,377–1,378 MB dedicated and 569 MB
  shared GPU memory against a 1,620 MB budget; NeMo at 1,634–1,650 MB and 205–259 MB. Whether the spill to shared
  memory causes the slowdown is not measured. In English the looping file adds decoder work as well.
- Model load: ParakeetRuntime GPU 3.7–8.8 s, CPU 1.5–2.7 s; NeMo 1.1–2.2 s everywhere.
- Peak RAM on the CPU: ParakeetRuntime 3.3–5.2 GB, NeMo 0.8–1.8 GB.
- Compared with the 2026-11-23 desktop matrix (Core Ultra 7 270K Plus, RTX 5070 Ti, Intel iGPU, different files):
  the CPU lead is 2.2–3.5× here against 3.9–4.3× there; the GPU leads of 1.9–3.1× there shrink to
  0.69–1.22× on the MX450 and about 1× on the UHD.

## 2026-11-25 · GPU LSTM tanh without overflow

- **Machine, model, audio and command:** as in the laptop matrix above, ParakeetRuntime's two GPUs only
  (`-LocalDevices gpu:MX450, gpu:Intel`, no NeMo-Speech.cpp), with `-Baseline` set to that matrix's folder;
  3 passes, best reported
- **Commit:** the commit that adds this record, on top of `7b26364`; the only engine change is
  `TanhWithoutOverflow` in `DecoderOps.hlsl`

| | MX450 RTF before → after | Intel UHD RTF before → after | WER before → after (both GPUs) | Same text as before |
| --- | --- | --- | --- | --- |
| PL ≤ 20 s | 0.02419 → 0.02278 | 0.09764 → 0.09766 | 6.64% → 6.64% | 150/150 |
| PL 60 s | 0.02136 → 0.01869 | 0.09304 → 0.09248 | 7.88% → 7.88% | 19/19 |
| PL 2 min | 0.05128 → 0.04469 | 0.10512 → 0.10784 | 10.29% → 10.29% | 10/10 |
| EN ≤ 20 s | 0.02592 → 0.02301 | 0.09647 → 0.09748 | 5.97% → 5.97% | 150/150 |
| EN 60 s | 0.01930 → 0.01827 | 0.09065 → 0.09360 | 36.02% → 22.75% | 20/21 |
| EN 2 min | 0.04666 → 0.04257 | 0.10375 → 0.10681 | 71.92% → 36.04% | 10/11 |

- Every transcript is unchanged except the two files that looped (`long60_006.wav`, `long120_003.wav`), which
  now read 120 and 193 words of normal text (NeMo-Speech.cpp: 121 and 209). English GPU WER is now level with
  NeMo-Speech.cpp on the same device (22.78–22.92% at 60 s, 35.38–35.64% at 2 min).
- RTF moved by −3% to +13% per row, faster on the MX450 in every row. The before and after runs were hours
  apart on a laptop, so this spread is not attributed to the change.

## 2026-11-26 · Single-file compression of the exe

- **Machine:** as in the 2026-11-25 laptop matrix (Intel Core i7-11850H, NVIDIA GeForce MX450, 32 GB RAM); another
  process held the model loaded on the MX450, idle, during the runs
- **Commit:** `4b7175d`; the compressed build adds only `EnableCompressionInSingleFile`
- **Model:** `parakeet-tdt-0.6b-v3.q8_0.gguf`
- **Command:** `scripts/Build-Release.ps1 -Version 0.0.0` for the plain exe, the same `dotnet publish` with
  `-p:EnableCompressionInSingleFile=true` for the compressed one. `--version` run 7 times (the first, then the
  median of the other 6). `serve --no-browser --device cpu|gpu` started 3 times each, polling `/health` every
  50 ms until `ready`; memory read 3 s later

| | Plain | Compressed |
| --- | --- | --- |
| Exe size | 99.9 MB | 48.4 MB |
| Release zip (`Compress-Archive -CompressionLevel Optimal`, as `release.yml` makes it), measured later the same day | 45.0 MB | 45.2 MB |
| `--version`, first run | 235 ms | 250 ms |
| `--version`, median of the next 6 | 72 ms | 142 ms |
| `serve` answering `/health` | 0.6–0.7 s | 0.6–0.8 s |
| Model ready, CPU | 2.8–3.7 s | 3.0–3.3 s |
| Model ready, MX450 | 7.0–8.9 s | 6.1–7.6 s |
| Working set when ready, CPU | 889–891 MB | 943–944 MB |
| Working set when ready, MX450 | 719–855 MB | 775–909 MB |

- The download does not shrink: the release zip already compresses the plain exe as well. Only the unzipped
  exe on disk halves. Model load is no slower. The first `--version` run took 15 ms more, later runs about
  70 ms more; the server and model-ready times overlap. The process uses 30–55 MB more once the model is ready.
- The council's prototype measured 103.6 → 50.3 MB for its own Kestrel build of the exe (2026-11-23,
  Core Ultra 7 270K Plus); its zip was not measured.
- Compression is passed on the release publish command (`Build-Release.ps1`), not set in the project, because
  a framework-dependent single-file publish fails with it (NETSDK1176).
- Signing a compressed exe is not checked here; the first signed release run checks it.

## 2026-11-26 · Model load: shader bytecode at build time, faster CPU packing, overlapped upload

- **Machine:** as in the 2026-11-25 laptop matrix (Intel Core i7-11850H, NVIDIA GeForce MX450 2 GB, Intel UHD
  Graphics, 32 GB RAM); PrivateType was running with its own engine during the runs; model file in the OS cache
- **Commit:** before is `4b7175d` (the `0.1.0-spike.1` package); after is the commit that adds this record, measured
  one change at a time as local packages
- **Model:** `parakeet-tdt-0.6b-v3.q8_0.gguf`
- **Audio:** FLEURS `en_us` dev `608005572552850776.wav` (14.9 s)
- **Command:** a console app on the package calls `SpeechEngine.LoadAsync`, `TranscribeWavAsync` and `Dispose` three
  times in one process, 2 s apart; 3 or 4 processes per build, builds alternating; no affinity. "First" is the first
  load in a process, "reload" the second and third

| Device | Build | Load, first | Load, reload | First transcription | Dispose |
| --- | --- | --- | --- | --- | --- |
| MX450 | before | 4.91–7.70 s | 4.16–5.68 s | 0.45–0.90 s | 0.75–1.81 s |
| MX450 | bytecode | 0.65–0.87 s | 0.52–0.69 s | 0.31–0.94 s | 0.04–0.09 s |
| MX450 | + overlapped upload | 0.54–0.62 s | 0.42–0.48 s | 0.28–0.67 s | 0.04–0.11 s |
| Intel UHD | before | 3.74–7.01 s | 4.54–6.09 s | 1.42–1.87 s | 0.18–1.71 s |
| Intel UHD | bytecode | 0.50–0.82 s | 0.40–0.51 s | 1.22–2.12 s | 0.09–0.15 s |
| Intel UHD | + overlapped upload | 0.43–0.47 s | 0.36–0.39 s | 1.24–1.34 s | 0.10–0.12 s |
| CPU | before (bytecode build) | 1.48–2.35 s | 1.14–2.44 s | 0.74–2.29 s | 0.08–0.47 s |
| CPU | + parallel 4-byte packing | 0.85–1.44 s | 0.60–1.02 s | 0.92–2.02 s | 0.08–0.26 s |

- **Bytecode:** the build compiles the 17 entry points (191 KB of DXBC) and embeds them; a load used to run FXC,
  about 13 s of CPU over all threads. The bytecode is byte-identical to the run-time compile
  (`ShaderBytecodeTests`). Dispose no longer waits for the 64 x 64 GEMM compile.
- **Packing:** groups of 8 rows in parallel, 4-byte runs moved as `int`. The CPU's first transcription varies
  with the machine's other load and is not attributed to the change.
- **Upload:** two staging pairs (+72 MiB during the load) let the CPU read the next batch from the model file while
  the GPU copies the last.
- Transcripts identical to the 2026-11-25 matrix in 471/471 files (`--compare`, `--affinity 5500`, 1 pass): `en_us`
  `wav16` ≤ 20 s and `long60` on the MX450 (150/150, 21/21), `pl_pl` `wav16` ≤ 20 s on the Intel UHD (150/150) and
  on the CPU (150/150). Those runs report a load of 0.58 s on the MX450, 0.46 s on the Intel UHD and 0.64 s on the CPU.
- The full test suite runs in 23–27 s instead of 5 min 40 s, because the GPU tests no longer compile shaders.

## 2026-11-26 · CPU memory between transcriptions: a background full collection after each one

- **Machine:** as in the 2026-11-25 laptop matrix (Intel Core i7-11850H, NVIDIA GeForce MX450 2 GB, Intel UHD
  Graphics, 32 GB RAM); PrivateType was running with its own engine during the runs
- **Commit:** before is `48cd84a`; after is the commit that adds this record
- **Model:** `parakeet-tdt-0.6b-v3.q8_0.gguf`
- **Audio:** FLEURS `en_us` dev `7271183655525300794.wav` (11.4 s)
- **Command:** a console app loads one engine with `UseGpu: false` and calls `TranscribeWavAsync` 8 times, then
  reads the process working set. "Before" calls nothing after a transcription; "background" and "blocking" call
  `GC.Collect(2, Forced)` with `blocking: false` or `true` from the app, which is what the engine now does with
  `blocking: false`. No affinity

Back to back, 8 transcriptions each:

| | Before | Background | Blocking |
| --- | --- | --- | --- |
| Working set after transcription 1 → 8 | 921 → 1,228 MB, still growing | 909 → 877 MB | 911 → 879 MB |
| Full collections in the run | 0 | 8 | 8 |
| Time the call takes | – | 0.2–0.5 ms (one 5.0 ms) | 3.4–7.9 ms |

With 1 s between transcriptions, before and background alternating, 3 processes each, transcriptions 2–8:

| | Before | Background |
| --- | --- | --- |
| Mean transcription time per process | 0.417, 0.598, 0.472 s | 0.447, 0.568, 0.535 s |
| Working set after transcription 8 | 1,224–1,227 MB | 872–876 MB |

- Each transcription allocates 51 MB, almost all of it the CPU path's large buffers. Without a collection the working
  set grows by about 44 MB per transcription, and the 2.6 GB peak noted during the 2026-11-25 work was the same
  growth over a longer run.
- The transcription times differ less between builds than between processes of the same build, which the laptop's
  clock changes dominate. Back to back, the background collection overlaps the next transcription; that case is not
  what an app does and is not measured further.
- With the change in the engine and nothing called by the app, the same 8 transcriptions end at 875 MB (peak 920 MB),
  and 8 on the MX450 run no extra full collection (working set 246 MB).
- A collection doesn't change any computed value, so transcripts were not compared; `--corpus` builds
  `ParakeetModel` directly and never runs this code. The full test suite passes (261/261).

## 2026-11-26 · Eight changes from a three-model research round

- **Machine:** as in the 2026-11-25 laptop matrix (Intel Core i7-11850H, NVIDIA GeForce MX450 2 GB, Intel UHD
  Graphics, 32 GB RAM); PrivateType was running with its own engine during all runs
- **Commit:** baseline `564a3a6`; the changes are `04b194c` (Dispose frees the CPU weights), `9f7fb5f` (memory
  after a GPU load), `39d00f6` (parallel CPU load), `5efe9f9` (AggressiveOptimization), `77b6079` (CPU buffer
  reuse), `a669b7a` (GEMM swizzle), `e82c82d` (GPU position table), `2e6688a` (valid frames); "final" is `2e6688a`
- **Model:** `parakeet-tdt-0.6b-v3.q8_0.gguf`
- **Audio:** FLEURS dev `wav16`, clips of 20 s or less: `en_us` 150 clips (1,436.8 s) and `pl_pl` 150 clips for
  transcripts; the first 50 `en_us` clips for the Intel UHD and the CPU corpus timings; `en_us`
  `608005572552850776.wav` (14.9 s) for load, first-call and memory
- **Command:** `--corpus ... --max-seconds 20 --passes 3 --affinity 5500` (best pass, builds alternating), a
  console app on the public API (`LoadAsync`, `TranscribeAsync` 4 times, `Dispose`, 3 loads per process, 3 or
  4 processes per build), `--session-memory --device cpu --sessions 2`, `--cpu-bench --frames 250`

Each patch alone against the baseline, before it was committed (builds alternating):

| Change | Measured | Before | After |
| --- | --- | --- | --- |
| GEMM swizzle | MX450, 150 clips, best pass (2 rounds) | 32.44 / 32.72 s | 27.33 / 27.77 s |
| GEMM swizzle | UHD, 50 clips, best pass (2 rounds) | 45.93 / 49.10 s | 43.94 / 44.93 s |
| GPU position table | MX450, 150 clips (2 rounds) | 32.44 / 32.72 s | 30.53 / 30.70 s |
| GPU position table | UHD, 50 clips (1 round) | 45.93 / 49.10 s | 43.24 s |
| Parallel CPU load | load 1 / reload, median ms | 878 / 743 | 495 / 378 |
| AggressiveOptimization | first CPU transcription / later, median ms | 1,313 / 992 | 1,101 / 1,033 |
| CPU buffer reuse | allocated per CPU transcription | 66.3 MB | 2.8 MB (Neon's patch) |
| Dispose fix | private bytes after Dispose, CPU | 814 MB | 28 MB |
| GPU load memory | working set / private bytes right after an MX450 load | 391 / 1,146 MB | 211 / 963 MB |

All eight together, baseline against final:

| Measured | Baseline | Final |
| --- | --- | --- |
| UHD, 50 clips, best pass (2 rounds) | 48.36 / 48.54 s | 42.33 / 42.30 s |
| CPU, 50 clips, best pass (2 rounds) | 37.79 / 37.54 s | 37.42 / 31.39 s |
| CPU corpus memory peak | 2,645–2,774 MB | 1,464–1,468 MB |
| CPU load 1 / reload, median ms (4 processes) | 802 / 640 | 399 / 355 |
| First CPU transcription / later, median ms | 1,158 / 938 | 967 / 837 |
| Allocated per CPU transcription after the first | 66.3 MB | 10.7 MB |
| CPU working set after 3 loads and 12 transcriptions | 1,720 MB | 991 MB |
| MX450 load 1 / reload, median ms (3 processes) | 531 / 414 | 528 / 420 |
| MX450 transcription of the 14.9 s clip, later calls, median ms | 252 | 210 |
| MX450 working set after 3 loads | 406 MB | 230 MB |
| Private bytes after Dispose, CPU, session 1 / 2 | 813 / 814 MB | 26 / 30 MB |
| Second CPU session while running | 1,787 MB | 1,018 MB |

- Transcripts: the baseline and every build up to `e82c82d` give identical text in 150/150 `en_us` and 150/150
  `pl_pl` clips on the CPU (checked at `39d00f6` and `77b6079`) and on the MX450 (each GPU patch). The final
  build changes 6 clips per device, all from the valid-frames change: WER on the CPU 5.97 → 5.94% (`en_us`) and
  6.68 → 6.64% (`pl_pl`), on the MX450 5.97 → 5.90% and 6.64 → 6.60%.
- The MX450 corpus numbers for the final build are inconclusive: by then the GPU sat at 72 °C idle and shared
  with a browser, and the baseline's three passes within one run ranged 31.4–38.2 s. Two rounds gave
  31.59 / 38.71 s against 28.37 / 30.55 s, and a third set 31.38 / 39.87 s against 32.65 / 28.27 s. The
  per-patch rows above were taken earlier on the cool machine.
- The CPU corpus pair is noisy too (the first round is level, the second 16% faster); the CPU changes target
  load, the first call and memory, not steady transcription speed.
- The two review-fix commits after `2e6688a` (`96b74f6`, `b9a9712`) change no transcript: identical results to
  `2e6688a` on the CPU (`96b74f6`) and the MX450 (both), both languages.
- Ideas measured and not built, and ideas not measured, are in [ideas.md](ideas.md).

## 2026-11-27 · GPU subsampling scratch sized to the frames needed

- **Machine:** Intel Core i7-11850H laptop, NVIDIA GeForce MX450 2 GB (driver 596.71), on mains power
- **Commit:** before `801c32a`; after: the commit that adds this record
- **Model:** `parakeet-tdt-0.6b-v3.q8_0.gguf`
- **Audio:** the laptop corpus, `en_us/long120` (11 files, 1,458.3 s), whole files (no `--cut`)
- **Command:** `parakeet-runtime --corpus <long120 list> --reference <dev.tsv> --passes 2 --device gpu:MX450 --affinity 5500`

`EnsureScratch` grew the Mel and subsampling buffers to at least twice their previous size. At about
33 KB per Mel frame, a 140 s file after a 120 s one asked for room for 240 s.

| | Before | After |
| --- | --- | --- |
| RTF, pass 1 / 2 | 0.05284 / 0.06010 | 0.02354 / 0.02349 |
| GPU peak dedicated / shared | 1,378 / 570 MB | 1,391 / 52 MB |
| Encoder / decoder share | 85.6% / 14.4% | 95.8% / 4.2% |

- Transcripts identical in 11 of 11 files.
- Same run of `long60` before the change, for scale: RTF 0.02051–0.02065, 44 MB shared. The 2-minute
  files now cost about what their extra attention work predicts.
- Only uncut audio over 20 s reached this: `SpeechEngine` cuts audio into pieces of 20 s or less.

## 2026-11-27 · Integrated GPU against the CPU path, and the default device

- **Machine:** Intel Core i7-11850H laptop (8 cores, 16 threads), Intel UHD Graphics (driver 32.0.101.7088), on mains power
- **Commit:** `7fcf7b7`
- **Model:** `parakeet-tdt-0.6b-v3.q8_0.gguf`
- **Audio:** the laptop corpus, `en_us/wav16`, the first 50 clips of 20 s or less (481.8 s)
- **Command:** `parakeet-runtime --corpus <list> --reference <dev.tsv> --max-seconds 20 --limit 50 --passes 2 --device <device> [--affinity 5500]`

| Device | Affinity | RTF, pass 2 | WER |
| --- | --- | --- | --- |
| Intel UHD | 5500 (4 cores) | 0.09328 | 6.65% |
| CPU, 4 threads | 5500 (4 cores) | 0.08298 | 6.65% |
| CPU, 8 threads (the library's default) | none | 0.07695 | 6.65% |

- The CPU path is 12% faster than the UHD on 4 cores and 21% faster with its default threads. The
  UHD run also held 965 MB of system memory after load.
- The desktop's records agree: Intel iGPU RTF 0.030 against CPU 0.0147–0.0150 (2026-11-23).
- So `SpeechEngine` now skips integrated GPUs unless `GpuNameContains` names one.

## 2026-11-27 · GPU time per operation on the MX450

- **Machine:** Intel Core i7-11850H laptop, NVIDIA GeForce MX450 2 GB (driver 596.71), on mains power
- **Commit:** the commit that adds this record (`--gpu-operations`, after `b65064a`)
- **Model:** `parakeet-tdt-0.6b-v3.q8_0.gguf`
- **Audio:** the laptop corpus, `en_us/wav16`, 150 clips of 20 s or less (1,436.8 s, 9.6 s on average)
- **Command:** `parakeet-runtime --corpus <list> --reference <dev.tsv> --max-seconds 20 --passes 1 --device gpu:MX450 --affinity 5500 --gpu-operations`

RTF 0.01887 with the timestamps (0.0177 without them, same day); transcripts identical in 150 of 150 clips.

| Operation | GPU time | Share | Each |
| --- | --- | --- | --- |
| GEMM feed-forward in (1024 → 4096, twice a layer) | 8.41 s | 31.5% | 1,167 µs |
| GEMM feed-forward out (4096 → 1024, twice a layer) | 7.48 s | 28.0% | 1,038 µs |
| GEMM q k v | 2.90 s | 10.9% | 806 µs |
| GEMM pointwise conv 1 | 1.75 s | 6.6% | 486 µs |
| Decoder LSTM (both layers, one step) | 1.07 s | 4.0% | 84.5 µs |
| GEMM attention out | 0.88 s | 3.3% | 245 µs |
| GEMM pointwise conv 2 | 0.87 s | 3.3% | 241 µs |
| Decoder joint output | 0.85 s | 3.2% | 67.0 µs |
| Attention | 0.82 s | 3.1% | 229 µs |
| Subsampling | 0.72 s | 2.7% | 4,824 µs |
| Layer norm | 0.32 s | 1.2% | 17.8 µs |
| Mel | 0.17 s | 0.6% | 1,121 µs |
| Everything else (decoder joint prediction, argmax, depthwise conv, GLU, joint encoder projection, state reset) | 0.44 s | 1.6% | |

- The encoder's Q8 GEMMs are 83.6% of the GPU time. Their time follows their FLOPs: feed-forward in
  and out do the same work and take 1,167 and 1,038 µs.
- The decoder's two large parts read their weights at about the card's memory rate: the LSTM's
  2 × 4 × 640 × 1,280 int8 weights (6.6 MB) in 84.5 µs, and the joint output's 8,198 × 640 (5.2 MB)
  in 67 µs, both near 80 GB/s. Fewer dispatches would not make them faster here.
- Layer norm, GLU and depthwise conv together are 1.9%; fusing them can't gain more than that.
- At 1,167 µs, one feed-forward-in GEMM does 2 × 120 × 4,096 × 1,024 = 1.0 GFLOP: 0.86 TFLOP/s.
  `--gemm-bench` at T = 120 gets 1.4 TFLOP/s from the same kernel, so the corpus run loses about a
  third somewhere (clocks under a sustained load, the timestamps, or cold caches); not traced.

## 2026-11-27 · Q8 GEMM tile on small GPUs, and two kernel variants rejected

- **Machine:** Intel Core i7-11850H laptop, NVIDIA GeForce MX450 2 GB (driver 596.71) and Intel UHD Graphics (driver 32.0.101.7088), on mains power
- **Commit:** before `5e4aff5`; after: the commit that adds this record
- **Model:** `parakeet-tdt-0.6b-v3.q8_0.gguf`
- **Audio:** `--gemm-bench` uses random data in one Conformer layer's GEMM shapes; the corpus is the laptop's `en_us/wav16`, 150 clips of 20 s or less (1,436.8 s)

`--gemm-bench --frames 16,32,48,64,80,96`, 64 × 64 tile against 32 × 32, ms per layer:

| Frames | 16 | 32 | 48 | 64 | 80 | 96 |
| --- | --- | --- | --- | --- | --- | --- |
| MX450, 32 × 32 | 2.575 | 1.828 | 3.665 | 3.425 | 5.806 | 5.760 |
| MX450, 64 × 64 | 3.497 | 2.437 | 2.796 | 2.812 | 4.650 | 4.628 |
| MX450, 64 × 64 speed-up | 0.74x | 0.75x | 1.31x | 1.22x | 1.25x | 1.24x |
| UHD, 64 × 64 speed-up | | 0.61x | 1.08x | 1.10x | | 0.92x |

Corpus on the MX450, the 64 × 64 tile above 40 rows instead of above 96, built alternately,
`--passes 3 --affinity 5500`, best pass of each run:

| Round | Above 96 rows (before) | Above 40 rows |
| --- | --- | --- |
| 3 | 0.01777 | 0.01671 |
| 4 | 0.01781 | 0.01673 |

- 6% faster, transcripts identical in 150 of 150 clips. Two earlier `--passes 2` rounds were noisier
  (0.4% and 9%).
- Built for GPUs with less than 4 GiB of dedicated memory only: the 96-row threshold was tuned on the
  RTX 5070 Ti (2026-11-22) and that card was not available to re-check. The UHD (128 MB dedicated)
  follows the small-GPU rule, a mixed result in the table above; it is used only when named.

Rejected, `--gemm-bench` on the MX450 against the shipped 64 × 64 kernel, bits identical:

| Variant | T = 1500 | T = 250 | T = 120 | T = 64 |
| --- | --- | --- | --- | --- |
| 8 × 8 outputs per thread (64 threads, Fable) | 0.86x | 0.68x | 0.68x | |
| Next k block loaded into registers during the current one | 1.13x | 0.97x | 0.95x | 0.96x |

- `SpeechEngine` never runs more than 251 frames at once, so the second variant's gain at 1,500
  frames does not reach users.
- GPU clocks during a corpus run and during `--gemm-bench` (`nvidia-smi`, 250 ms samples): 1,719 and
  1,800 MHz, memory 5,000 MHz both. Clocks do not explain the corpus GEMMs running slower than the
  bench; the tile choice for short clips does part of it.

## 2026-11-27 · Correction to "GPU time per operation on the MX450"

- The decoder's counts in that record (12,635 each) are recorded dispatches, not working steps.
  `LstmLayerCondMain` returns at once when no prediction is needed or the clip has ended
  (`DecoderOps.hlsl:88`), and the joint products return once the clip has ended (`:210-211`). So the
  84.5 µs and 67.0 µs averages mix working dispatches with ones that do nothing.
- The record's conclusion that the LSTM and the joint output read their weights at about the card's
  memory rate, and that fewer dispatches would not make them faster, does not follow from these
  numbers and is withdrawn. Found by the 2026-11-27 review (Sol).
- The record also left out the one-off submit that builds the positions table on the first
  utterance of 20 s or less; `--gpu-operations` now reports it as "positions table, once". In that
  run the warm-up clip built it, so the shares in the table are unchanged.

## 2026-11-27 · Correction to "Q8 GEMM tile on small GPUs": 3 GiB, not 4 GiB

- The small-GPU rule now applies below 3 GiB of dedicated memory instead of below 4 GiB. Windows can
  report a 4 GB card as a little under 4 GiB, which would have put it on the rule measured only on
  the 2 GB MX450. Found by the 2026-11-27 review (Neon). The MX450's numbers in that record are
  unchanged.

## 2026-11-27 · Laptop rows of the README table

- **Machine:** Intel Core i7-11850H laptop (8 cores, 16 threads), 32 GB RAM, on mains power; NVIDIA GeForce MX450 2 GB (driver 596.71) and Intel UHD Graphics (driver 32.0.101.7088)
- **Commit:** `22fb689` (`master`)
- **Model:** `parakeet-tdt-0.6b-v3.q8_0.gguf`
- **Audio:** the laptop corpus, FLEURS dev `en_us` and `pl_pl`, clips of 20 s or less (150 each; 1,436.8 s and 1,311.5 s)
- **Command:** `scripts/Run-Matrix.ps1 -Lengths wav16 -LocalDevices gpu:MX450,gpu:Intel,cpu -Affinity 5500 -Baseline <the 2026-11-25 run>`; 3 passes, best reported. NeMo-Speech.cpp was not run again: its 2026-11-25 run on the same laptop, files and model is the comparison.

| | EN RTF | PL RTF | NeMo EN / PL (2026-11-25) | × NeMo | WER EN / PL | Load |
| --- | --- | --- | --- | --- | --- | --- |
| MX450 | 0.01659 | 0.01737 | 0.02938 / 0.02963 | 1.77 / 1.71 | 5.90% / 6.60% | 0.59–0.61 s |
| CPU (4 cores, `5500`) | 0.05537* | 0.05315 | 0.20324 / 0.19881 | 3.67 / 3.74 | 5.94% / 6.64% | 0.35–0.44 s |
| Intel UHD | 0.08619 | 0.09140 | 0.09588 / 0.09215 | 1.11 / 1.01 | 5.90% / 6.60% | 0.43–0.48 s |

- \* The matrix's English CPU run came right after 6 minutes of UHD work and was throttled (passes
  0.07797, 0.06935, 0.06956). Run again alone at once, the same command gave 0.05537, 0.05646 and
  0.05655; the table uses that run.
- Against our own 2026-11-25 transcripts: 146–148 of 150 identical per run, the clips the
  2026-11-26 valid-frames change moved.
- Load is the corpus bench's "loaded in" figure from these runs; NeMo's is from its 2026-11-25 runs
  (1.08–1.60 s).
- README rows: time per minute of audio is RTF × 60 (MX450 1.00–1.04 s, CPU 3.19–3.32 s, UHD
  5.17–5.48 s).

## 2026-12-05 · Smoke check of 0.6.0 against v0.5.0 on the laptop

- **Machine:** Intel Core i7-11850H laptop, NVIDIA GeForce MX450 2 GB (driver 596.71)
- **Commits:** `94952ea` (`master`, the 0.6.0 code) against `v0.5.0` (`19d3ff7`)
- **Model:** `parakeet-tdt-0.6b-v3.q8_0.gguf`
- **Audio:** the eight acceptance clips in `scripts/acceptance/audio` plus the file that joins them (about 60 s)
- **Command:** `scripts/Test-Smoke.ps1 -Baseline v0.5.0 -Affinity 5500`; 5 rounds, 3 passes each, best pass reported

| Device | v0.5.0 | 0.6.0 | Change | Transcripts |
| --- | --- | --- | --- | --- |
| CPU (4 cores, `5500`) | 6.63 s | 6.48 s | −2.3% | identical |
| MX450 | 2.06 s | 2.07 s | +0.5% | identical |

- The CPU rounds ranged from 6.48 to 8.51 s for both builds, so the CPU difference is noise; the GPU
  rounds stayed within 2.06–2.08 s.
- Result: PASS. The release notes for 0.6.0 quote these numbers.

## 2026-12-05 · Smoke check of 0.6.0 against v0.5.0 on the desktop

- **Machine:** Intel Core Ultra 7 270K Plus, 95 GB RAM; NVIDIA GeForce RTX 5070 Ti (driver 610.88)
- **Commits:** `371973c` (`master`, the 0.6.0 code and its release notes) against `v0.5.0` (`19d3ff7`)
- **Model:** `parakeet-tdt-0.6b-v3.q8_0.gguf`
- **Audio:** the eight acceptance clips in `scripts/acceptance/audio` plus the file that joins them (126.8 s in all)
- **Command:** `scripts/Test-Smoke.ps1 -Baseline v0.5.0 -Affinity C03`; 5 rounds, 3 passes each, best pass reported

| Device | v0.5.0 | 0.6.0 | Change | Transcripts |
| --- | --- | --- | --- | --- |
| CPU (4 P-cores, `C03`) | 1.74 s | 1.74 s | 0.0% | identical |
| RTX 5070 Ti | 0.24 s | 0.23 s | −4.2% | identical |

- The CPU passes ranged from 1.74 to 2.87 s for both builds; the GPU passes stayed within 0.23–0.27 s.
  The log prints pass times to 0.01 s, so the GPU difference is one step of rounding.
- Result: PASS.

## 2026-12-05 · Desktop CPU against the 2026-11-23 matrix: run-to-run noise

- **Machine:** Intel Core Ultra 7 270K Plus (CPUs 0, 1, 10–13 and 22–23 are P-cores, from
  `GetSystemCpuSetInformation`), 95 GB RAM, High performance power plan; NVIDIA GeForce RTX 5070 Ti (driver
  610.88) and Intel(R) Graphics (driver 32.0.101.8331); Docker Desktop, Spotify, Brave and Steam open and idle
- **Commits:** `371973c` (`master`) and `4738960` (the engine as moved in from LocalBuddy `19d2905` on 2026-11-23)
- **Model:** `parakeet-tdt-0.6b-v3.q8_0.gguf`; NeMo-Speech.cpp v0.2.0
- **Audio:** the desktop corpus, FLEURS dev `pl_pl` `wav16`, clips of 20 s or less (147 clips, 1,325.6 s)
- **Command:** `parakeet-runtime --corpus <list> --reference <dev.tsv> --max-seconds 20 --device cpu --affinity <mask> --passes <n>`

`scripts/Run-Matrix.ps1` on all devices was stopped after this corpus. Its runs, 3 passes, best reported:

| Run | RTF | WER |
| --- | --- | --- |
| NeMo-Speech.cpp CPU | 0.08134 | 5.72% |
| NeMo-Speech.cpp `vulkan:0` (RTX 5070 Ti) | 0.00583 | 5.53% |
| NeMo-Speech.cpp `vulkan:1` (Intel) | 0.06683 | 5.53% |
| ParakeetRuntime RTX 5070 Ti | 0.00206 | 5.61% |
| ParakeetRuntime Intel iGPU | 0.03109 | 5.61% |
| ParakeetRuntime CPU | 0.01821 | 5.76% |

The CPU row was 21% slower than the 2026-11-23 matrix (0.01505), and NeMo's CPU about 29% slower than the
0.063 that record's ratio implies. Checks that followed, one at a time:

| Check | Passes | RTF (best pass of each run) |
| --- | --- | --- |
| `371973c` alone, `C03` | 3 | 0.01708 |
| `4738960`, then `371973c`, then again, `C03` | 2 | 0.01512, 0.01710, 0.01798, 0.01434 |
| First 50 clips, `C03` / `3C00` / `C03` / `3C00` | 2 | 0.01445 / 0.01692 / 0.01515 / 0.01534 |
| First 50 clips, `C03C03` (8 P-cores, 8 threads) | 2 | 0.01087 |

- The same build lands anywhere within about 20% from one full run to the next, and the 2026-11-23 build
  does too, so the matrix's CPU row is noise, not a regression. Today's best, 0.01434, is 5% below the
  2026-11-23 row. The cause of the swings is not traced.
- Pinning other P-cores (`3C00`) is no faster than `C03`.
- WER is 5.76% for both builds in every run.
- The integrated GPU's passes agree to 0.1% (0.03109–0.03110) and sit 1.8% above the 2026-11-23 row, within
  that row's variation; the README keeps the 2026-11-23 CPU and integrated GPU rows.
- With 8 P-cores and 8 threads, the library's default on this CPU, the first 50 clips run about 1.3× faster
  than on 4.

## 2026-12-05 · Desktop GPU row and load times of the README table

- **Machine:** Intel Core Ultra 7 270K Plus, 95 GB RAM; NVIDIA GeForce RTX 5070 Ti (driver 610.88) and Intel(R)
  Graphics (driver 32.0.101.8331)
- **Commit:** `371973c` (`master`)
- **Model:** `parakeet-tdt-0.6b-v3.q8_0.gguf`; NeMo-Speech.cpp v0.2.0, the same version as the 2026-11-22/23 runs
- **Audio:** the desktop corpus, FLEURS dev clips of 20 s or less: `pl_pl` 147 clips (1,325.6 s), `en_us`
  149 clips (1,433.5 s)
- **Command:** `parakeet-runtime --corpus <list> --reference <dev.tsv> --max-seconds 20 --passes 3 --affinity C03`
  with `--device gpu:RTX`, and with `--nemo <nemo-speech.exe> --device vulkan:0`; Polish from the stopped
  `Run-Matrix.ps1` run above, English the same arguments by hand. Load: a console app on the package calls
  `SpeechModel.LoadAsync`, transcribes one clip (`en_us` `10010138729160973689.wav`, 6.5 s) and disposes, 3 times per process, 3 processes per device,
  devices alternating, no affinity

| | PL RTF | EN RTF | NeMo `vulkan:0` PL / EN | × NeMo | WER PL / EN | NeMo WER PL / EN |
| --- | --- | --- | --- | --- | --- | --- |
| RTX 5070 Ti | 0.00206 | 0.00198 | 0.00583 / 0.00517 | 2.83 / 2.61 | 5.61% / 5.25% | 5.53% / 5.44% |

Against the 2026-11-23 matrix: RTX 0.00260 → 0.00206 (Polish) and 0.00245 → 0.00198 (English), 1.26× and
1.24× faster; NeMo-Speech.cpp `vulkan:0` was about 0.0060 and 0.0051 then (implied by that record's rounded ratios), so
it is about the same.

| Load | First in a process | Later in the process | Corpus bench "loaded in" |
| --- | --- | --- | --- |
| RTX 5070 Ti | 0.41–0.53 s | 0.31–0.32 s | 0.36–0.47 s |
| Intel iGPU | 0.32–0.37 s | 0.28–0.31 s | 0.41 s |
| CPU | 0.17–0.19 s | 0.15–0.17 s | 0.20 s |
| NeMo-Speech.cpp | | | 0.55–1.58 s |

- On 2026-11-23 the GPU loads took 1.93–1.94 s (RTX) and 2.29–2.31 s (Intel), and the CPU about 1.0 s; the
  2026-11-26 load work (shader bytecode, parallel packing, overlapped upload) explains the difference.
- README rows: time per minute of audio is RTF × 60 (RTX 0.12 s); the load column uses the first load in a
  process.
- English: 117 of 149 transcripts identical to NeMo's on the same GPU; Polish: 142 of 147 identical to
  NeMo's CPU run.

## 2026-12-13 · Frame offsets in Maximum

KRZYSIEK-PC, NVIDIA GeForce RTX 5070 Ti, D3D12, Parakeet TDT 0.6B v3 Q8_0,
Maximum with WPE. Baseline `d97a104` and the adaptive decoder in `5d74adc`.
Each entry counts word edits summed over recordings. Scoring lowercases invariantly,
extracts Unicode words with `[^\W_]+` and uses Levenshtein distance. Numbers are scored as written.

| FLEURS audio | Reference words | Baseline edits | Adaptive edits | Adaptive WER |
| --- | ---: | ---: | ---: | ---: |
| Polish dev, 60 s | 2,640 | 151 | 144 | 5.45% |
| Polish dev, 120 s | 2,509 | 148 | 142 | 5.66% |
| Polish dev, 60 s with room simulation | 2,640 | 897 | 811 | 30.72% |
| English dev, 60 s | 3,182 | 173 | 163 | 5.12% |
| English dev, 120 s | 3,253 | 194 | 183 | 5.63% |
| Polish test, 111 clean recordings | 14,200 | 987 | 987 | 6.95% |
| Polish test, same recordings with room simulation | 14,200 | 4,395 | 4,133 | 29.11% |

The two dev lengths regroup the same source clips with half-second gaps. We used dev
results to choose the decoder. The noisy dev audio adds eight delayed copies and
colored noise to each joined recording. The separate Polish test audio uses six
reflections and white noise per source clip before joining. The test set excludes
sentences shared with train or dev. Neither simulation measures accuracy on a real lecture.

On dev, using all three cut schedules at every offset improved noisy Polish but
raised English 120 s errors from 194 to 207. Two offsets dropped the same phrase.
The adaptive version uses one schedule per offset when quiet pauses are present.
It uses up to nine decodes when fewer than 10% of 30 ms frames have RMS at or below
5% of the recording RMS. Training a separate spectral mask on clean Polish train
clips with synthetic noise increased noisy Polish dev errors to 1,076 with the
baseline decoder. That model is excluded.

On one local 21 min 20 s Polish lecture, one warm run per build took 8.85 s and
21.68 s respectively. Both had zero segment overlaps, timestamp inversions or
words outside the recording. No human reference was available for that lecture.

On the 22 Polish 60 s dev recordings, we pooled the words available for each
recording from 15 cut variants, 10 speed and voting variants, Whisper large-v3-turbo
with Polish selected, and the adaptive decoder's individual passes and final text.
For each reference word occurrence, we checked whether its spelling appeared anywhere
in that recording's pool. Even ignoring word order and allowing unlimited reuse,
55 clean and 402 noisy occurrences were missing. The 3% target permits 79 edits.
Reordering or selecting words from this pool alone cannot reach it on noisy audio.

The standard smoke check on the eight acceptance clips and their concatenation
produced identical transcripts on both devices. With affinity C03, the best CPU
pass went from 1.71 s to 1.70 s and the best GPU pass stayed at 0.23 s. This check
covers the ordinary transcription path. The lecture timings above cover Maximum.

## 2026-12-14 · Maximum after merging the runtime fixes

KRZYSIEK-PC, Core Ultra 7 270K Plus, GeForce RTX 5070 Ti, D3D12,
Parakeet TDT 0.6B v3 Q8_0. The baseline was the TranscriptionApp package
`0.7.0-local.4` (`d261b1d`). The earlier offset build was `5dab2a7` and the
merged build was `5898739`. All three ran Maximum with WPE on the same FLEURS
recordings using the December 13 scoring procedure on the joined text.
Times are total warm decode seconds for one run per set, excluding model load.

| FLEURS audio | Words | Baseline edits | Earlier offset edits | Merged edits | Baseline s | Merged s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Polish dev, 60 s | 2,640 | 149 | 144 | 144 | 10.70 | 10.54 |
| Polish dev, 120 s | 2,509 | 150 | 142 | 143 | 9.91 | 9.72 |
| Polish dev, 60 s with room simulation | 2,640 | 901 | 811 | 812 | 10.15 | 25.36 |
| English dev, 60 s | 3,182 | 173 | 163 | 164 | 10.59 | 10.80 |
| English dev, 120 s | 3,253 | 194 | 183 | 191 | 10.52 | 10.67 |

The two durations regroup the same speech. The merged build reduced errors
on all five sets versus the baseline. It lost eight edits on English 120 s
versus the earlier offset build. On the local 21 min 20 s Polish lecture,
two warm runs took 8.67 and 8.60 s on the baseline and 21.54 s each after
the merge. Each build repeated its own text. Neither had backward word starts
or words outside the audio. The lecture has no verified reference.

For plain `TranscribeAsync`, three warm rounds on the eight acceptance clips
gave the same median (15 ms) and 90th percentile (22 ms) on both builds on GPU.
The smoke check on those clips and their concatenation matched transcripts
on CPU and GPU in all five rounds. Best CPU passes with affinity C03 took
5.08 s on the baseline and 5.31 s after merging (+4.5%). Both GPU passes
took 0.23 s. These smoke times use three passes per round.
