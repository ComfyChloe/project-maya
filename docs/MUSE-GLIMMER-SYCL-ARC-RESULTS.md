# Muse Glimmer 1.5 30B Q6_K on Intel Arc Pro B70 — SYCL results (2026-12-26)

Host DESKTOP-GD43ITJ. GPU: **Intel Arc Pro B70 32 GB** (32 Xe2 cores, 608 GB/s, 183.5 TF FP16 / 367 INT8 TOPS),
used alone (RTX 3090 idle: Q6 21.3 GB + mmproj 3.6 GB did not fit its 24 GB with the desktop on it).

## Build (llama.cpp SYCL backend)

`tools/glimmer/build_llama.py` only knows CUDA/CPU; the SYCL build was configured directly with the oneAPI env
(`icx` 2026.2.1, `-DGGML_SYCL=ON -DGGML_SYCL_F16=ON -DGGML_CUDA=OFF -DBUILD_SHARED_LIBS=ON
-DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF`, Ninja):
`build-glimmer-sycl/` → `bin/ggml-sycl.dll` (62 MB), `llama.dll`, `ggml.dll`, `ggml-base/cpu.dll`, `mtmd.dll`,
`llama-common.dll` (+ `ggml-cuda.dll` absent). Needs oneMKL 2026.3 for ggml-sycl (`mkl_sycl_blas.6.dll` etc.; the
extracted package at `D:\AI\oneapi-mkl\devel\_installdir\mkl\2026.3`, MKL_DIR/OMP_DLL_DIR set for cmake; runtime
dlls from `...\runtime\_installdir\mkl\2026.3\bin` on PATH). Runtime dir `build-glimmer-sycl/glimmer/` =
`maya-glimmer.exe` (unchanged front, backend agnostic) + those dlls; config `maya-glimmer-q6-intel.json`
(`backend intel`, `gpu [0]`, `lib_dirs` = oneMKL runtime bin + oneapi-conda bin + oneAPI compiler bin).

## Config used (final)

`maya-glimmer-q6-intel.json`: Q6_K + mmproj-F16, `--max-context 262144`, `--kv f16`, `--gpu-layers 999`,
`--flash-attn auto` (on), `--prefill-chunk 16384`, `--ubatch 2048`, no drafter (`--draft`/`--drafting` removed).
All on `SYCL0` (log: `dev = SYCL0`). Memory while decoding: **dedicated 24.0–25.8 GB of 34.2 GB, shared 1.1 GB**
(= the engine's `SYCL_Host compute buffer`, 1144 MiB) — constant, no spill.

## Tuning sweep — ubatch / kv / chunk (1 471-token fresh prompt)

| config | prefill tok/s | decode short/mid/long |
|---|---|---|
| baseline: ubatch 512, chunk 2048, kv q8 | 804 | 20.9 / 20.2 / 23.4 |
| kv f16 | 781 | 21.3 / 20.5 / 23.9 |
| ubatch 1024, chunk 4096 | 929 | 21.2 / 20.5 / 23.9 |
| **ubatch 2048, chunk 8192** | **1 136** | 21.2 / 20.4 / 23.8 |
| ubatch 4096, chunk 16384 | 1 128 (plateau) | — |
| `GGML_SYCL_ENABLE_GRAPH=1` | engine crash (exit 1) | — |

Chunk size at fixed ubatch 2048 (≈6 836-token prompt): chunk 8192 → 525, **16384 → 665**, 32768 → 653,
65536 → 665 tok/s (plateau ≥16k; memory unchanged). Final: **16384** (same speed as 65k, a stop waits for a
16k pass instead of 64k).

## Big prompts (ubatch 2048, chunk 16384, kv f16)

| prompt tokens | chunk | prefill | tok/s | decode after |
|---|---|---|---|---|
| 6 836 | 16384 | 10.3 s | 664.5 | 20–21 |
| 13 500 | 16384 | 17.5 s | 770.8 | 8.4 |
| 25 164 | 16384 | 30.9 s | 814.7 | 23.7 |
| 63 489 | 16384 | 106.6 s | 595.3 | 19.5 |
| 63 489 | 32768 | 107.5 s | 590.7 | 8.4 |
| 63 489 | 65536 | 107.5 s | 590.7 | 19.7 |
| 126 807 | 65536 | 310.0 s | 409.0 | 18.4 |

(Chunk size does not matter at 64k+ — llama.cpp re-batches by ubatch. Decode after long context falls: attention
over the prompt; short-context decode is ~21–24 tok/s, ≈85 % of the card's 608 GB/s bandwidth floor for 21.3 GB.)
Caution: the 128k prompt at chunk 32768 was still grinding (at 98k/126k tokens after 445 s) when aborted; that heavy
run preceded a Windows blue screen on this machine — keep prompt stress ≤ 64k / chunk 16384.

## Drafter (DFlash2 Q4_0, 1.47 GB) — tested, dropped

- ubatch 512: blocks 80–92 ms (`draft 58–68`, `verify 21–23`), acceptance 34–55 % → decode 8–21 tok/s (below plain).
- ubatch 1024 + kv q8: fits (dedicated 31.1 GB, shared 1.7 GB); 122 ms/block (`draft 89.8`, `verify 29.6`),
  acceptance 12 % → 7.4 tok/s.
- ubatch 2048: **spills** — buffers 28.2 GiB on the 31.9 GiB card (drafter weights 1 488 + drafter compute 1 914
  + main compute 2 931 MiB) → measured dedicated 31.7 GB + shared 4.0 GB, `draft 12 577 ms/block` → 0.1–0.2 tok/s.

Verdict: the drafter's draft pass on SYCL is too expensive per block; plain decode wins. (It also adds ~3.4 GB
weights+compute, which is what pushed VRAM over the edge at ubatch 2048.)

## Numbers to beat (same model on a clean RTX 3090, docs/MUSE-GLIMMER.md)

~30 tok/s decode / ~724 tok/s prefill at 2K without drafter (Q6_K fits a free 24 GB 3090).
