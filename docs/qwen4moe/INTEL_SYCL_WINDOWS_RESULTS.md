# Qwen4-35B-A3B on Intel Arc (SYCL, Windows) and the Intel + NVIDIA pair: build and throughput (2026-12-25)

Host: DESKTOP-GD43ITJ (Windows 10, 128 GB RAM). GPUs: **Intel Arc Pro B70 32 GB** (SYCL/Level Zero) and
**NVIDIA GeForce RTX 3090 24 GB** (CUDA). Model: `Qwen4-35B-A3B-OpenUncensored-FITQ-5.00bpw` (FITQ pack, Q8_0 MTP
drafter, mmproj), context 393,216, `--kv q8`, `--drafting mtp`, `--parallel 4`, `--prefill-chunk 512`, `--reserve-gb 0`.

## Build

`maya-qwen4moe.exe` for Intel was built with the setup's own path (`maya.compile_engine_intel`, icx + Ninja + MSVC):

    tools/build_intel_q4_local.py   # (local helper) maya.compile_engine_intel(pc_intel, llama, src, target="maya-qwen4moe")
    -> build-sycl/maya-qwen4moe.exe      # --backends: "cpu sycl"

- oneMKL: not installed on this box → Maya's own kernels (the build says so: "long prompts are read at about half the
  speed" than with oneMKL).
- `ocloc.exe` is not in this oneAPI install; the default qwen4moe SYCL target list on Windows is AOT
  (`spir64;intel_gpu_bmg_g21;intel_gpu_bmg_g31;intel_gpu_acm_g10`) and icx fails at the link step
  (`llvm-foreach: command failed ... ocloc.exe`). Fixed in `cmake/qwen4moe.cmake` (commit 322ef176): the Windows
  branch now checks for ocloc like the Linux one and falls back to **spir64 (JIT)** with a status message, so the
  build completes without it. A full configure+build took ~2 min (64 objects); an update link ~50 s.
- First engine start after that: the card compiles the SYCL kernels on first use — the **first request after a load
  took ~29 s** (24 prompt tokens), then everything below is steady state.

## Throughput — Qwen4-35B-A3B, Intel Arc Pro B70 (SYCL, spir64 JIT, no oneMKL)

`python tools/qwen4/bench_openai_timings.py --model qwen4-35b-a3b` (responses' `timings`):

| prompt | prompt tokens | prefill tok/s | decode tokens | decode tok/s |
|---|---|---|---|---|
| short ("Say hello…") | 16 | 103 | 20 | 50.2 |
| mid (passage ×8) | 268 | 295 | 59 | 58.2 |
| long (passage ×55) | 1,725 | 263 | 32 | 60.0 |
| warm-up (first request) | 24 | 0.8 (28.7 s: kernel compile) | 8 | 73.6 |

Engine's own memory lines at start: `backend sycl: Intel(R) Arc(TM) Pro B70 Graphics (arch_500800000, 32 Xe, 256 XVEs
...)`; `q8 KV, weights 22257 MiB in VRAM`; `SYCL0 VRAM before the expert pool: total 31.23 GB, weights 3.40 GB,
state/KV (393216 ctx) 2.46 GB`. The 32 GB Arc holds 22.3 GB of the 47 GB pack in VRAM, so most experts stay resident.

## Same model on the RTX 3090 (CUDA) for comparison

`maya-qwen4.json` (build/maya-qwen4moe.exe, `--backend cuda`, same settings):

| prompt | prompt tokens | prefill tok/s | decode tokens | decode tok/s |
|---|---|---|---|---|
| short | 16 | 65 | 18 | 15.0 |
| mid | 268 | 95 | 64 | 20.6 |
| long | 1,725 | 122 | 32 | 3.8 |

The 24 GB 3090 cannot keep the pack resident: its expert tier falls back to RAM/disk as the context grows, so decode
collapses (3.8 tok/s at 1.7k prompt). On this PC the **Intel Arc is the faster GPU for Qwen4** (50–60 tok/s decode
vs 15–21, and no collapse at 1.7k).

## NemoChonk Nano 95B-A7B — Intel Arc + RTX 3090 together (SYCL lead + CUDA rhelper)

`maya-nemochonk-maya-s-intel.json` (model_label "… Maya-S · Intel + NVIDIA"), bench with `--model nemochonk-nano-95b`:

| prompt | prefill tok/s | decode tok/s |
|---|---|---|
| short (9 tok) | 104 | 49.1 |
| mid (261 tok) | 376 | 45.4 |
| long (1,718 tok, first run) | 366 | 41.1 |

First request after a load: 12.6 s warm-up (kernel compile), then the numbers above (second run, kernels warm).
The mixed pair decodes at ~41-49 tok/s; NemoChonk's 95B run holds 2 experts tiers across the two cards
(Intel Arc leads, RTX 3090 computes routed experts as the remote helper).

### Speed tuning on the mixed run (26 Dec 2026)

Settings changed one at a time through `POST /api/models/settings` (the server restarted itself, 32-36 s a time), then
three fresh prompts (a nonce keeps the slot cache from answering): short ~22 tok, mid ~730 tok, long ~5.6k tok; warm,
3 reps for decode. `nemochonk-nano-95b`, context 262144, images on, mixed helper mode auto (cold).

| setting | short decode tok/s | mid prefill / decode | long prefill / decode |
|---|---|---|---|
| **as found**: chunk 256, drafting off, q8, 8T | 50.7 | 398 / 48.8 | 301 / 41.6 |
| chunk 1024 | - | 520 / 47.3 | 399 / 47.1 |
| chunk 2048 | - | 511 / 44.6 | 434 / 41.0 |
| chunk 4096 | - | 513 / 46.4 | 433 / 50.6 |
| chunk 2048, drafting auto (MTP + prompt lookup) | 63-65 | 505-512 / 56-61 | 387 / 53-54 |
| chunk 2048, drafting auto, kv f16 | 54.8 | 527 / 48.1 | 461-465 / 46-65 |
| chunk 2048, drafting auto, cpu threads 16 | 64.9 | 495 / 56.6 | 387 / 63.4 (noise) |

- **Prompt chunk 256 -> 2048: prefill +30..44%** (5.6k prompt 301 -> 387-434 tok/s, 0.7k 398 -> 505-520), decode
  unchanged. 4096 is no better than 2048 (the knee is at 2048).
- **Drafting auto** (the config ran `--drafting off`): MTP drafts kept ~70% (`drafts 26 of 36 kept (mtp 26/36)`) and
  decode gains ~10-25% warm. First answer after a start pays the SYCL draft-kernel compile (a few seconds); drafting on
  Intel can shift a greedy answer (docs/INTEL_ARC.md), so `--drafting off` is the strict-parity choice.
- **KV q8 vs f16**: f16 reads long prompts ~19% faster (461 vs 387) but decodes slower (54.8/48.1/46-65 vs
  63-65/56/53) and uses 1.33 GiB more at 262144: q8 kept.
- **CPU threads 8 vs 16**: no measurable difference (the card does the work). 8 kept.
- Chosen: `--prefill-chunk 2048 --drafting auto --kv q8 --cpu-threads 8`; mixed helper stays auto (mode=cold:
  the Arc holds 11022 experts, the RTX 3090 computes 3314 as rhelper, 0 RAM, 0 SSD; with MTP 3954 on the 3090).

## Reproduce

    # Intel (SYCL) Qwen4
    #   maya-qwen4-intel.json: exe build-sycl\\maya-qwen4moe.exe, backend intel, --backend sycl --gpus 0 ...
    python tools/qwen4/bench_openai_timings.py --model qwen4-35b-a3b
    # CUDA Qwen4: switch Maya to maya-qwen4.json, same command
    # NemoChonk Intel+NVIDIA: switch to maya-nemochonk-maya-s-intel.json, --model nemochonk-nano-95b

Numbers are single-run, one conversation at a time (`--parallel 4` set but one request in flight), first-token and
sampling settings Maya's defaults (temperature 1.0). Decode varies ±10% run to run; prefill on the first long prompt
of a process includes kernel compilation on SYCL.
