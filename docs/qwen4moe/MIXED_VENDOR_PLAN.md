# Qwen4-35B-A3B on Intel Arc + NVIDIA together: what "dual usage" needs

Status: not implemented yet. This is the design + work plan (Chloe, 2026-12-25: "support the intel and nvidia ...
like how it was for the dual 3090/3090 layer split").

## What works today

- Qwen4-35B-A3B (`maya-qwen4moe`) does multi-GPU **inside one backend**: `--gpus 0,1` + `--layer-split` (layers split
  across cards of the chosen backend: two NVIDIA cards on CUDA, two AMD cards on HIP, ...). That is the "dual
  3090/3090 layer split".
- The build is **one GPU backend per binary**: `CMakeLists.txt` refuses `MAYA_ENABLE_SYCL` together with
  `MAYA_ENABLE_CUDA`/`MAYA_ENABLE_HIP` ("its own backend; enable only one"), and the qwen4moe GPU backend is
  compiled as either `q4_gpu` (CUDA/HIP, `src/qwen4moe/gpu/*.cu`) or `q4_sycl` (`src/qwen4moe/sycl/*.cpp`).
- **Cross-vendor** exists only in **NemoChonk**: `src/nemochonk/gpu/nc_rhelper.h` (1475 lines) + ~328 call sites in
  `nc_main.cpp` / `nc_gpu_backend.cu`: a shared-memory job protocol (POSIX shm / Windows named section), a
  `--rhelper-serve` CUDA helper process that holds routed experts, and a lead that ships expert batches to it.
  `serve/mixed_gpus.py` knows that pair: `READY = {"maya-ds4": True, "maya-qwen4moe": False, "maya-nemochonk": True}`.
  `docs/QWEN4MOE_PLAN.md` D3 lists "the mixed-vendor helper GPU" as post-merge not-yet.

So an Intel Arc + RTX 3090 Qwen4 run needs new engine code. It is not a config flag.

## Design A (recommended): experts helper, the NemoChonk pattern

The Arc (SYCL build, `--backend sycl`) is the **lead**; the RTX 3090 (CUDA build) runs as an **experts-only helper**
(`--rhelper-serve NAME`). The lead keeps the dense trunk and router; experts placed on the helper are computed there
and combined on the lead.

1. **Job protocol** (new, qwen4moe-side; modelled on `nc_rhelper.h` but simpler: no slots/promotion needed at first):
   a pagefile-backed named section (Windows `CreateFileMappingW` "Local\\name" / POSIX shm), a request ring:
   `{layer, n_slots, expert_id[slot], token_id[slot], T, in_hidden[T][embd]}` → response
   `{out_hidden[T][embd]}` (already multiplied by the router weight), plus a control block (hello, caps, ready).
2. **Lead (SYCL `maya-qwen4moe`)**:
   - `--rhelper NAME`, `--rhelper-mode auto|cold|hot`, `--rhelper-gb B` (budget of helper VRAM for experts);
   - in the MoE dispatch (`q4s_moe.cpp` launchers around `q4a_moe`: count/scan/fill → up/down slots): slots whose
     expert is remote go into the job instead of the local slot kernels; after the response, their outputs are added
     into the token lanes like the local `moe_down_slots + moe_combine` path;
   - placement planner at load: pick `k` experts for the helper from its free VRAM (minus its own reserve), keep the
     most-routed/expert-hot set locally.
3. **Helper (CUDA `maya-qwen4moe --rhelper-serve NAME`)**:
   - loads the pack's expert weights for the assisted layers (the CUDA path already loads FITQ/GGUF quants —
     `fitq-imma`, `q4g_moe` kernels);
   - serves the ring: for each job, runs the up/gate/down expert kernels on the received hidden states with the
     local weights of those experts. No KV state, no trunk on the helper.
4. **Server side**: `mixed_gpus.py`: `READY["maya-qwen4moe"] = True`, allow `mixed_gpus` on a qwen4 config whose
   backend is Intel (lead) with NVIDIA helper (the table there already names `maya-nemochonk` + `helper_backend`
   pieces to copy); models.py: config generation (`--rhelper`, helper exe `maya-qwen4moe.exe` CUDA build,
   `--rhelper-serve` child), `mixed_helper_backend`.
5. **Tests + bench**: a loopback protocol test (no GPU), the existing engine tests, a 2-card run on this PC with
   numbers against Arc-alone and 3090-alone in `docs/qwen4moe/INTEL_SYCL_WINDOWS_RESULTS.md`.

Why not "layer split across two backends": the `q4::backend` abstraction is per-process and per-backend; layer
split lives inside the GPU backend; a heterogeneous build (CUDA + SYCL in one exe) means removing the one-backend
CMake rule and adding layer-boundary hand-off across two device runtimes (host round-trip at each boundary) — larger
than the helper, and less useful: layer split across two fast links needs equal per-layer bandwidth; expert helper
fits MoE (only routed experts cross the link).

## Work order

1. Protocol header + loopback test (pure CPU, in `src/qwen4moe`): ring, hello, job round trip. (1 session)
2. `--rhelper-serve` in the CUDA build: load a pack, answer an expert FFN batch; verified against the same
   computation done by the engine locally. (1-2 sessions)
3. Lead integration (SYCL): remote slots in the MoE dispatch + placement planner. (2 sessions)
4. `mixed_gpus` + models.py config + a `maya-qwen4-mixed.json`; run on this PC (Arc lead, 3090 helper). (1 session)
5. Bench + docs; remove the `READY` false. (1 session)

Estimated: several focused sessions of engine work; risks: FITQ expert kernels on the CUDA helper at load time
(weight subset selection), and the MoE slot kernel split seam in `q4s_moe`.
