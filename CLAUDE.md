# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this project does

`scilib-accel` is an `LD_PRELOAD` library that intercepts BLAS calls from CPU applications and offloads them to the GPU via cuBLAS / cuSolver, targeting NVIDIA Grace-Hopper's unified-memory architecture. All 30 Level-3 BLAS routines are intercepted. The point of the library is to make pre-existing CPU codes (PARSEC, MuST, HPL, ...) run on the GPU **without source modification** — just `LD_PRELOAD=scilib-dbi.so ./your_binary`.

Two interception mechanisms exist:
- `scilib-dbi.so` — FRIDA dynamic binary instrumentation. Works with statically *or* dynamically linked BLAS. **Recommended.**
- `scilib-dl.so` — classic `dlsym(RTLD_NEXT, ...)`. Works only with dynamically linked BLAS but has no FRIDA dependency.

Build with `make dbi`, `make dl`, or `make` (both + `test_dgemm.x`). Needs NVHPC (`pgcc`/`pgf90`/`nvcc`) and cuBLAS/cuSolver.

## How it's organised

```
scilib-accel/
├── main-dbi.c, main-dl.c     FRIDA / dlsym entry points (.init_array/.fini_array)
├── init.c, global.h          env-var parsing (SCILIB_*)
├── freplace.h                 the 72-entry table of BLAS symbols to intercept
├── nvidia.c, nvidia.h        cuBLAS/cuSolver handle + stream lifecycle
├── blas/NVIDIA/*.c           30 wrappers (one per Level-3 routine)
├── utils/
│   ├── utils.c               move_numa, which_numa, HBM-aware malloc, timers
│   ├── utils.h
│   ├── gpu_migrate.cu        experimental GPU page-touch kernel
│   └── utils-mpi.c
├── test_dgemm.f90            single-process dgemm micro-test (UNRELIABLE — see below)
├── test_ztrsm.f90
├── proxy/                    multi-rank fast benchmark (closer to real workloads)
├── quick-test/               (sibling) full MuST/LSMS test harness
└── NOTES_HBM_MALLOC.md       record of the HBM-malloc + SCILIB_MV work
```

Parent `../CLAUDE.md` has the original architecture / migration-history write-up; don't duplicate it here.

## Data-movement strategy

Three offload modes selectable via `SCILIB_OFFLOAD_MODE`:
- **S1** (`=1`) `cudaMallocAsync`/`cudaMemcpyAsync` H2D, compute, D2H. Works on any GPU.
- **S2** (`=2`) Unified access; pin matrices on HBM, no explicit migration. Grace-Hopper only.
- **S3** (`=3`, **default**) "GPU First Use": on each BLAS call, check NUMA location, migrate DRAM→HBM if needed, run cuBLAS directly on the same pointer. Best on Grace-Hopper for typical reuse-heavy workloads.

In S3, the per-BLAS-call migration goes through `move_numa()` in `utils/utils.c`.

## What changed recently (the headline)

Two layered improvements to the data-movement path, both on by default and toggleable:

### 1. HBM-aware malloc interposer (the big win)

`utils/utils.c` now exports `malloc`/`calloc`/`realloc`/`free`. Allocations ≥ a threshold are `mbind`-ed to HBM at allocation time, so by the time a BLAS call arrives the pages are already on HBM and `move_numa` becomes a no-op for them.

- Env: `SCILIB_HBM_MALLOC_MB`
  - unset (default) → **on**, 64 MB threshold
  - `0` → off (interposer still in front of glibc, but no `mbind`)
  - `N>0` → on, N MB threshold

Below the threshold, small allocs pass through unchanged so CPU-side scratch keeps DRAM locality.

### 2. `SCILIB_MV` switch inside `move_numa`

Six implementations of the page-migration step are now selectable at runtime:

| `SCILIB_MV` | implementation | notes |
|---|---|---|
| `0` (default) | `move_pages` syscall | state-of-the-art on real workloads |
| `1` | `mbind(MPOL_BIND \| MPOL_MF_MOVE)` parallel chunks | ties `0` on real workloads |
| `2` | `cudaMemPrefetchAsync` on cuBLAS stream | 3× faster on test_dgemm, **2× slower on run2.sh** |
| `3` | `cudaMemAdvise(SetPreferredLocation)` + prefetch | same as 2 |
| `4` | no-op (rely on hardware coherence) | wins on tiny tests, 2.2× slower on run2.sh |
| `5` | GPU page-touch kernel | 2.2× slower on run2.sh |
| `6` | VMA-wide `mbind` on first touch | cuts migration time but kills CPU access — 1.8× slower |

**Do not change the default unless you're A/B testing**. None of variants 1–6 has been shown to beat 0 on the real workload.

## Headline numbers (quick-test/run2.sh, MuST/LSMS, CoCrFeMnNi, 28 MPI × OMP=2)

```
config                                              app wall (s)   speedup vs CPU
Pure CPU baseline (no LD_PRELOAD)                      126.7          1.00×
scilib-accel, HBM-malloc OFF                            32.2          3.94×
scilib-accel + HBM-malloc 64 MB, 16-byte align          26.5          4.78×
scilib-accel + HBM-malloc + MPS (16-byte align)         23.8          5.33×
scilib-accel + HBM-malloc + MPS + 4 KB align (default)  22.8          5.55×
```

Physics output matches the reference `o_n0000000_CoCrFeMnNi.ref` byte-for-byte in every config tested. See `NOTES_HBM_MALLOC.md` for the full investigation, profile data, and what was ruled out.

The 4 KB alignment win comes from giving cuBLAS-target buffers stronger alignment than glibc's default 16 bytes — see the env-var table below. The MPS win comes from running with NVIDIA's Multi-Process Service active so 28 MPI ranks share a CUDA context and cuBLAS launches overlap on the SMs; `quick-test/run2.sh` starts it by default (`MPS=0 ./run2.sh` to disable). MPS isn't a scilib-accel feature — it's an NVIDIA daemon — but the speedup ladder above accounts for it.

## Don't trust `test_dgemm.x` to validate `move_numa` changes

`test_dgemm.x` is a single-process micro-test (5 iterations of the same dgemm on one reused buffer). It badly mispredicts real-workload behaviour for any change to the data-movement path:

| variant | `test_dgemm` says | `run2.sh` actually |
|---|---|---|
| `SCILIB_MV=2` (prefetch) | 3× faster | 2× **slower** |
| HBM-malloc 64 MB | hard to tell | 17 % **faster** |
| `SCILIB_MV=4` (no-op) | 5× faster (wall) | 2.2× **slower** |

Reasons: `test_dgemm` doesn't expose 28-rank GPU/driver contention, doesn't expose CPU-side regressions from HBM-resident data, and amortises migration across only 5 calls.

**Always validate on `quick-test/run2.sh` (or `proxy/run_proxy.sh`) before declaring a win.**

## How to verify a change

Real workload (~30 s / run; 3 reps by default):

```bash
cd quick-test
./run2.sh                                # default config
SCILIB_HBM_MALLOC_MB=0 ./run2.sh         # interposer off
SCILIB_MV=2 ./run2.sh                    # try a move_numa variant
NRUNS=5 ./run2.sh                        # more reps
```

Outputs: `o_n0000000_CoCrFeMnNi.run<N>` (physics output, "Job total" line) and `log.run<N>` (per-rank BLAS timing).

Fast proxy (~10 s / run; same launch shape, less compute, magnifies migration effects):

```bash
cd proxy && make
./run_proxy.sh                # baseline
./run_proxy.sh 3 0 64         # HBM-malloc 64 MB
./run_proxy.sh 3 2            # try cudaMemPrefetchAsync
```

The proxy reproduces the **sign** of each variant change (prefetch → slower, HBM-malloc → faster); trust the ordering, validate magnitudes on `run2.sh`.

## Env vars

| variable | purpose | default |
|---|---|---|
| `SCILIB_HBM_MALLOC_MB` | HBM-aware malloc threshold (0 = off) | on, **64 MB** |
| `SCILIB_HBM_MALLOC_ALIGN` | alignment (bytes, power of two) for ≥threshold allocations via `posix_memalign` | **4096** |
| `SCILIB_MV` | `move_numa` variant 0–6 | `0` (`move_pages`) |
| `SCILIB_OFFLOAD_MODE` | S1/S2/S3 strategy | `3` |
| `SCILIB_MATRIX_OFFLOAD_SIZE` | offload threshold as cbrt(m·n·k) | `500` |
| `SCILIB_OFFLOAD_FUNC` | comma-list of routines to intercept | all |
| `SCILIB_DEBUG` | 0–3 verbosity | `0` (timing summary still printed at fini) |
| `SCILIB_THPOFF` | turn off THP via prctl | `0` |
| `SCILIB_HBM_NUMA` | target NUMA node for HBM | `1` |
| `SCILIB_GEMM3M` | use `cublas[CZ]gemm3m` (3-mult complex GEMM, ~25% faster zgemm; last-ulp diff vs classic) for cgemm/zgemm | `0` (off) |
| `SCILIB_SMALLK_MAX` | sub-threshold `zgemm` (nn, beta 0/1, all dims <= N) on the tuned FCMLA kernel in `smallk/` instead of the vendor BLAS; 0 = off, max 64 | `64` |
| `SCILIB_SMALLK_THREADS` | OpenMP team for that kernel (columns split across threads; workers per call sized by flops) | `min(omp_get_max_threads(), 16)` |
| `SCILIB_SMALLK_POOL` | 1: that kernel hands column shares to its own spinning helper threads (~0.25 us) instead of an OpenMP fork/join (0.6-0.8 us); helpers sleep after 200 us without calls; 0 = OpenMP | `1` |
| `SCILIB_LU_OFFLOAD_SIZE` | `?getrf` with min(m,n) below this stays on the CPU (from `bench/lu_crossover`) | `256` complex, `768` real |
| `SCILIB_GETRF_MODE` | force the GPU LU path: 0 cuSolver, 1 hybrid (CPU panel + GPU update), 2 hybrid + lookahead | unset = by benchmark rule below |
| `SCILIB_GETRF_HYBRID_RANKS` | with this many MPI processes per GPU or more, `?getrf` below `SCILIB_GETRF_HYBRID_MAX` uses the hybrid LU | `24` |
| `SCILIB_GETRF_HYBRID_MAX` | see above | `3072` |

## Known caveats

- After a run, `nvidia-smi` shows ~1.5 GiB still "used" on HBM even with no compute process running. **This is the CUDA driver's persistent-mode context cache, not a leak.** It does not grow with repeated runs; `cudaDeviceReset` does not free it; recovery needs `sudo nvidia-smi -pm 0/1` or `--gpu-reset`. Pre-dates the HBM-malloc work — confirmed by running with `SCILIB_HBM_MALLOC_MB=0` (residual is unchanged).
- OpenMPI+UCX requires `--mca coll ^hcoll` (already wired into `quick-test/run2.sh`).
- THP on the test node is `never` — hugepage optimisations don't apply without a system-level change.
- **HPC-X 2.50 (NVHPC 26.9) costs ~1.3 s on MuST quick-test** vs HPC-X 2.22.1 (NVHPC 25.3): 20.9-21.1 s
  vs 19.6 s with the same NVHPC/NVPL 26.9 and scilib (CUDA 13.3 vs 13.1 libs: no difference). Not scilib:
  - UCX 1.21 memory-event hooks (mmap/munmap interception), ~1 s: `-x UCX_MEM_EVENTS=no` removes it
    (on one node `--mca pml ob1 --mca btl self,vader --mca osc ^ucx` also works). `UCX_MEMTYPE_CACHE=n`
    and `UCX_TLS=self,sm` do not help.
  - UCC collectives, which 2.50 enables (2.22.1 sets `OMPI_MCA_coll_ucc_enable=0`): a fixed start-up cost
    only, +0.1-0.2 s in `MPI_Init` and ~5 ms per communicator (MuST uses 6); SCF iterations are identical.
    The collectives themselves are faster with UCC (28 ranks: Allreduce of 560 doubles 3.5-5.7 us vs
    ~45 us, Barrier 1.3-1.6 vs 2.3-2.8 us), so leave it on for long runs; quick-test with UCC on and
    `UCX_MEM_EVENTS=no`: 19.8-20.1 s, UCC off: 19.7 s.
  `UCX_MEM_EVENTS=no` disables UCX's registration cache, so check inter-node bandwidth before using it
  across nodes. 26.9's default mpirun is Open MPI 5 (rejects `-map-by node:PE=N`); use
  `hpcx-2.50/ompi4` (set `OPAL_PREFIX`, `PATH`, `LD_LIBRARY_PATH`) for binaries built with Open MPI 4.

## What's been committed and pushed

Commits on `main` from this work (most recent first):

- `a465f6d` Add `SCILIB_GEMM3M` runtime switch (was a compile-time `#define`) for `cublas[CZ]gemm3m`; add `NOTES_NVPL261_LAPACK_REGRESSION.md` (nvhpc 26.1 investigation).
- `6eba2d9` Add missing `utils/gpu_migrate.{cu,h}` so the build is reproducible.
- `85b17f2` Force ≥64 MB allocations to 4 KB alignment (~0.9 s faster on MuST).
- `3be0157` README: document MPS (~10 % extra speedup, total 5.33× over CPU).
- `b2aa6c5` Add HBM-aware malloc interposer; `SCILIB_MV` variant switch; misc cleanup; uniform debug prints across 30 BLAS wrappers; new `proxy/` benchmark.

`quick-test/run2.sh` and `quick-test/exe.sh` are intentionally not in this repo — they live in the parent test harness and are managed locally.

## Branch `lapack-hooks`: LAPACK-level interception (2026-11-08)

Motivation and numbers are in `PLAN_LAPACK_HOOKS.md`. Short version: NVPL LAPACK changes how it
blocks `zgetrf` and which (private) BLAS symbols it calls between releases, which made MuST 20-40 %
slower with NVHPC 26.1/26.9 under BLAS-only hooks. The branch adds:

- `lapack/NVIDIA/{lu.c,chol.c,lapack_common.c,mylapack.h}`: `?getrf/?getrs/?gesv/?getri` and
  `?potrf/?potrs/?posv` (s/d/c/z) on cuSolver's 64-bit `cusolverDnX*` API, same wrapper
  conventions and `scilib_farray` timing slots as the BLAS wrappers. Offload gate: n (or min(m,n))
  >= `SCILIB_MATRIX_OFFLOAD_SIZE`. Workspaces, pivots (int64 managed) and the getri identity
  scratch are cached per process. `?getrf` has its own gate and path, both from standalone benchmarks
  (`bench/lu_crossover`, same idea as the gemm threshold): `SCILIB_LU_OFFLOAD_SIZE` 256 (complex) /
  768 (real) from the CPU/GPU crossover; on the GPU, cuSolver unless >= 24 MPI processes share the
  GPU and n < 3072, then the hybrid LU (from the getrf+getrs benchmark, nrhs = 2n: with 28 processes
  cuSolver's GPU panels slow everyone's getrs). MuST: quick-test 19.7 s, FeNi3 117.4 s.
- Hook table holds **public names only** (30 BLAS + 28 LAPACK); the NVPL-private `*_internal_*`
  entries are gone. `SCILIB_ILP64=1` routes the public names to int-narrowing shims for same-name
  ILP64 libraries (MKL/ArmPL ilp64, -i8), `SCILIB_ILP64=2` additionally hooks the `64_`-suffix names
  (`blas/NVIDIA/ilp64_shims.c`, `INIT_F64ARRAY`). Off by default on purpose (see PLAN round 3).
- Makefile has header dependencies now; always rebuild everything after touching `freplace.h`.
- `freplace.h` now has an include guard; `test_lu.c` is a residual check for the new wrappers.

Validate with the usual quick-test; `quick-test/exe_nvpl.sh` honours `NVPL_LIB=<dir>` to swap the
NVPL version at run time.
