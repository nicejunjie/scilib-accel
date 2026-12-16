# Plan: make scilib-accel robust to any LAPACK

Written 2026-11-08 after measuring MuST (quick-test, 28 ranks x 2 threads, MPS on) against
three NVPL versions with the current BLAS-level hooks:

| NVPL source   | BLAS / LAPACK | MuST job total | cause                                                  |
|---------------|---------------|----------------|--------------------------------------------------------|
| NVHPC 25.3    | 0.4.0 / 0.3.0 | 23.1 s         | baseline; zgetrf calls public `zgemm_`/`ztrsm_`, nb=256 |
| NVHPC 26.1    | 0.5.0 / 0.3.2 | 27.7 s         | nb=192 + recursive panel -> many sub-threshold k=24 gemms run on CPU against HBM-resident data (threshold 250 recovers to 23.2 s) |
| NVHPC 26.9    | 0.6.0 / 0.4.0 | 32.1 s         | LAPACK core calls only `zgemm_internal_64_`/`ztrsm_internal_64_`; not hooked, whole LU on CPU |

Root problem: intercepting leaf BLAS lets LAPACK choose the blocking (tuned for CPU caches) and
exposes us to private symbol renames. Fix at two levels.

## Phase 1 - LAPACK driver hooks on cuSolver (the real fix)

Hook the *public* LAPACK driver symbols, which every implementation exports under the same
name/signature, and run the whole factorization on the GPU with cuSolver:

- `?getrf_`, `?getrs_`, `?gesv_`, `?getri_`  (LU family; covers MuST)
- `?potrf_`, `?potrs_`, `?posv_`            (Cholesky family)
- `?` = s, d, c, z. Eigensolvers/SVD are out of scope for now.

Design:
- New dir `lapack/NVIDIA/` with one file per routine family; same wrapper style as `blas/NVIDIA`
  (`my<name>` under `-DDBI`, plain symbol otherwise), same `scilib_farray` timing slots.
- Size gate: offload when n >= SCILIB_MATRIX_OFFLOAD_SIZE (same env var); else call original.
- Data movement: reuse S3 path (`which_numa` + `move_numa`) on A (and B for solves), then pass
  the host pointer straight to cuSolver (GH200 ATS). S1 path: cudaMalloc + memcpy as in BLAS.
- `getrf`: `cusolverDnXgetrf` (64-bit API, generic in type), `ipiv` is 1-based like LAPACK;
  `info` from device `d_info`. Workspace: cached per handle, grown on demand, never freed per call.
- `getrs`: `cusolverDnXgetrs`. `gesv` = getrf + getrs. `getri` = getrs against identity in a
  temp HBM buffer, then copy back (cuSolver has no getri).
- `potrf`/`potrs`: `cusolverDnXpotrf` / `cusolverDnXpotrs`; `posv` = both.
- Keep BLAS hooks as the fallback for everything that is not a factorization.
- Expected: NVPL 26.9 drops from 32 s to ~23 s; 25.3 unchanged or slightly faster.
  Results differ from gold at rounding level (different accumulation order) -> compare with tolerance.

## Phase 2 - dynamic BLAS hook table (cheap insurance)

In `main-dbi.c`, after loading the hook table, enumerate exported symbols of the loaded BLAS
library (FRIDA `gum_module_enumerate_exports`) and hook anything matching
`[sdcz](gemm|trsm)_internal(_64)?_` not already in the table. `_64_` variants get ILP64
shim wrappers (`my?gemm64`) that narrow the `int64_t*` arguments and call the LP64 wrapper.
This would have caught both NVPL renames automatically.

## Phase 3 - validate

1. `make dbi` on the node; unit-check zgetrf/zgetrs against NVPL on a random 2000x2000 system.
2. quick-test with MPS: NVPL 25.3, 26.1, 26.9, 3 reps each; compare job total to the table above
   and check energies against gold.out within tolerance (`grep "Total Energy"`).
3. Record results in NOTES (append to this file).

## Out of scope / later
- `?trtri_` (no cuSolver equivalent; could be trsm against identity).
- Eigensolvers (`?heevd_`, `?syevd_`), SVD, QR: different workspace semantics, do after LU/Cholesky proven.
- Making `scilib-dl.so` cover the new hooks via dlsym (same wrapper code, `#ifndef DBI` symbol names).

## Results (2026-11-08, branch `lapack-hooks`, commit f5dd3ca)

Phase 1 and 2 implemented; Phase 3 run on c642-001 (GH200, MuST quick-test, 28 ranks x 2 threads, MPS on, 3 reps):

| NVPL source | BLAS-only hooks (main) | LAPACK hooks (this branch) |
|-------------|------------------------|----------------------------|
| NVHPC 25.3  | 23.1 s                 | 24.2 s                     |
| NVHPC 26.1  | 27.7 s                 | 24.3 s                     |
| NVHPC 26.9  | 32.1 s                 | 24.2 s                     |

- All three now identical within noise: the run no longer depends on the LAPACK version.
- Core/semicore energies match gold.out to all printed digits; no NaNs; no shutdown aborts.
- Per rank (NVPL 26.9): zgetrf 5.4 s, zgetrs 5.4 s, zgemm 8.6 s. MuST calls zgetrf on 1675/2233/2234
  blocks (lda 6750) and zgetrs with nrhs up to 5075; zgetri/zpotrf are not used by MuST.
- test_lu.c (n=3000): zgetrf 1.68 s -> 0.09 s, zgetri 3.44 s -> 0.008 s; residuals ~1e-15.
- On NVPL 25.3 the LAPACK path is ~1 s slower than the tuned BLAS-only path. Likely causes to look at:
  cuSolver Xgetrf per-call overhead under 28-way MPS contention, and getrs with large nrhs
  (cuSolver does laswp + 2 trsm; the old path only saw the trsm). Try SCILIB_OFFLOAD_FUNC to
  A/B getrf vs getrs, and consider routing getrs to cuBLAS trsm pairs directly.
- Not done: dl build has the LAPACK wrappers (symbol names ?getrf_ etc.) but not the ILP64 shims;
  ?trtri_, eigensolvers, QR/SVD; a true export-enumeration of *_internal* symbols (currently a
  fixed probe list in INIT_F64ARRAY).

## Round 2: hybrid LU replaces cuSolver getrf (same day)

Why cuSolver getrf lost ~1 s on NVPL 25.3: it is latency-bound (n=2234 complex: 8.1 ms standalone =
~3.7 TFLOP/s) and scales badly across ranks (28 concurrent procs under MPS: 35 ms/call; ALG_1 102 ms,
ALG_2 56 ms). The old BLAS-only path was effectively a hybrid: NVPL did the panels on each rank's
CPU cores in parallel, and the GPU only saw big k=256 zgemm/ztrsm updates.

So `?getrf` now defaults to our own hybrid blocked right-looking LU (`SCILIB_GETRF_MODE=1`):
panel = original LAPACK `?getrf` on an (m-j) x nb strip (CPU, any LAPACK works), row swaps via
`?laswp_` (dlsym), trailing update via this library's own `?trsm`/`?gemm` wrappers (GPU, threshold +
S3 migration + timing for free). `SCILIB_LU_NB` sets the block (default 512). `SCILIB_GETRF_MODE=0`
keeps the cuSolver path; `SCILIB_GETRF_ALG` selects cuSolver's algorithm for A/B.

MuST quick-test, 28 x 2, MPS, 3 reps each, `SCILIB_LU_NB=512`:

| NVPL source | BLAS-only hooks (main) | cuSolver getrf | hybrid getrf (default now) |
|-------------|------------------------|----------------|----------------------------|
| NVHPC 25.3  | 23.1 s                 | 24.2 s         | **22.86 s**                |
| NVHPC 26.1  | 27.7 s                 | 24.3 s         | **22.52 s**                |
| NVHPC 26.9  | 32.1 s                 | 24.2 s         | **22.60 s**                |

nb=256 gave 23.4 s and nb=1024 22.9 s on 25.3, so 512 is the default. Energies match gold.out to all
printed digits; no NaNs, no aborts. `?getrs` stays on cuSolver (A/B showed it neutral-to-positive:
3.3 s/rank vs 3.8 s for the old ztrsm path). test_lu.c residuals unchanged (~1e-15).

## Round 3: generic symbol names only

User requirement: hook only public, library-independent names. Done:
- Removed every NVPL-private `?xxx_internal_` / `?xxx_internal_64_` entry from the hook table (they were
  only needed when the vendor LAPACK's internal BLAS calls were the offload path; the LAPACK driver
  hooks + hybrid LU make that unnecessary). Table is now 30 public BLAS + 28 public LAPACK names.
- `SCILIB_ILP64`: 0 (default) LP64 names; 1 = application BLAS uses 64-bit ints under the LP64 names
  (MKL ilp64, ArmPL ilp64, -i8 builds) -> public names routed to the int-narrowing shims, routines
  without a shim are left unhooked; 2 = `64_` suffix convention (OpenBLAS SYMBOLSUFFIX=64_, NVPL _64 API).
  Only ?gemm/?trsm have shims so far. Verified mode 1 with libnvpl_blas_ilp64 (dgemm offloaded, correct).
- Why ILP64 is opt-in: NVPL's LP64 LAPACK routes panel work through 64-bit entries; hooking them
  by default cost +1.4 s on MuST with NVPL 26.9 (24.1 s vs 22.7 s).
- Makefile now has header dependencies (changing freplace.h without rebuilding every object left stale
  enum indices in the wrappers -> SIGBUS).

MuST, generic table, defaults: NVPL 25.3 22.81 s, NVPL 26.9 22.73 s (26.1 22.67 s with the equivalent
SCILIB_OFFLOAD_FUNC filter). test_lu.c residuals ~1e-15.

Remaining limits of "works for all math libs": the ILP64 integer width must be declared via
SCILIB_ILP64 (not detectable from symbol names); CBLAS entry points (`cblas_dgemm`) are not hooked;
LAPACK routines without a driver hook (eigensolvers, QR, SVD, trtri) run on the CPU.

## Round 4 (2026-11-30): one-step lookahead in the hybrid LU — implemented, NOT yet validated for speed

`SCILIB_GETRF_MODE=2` (opt-in; default stays 1 until measured on a working S3 node):
- GPU first updates only the next panel's columns (trsm+gemm on a dedicated stream), records an event;
- the rest of the trailing update is launched asynchronously on the same stream;
- the CPU waits on the event and factors the next panel while the GPU finishes stage B;
- stream sync at the top of each iteration before the panel's left-column row swaps touch A21.
cuBLAS is called directly (type-specific `cublas?trsm`/`cublas?gemm`) because the library's wrappers
synchronise the device after every call. The handle's stream is restored on exit.

Correctness: test_lu.c (n=3000) and PA=LU reconstruction checks for 1300x900, 900x1300, 1100x1100 with
nb=300 all at ~1e-15 (run in S2 mode, see below). Standalone S2 n=2234: mode1 170 ms, mode2 155 ms.

**Environment regression on Vista:** node c609-061 (rebooted 2026-11-11, kernel 5.14.0-687 el9_8,
driver 615.71.09) no longer exposes GPU HBM as NUMA node 1 (0 kB, `EnableUserNUMAManagement: 0`,
no `/proc/driver/nvidia/gpus/*/numa_status`). `move_pages` to node 1 fails and S3 exits; the HBM-malloc
`mbind` is a no-op. S2 is not a usable proxy here (MuST 240 s, getrs 130 s/rank over C2C). Lookahead
must be benchmarked on a node where `numactl -H` shows node 1 with memory.

Validation recipe (on such a node, MPS on):
```
cd quick-test
for m in 1 2; do for nb in 512 1024; do SCILIB_GETRF_MODE=$m SCILIB_LU_NB=$nb \
  mpirun --mca coll ^hcoll -np 28 -map-by node:PE=2 -x SCILIB_GETRF_MODE -x SCILIB_LU_NB ./exe_nvpl.sh 2 >& log.la.$m.$nb; \
  grep 'Job total including' o_n0000000_CoCrFeMnNi; mv o_n0000000_CoCrFeMnNi o.la.$m.$nb; done; done
```
Expect mode 2 to hide most of the ~2-3 s/rank CPU panel time and to favour the larger nb.
If mode 2 wins, flip the default in `getrf_mode()` (lu.c) to 2.

**Result (2026-12-15, c642-072, HBM as NUMA node 1, MPS on, NVPL 25.3, branch customized-kernel ee5f803):**
quick-test, 28 ranks x 2 threads, 3 runs each (warm-up included), all energies match gold:

| mode / nb | wall (s)            | zgetrf per rank (s) |
|-----------|---------------------|---------------------|
| 1 / 512   | 20.11 19.97 20.28   | 6.25 6.18 6.19      |
| 2 / 512   | 19.70 19.78 19.67   | 6.39 6.40 6.34      |
| 1 / 1024  | 19.87 19.98 20.02   | 6.40 6.36 6.41      |
| 2 / 1024  | 19.90 19.95 19.96   | 6.34 6.34 6.35      |

Lookahead does not shorten LU here: zgetrf time per rank is the same or ~0.15 s longer. The wall-time
edge of mode 2 / nb 512 (~0.3 s) is within run-to-run spread and does not come from zgetrf. With
n=2234 there are only 4-5 panels, and 28 ranks share one GPU through MPS, so there is little
idle GPU or CPU time for the overlap to recover. **Default stays mode 1, nb 512.** Worth re-testing
only on cases with much larger LU and few ranks per GPU (e.g. FeNi3: n=11233/8425, 4 ranks).

## Round 5 (2026-12-15): large LUs go to cuSolver by default

FeNi3 (4 ranks x 18 threads, n=11233/8425, lda=33750, one GH200, S3, NVPL 25.3), one run each unless noted:

| ?getrf path                                 | wall (s)        | zgetrf/rank (s) |
|---------------------------------------------|-----------------|-----------------|
| hybrid, nb 512 (old default)                | 131.3, 130.6    | 50-51           |
| hybrid + lookahead (mode 2), nb 512 / 1024  | 129.9 / 128.5   | 51 / 54         |
| hybrid, panel copied to DDR, nb 512 / 256   | 130.0 / 133.0   | 55 / 47         |
| hybrid, row swaps on GPU (cublas?swap)      | 130.4           | 56              |
| cuSolver (mode 0)                           | 119.6, 119.4    | 31-39           |
| new default (auto: cuSolver for n >= 4096)  | 119.7           | 38              |

Per 11234 LU the hybrid spends ~2 s in the CPU panel (18 threads) and ~1.9 s in CPU row swaps from HBM
(0.5 s from DDR). Copying panels to DDR and doing the swaps with cublas?swap did not help. quick-test
keeps the hybrid (cuSolver there: 21.4-21.6 s vs 20.0 s), and the auto rule leaves it at 20.0-20.1 s.
Experiment patches (not applied): panel copy, GPU swaps; kept outside the repo.

## Round 6 (2026-12-15): ?getrf gate and path from a crossover benchmark (replaces the Round 5 rule)

As for the gemm offload threshold, the LU defaults now come from an application-independent benchmark
(`bench/lu_crossover`), not from MuST: CPU (NVPL) vs hybrid vs cuSolver, n = 64..8192, with 1, 4 and 28
processes sharing one GH200 (72/P threads each, MPS). GPU starts to win at zgetrf 96/128/256 and
dgetrf 256/384/768 (1/4/28 processes); cuSolver is the fastest GPU path except dgetrf n=768-1024 at 28
processes. Defaults: `SCILIB_LU_OFFLOAD_SIZE` 256 complex / 768 real (most contended case), path cuSolver.
The Round 5 `SCILIB_GETRF_CUSOLVER_MIN` rule is removed.

Known trade-off (MuST quick-test, 28 ranks, n=1675-2234): cuSolver's LU is cheaper (5.4 s/rank vs ~9.5 s
for the hybrid incl. its GPU trsm/gemm), but the extra GPU load slows the 28 ranks' large zgetrs from
3.5 to 6.0 s/rank, so the run takes 21.5 s vs 20.0 s. Use `SCILIB_GETRF_MODE=1` for such runs.
getrs/gesv/getri still use `SCILIB_MATRIX_OFFLOAD_SIZE` (not benchmarked yet).

## Round 7 (2026-12-15): GPU path from an LU+solve benchmark, aware of processes per GPU

Round 6's cuSolver default made quick-test 21.0 s (was 20.0). Cause, reproduced without MuST
(`bench/lu_crossover/lusolve.c`, ?getrf then ?getrs): with 28 processes per GPU, cuSolver's GPU panels
slow every process's ?getrs (z n=1536, nrhs 1.5n: 42 ms vs 4.8 ms after a hybrid getrf). The faster pair:
cuSolver at all n for 1/4/8/14/21 processes per GPU; with 28, hybrid below n = 2048/3072/4096 for nrhs =
n/2n/3n (z; d at 2n also 3072). Default (user choice, nrhs = 2n): hybrid when processes per GPU >= 24
and n < 3072, else cuSolver. Processes per GPU = launcher's local size (OMPI/MPICH/MVAPICH/PMI/Slurm
env) / cudaGetDeviceCount. Also fixed missing <stdlib.h> in utils/utils-mpi.c (getenv was implicit).

MuST, one GH200, NVPL 25.3, energies match: quick-test 19.74/19.68/19.68 s; FeNi3 117.4 s.
