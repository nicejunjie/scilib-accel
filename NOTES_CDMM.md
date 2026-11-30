# CDMM mode on Vista GH200: what still reaches HBM (exploration, 2026-11-30, node c609-061)

Vista nodes now run the GPU in CDMM (Coherent Driver-based Memory Management): driver 615.71.09,
`EnableUserNUMAManagement=0`, `uvm_ats_mode=1`, HMM not disabled. HBM is no longer NUMA node 1
(0 kB), so `move_pages`/`mbind` cannot target it and scilib-accel's S3 path exits with "move_pages failed".
The HBM-malloc interposer's `mbind` is a silent no-op. Nothing below has been implemented yet; the user
wants to wait in case the machines return to NUMA mode.

## Measurements (zgemm n=4000, 3 x 244 MB, single process)

| memory / mode                                             | GPU zgemm      | CPU access to the data            | re-migration after CPU touch |
|-----------------------------------------------------------|----------------|-----------------------------------|------------------------------|
| plain malloc, S2 (GPU reads DRAM over C2C/ATS)            | 4.3 TF/s       | DRAM speed (24.6 GB/s read)       | n/a                          |
| plain malloc, S3 + `cudaMemPrefetchAsync` (SCILIB_MV=2/3) | 2.6-3.2 TF/s   | DRAM speed                        | prefetch is NOT honoured for malloc'd memory under ATS |
| S1: cudaMalloc + explicit copies                          | 46.9 TF/s incl. copies | n/a (copies each call)    | n/a                          |
| `cudaMallocManaged`, no advice                            | 63 TF/s        | 10.9 GB/s read, pages migrate back| yes: next gemm 0.068 s (re-migrate 732 MB) |
| `cudaMallocManaged` + `SetPreferredLocation(GPU)`         | 63 TF/s        | 8.6 GB/s read, ~3 GB/s write, **in place over C2C** | **none**: next gemm 0.008 s |
| `cudaMalloc` touched from CPU                             | -              | SIGSEGV                           | -                            |

`SetAccessedBy(host)` returns "invalid argument" on this driver for both `cudaMemLocationTypeHost` and
`HostNuma`; `SetPreferredLocation(GPU)` alone already gives the desired behaviour.

## What this means

- **Existing malloc'd pages cannot be moved to HBM in CDMM** by any user-space call we found: not
  `move_pages`, not `mbind`, not `cudaMemPrefetchAsync`.
- **Managed memory with preferred location = GPU reproduces the old S3/NUMA semantics**: data lives in
  HBM, GPU runs at full speed, CPU reads/writes it remotely without pulling pages back. This is exactly
  the "GPU First Use, stay resident" model, only the allocation has to come from the CUDA driver.
- So the route in CDMM is the **allocator**, not migration: have the HBM-malloc interposer hand out
  `cudaMallocManaged` + `SetPreferredLocation(GPU)` for allocations >= threshold (MuST's 6750^2 complex
  matrices are 729 MB, well above the 64 MB default), keep a registry so `free`/`realloc` route to
  `cudaFree`, and replace `which_numa` with `cudaPointerGetAttributes` (managed vs. unregistered host).
  Anything not caught by the interposer stays in DRAM and would be best served by S1 copies rather than
  S2 remote access (46.9 vs 4.3 TF/s).
- Risks to handle if implemented: CUDA runtime init from inside `malloc` (guard against recursion and
  allocate via glibc before the runtime is usable), fork safety with MPI launchers, per-process HBM
  footprint with 28 ranks (28 x several matrices must fit in 120 GB), and `cudaFree` cost on hot paths.

## Baseline that works today on CDMM nodes

MuST quick-test, 28 x 2, MPS on, `SCILIB_OFFLOAD_MODE=1` (explicit copies), `SCILIB_HBM_MALLOC_MB=0`:
**26.9 s** (zgemm 11.8 s/rank of which 2.6 s copies; getrf falls back to cuSolver 4.4 s; getrs 3.8 s).
Compare 22.8 s with S3 on the former NUMA-mode node. S2 on CDMM is unusable (240 s).
Expected for a managed-memory interposer: close to the old S3 figure, since the access pattern is the same.
