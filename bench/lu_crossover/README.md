# ?getrf CPU/GPU crossover

Standalone, application-independent timing of `?getrf` (square, lda = n, best of reps) on:
- `cpu`: the vendor LAPACK (no scilib);
- `hybrid`: scilib `SCILIB_GETRF_MODE=1`;
- `cusolver`: scilib `SCILIB_GETRF_MODE=0`.

```
gcc -O2 lubench.c -o lubench -L$NVPL_LIB -lnvpl_lapack_lp64_gomp -lnvpl_blas_lp64_gomp -lm
./run_cross.sh z 1 8192; ./run_cross.sh z 4 8192; ./run_cross.sh z 28 4096   # P processes x 72/P threads, MPS on
python3 table.py z                                                         # also for d
```
`run_cross.sh` uses the library built two directories up (override with `SO=`) and the NVHPC paths of
Vista; edit those for another system. The smallest n where the GPU path wins sets the
`SCILIB_LU_OFFLOAD_SIZE` default; the most contended case (28 processes) is used.

Vista GH200, 2026-12-15 (NVPL 25.3, S3), GPU starts to win at:

| | 1 x 72 thr | 4 x 18 | 28 x 2 |
|---|---|---|---|
| zgetrf | 96 | 128 | 256 |
| dgetrf | 256 | 384 | 768 |

cuSolver was the fastest GPU path everywhere except dgetrf n = 768-1024 with 28 processes (hybrid).

## LU + solve (path choice on the GPU)

`lusolve.c` times `?getrf` followed by `?getrs` with nrhs = RHS*n (default 1.5), the way an LU is used.
```
gcc -O2 lusolve.c -o lusolve -L$NVPL_LIB -lnvpl_lapack_lp64_gomp -lnvpl_blas_lp64_gomp -lm
RHS=2 PATHS="hybrid cusolver" ./run_solve.sh z 28 4096     # results in solve.z.P28/
```
Faster pair, Vista GH200 2026-12-15:

| processes per GPU | result |
|---|---|
| 1, 4, 8, 14, 21 | cuSolver at every n (z, nrhs 1.5n) |
| 28 | hybrid below n = 2048 (nrhs n), 3072 (2n, z and d), 4096 (3n) |

With many processes, cuSolver's latency-bound GPU panels slow everyone's `?getrs` (z n=1536, nrhs 1.5n,
28 procs: 42 ms after cuSolver getrf vs 4.8 ms after hybrid). Defaults: hybrid when >= 24 processes share
a GPU and n < 3072 (nrhs = 2n assumed), cuSolver otherwise.
