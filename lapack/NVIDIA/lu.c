/* LU family: ?getrf_, ?getrs_, ?gesv_, ?getri_ for s/d/c/z on cuSolver (64-bit "X" API).
 * One macro instantiates all four precisions. Offload when min(m,n) >= SCILIB_MATRIX_OFFLOAD_SIZE,
 * otherwise fall through to the original LAPACK. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include "mylapack.h"
#include "utils.h"

/* BLAS wrappers of this library (threshold + S3 migration + timing come for free) */
#ifdef DBI
#define BLAS_WRAP(pfx, name) my##pfx##name
#else
#define BLAS_WRAP(pfx, name) pfx##name##_
#endif
#define DECL_BLAS(P) \
void BLAS_WRAP(P,trsm)(const char*, const char*, const char*, const char*, const int*, const int*, \
        const void*, const void*, const int*, void*, const int*); \
void BLAS_WRAP(P,gemm)(const char*, const char*, const int*, const int*, const int*, \
        const void*, const void*, const int*, const void*, const int*, const void*, void*, const int*);
DECL_BLAS(s) DECL_BLAS(d) DECL_BLAS(c) DECL_BLAS(z)

/* ?getrf offload gate and GPU path, both from standalone benchmarks (bench/lu_crossover), the same
 * way SCILIB_MATRIX_OFFLOAD_SIZE was derived for gemm. Measured on one GH200 with P processes sharing the
 * GPU (72/P threads each, MPS on).
 *
 * SCILIB_LU_OFFLOAD_SIZE: min(m,n) below this stays on the CPU. Default per precision = where ?getrf on
 *   the GPU beats the CPU with 28 processes (fewer processes cross lower): complex 256 (1/4/28 procs:
 *   96/128/256), real 768 (256/384/768).
 * SCILIB_GETRF_MODE: GPU path; unset = chosen per call from the LU+solve benchmark (?getrf followed by
 *   ?getrs; nrhs = 2n assumed, since ?getrf cannot know the later solve). cuSolver (0) is the faster pair
 *   with 1-21 processes per GPU at every size. With 28 processes the hybrid (1: CPU panel, GPU trailing
 *   update) wins below n = 3072 for z and d (nrhs n: 2048, 3n: 4096): cuSolver's latency-bound GPU
 *   panels then slow every process's ?getrs (n=1536, nrhs 1.5n: 42 vs 4.8 ms). So: hybrid if processes
 *   per GPU >= SCILIB_GETRF_HYBRID_RANKS (24, between the measured 21 and 28) and
 *   min(m,n) < SCILIB_GETRF_HYBRID_MAX (3072); cuSolver otherwise. Processes per GPU = MPI processes on
 *   the node (launcher env) / visible GPUs. 2 = hybrid with lookahead. */
static int getrf_mode(void) { static int m = -2; if (m == -2) { const char *e = getenv("SCILIB_GETRF_MODE"); m = e ? atoi(e) : -1; } return m; }
static int lu_env(const char *name, int dflt) { const char *e = getenv(name); return e ? atoi(e) : dflt; }
static int lu_offload_size(char p) {
    static int v = -2; if (v == -2) v = lu_env("SCILIB_LU_OFFLOAD_SIZE", -1);
    if (v >= 0) return v;
    return (p == 'c' || p == 'z') ? 256 : 768;
}
static int lu_ranks_per_gpu(void) {
    static int r = 0;
    if (!r) { int ng = 1; if (cudaGetDeviceCount(&ng) != cudaSuccess || ng < 1) ng = 1;
              r = (get_MPI_local_size() + ng - 1) / ng; if (r < 1) r = 1; }
    return r;
}
static int getrf_path(char p, int mn) {
    int m = getrf_mode(); if (m >= 0) return m;
    static int hr = -1, hmax = -2;
    if (hr < 0) hr = lu_env("SCILIB_GETRF_HYBRID_RANKS", 24);
    if (hmax == -2) hmax = lu_env("SCILIB_GETRF_HYBRID_MAX", -1);
    int mx = hmax >= 0 ? hmax : 3072;
    return (lu_ranks_per_gpu() >= hr && mn < mx) ? 1 : 0;
}
static int lu_nb(void)      { static int b = -1; if (b < 0) { const char *e = getenv("SCILIB_LU_NB");      b = e ? atoi(e) : 512; if (b < 16) b = 16; } return b; }
/* mode 2 = hybrid with one-step lookahead: GPU first updates only the next panel's columns and
 * signals an event; the CPU factors that panel while the GPU finishes the rest of the trailing
 * update asynchronously on a dedicated stream. */
static cudaStream_t lu_stream(void) { static cudaStream_t s = NULL; if (!s) CUDA_CHECK(cudaStreamCreate(&s)); return s; }
static cudaEvent_t  lu_event(void)  { static cudaEvent_t  e = NULL; if (!e) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming)); return e; }

#define DEFINE_LU(P, ELEM, CUDA_T, CTYPE, CUBLAS_TRSM, CUBLAS_GEMM)                                                              \
                                                                                                   \
void LAPACK_WRAP(P,getrf)(const int *m, const int *n, void *A, const int *lda, int *ipiv, int *info)\
{                                                                                                  \
    enum findex fi = LAPACK_IDX(P,getrf);                                                          \
    static void (*orig_f)() = NULL;                                                                \
    double t0 = 0.0, t1 = 0.0;                                                                     \
    DEBUG1(t0 -= scilib_second());                                                                 \
    int mn = (*m < *n) ? *m : *n;                                                                  \
    if (mn < lu_offload_size(LAPACK_XSTR(P)[0])) {                                                \
        DEBUG3(fprintf(stderr, "cpu: " LAPACK_XSTR(P) "getrf args: m=%d, n=%d, lda=%d\n", *m, *n, *lda)); \
        if (!orig_f) orig_f = scilib_farray[fi].fptr;                                              \
        DEBUG1(t1 -= scilib_second());                                                             \
        orig_f(m, n, A, lda, ipiv, info);                                                          \
        DEBUG1(t1 += scilib_second()); DEBUG1(t0 += scilib_second());                              \
        DEBUG1(scilib_farray[fi].t0 += t0); DEBUG1(scilib_farray[fi].t1 += t1);                    \
        return;                                                                                    \
    }                                                                                              \
    DEBUG2(fprintf(stderr, "gpu: " LAPACK_XSTR(P) "getrf args: m=%d, n=%d, lda=%d\n", *m, *n, *lda)); \
    size_t sizeA = (size_t)(*lda) * (size_t)(*n) * ELEM;                                           \
    static void (*laswp)(const int*, void*, const int*, const int*, const int*, const int*, const int*) = NULL; \
    if (!laswp) laswp = dlsym(RTLD_DEFAULT, LAPACK_XSTR(P) "laswp_");                              \
    if (!orig_f) orig_f = scilib_farray[fi].fptr;                                                  \
    int gmode = getrf_path(LAPACK_XSTR(P)[0], mn);                                                                \
    if (gmode == 2 && scilib_offload_mode != 1 && laswp && orig_f) {                        \
        /* ---- hybrid LU with one-step lookahead (see lu_stream comment) ---- */                   \
        scilib_lapack_in(A, sizeA, 1);                                                             \
        char one_b[16] = {0}, mone_b[16] = {0};                                                    \
        if (ELEM == 4) { *(float*)one_b = 1.0f; *(float*)mone_b = -1.0f; }                         \
        else if (CUDA_T == CUDA_R_64F) { *(double*)one_b = 1.0; *(double*)mone_b = -1.0; }         \
        else if (ELEM == 8) { ((float*)one_b)[0] = 1.0f; ((float*)mone_b)[0] = -1.0f; }            \
        else { ((double*)one_b)[0] = 1.0; ((double*)mone_b)[0] = -1.0; }                           \
        const CTYPE *one = (const CTYPE*)one_b, *mone = (const CTYPE*)mone_b;                      \
        char *Ab = (char *)A; int ld = *lda, nb = lu_nb(), M = *m, N = *n, ione = 1;              \
        cudaStream_t st = lu_stream(); cudaEvent_t ev = lu_event();                               \
        CUBLAS_CHECK(cublasSetStream(scilib_cublas_handle, st));                                   \
        *info = 0;                                                                                 \
        { int jb0 = (mn < nb) ? mn : nb, iinfo = 0;                               /* panel 0 */    \
          DEBUG1(t1 -= scilib_second());                                                           \
          orig_f(&M, &jb0, Ab, lda, ipiv, &iinfo);                                                 \
          DEBUG1(t1 += scilib_second());                                                           \
          if (iinfo > 0) *info = iinfo; }                                                          \
        for (int j = 0; j < mn; j += nb) {                                                         \
            int jb = (mn - j < nb) ? mn - j : nb, k1 = j + 1, k2 = j + jb;                         \
            CUDA_CHECK(cudaStreamSynchronize(st));        /* previous trailing update complete */  \
            if (j > 0) laswp(&j, Ab, lda, &k1, &k2, ipiv, &ione);   /* panel-j swaps, left cols */ \
            int jn = j + jb;                                                                       \
            if (jn >= N) break;                                                                    \
            int jbn = (jn < mn) ? ((mn - jn < nb) ? mn - jn : nb) : 0;      /* next panel width */ \
            int mrow = M - jn;                                                                     \
            char *Ajj = Ab + ((size_t)j + (size_t)j * ld) * ELEM;                                  \
            char *A21 = Ab + ((size_t)jn + (size_t)j * ld) * ELEM;                                 \
            if (jbn > 0) {                        /* stage A: only the next panel's columns */     \
                char *Acol = Ab + ((size_t)jn * ld) * ELEM;                                        \
                char *A12 = Ab + ((size_t)j + (size_t)jn * ld) * ELEM;                             \
                char *A22 = Ab + ((size_t)jn + (size_t)jn * ld) * ELEM;                            \
                laswp(&jbn, Acol, lda, &k1, &k2, ipiv, &ione);                                     \
                CUBLAS_CHECK(CUBLAS_TRSM(scilib_cublas_handle, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_UNIT, jb, jbn, one, (const CTYPE*)Ajj, ld, (CTYPE*)A12, ld)); \
                if (mrow > 0) CUBLAS_CHECK(CUBLAS_GEMM(scilib_cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, mrow, jbn, jb, mone, (const CTYPE*)A21, ld, (const CTYPE*)A12, ld, one, (CTYPE*)A22, ld)); \
                CUDA_CHECK(cudaEventRecord(ev, st));                                               \
            }                                                                                      \
            int jr = jn + jbn, ncol = N - jr;                                                      \
            if (ncol > 0) {                       /* stage B: the rest, asynchronous */            \
                char *Acol = Ab + ((size_t)jr * ld) * ELEM;                                        \
                char *A12 = Ab + ((size_t)j + (size_t)jr * ld) * ELEM;                             \
                char *A22 = Ab + ((size_t)jn + (size_t)jr * ld) * ELEM;                            \
                laswp(&ncol, Acol, lda, &k1, &k2, ipiv, &ione);                                    \
                CUBLAS_CHECK(CUBLAS_TRSM(scilib_cublas_handle, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_UNIT, jb, ncol, one, (const CTYPE*)Ajj, ld, (CTYPE*)A12, ld)); \
                if (mrow > 0) CUBLAS_CHECK(CUBLAS_GEMM(scilib_cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, mrow, ncol, jb, mone, (const CTYPE*)A21, ld, (const CTYPE*)A12, ld, one, (CTYPE*)A22, ld)); \
            }                                                                                      \
            if (jbn > 0) {                        /* CPU: factor next panel while stage B runs */  \
                CUDA_CHECK(cudaEventSynchronize(ev));                                              \
                int iinfo = 0;                                                                     \
                char *Ann = Ab + ((size_t)jn + (size_t)jn * ld) * ELEM;                            \
                DEBUG1(t1 -= scilib_second());                                                     \
                orig_f(&mrow, &jbn, Ann, lda, ipiv + jn, &iinfo);                                  \
                DEBUG1(t1 += scilib_second());                                                     \
                if (*info == 0 && iinfo > 0) *info = iinfo + jn;                                   \
                int jend = (M < jn + jbn) ? M : jn + jbn;                                          \
                for (int i = jn; i < jend; i++) ipiv[i] += jn;                                     \
            }                                                                                      \
        }                                                                                          \
        CUDA_CHECK(cudaStreamSynchronize(st));                                                     \
        CUBLAS_CHECK(cublasSetStream(scilib_cublas_handle, scilib_offload_mode == 1 ? scilib_cuda_stream : 0)); \
        DEBUG1(t0 += scilib_second());                                                             \
        DEBUG3(fprintf(stderr, "gpu: single " LAPACK_XSTR(P) "getrf(lookahead) timing(s): total= %10.6f, panel= %10.6f\n", t0, t1)); \
        DEBUG1(scilib_farray[fi].t0 += t0); DEBUG1(scilib_farray[fi].t1 += t1);                    \
        return;                                                                                    \
    }                                                                                              \
    if (gmode == 1 && scilib_offload_mode != 1 && laswp && orig_f) {                        \
        /* ---- hybrid blocked right-looking LU (same structure as reference ?getrf) ---- */       \
        scilib_lapack_in(A, sizeA, 1);     /* S3: bring A to HBM once */                           \
        char one_b[16] = {0}, mone_b[16] = {0};                                                    \
        if (ELEM == 4) { *(float*)one_b = 1.0f; *(float*)mone_b = -1.0f; }                         \
        else if (CUDA_T == CUDA_R_64F) { *(double*)one_b = 1.0; *(double*)mone_b = -1.0; }         \
        else if (ELEM == 8) { ((float*)one_b)[0] = 1.0f; ((float*)mone_b)[0] = -1.0f; }            \
        else { ((double*)one_b)[0] = 1.0; ((double*)mone_b)[0] = -1.0; }                           \
        char *Ab = (char *)A; int ld = *lda, nb = lu_nb(), M = *m, N = *n, ione = 1;              \
        *info = 0;                                                                                 \
        for (int j = 0; j < mn; j += nb) {                                                         \
            int jb = (mn - j < nb) ? mn - j : nb, iinfo = 0, rows = M - j;                         \
            char *Ajj = Ab + ((size_t)j + (size_t)j * ld) * ELEM;                                  \
            DEBUG1(t1 -= scilib_second());                                                         \
            orig_f(&rows, &jb, Ajj, lda, ipiv + j, &iinfo);          /* CPU panel */               \
            DEBUG1(t1 += scilib_second());                                                         \
            if (*info == 0 && iinfo > 0) *info = iinfo + j;                                        \
            int jend = (M < j + jb) ? M : j + jb;                                                  \
            for (int i = j; i < jend; i++) ipiv[i] += j;                                           \
            int k1 = j + 1, k2 = j + jb;                                                           \
            if (j > 0) laswp(&j, Ab, lda, &k1, &k2, ipiv, &ione);   /* swaps in columns left */   \
            if (j + jb < N) {                                                                      \
                int ncol = N - j - jb;                                                             \
                char *Ajr = Ab + ((size_t)(j + jb) * ld) * ELEM;                 /* A(0, j+jb) */   \
                laswp(&ncol, Ajr, lda, &k1, &k2, ipiv, &ione);                                     \
                char *A12 = Ab + ((size_t)j + (size_t)(j + jb) * ld) * ELEM;                       \
                BLAS_WRAP(P,trsm)("L", "L", "N", "U", &jb, &ncol, one_b, Ajj, lda, A12, lda);      \
                if (j + jb < M) {                                                                  \
                    int mrow = M - j - jb;                                                         \
                    char *A21 = Ab + ((size_t)(j + jb) + (size_t)j * ld) * ELEM;                   \
                    char *A22 = Ab + ((size_t)(j + jb) + (size_t)(j + jb) * ld) * ELEM;            \
                    BLAS_WRAP(P,gemm)("N", "N", &mrow, &ncol, &jb, mone_b, A21, lda, A12, lda, one_b, A22, lda); \
                }                                                                                  \
            }                                                                                      \
        }                                                                                          \
        DEBUG1(t0 += scilib_second());                                                             \
        DEBUG3(fprintf(stderr, "gpu: single " LAPACK_XSTR(P) "getrf(hybrid) timing(s): total= %10.6f, panel= %10.6f\n", t0, t1)); \
        DEBUG1(scilib_farray[fi].t0 += t0); DEBUG1(scilib_farray[fi].t1 += t1);                    \
        return;                                                                                    \
    }                                                                                              \
    void *dA = scilib_lapack_in(A, sizeA, 1);                                                      \
    int64_t *dipiv = scilib_lapack_ipiv64(mn);                                                     \
    int *dinfo = scilib_lapack_dinfo();                                                            \
    cusolverDnParams_t prm = scilib_lapack_params();                                               \
    size_t wsd = 0, wsh = 0;                                                                       \
    CUSOLVER_CHECK(cusolverDnXgetrf_bufferSize(scilib_cusolverDn_handle, prm, *m, *n, CUDA_T, dA, *lda, CUDA_T, &wsd, &wsh)); \
    void *bd = scilib_lapack_devws(wsd), *bh = scilib_lapack_hostws(wsh);                          \
    DEBUG1(t1 -= scilib_second());                                                                 \
    CUSOLVER_CHECK(cusolverDnXgetrf(scilib_cusolverDn_handle, prm, *m, *n, CUDA_T, dA, *lda, dipiv, CUDA_T, bd, wsd, bh, wsh, dinfo)); \
    CUDA_CHECK(cudaDeviceSynchronize());                                                           \
    DEBUG1(t1 += scilib_second());                                                                 \
    for (int i = 0; i < mn; i++) ipiv[i] = (int)dipiv[i];                                          \
    *info = *dinfo;                                                                                \
    scilib_lapack_out(A, dA, sizeA, 1);                                                            \
    DEBUG1(t0 += scilib_second());                                                                 \
    DEBUG3(fprintf(stderr, "gpu: single " LAPACK_XSTR(P) "getrf timing(s): total= %10.6f, compute= %10.6f\n", t0, t1)); \
    DEBUG1(scilib_farray[fi].t0 += t0); DEBUG1(scilib_farray[fi].t1 += t1);                        \
}                                                                                                  \
                                                                                                   \
void LAPACK_WRAP(P,getrs)(const char *trans, const int *n, const int *nrhs, const void *A, const int *lda, \
                          const int *ipiv, void *B, const int *ldb, int *info)                     \
{                                                                                                  \
    enum findex fi = LAPACK_IDX(P,getrs);                                                          \
    static void (*orig_f)() = NULL;                                                                \
    double t0 = 0.0, t1 = 0.0;                                                                     \
    DEBUG1(t0 -= scilib_second());                                                                 \
    if (*n < scilib_matrix_offload_size) {                                                         \
        DEBUG3(fprintf(stderr, "cpu: " LAPACK_XSTR(P) "getrs args: trans=%c, n=%d, nrhs=%d, lda=%d, ldb=%d\n", *trans, *n, *nrhs, *lda, *ldb)); \
        if (!orig_f) orig_f = scilib_farray[fi].fptr;                                              \
        DEBUG1(t1 -= scilib_second());                                                             \
        orig_f(trans, n, nrhs, A, lda, ipiv, B, ldb, info);                                        \
        DEBUG1(t1 += scilib_second()); DEBUG1(t0 += scilib_second());                              \
        DEBUG1(scilib_farray[fi].t0 += t0); DEBUG1(scilib_farray[fi].t1 += t1);                    \
        return;                                                                                    \
    }                                                                                              \
    DEBUG2(fprintf(stderr, "gpu: " LAPACK_XSTR(P) "getrs args: trans=%c, n=%d, nrhs=%d, lda=%d, ldb=%d\n", *trans, *n, *nrhs, *lda, *ldb)); \
    cublasOperation_t op = (trans[0]=='N'||trans[0]=='n') ? CUBLAS_OP_N : (trans[0]=='T'||trans[0]=='t') ? CUBLAS_OP_T : CUBLAS_OP_C; \
    size_t sizeA = (size_t)(*lda) * (size_t)(*n) * ELEM;                                           \
    size_t sizeB = (size_t)(*ldb) * (size_t)(*nrhs) * ELEM;                                        \
    void *dA = scilib_lapack_in(A, sizeA, 1);                                                      \
    void *dB = scilib_lapack_in(B, sizeB, 1);                                                      \
    int64_t *dipiv = scilib_lapack_ipiv64(*n);                                                     \
    for (int i = 0; i < *n; i++) dipiv[i] = (int64_t)ipiv[i];                                      \
    int *dinfo = scilib_lapack_dinfo();                                                            \
    DEBUG1(t1 -= scilib_second());                                                                 \
    CUSOLVER_CHECK(cusolverDnXgetrs(scilib_cusolverDn_handle, scilib_lapack_params(), op, *n, *nrhs, CUDA_T, dA, *lda, dipiv, CUDA_T, dB, *ldb, dinfo)); \
    CUDA_CHECK(cudaDeviceSynchronize());                                                           \
    DEBUG1(t1 += scilib_second());                                                                 \
    *info = *dinfo;                                                                                \
    scilib_lapack_out((void *)A, dA, sizeA, 0);                                                    \
    scilib_lapack_out(B, dB, sizeB, 1);                                                            \
    DEBUG1(t0 += scilib_second());                                                                 \
    DEBUG3(fprintf(stderr, "gpu: single " LAPACK_XSTR(P) "getrs timing(s): total= %10.6f, compute= %10.6f\n", t0, t1)); \
    DEBUG1(scilib_farray[fi].t0 += t0); DEBUG1(scilib_farray[fi].t1 += t1);                        \
}                                                                                                  \
                                                                                                   \
void LAPACK_WRAP(P,gesv)(const int *n, const int *nrhs, void *A, const int *lda, int *ipiv,          \
                         void *B, const int *ldb, int *info)                                       \
{                                                                                                  \
    enum findex fi = LAPACK_IDX(P,gesv);                                                           \
    static void (*orig_f)() = NULL;                                                                \
    if (*n < scilib_matrix_offload_size) {                                                         \
        DEBUG3(fprintf(stderr, "cpu: " LAPACK_XSTR(P) "gesv args: n=%d, nrhs=%d\n", *n, *nrhs));   \
        if (!orig_f) orig_f = scilib_farray[fi].fptr;                                              \
        double t0 = 0.0; DEBUG1(t0 -= scilib_second());                                            \
        orig_f(n, nrhs, A, lda, ipiv, B, ldb, info);                                               \
        DEBUG1(t0 += scilib_second()); DEBUG1(scilib_farray[fi].t0 += t0); DEBUG1(scilib_farray[fi].t1 += t0); \
        return;                                                                                    \
    }                                                                                              \
    DEBUG2(fprintf(stderr, "gpu: " LAPACK_XSTR(P) "gesv args: n=%d, nrhs=%d (getrf+getrs)\n", *n, *nrhs)); \
    LAPACK_WRAP(P,getrf)(n, n, A, lda, ipiv, info);                                                \
    if (*info == 0) LAPACK_WRAP(P,getrs)("N", n, nrhs, A, lda, ipiv, B, ldb, info);                \
}                                                                                                  \
                                                                                                   \
void LAPACK_WRAP(P,getri)(const int *n, void *A, const int *lda, const int *ipiv,                   \
                          void *work, const int *lwork, int *info)                                 \
{                                                                                                  \
    enum findex fi = LAPACK_IDX(P,getri);                                                          \
    static void (*orig_f)() = NULL;                                                                \
    double t0 = 0.0, t1 = 0.0;                                                                     \
    DEBUG1(t0 -= scilib_second());                                                                 \
    if (*lwork == -1 || *n < scilib_matrix_offload_size) {  /* workspace query or small */         \
        DEBUG3(fprintf(stderr, "cpu: " LAPACK_XSTR(P) "getri args: n=%d, lda=%d, lwork=%d\n", *n, *lda, *lwork)); \
        if (!orig_f) orig_f = scilib_farray[fi].fptr;                                              \
        DEBUG1(t1 -= scilib_second());                                                             \
        orig_f(n, A, lda, ipiv, work, lwork, info);                                                \
        DEBUG1(t1 += scilib_second()); DEBUG1(t0 += scilib_second());                              \
        DEBUG1(scilib_farray[fi].t0 += t0); DEBUG1(scilib_farray[fi].t1 += t1);                    \
        return;                                                                                    \
    }                                                                                              \
    DEBUG2(fprintf(stderr, "gpu: " LAPACK_XSTR(P) "getri args: n=%d, lda=%d (getrs vs identity)\n", *n, *lda)); \
    size_t sizeA = (size_t)(*lda) * (size_t)(*n) * ELEM;                                           \
    size_t sizeI = (size_t)(*n) * (size_t)(*n) * ELEM;                                             \
    void *dA = scilib_lapack_in(A, sizeA, 1);                                                      \
    void *dI = scilib_lapack_scratch(sizeI);                                                       \
    /* identity: zero, then write the diagonal with a strided 2-D copy from a host vector of ones */ \
    static void *ones = NULL; static int ones_n = 0;                                               \
    if (*n > ones_n) { free(ones); ones = calloc((size_t)(*n), ELEM); ones_n = *n;                 \
        for (int i = 0; i < *n; i++) { if (ELEM == 4) ((float*)ones)[i] = 1.0f;                   \
            else if (ELEM == 8 && CUDA_T == CUDA_R_64F) ((double*)ones)[i] = 1.0;                  \
            else if (ELEM == 8) ((float*)ones)[2*i] = 1.0f; else ((double*)ones)[2*i] = 1.0; } }   \
    CUDA_CHECK(cudaMemset(dI, 0, sizeI));                                                          \
    CUDA_CHECK(cudaMemcpy2D(dI, (size_t)(*n + 1) * ELEM, ones, ELEM, ELEM, (size_t)(*n), cudaMemcpyHostToDevice)); \
    int64_t *dipiv = scilib_lapack_ipiv64(*n);                                                     \
    for (int i = 0; i < *n; i++) dipiv[i] = (int64_t)ipiv[i];                                      \
    int *dinfo = scilib_lapack_dinfo();                                                            \
    DEBUG1(t1 -= scilib_second());                                                                 \
    CUSOLVER_CHECK(cusolverDnXgetrs(scilib_cusolverDn_handle, scilib_lapack_params(), CUBLAS_OP_N, *n, *n, CUDA_T, dA, *lda, dipiv, CUDA_T, dI, *n, dinfo)); \
    CUDA_CHECK(cudaDeviceSynchronize());                                                           \
    DEBUG1(t1 += scilib_second());                                                                 \
    *info = *dinfo;                                                                                \
    CUDA_CHECK(cudaMemcpy2D(dA, (size_t)(*lda) * ELEM, dI, (size_t)(*n) * ELEM, (size_t)(*n) * ELEM, (size_t)(*n), cudaMemcpyDefault)); \
    CUDA_CHECK(cudaDeviceSynchronize());                                                           \
    scilib_lapack_out(A, dA, sizeA, 1);                                                            \
    DEBUG1(t0 += scilib_second());                                                                 \
    DEBUG3(fprintf(stderr, "gpu: single " LAPACK_XSTR(P) "getri timing(s): total= %10.6f, compute= %10.6f\n", t0, t1)); \
    DEBUG1(scilib_farray[fi].t0 += t0); DEBUG1(scilib_farray[fi].t1 += t1);                        \
}

DEFINE_LU(s, 4,  CUDA_R_32F, float,           cublasStrsm, cublasSgemm)
DEFINE_LU(d, 8,  CUDA_R_64F, double,          cublasDtrsm, cublasDgemm)
DEFINE_LU(c, 8,  CUDA_C_32F, cuComplex,       cublasCtrsm, cublasCgemm)
DEFINE_LU(z, 16, CUDA_C_64F, cuDoubleComplex, cublasZtrsm, cublasZgemm)
