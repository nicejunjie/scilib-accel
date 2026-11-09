/* LU family: ?getrf_, ?getrs_, ?gesv_, ?getri_ for s/d/c/z on cuSolver (64-bit "X" API).
 * One macro instantiates all four precisions. Offload when min(m,n) >= SCILIB_MATRIX_OFFLOAD_SIZE,
 * otherwise fall through to the original LAPACK. */
#include "mylapack.h"

#define DEFINE_LU(P, ELEM, CUDA_T)                                                                 \
                                                                                                   \
void LAPACK_WRAP(P,getrf)(const int *m, const int *n, void *A, const int *lda, int *ipiv, int *info)\
{                                                                                                  \
    enum findex fi = LAPACK_IDX(P,getrf);                                                          \
    static void (*orig_f)() = NULL;                                                                \
    double t0 = 0.0, t1 = 0.0;                                                                     \
    DEBUG1(t0 -= scilib_second());                                                                 \
    int mn = (*m < *n) ? *m : *n;                                                                  \
    if (mn < scilib_matrix_offload_size) {                                                         \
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

DEFINE_LU(s, 4,  CUDA_R_32F)
DEFINE_LU(d, 8,  CUDA_R_64F)
DEFINE_LU(c, 8,  CUDA_C_32F)
DEFINE_LU(z, 16, CUDA_C_64F)
