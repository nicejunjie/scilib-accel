/* Cholesky family: ?potrf_, ?potrs_, ?posv_ for s/d/c/z on cuSolver (64-bit "X" API). */
#include "mylapack.h"

#define DEFINE_CHOL(P, ELEM, CUDA_T)                                                               \
                                                                                                   \
void LAPACK_WRAP(P,potrf)(const char *uplo, const int *n, void *A, const int *lda, int *info)       \
{                                                                                                  \
    enum findex fi = LAPACK_IDX(P,potrf);                                                          \
    static void (*orig_f)() = NULL;                                                                \
    double t0 = 0.0, t1 = 0.0;                                                                     \
    DEBUG1(t0 -= scilib_second());                                                                 \
    if (*n < scilib_matrix_offload_size) {                                                         \
        DEBUG3(fprintf(stderr, "cpu: " LAPACK_XSTR(P) "potrf args: uplo=%c, n=%d, lda=%d\n", *uplo, *n, *lda)); \
        if (!orig_f) orig_f = scilib_farray[fi].fptr;                                              \
        DEBUG1(t1 -= scilib_second());                                                             \
        orig_f(uplo, n, A, lda, info);                                                             \
        DEBUG1(t1 += scilib_second()); DEBUG1(t0 += scilib_second());                              \
        DEBUG1(scilib_farray[fi].t0 += t0); DEBUG1(scilib_farray[fi].t1 += t1);                    \
        return;                                                                                    \
    }                                                                                              \
    DEBUG2(fprintf(stderr, "gpu: " LAPACK_XSTR(P) "potrf args: uplo=%c, n=%d, lda=%d\n", *uplo, *n, *lda)); \
    cublasFillMode_t fill = (uplo[0]=='U'||uplo[0]=='u') ? CUBLAS_FILL_MODE_UPPER : CUBLAS_FILL_MODE_LOWER; \
    size_t sizeA = (size_t)(*lda) * (size_t)(*n) * ELEM;                                           \
    void *dA = scilib_lapack_in(A, sizeA, 1);                                                      \
    int *dinfo = scilib_lapack_dinfo();                                                            \
    cusolverDnParams_t prm = scilib_lapack_params();                                               \
    size_t wsd = 0, wsh = 0;                                                                       \
    CUSOLVER_CHECK(cusolverDnXpotrf_bufferSize(scilib_cusolverDn_handle, prm, fill, *n, CUDA_T, dA, *lda, CUDA_T, &wsd, &wsh)); \
    void *bd = scilib_lapack_devws(wsd), *bh = scilib_lapack_hostws(wsh);                          \
    DEBUG1(t1 -= scilib_second());                                                                 \
    CUSOLVER_CHECK(cusolverDnXpotrf(scilib_cusolverDn_handle, prm, fill, *n, CUDA_T, dA, *lda, CUDA_T, bd, wsd, bh, wsh, dinfo)); \
    CUDA_CHECK(cudaDeviceSynchronize());                                                           \
    DEBUG1(t1 += scilib_second());                                                                 \
    *info = *dinfo;                                                                                \
    scilib_lapack_out(A, dA, sizeA, 1);                                                            \
    DEBUG1(t0 += scilib_second());                                                                 \
    DEBUG3(fprintf(stderr, "gpu: single " LAPACK_XSTR(P) "potrf timing(s): total= %10.6f, compute= %10.6f\n", t0, t1)); \
    DEBUG1(scilib_farray[fi].t0 += t0); DEBUG1(scilib_farray[fi].t1 += t1);                        \
}                                                                                                  \
                                                                                                   \
void LAPACK_WRAP(P,potrs)(const char *uplo, const int *n, const int *nrhs, const void *A, const int *lda, \
                          void *B, const int *ldb, int *info)                                      \
{                                                                                                  \
    enum findex fi = LAPACK_IDX(P,potrs);                                                          \
    static void (*orig_f)() = NULL;                                                                \
    double t0 = 0.0, t1 = 0.0;                                                                     \
    DEBUG1(t0 -= scilib_second());                                                                 \
    if (*n < scilib_matrix_offload_size) {                                                         \
        DEBUG3(fprintf(stderr, "cpu: " LAPACK_XSTR(P) "potrs args: uplo=%c, n=%d, nrhs=%d\n", *uplo, *n, *nrhs)); \
        if (!orig_f) orig_f = scilib_farray[fi].fptr;                                              \
        DEBUG1(t1 -= scilib_second());                                                             \
        orig_f(uplo, n, nrhs, A, lda, B, ldb, info);                                               \
        DEBUG1(t1 += scilib_second()); DEBUG1(t0 += scilib_second());                              \
        DEBUG1(scilib_farray[fi].t0 += t0); DEBUG1(scilib_farray[fi].t1 += t1);                    \
        return;                                                                                    \
    }                                                                                              \
    DEBUG2(fprintf(stderr, "gpu: " LAPACK_XSTR(P) "potrs args: uplo=%c, n=%d, nrhs=%d\n", *uplo, *n, *nrhs)); \
    cublasFillMode_t fill = (uplo[0]=='U'||uplo[0]=='u') ? CUBLAS_FILL_MODE_UPPER : CUBLAS_FILL_MODE_LOWER; \
    size_t sizeA = (size_t)(*lda) * (size_t)(*n) * ELEM;                                           \
    size_t sizeB = (size_t)(*ldb) * (size_t)(*nrhs) * ELEM;                                        \
    void *dA = scilib_lapack_in(A, sizeA, 1);                                                      \
    void *dB = scilib_lapack_in(B, sizeB, 1);                                                      \
    int *dinfo = scilib_lapack_dinfo();                                                            \
    DEBUG1(t1 -= scilib_second());                                                                 \
    CUSOLVER_CHECK(cusolverDnXpotrs(scilib_cusolverDn_handle, scilib_lapack_params(), fill, *n, *nrhs, CUDA_T, dA, *lda, CUDA_T, dB, *ldb, dinfo)); \
    CUDA_CHECK(cudaDeviceSynchronize());                                                           \
    DEBUG1(t1 += scilib_second());                                                                 \
    *info = *dinfo;                                                                                \
    scilib_lapack_out((void *)A, dA, sizeA, 0);                                                    \
    scilib_lapack_out(B, dB, sizeB, 1);                                                            \
    DEBUG1(t0 += scilib_second());                                                                 \
    DEBUG3(fprintf(stderr, "gpu: single " LAPACK_XSTR(P) "potrs timing(s): total= %10.6f, compute= %10.6f\n", t0, t1)); \
    DEBUG1(scilib_farray[fi].t0 += t0); DEBUG1(scilib_farray[fi].t1 += t1);                        \
}                                                                                                  \
                                                                                                   \
void LAPACK_WRAP(P,posv)(const char *uplo, const int *n, const int *nrhs, void *A, const int *lda,   \
                         void *B, const int *ldb, int *info)                                       \
{                                                                                                  \
    enum findex fi = LAPACK_IDX(P,posv);                                                           \
    static void (*orig_f)() = NULL;                                                                \
    if (*n < scilib_matrix_offload_size) {                                                         \
        DEBUG3(fprintf(stderr, "cpu: " LAPACK_XSTR(P) "posv args: uplo=%c, n=%d, nrhs=%d\n", *uplo, *n, *nrhs)); \
        if (!orig_f) orig_f = scilib_farray[fi].fptr;                                              \
        double t0 = 0.0; DEBUG1(t0 -= scilib_second());                                            \
        orig_f(uplo, n, nrhs, A, lda, B, ldb, info);                                               \
        DEBUG1(t0 += scilib_second()); DEBUG1(scilib_farray[fi].t0 += t0); DEBUG1(scilib_farray[fi].t1 += t0); \
        return;                                                                                    \
    }                                                                                              \
    DEBUG2(fprintf(stderr, "gpu: " LAPACK_XSTR(P) "posv args: uplo=%c, n=%d, nrhs=%d (potrf+potrs)\n", *uplo, *n, *nrhs)); \
    LAPACK_WRAP(P,potrf)(uplo, n, A, lda, info);                                                   \
    if (*info == 0) LAPACK_WRAP(P,potrs)(uplo, n, nrhs, A, lda, B, ldb, info);                     \
}

DEFINE_CHOL(s, 4,  CUDA_R_32F)
DEFINE_CHOL(d, 8,  CUDA_R_64F)
DEFINE_CHOL(c, 8,  CUDA_C_32F)
DEFINE_CHOL(z, 16, CUDA_C_64F)
