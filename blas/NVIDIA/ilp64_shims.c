/* ILP64 shims: NVPL LAPACK >= 0.4.0 calls BLAS through `?gemm_internal_64_` / `?trsm_internal_64_`
 * (64-bit integer arguments). These narrow the integers and forward to the LP64 wrappers so the
 * existing offload logic is reused. Hooked dynamically from main-dbi.c when the symbols exist. */
#ifdef DBI
#include <stdint.h>

#define DECL_GEMM(P) void my##P##gemm(const char*, const char*, const int*, const int*, const int*, \
        const void*, const void*, const int*, const void*, const int*, const void*, void*, const int*);
#define DECL_TRSM(P) void my##P##trsm(const char*, const char*, const char*, const char*, const int*, const int*, \
        const void*, const void*, const int*, void*, const int*);

#define DEFINE_GEMM64(P)                                                                           \
DECL_GEMM(P)                                                                                       \
void my##P##gemm64(const char *ta, const char *tb, const int64_t *m, const int64_t *n, const int64_t *k, \
        const void *alpha, const void *A, const int64_t *lda, const void *B, const int64_t *ldb,    \
        const void *beta, void *C, const int64_t *ldc) {                                           \
    int m32 = (int)*m, n32 = (int)*n, k32 = (int)*k, lda32 = (int)*lda, ldb32 = (int)*ldb, ldc32 = (int)*ldc; \
    my##P##gemm(ta, tb, &m32, &n32, &k32, alpha, A, &lda32, B, &ldb32, beta, C, &ldc32);           \
}

#define DEFINE_TRSM64(P)                                                                           \
DECL_TRSM(P)                                                                                       \
void my##P##trsm64(const char *side, const char *uplo, const char *ta, const char *diag,           \
        const int64_t *m, const int64_t *n, const void *alpha, const void *A, const int64_t *lda,  \
        void *B, const int64_t *ldb) {                                                             \
    int m32 = (int)*m, n32 = (int)*n, lda32 = (int)*lda, ldb32 = (int)*ldb;                        \
    my##P##trsm(side, uplo, ta, diag, &m32, &n32, alpha, A, &lda32, B, &ldb32);                    \
}

DEFINE_GEMM64(s) DEFINE_GEMM64(d) DEFINE_GEMM64(c) DEFINE_GEMM64(z)
DEFINE_TRSM64(s) DEFINE_TRSM64(d) DEFINE_TRSM64(c) DEFINE_TRSM64(z)
#endif
