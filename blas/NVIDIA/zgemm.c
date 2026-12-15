#include "myblas.h"
#include <stdlib.h>
void scilib_zk_gemm_nn_mt(int,int,int,const double*,const void*,int,const void*,int,int,void*,int,int);
int scilib_zk_available(void);
#include <omp.h>
/* SCILIB_SMALLK_THREADS: threads for the small kernel (default: omp_get_max_threads()). */
/* SCILIB_SMALLK_THREADS: OpenMP team for the small kernel. Default min(omp_get_max_threads(), 16): on Grace,
 * 25^3 is fastest at ~4 threads and 50^3/64^3 gain < 1 us per call past 16-18, while forking a 72-thread team
 * makes 25^3 as slow as one thread. Setting the variable overrides the cap. */
static int smallk_threads(void){ static int v=-1; if(v<0){ const char*e=getenv("SCILIB_SMALLK_THREADS");
  if(e) v=atoi(e); else { v=omp_get_max_threads(); if(v>16) v=16; } if(v<1) v=1; } return v; }
/* SCILIB_SMALLK_MAX: sub-threshold nn zgemm with beta in {0,1} and all dims <= this use a tuned
 * Neoverse-V2 FCMLA kernel (smallk/zsmall_kernel.c) instead of the vendor BLAS (0 disables; default 64, max 64). */
static int smallk_max(void){ static int v=-1; if(v<0){ const char*e=getenv("SCILIB_SMALLK_MAX"); v=e?atoi(e):64; if(v>64) v=64; } return v; }


// cublasZgemm3m (3-mult complex GEMM, ~25% faster) vs cublasZgemm, chosen at
// runtime via SCILIB_GEMM3M (default off). See init.c.
#define _CUBLASZGEMM(...) \
    (scilib_gemm3m ? cublasZgemm3m(__VA_ARGS__) : cublasZgemm(__VA_ARGS__))

#ifdef DBI
#define _ZGEMM myzgemm
#else 
#define _ZGEMM zgemm_
#endif 
void _ZGEMM( const char* transa, const char* transb, const int* m, const int* n, const int* k, 
                 const void* alpha, const void* A, const int* lda, const void* B, const int* ldb, 
                 const void* beta, void* C, const int* ldc) {

    enum findex fi = zgemm; 
    static void (*orig_f)() = NULL; 
    double t0=0.0, t1=0.0;

    DEBUG1(t0 -= scilib_second());

    double avgn=cbrt(*m)*cbrt(*n)*cbrt(*k);

    size_t size_type = sizeof(cuDoubleComplex); //for complex
    size_t sizeA = (transa[0] == 'N'||transa[0] == 'n') ? ((size_t)(*k) * (size_t)(*lda)) : ((size_t)(*m) * (size_t)(*lda));
    size_t sizeB = (transb[0] == 'N'||transb[0] == 'n') ? ((size_t)(*n) * (size_t)(*ldb)) : ((size_t)(*k) * (size_t)(*ldb));
    size_t sizeC = (size_t)(*n) * (size_t)(*ldc);
    sizeA *= size_type;
    sizeB *= size_type;
    sizeC *= size_type;
    double matrix_mem_size_mb = ((double)sizeA+(double)sizeB+(double)sizeC) / 1024.0 / 1024.0;
    cuDoubleComplex *beta2=(cuDoubleComplex *)beta;
    double beta_abs = cuCabs( *beta2);
    int ic = (beta_abs > 1.0e-8) ? 2:1; 
    double matrix_mem_size_mb_copy = ((double)sizeA+(double)sizeB+(double)sizeC*ic) / 1024.0 / 1024.0;

    if(avgn<scilib_matrix_offload_size)  {
         DEBUG3(fprintf(stderr, "cpu: zgemm args: transa=%c, transb=%c, m=%d, n=%d, k=%d, alpha=(%.1e, %.1e), lda=%d, ldb=%d, beta=(%.1e, %.1e),ldc=%d\n",
           *transa, *transb, *m, *n, *k, creal(*(double complex*)alpha), cimag(*(double complex*)alpha), 
           *lda, *ldb, creal(*(double complex*)beta), cimag(*(double complex*)beta), *ldc));

         if (!orig_f) orig_f = scilib_farray[fi].fptr;
         DEBUG1(t1 -= scilib_second());
         const double *al=(const double*)alpha,*be=(const double*)beta; int smx=smallk_max();
         if (smx>0 && scilib_zk_available() && (transa[0]=='N'||transa[0]=='n') && (transb[0]=='N'||transb[0]=='n') &&
             *m<=smx && *n<=smx && *k<=smx && *m>0 && *n>0 && *k>0 &&
             be[1]==0.0 && (be[0]==0.0 || be[0]==1.0))
             scilib_zk_gemm_nn_mt(*m,*n,*k,al,A,*lda,B,*ldb,be[0]==1.0,C,*ldc,smallk_threads());
         else
             orig_f(transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
         double ts;
         DEBUG1(ts = scilib_second());
         DEBUG1(t1 += ts);
         DEBUG1(t0 += ts);

         DEBUG3(fprintf(stderr, "cpu: single zgemm timing(s): total= %10.6f\n", t0 ));

         DEBUG1(scilib_farray[fi].t0 += t0);
         DEBUG1(scilib_farray[fi].t1 += t1);

         return;
    }

    DEBUG2(fprintf(stderr, "gpu: zgemm args: transa=%c, transb=%c, m=%d, n=%d, k=%d, alpha=(%.1e, %.1e), lda=%d, ldb=%d, beta=(%.1e, %.1e),ldc=%d\n",
       *transa, *transb, *m, *n, *k, creal(*(double complex*)alpha), cimag(*(double complex*)alpha), 
       *lda, *ldb, creal(*(double complex*)beta), cimag(*(double complex*)beta), *ldc));

    cublasOperation_t transA;
    if (transa[0] == 'N' || transa[0] == 'n')  
        transA = CUBLAS_OP_N;
    else if (transa[0] == 'T' || transa[0] == 't')  
        transA = CUBLAS_OP_T;
    else if (transa[0] == 'C' || transa[0] == 'c') 
        transA = CUBLAS_OP_C;
    else {
        printf("Invalid transA value: %c\n", transa[0]);
        exit(1);
    }
    cublasOperation_t transB;
    if (transb[0] == 'N' || transb[0] == 'n')  
        transB = CUBLAS_OP_N;
    else if (transb[0] == 'T' || transb[0] == 't')  
        transB = CUBLAS_OP_T;
    else if (transb[0] == 'C' || transb[0] == 'c') 
        transB = CUBLAS_OP_C;
    else {
        printf("Invalid transB value: %c\n", transb[0]);
        exit(1);
    }


if (scilib_offload_mode==1) {
    cuDoubleComplex *d_A, *d_B, *d_C;

    CUDA_CHECK(cudaMallocAsync((void **)&d_A, sizeA, scilib_cuda_stream));
    CUDA_CHECK(cudaMallocAsync((void **)&d_B, sizeB, scilib_cuda_stream));
    CUDA_CHECK(cudaMallocAsync((void **)&d_C, sizeC, scilib_cuda_stream));
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpyAsync(d_A, A, sizeA, cudaMemcpyHostToDevice, scilib_cuda_stream));
    CUDA_CHECK(cudaMemcpyAsync(d_B, B, sizeB, cudaMemcpyHostToDevice, scilib_cuda_stream));
    CUDA_CHECK(cudaMemcpyAsync(d_C, C, sizeC, cudaMemcpyHostToDevice, scilib_cuda_stream));
    CUDA_CHECK(cudaDeviceSynchronize());

    DEBUG1(t1 -= scilib_second());
    CUBLAS_CHECK(_CUBLASZGEMM(scilib_cublas_handle, transA, transB, *m, *n, *k, alpha, d_A, *lda, d_B, *ldb, beta, d_C, *ldc));
    CUDA_CHECK(cudaDeviceSynchronize());
    DEBUG1(t1 += scilib_second());
    CUDA_CHECK(cudaMemcpyAsync(C, d_C, sizeC, cudaMemcpyDeviceToHost, scilib_cuda_stream));

    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFreeAsync(d_A, scilib_cuda_stream));
    CUDA_CHECK(cudaFreeAsync(d_B, scilib_cuda_stream));
    CUDA_CHECK(cudaFreeAsync(d_C, scilib_cuda_stream));

} 
else {
    if(scilib_offload_mode == 3){
       int inumaA=which_numa(A, sizeA);
       int inumaB=which_numa(B, sizeB);
       int inumaC=which_numa(C, sizeC);
       if ( inumaA == 0 ) move_numa(A, (size_t)sizeA, scilib_hbm_numa);
       if ( inumaB == 0 ) move_numa(B, (size_t)sizeB, scilib_hbm_numa);
       if ( inumaC == 0 ) move_numa(C, (size_t)sizeC, scilib_hbm_numa);
    }

    DEBUG1(t1 -= scilib_second());
    CUBLAS_CHECK(_CUBLASZGEMM(scilib_cublas_handle, transA, transB, *m, *n, *k, alpha, A, *lda, B, *ldb, beta, C, *ldc));
    CUDA_CHECK(cudaDeviceSynchronize());
    DEBUG1(t1 += scilib_second());
}

    DEBUG1(t0 += scilib_second());

    DEBUG3(fprintf(stderr, "gpu: single zgemm timing(s): total= %10.6f, compute= %10.6f, other= %10.6f\n", t0, t1, t0-t1));

    DEBUG1(scilib_farray[fi].t0 += t0);
    DEBUG1(scilib_farray[fi].t1 += t1);

    return;
}

