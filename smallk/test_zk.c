// Randomized check: scilib_zk_gemm_nn_mt vs vendor zgemm_ for M,N,K in [1,64], beta in {0,1},
// random complex alpha, leading dimensions > minimum, 1 and 2 threads.
#include <stdio.h>
#include <stdlib.h>
#include <complex.h>
#include <math.h>
#include <dlfcn.h>
typedef void (*zg_t)(const char*,const char*,const int*,const int*,const int*,const double complex*,const double complex*,const int*,const double complex*,const int*,const double complex*,double complex*,const int*);
void scilib_zk_gemm_nn_mt(int,int,int,const double*,const void*,int,const void*,int,int,void*,int,int);
static double r(){return 2.0*rand()/RAND_MAX-1;}
int main(int argc,char**argv){
  zg_t zg=(zg_t)dlsym(dlopen(argv[1],RTLD_NOW|RTLD_LOCAL),"zgemm_"); srand(12345);
  int ntest=atoi(argv[2]), fails=0; double worst=0;
  for(int t=0;t<ntest;t++){
    int M=1+rand()%64,N=1+rand()%64,K=1+rand()%64, lda=M+rand()%7, ldb=K+rand()%7, ldc=M+rand()%7, b1=rand()%2, th=1+rand()%2;
    double complex al=r()+I*r(), be=b1?1:0;
    double complex *A=malloc(16*(size_t)lda*K),*B=malloc(16*(size_t)ldb*N),*C1=malloc(16*(size_t)ldc*N),*C2=malloc(16*(size_t)ldc*N);
    for(size_t i=0;i<(size_t)lda*K;i++)A[i]=r()+I*r(); for(size_t i=0;i<(size_t)ldb*N;i++)B[i]=r()+I*r();
    for(size_t i=0;i<(size_t)ldc*N;i++)C1[i]=C2[i]=r()+I*r();
    zg("n","n",&M,&N,&K,&al,A,&lda,B,&ldb,&be,C1,&ldc);
    scilib_zk_gemm_nn_mt(M,N,K,(double*)&al,A,lda,B,ldb,b1,C2,ldc,th);
    double e=0; for(int j=0;j<N;j++)for(int i=0;i<ldc;i++) e=fmax(e,cabs(C1[i+(size_t)j*ldc]-C2[i+(size_t)j*ldc]));  /* includes padding rows: must be untouched */
    double tol=1e-13*K; if(e>tol){fails++; if(fails<5) printf("FAIL M=%d N=%d K=%d lda=%d ldb=%d ldc=%d beta=%d thr=%d err=%.2e\n",M,N,K,lda,ldb,ldc,b1,th,e);}
    worst=fmax(worst,e/K); free(A);free(B);free(C1);free(C2);
  }
  printf("%d random cases, %d failures, worst err/K = %.2e\n",ntest,fails,worst); return fails!=0;
}
