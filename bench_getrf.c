#include <stdio.h>
#include <stdlib.h>
#include <complex.h>
#include <time.h>
void zgetrf_(const int*, const int*, void*, const int*, int*, int*);
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+1e-9*t.tv_nsec;}
int main(int argc,char**argv){ int n=atoi(argv[1]), reps=atoi(argv[2]), lda=6750, info;
  double complex *A=malloc(sizeof(*A)*(size_t)lda*n), *A0=malloc(sizeof(*A)*(size_t)lda*n); int *ipiv=malloc(sizeof(int)*n);
  for(size_t i=0;i<(size_t)lda*n;i++) A0[i]=(rand()/(double)RAND_MAX-0.5)+I*(rand()/(double)RAND_MAX-0.5);
  for(int i=0;i<n;i++) A0[(size_t)i*lda+i]+=n;
  for(size_t i=0;i<(size_t)lda*n;i++) A[i]=A0[i]; zgetrf_(&n,&n,A,&lda,ipiv,&info); /* warm-up */
  double t=0; for(int r=0;r<reps;r++){ for(size_t i=0;i<(size_t)lda*n;i++) A[i]=A0[i]; double t0=now(); zgetrf_(&n,&n,A,&lda,ipiv,&info); t+=now()-t0; }
  printf("zgetrf n=%d lda=%d: %.1f ms/call (%d reps)\n", n, lda, 1e3*t/reps, reps); return 0; }
