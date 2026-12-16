// Application-independent ?getrf timing vs n, like the gemm CPU/GPU crossover test.
// Run once without scilib (CPU, vendor LAPACK) and with scilib preloaded + SCILIB_GETRF_MODE=0/1
// (GPU paths). Matrix restored from a copy before each rep (not timed); best of reps reported.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
void zgetrf_(const int*,const int*,void*,const int*,int*,int*);
void dgetrf_(const int*,const int*,void*,const int*,int*,int*);
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+1e-9*t.tv_nsec;}
int main(int argc,char**argv){
  char p=argv[1][0]; int esz=p=='z'?16:8; const char*tag=argv[2];
  int ns0[]={64,96,128,192,256,384,512,768,1024,1536,2048,3072,4096,6144,8192}; int nmx=getenv("NMAX")?atoi(getenv("NMAX")):8192;
  int ns[32],nn=0; for(int i=0;i<(int)(sizeof ns0/sizeof ns0[0]);i++) if(ns0[i]<=nmx) ns[nn++]=ns0[i];
  int nmax=ns[nn-1]; size_t bytes=(size_t)esz*nmax*nmax;
  double *A0=malloc(bytes),*A=malloc(bytes); int *ip=malloc(4*nmax),info;
  srand(7); for(size_t i=0;i<bytes/8;i++) A0[i]=rand()/(double)RAND_MAX-0.5;
  for(int k=0;k<nn;k++){ int n=ns[k]; size_t b=(size_t)esz*n*n;
    int reps = n<=256?20 : n<=1024?10 : n<=3072?4 : 2; double best=1e30;
    for(int r=0;r<=reps;r++){ memcpy(A,A0,b);
      double t=now(); if(p=='z') zgetrf_(&n,&n,A,&n,ip,&info); else dgetrf_(&n,&n,A,&n,ip,&info); t=now()-t;
      if(r>0 && t<best) best=t; }               /* rep 0 = warm-up (and S3 page migration) */
    double fl=(p=='z'?8.0:2.0)/3.0*n*(double)n*n;
    printf("%c %-8s n=%5d  %10.4f ms  %8.1f GF/s\n",p,tag,n,best*1e3,fl/best/1e9); fflush(stdout);
  }
}
