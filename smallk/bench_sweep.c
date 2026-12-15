// Sweep: custom kernel vs NVPL zgemm over shapes x thread counts. beta=0, complex alpha, ld = minimal.
#include <stdio.h>
#include <stdlib.h>
#include <complex.h>
#include <math.h>
#include <time.h>
#include <dlfcn.h>
#include <omp.h>
typedef void (*zg_t)(const char*,const char*,const int*,const int*,const int*,const double complex*,const double complex*,const int*,const double complex*,const int*,const double complex*,double complex*,const int*);
void scilib_zk_gemm_nn_mt(int,int,int,const double*,const void*,int,const void*,int,int,void*,int,int);
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+1e-9*t.tv_nsec;}
int main(int argc,char**argv){
  zg_t zg=(zg_t)dlsym(dlopen(argv[1],RTLD_NOW|RTLD_LOCAL),"zgemm_");
  int shapes[][3]={{4,4,4},{8,8,8},{16,16,16},{25,25,25},{32,32,32},{50,50,50},{64,64,64},
                   {64,64,8},{8,64,64},{64,8,64},{16,64,32},{50,25,50},{25,50,25}};
  int ths[64]; int nth=0; for(char*p=getenv("THS")?getenv("THS"):"1,2,4,9,18";p&&*p;){ths[nth++]=strtol(p,&p,10); if(*p==',')p++;} int ns=sizeof shapes/sizeof shapes[0];
  double complex *A=malloc(16*64*64),*B=malloc(16*64*64),*C=malloc(16*64*64), al=0.3-0.7*I, zero=0;
  for(int i=0;i<4096;i++){A[i]=sin(i)+I*cos(i);B[i]=cos(0.5*i)-I*sin(0.2*i);}
  printf("%-12s %4s %10s %10s %8s\n","MxNxK","thr","NVPL us","zk us","zk/NVPL");
  for(int s=0;s<ns;s++){ int M=shapes[s][0],N=shapes[s][1],K=shapes[s][2];
    long it=(long)(2e8/(8.0*M*N*K)); if(it<2000) it=2000; if(it>2000000) it=2000000;
    for(int t=0;t<nth;t++){ int th=ths[t]; omp_set_num_threads(th);
      for(int w=0;w<200;w++){ zg("n","n",&M,&N,&K,&al,A,&M,B,&K,&zero,C,&M); scilib_zk_gemm_nn_mt(M,N,K,(double*)&al,A,M,B,K,0,C,M,th); }
      double t0=now(); for(long i=0;i<it;i++) zg("n","n",&M,&N,&K,&al,A,&M,B,&K,&zero,C,&M); double t1=now();
      for(long i=0;i<it;i++) scilib_zk_gemm_nn_mt(M,N,K,(double*)&al,A,M,B,K,0,C,M,th); double t2=now();
      double v=(t1-t0)/it*1e6, z=(t2-t1)/it*1e6;
      printf("%3dx%3dx%3d %4d %10.3f %10.3f %8.2f%s\n",M,N,K,th,v,z,z/v, z>v*1.05?"  <-- NVPL faster":"");
    }
  }
}
