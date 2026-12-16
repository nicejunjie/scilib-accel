// Application-independent LU *use*: ?getrf followed by ?getrs with nrhs = RHS*n (default 1.5n),
// the way LU is normally used. Reports getrf, getrs and total per call (best of reps).
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
void zgetrf_(const int*,const int*,void*,const int*,int*,int*);
void dgetrf_(const int*,const int*,void*,const int*,int*,int*);
void zgetrs_(const char*,const int*,const int*,const void*,const int*,const int*,void*,const int*,int*);
void dgetrs_(const char*,const int*,const int*,const void*,const int*,const int*,void*,const int*,int*);
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+1e-9*t.tv_nsec;}
int main(int argc,char**argv){
  char p=argv[1][0]; int esz=p=='z'?16:8; const char*tag=argv[2];
  double rf=getenv("RHS")?atof(getenv("RHS")):1.5; int nmx=getenv("NMAX")?atoi(getenv("NMAX")):4096;
  int ns0[]={256,384,512,768,1024,1536,2048,3072,4096}; int ns[16],nn=0;
  for(int i=0;i<9;i++) if(ns0[i]<=nmx) ns[nn++]=ns0[i];
  int nmax=ns[nn-1], rmax=(int)(rf*nmax);
  double *A0=malloc((size_t)esz*nmax*nmax),*A=malloc((size_t)esz*nmax*nmax);
  double *B0=malloc((size_t)esz*nmax*rmax),*B=malloc((size_t)esz*nmax*rmax); int *ip=malloc(4*nmax),info;
  srand(7); for(size_t i=0;i<(size_t)esz/8*nmax*nmax;i++) A0[i]=rand()/(double)RAND_MAX-0.5;
  for(size_t i=0;i<(size_t)esz/8*nmax*rmax;i++) B0[i]=rand()/(double)RAND_MAX-0.5;
  for(int k=0;k<nn;k++){ int n=ns[k], r=(int)(rf*n); int reps=n<=1024?6:n<=2048?3:2;
    double bf=1e30,bs=1e30,bt=1e30;
    for(int it=0;it<=reps;it++){ memcpy(A,A0,(size_t)esz*n*n); memcpy(B,B0,(size_t)esz*n*r);
      double t0=now(); if(p=='z') zgetrf_(&n,&n,A,&n,ip,&info); else dgetrf_(&n,&n,A,&n,ip,&info);
      double t1=now(); if(p=='z') zgetrs_("N",&n,&r,A,&n,ip,B,&n,&info); else dgetrs_("N",&n,&r,A,&n,ip,B,&n,&info);
      double t2=now(); if(it){ if(t1-t0<bf)bf=t1-t0; if(t2-t1<bs)bs=t2-t1; if(t2-t0<bt)bt=t2-t0; } }
    printf("%c %-8s n=%5d getrf %9.3f ms getrs %9.3f ms total %9.3f ms\n",p,tag,n,bf*1e3,bs*1e3,bt*1e3); fflush(stdout);
  }
}
