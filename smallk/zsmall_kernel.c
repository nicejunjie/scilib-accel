#define _GNU_SOURCE
#include <stddef.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdatomic.h>
#include <pthread.h>
#include <signal.h>
#include <time.h>
#include <unistd.h>
#include <sched.h>
#include <sys/syscall.h>
#include <linux/futex.h>
#include <omp.h>
#include <sys/auxv.h>
#include <asm/hwcap.h>
#include <arm_neon.h>
static inline __attribute__((always_inline)) void b11(int K,const double*A,int lda,const double*B,int ldb,double*C,int ldc,float64x2_t al,int b1){
  const float64x2_t z=vdupq_n_f64(0);
  float64x2_t x00=z, y00=z;
  for(int p=0;p<K;p++){ const double*ap=A+2*((size_t)p*lda);
    float64x2_t a0=vld1q_f64(ap+0);
    float64x2_t b0=vld1q_f64(B+2*(p+0*(size_t)ldb));
    x00=vcmlaq_f64(x00,a0,b0); y00=vcmlaq_rot90_f64(y00,a0,b0);
  }
  { float64x2_t t=vaddq_f64(x00,y00); double*cp=C+2*(0+(size_t)0*ldc); float64x2_t r=b1?vld1q_f64(cp):z; r=vcmlaq_f64(r,al,t); r=vcmlaq_rot90_f64(r,al,t); vst1q_f64(cp,r); }
}
static inline __attribute__((always_inline)) void b12(int K,const double*A,int lda,const double*B,int ldb,double*C,int ldc,float64x2_t al,int b1){
  const float64x2_t z=vdupq_n_f64(0);
  float64x2_t x00=z, y00=z;
  float64x2_t x01=z, y01=z;
  for(int p=0;p<K;p++){ const double*ap=A+2*((size_t)p*lda);
    float64x2_t a0=vld1q_f64(ap+0);
    float64x2_t b0=vld1q_f64(B+2*(p+0*(size_t)ldb)); float64x2_t b1=vld1q_f64(B+2*(p+1*(size_t)ldb));
    x00=vcmlaq_f64(x00,a0,b0); y00=vcmlaq_rot90_f64(y00,a0,b0);
    x01=vcmlaq_f64(x01,a0,b1); y01=vcmlaq_rot90_f64(y01,a0,b1);
  }
  { float64x2_t t=vaddq_f64(x00,y00); double*cp=C+2*(0+(size_t)0*ldc); float64x2_t r=b1?vld1q_f64(cp):z; r=vcmlaq_f64(r,al,t); r=vcmlaq_rot90_f64(r,al,t); vst1q_f64(cp,r); }
  { float64x2_t t=vaddq_f64(x01,y01); double*cp=C+2*(0+(size_t)1*ldc); float64x2_t r=b1?vld1q_f64(cp):z; r=vcmlaq_f64(r,al,t); r=vcmlaq_rot90_f64(r,al,t); vst1q_f64(cp,r); }
}
static inline __attribute__((always_inline)) void b21(int K,const double*A,int lda,const double*B,int ldb,double*C,int ldc,float64x2_t al,int b1){
  const float64x2_t z=vdupq_n_f64(0);
  float64x2_t x00=z, y00=z;
  float64x2_t x10=z, y10=z;
  for(int p=0;p<K;p++){ const double*ap=A+2*((size_t)p*lda);
    float64x2_t a0=vld1q_f64(ap+0); float64x2_t a1=vld1q_f64(ap+2);
    float64x2_t b0=vld1q_f64(B+2*(p+0*(size_t)ldb));
    x00=vcmlaq_f64(x00,a0,b0); y00=vcmlaq_rot90_f64(y00,a0,b0);
    x10=vcmlaq_f64(x10,a1,b0); y10=vcmlaq_rot90_f64(y10,a1,b0);
  }
  { float64x2_t t=vaddq_f64(x00,y00); double*cp=C+2*(0+(size_t)0*ldc); float64x2_t r=b1?vld1q_f64(cp):z; r=vcmlaq_f64(r,al,t); r=vcmlaq_rot90_f64(r,al,t); vst1q_f64(cp,r); }
  { float64x2_t t=vaddq_f64(x10,y10); double*cp=C+2*(1+(size_t)0*ldc); float64x2_t r=b1?vld1q_f64(cp):z; r=vcmlaq_f64(r,al,t); r=vcmlaq_rot90_f64(r,al,t); vst1q_f64(cp,r); }
}
static inline __attribute__((always_inline)) void b22(int K,const double*A,int lda,const double*B,int ldb,double*C,int ldc,float64x2_t al,int b1){
  const float64x2_t z=vdupq_n_f64(0);
  float64x2_t x00=z, y00=z;
  float64x2_t x10=z, y10=z;
  float64x2_t x01=z, y01=z;
  float64x2_t x11=z, y11=z;
  for(int p=0;p<K;p++){ const double*ap=A+2*((size_t)p*lda);
    float64x2_t a0=vld1q_f64(ap+0); float64x2_t a1=vld1q_f64(ap+2);
    float64x2_t b0=vld1q_f64(B+2*(p+0*(size_t)ldb)); float64x2_t b1=vld1q_f64(B+2*(p+1*(size_t)ldb));
    x00=vcmlaq_f64(x00,a0,b0); y00=vcmlaq_rot90_f64(y00,a0,b0);
    x10=vcmlaq_f64(x10,a1,b0); y10=vcmlaq_rot90_f64(y10,a1,b0);
    x01=vcmlaq_f64(x01,a0,b1); y01=vcmlaq_rot90_f64(y01,a0,b1);
    x11=vcmlaq_f64(x11,a1,b1); y11=vcmlaq_rot90_f64(y11,a1,b1);
  }
  { float64x2_t t=vaddq_f64(x00,y00); double*cp=C+2*(0+(size_t)0*ldc); float64x2_t r=b1?vld1q_f64(cp):z; r=vcmlaq_f64(r,al,t); r=vcmlaq_rot90_f64(r,al,t); vst1q_f64(cp,r); }
  { float64x2_t t=vaddq_f64(x10,y10); double*cp=C+2*(1+(size_t)0*ldc); float64x2_t r=b1?vld1q_f64(cp):z; r=vcmlaq_f64(r,al,t); r=vcmlaq_rot90_f64(r,al,t); vst1q_f64(cp,r); }
  { float64x2_t t=vaddq_f64(x01,y01); double*cp=C+2*(0+(size_t)1*ldc); float64x2_t r=b1?vld1q_f64(cp):z; r=vcmlaq_f64(r,al,t); r=vcmlaq_rot90_f64(r,al,t); vst1q_f64(cp,r); }
  { float64x2_t t=vaddq_f64(x11,y11); double*cp=C+2*(1+(size_t)1*ldc); float64x2_t r=b1?vld1q_f64(cp):z; r=vcmlaq_f64(r,al,t); r=vcmlaq_rot90_f64(r,al,t); vst1q_f64(cp,r); }
}
static inline __attribute__((always_inline)) void b31(int K,const double*A,int lda,const double*B,int ldb,double*C,int ldc,float64x2_t al,int b1){
  const float64x2_t z=vdupq_n_f64(0);
  float64x2_t x00=z, y00=z;
  float64x2_t x10=z, y10=z;
  float64x2_t x20=z, y20=z;
  for(int p=0;p<K;p++){ const double*ap=A+2*((size_t)p*lda);
    float64x2_t a0=vld1q_f64(ap+0); float64x2_t a1=vld1q_f64(ap+2); float64x2_t a2=vld1q_f64(ap+4);
    float64x2_t b0=vld1q_f64(B+2*(p+0*(size_t)ldb));
    x00=vcmlaq_f64(x00,a0,b0); y00=vcmlaq_rot90_f64(y00,a0,b0);
    x10=vcmlaq_f64(x10,a1,b0); y10=vcmlaq_rot90_f64(y10,a1,b0);
    x20=vcmlaq_f64(x20,a2,b0); y20=vcmlaq_rot90_f64(y20,a2,b0);
  }
  { float64x2_t t=vaddq_f64(x00,y00); double*cp=C+2*(0+(size_t)0*ldc); float64x2_t r=b1?vld1q_f64(cp):z; r=vcmlaq_f64(r,al,t); r=vcmlaq_rot90_f64(r,al,t); vst1q_f64(cp,r); }
  { float64x2_t t=vaddq_f64(x10,y10); double*cp=C+2*(1+(size_t)0*ldc); float64x2_t r=b1?vld1q_f64(cp):z; r=vcmlaq_f64(r,al,t); r=vcmlaq_rot90_f64(r,al,t); vst1q_f64(cp,r); }
  { float64x2_t t=vaddq_f64(x20,y20); double*cp=C+2*(2+(size_t)0*ldc); float64x2_t r=b1?vld1q_f64(cp):z; r=vcmlaq_f64(r,al,t); r=vcmlaq_rot90_f64(r,al,t); vst1q_f64(cp,r); }
}
static inline __attribute__((always_inline)) void b32(int K,const double*A,int lda,const double*B,int ldb,double*C,int ldc,float64x2_t al,int b1){
  const float64x2_t z=vdupq_n_f64(0);
  float64x2_t x00=z, y00=z;
  float64x2_t x10=z, y10=z;
  float64x2_t x20=z, y20=z;
  float64x2_t x01=z, y01=z;
  float64x2_t x11=z, y11=z;
  float64x2_t x21=z, y21=z;
  for(int p=0;p<K;p++){ const double*ap=A+2*((size_t)p*lda);
    float64x2_t a0=vld1q_f64(ap+0); float64x2_t a1=vld1q_f64(ap+2); float64x2_t a2=vld1q_f64(ap+4);
    float64x2_t b0=vld1q_f64(B+2*(p+0*(size_t)ldb)); float64x2_t b1=vld1q_f64(B+2*(p+1*(size_t)ldb));
    x00=vcmlaq_f64(x00,a0,b0); y00=vcmlaq_rot90_f64(y00,a0,b0);
    x10=vcmlaq_f64(x10,a1,b0); y10=vcmlaq_rot90_f64(y10,a1,b0);
    x20=vcmlaq_f64(x20,a2,b0); y20=vcmlaq_rot90_f64(y20,a2,b0);
    x01=vcmlaq_f64(x01,a0,b1); y01=vcmlaq_rot90_f64(y01,a0,b1);
    x11=vcmlaq_f64(x11,a1,b1); y11=vcmlaq_rot90_f64(y11,a1,b1);
    x21=vcmlaq_f64(x21,a2,b1); y21=vcmlaq_rot90_f64(y21,a2,b1);
  }
  { float64x2_t t=vaddq_f64(x00,y00); double*cp=C+2*(0+(size_t)0*ldc); float64x2_t r=b1?vld1q_f64(cp):z; r=vcmlaq_f64(r,al,t); r=vcmlaq_rot90_f64(r,al,t); vst1q_f64(cp,r); }
  { float64x2_t t=vaddq_f64(x10,y10); double*cp=C+2*(1+(size_t)0*ldc); float64x2_t r=b1?vld1q_f64(cp):z; r=vcmlaq_f64(r,al,t); r=vcmlaq_rot90_f64(r,al,t); vst1q_f64(cp,r); }
  { float64x2_t t=vaddq_f64(x20,y20); double*cp=C+2*(2+(size_t)0*ldc); float64x2_t r=b1?vld1q_f64(cp):z; r=vcmlaq_f64(r,al,t); r=vcmlaq_rot90_f64(r,al,t); vst1q_f64(cp,r); }
  { float64x2_t t=vaddq_f64(x01,y01); double*cp=C+2*(0+(size_t)1*ldc); float64x2_t r=b1?vld1q_f64(cp):z; r=vcmlaq_f64(r,al,t); r=vcmlaq_rot90_f64(r,al,t); vst1q_f64(cp,r); }
  { float64x2_t t=vaddq_f64(x11,y11); double*cp=C+2*(1+(size_t)1*ldc); float64x2_t r=b1?vld1q_f64(cp):z; r=vcmlaq_f64(r,al,t); r=vcmlaq_rot90_f64(r,al,t); vst1q_f64(cp,r); }
  { float64x2_t t=vaddq_f64(x21,y21); double*cp=C+2*(2+(size_t)1*ldc); float64x2_t r=b1?vld1q_f64(cp):z; r=vcmlaq_f64(r,al,t); r=vcmlaq_rot90_f64(r,al,t); vst1q_f64(cp,r); }
}
static inline __attribute__((always_inline)) void b41(int K,const double*A,int lda,const double*B,int ldb,double*C,int ldc,float64x2_t al,int b1){
  const float64x2_t z=vdupq_n_f64(0);
  float64x2_t x00=z, y00=z;
  float64x2_t x10=z, y10=z;
  float64x2_t x20=z, y20=z;
  float64x2_t x30=z, y30=z;
  for(int p=0;p<K;p++){ const double*ap=A+2*((size_t)p*lda);
    float64x2_t a0=vld1q_f64(ap+0); float64x2_t a1=vld1q_f64(ap+2); float64x2_t a2=vld1q_f64(ap+4); float64x2_t a3=vld1q_f64(ap+6);
    float64x2_t b0=vld1q_f64(B+2*(p+0*(size_t)ldb));
    x00=vcmlaq_f64(x00,a0,b0); y00=vcmlaq_rot90_f64(y00,a0,b0);
    x10=vcmlaq_f64(x10,a1,b0); y10=vcmlaq_rot90_f64(y10,a1,b0);
    x20=vcmlaq_f64(x20,a2,b0); y20=vcmlaq_rot90_f64(y20,a2,b0);
    x30=vcmlaq_f64(x30,a3,b0); y30=vcmlaq_rot90_f64(y30,a3,b0);
  }
  { float64x2_t t=vaddq_f64(x00,y00); double*cp=C+2*(0+(size_t)0*ldc); float64x2_t r=b1?vld1q_f64(cp):z; r=vcmlaq_f64(r,al,t); r=vcmlaq_rot90_f64(r,al,t); vst1q_f64(cp,r); }
  { float64x2_t t=vaddq_f64(x10,y10); double*cp=C+2*(1+(size_t)0*ldc); float64x2_t r=b1?vld1q_f64(cp):z; r=vcmlaq_f64(r,al,t); r=vcmlaq_rot90_f64(r,al,t); vst1q_f64(cp,r); }
  { float64x2_t t=vaddq_f64(x20,y20); double*cp=C+2*(2+(size_t)0*ldc); float64x2_t r=b1?vld1q_f64(cp):z; r=vcmlaq_f64(r,al,t); r=vcmlaq_rot90_f64(r,al,t); vst1q_f64(cp,r); }
  { float64x2_t t=vaddq_f64(x30,y30); double*cp=C+2*(3+(size_t)0*ldc); float64x2_t r=b1?vld1q_f64(cp):z; r=vcmlaq_f64(r,al,t); r=vcmlaq_rot90_f64(r,al,t); vst1q_f64(cp,r); }
}
static inline __attribute__((always_inline)) void b42(int K,const double*A,int lda,const double*B,int ldb,double*C,int ldc,float64x2_t al,int b1){
  const float64x2_t z=vdupq_n_f64(0);
  float64x2_t x00=z, y00=z;
  float64x2_t x10=z, y10=z;
  float64x2_t x20=z, y20=z;
  float64x2_t x30=z, y30=z;
  float64x2_t x01=z, y01=z;
  float64x2_t x11=z, y11=z;
  float64x2_t x21=z, y21=z;
  float64x2_t x31=z, y31=z;
  for(int p=0;p<K;p++){ const double*ap=A+2*((size_t)p*lda);
    float64x2_t a0=vld1q_f64(ap+0); float64x2_t a1=vld1q_f64(ap+2); float64x2_t a2=vld1q_f64(ap+4); float64x2_t a3=vld1q_f64(ap+6);
    float64x2_t b0=vld1q_f64(B+2*(p+0*(size_t)ldb)); float64x2_t b1=vld1q_f64(B+2*(p+1*(size_t)ldb));
    x00=vcmlaq_f64(x00,a0,b0); y00=vcmlaq_rot90_f64(y00,a0,b0);
    x10=vcmlaq_f64(x10,a1,b0); y10=vcmlaq_rot90_f64(y10,a1,b0);
    x20=vcmlaq_f64(x20,a2,b0); y20=vcmlaq_rot90_f64(y20,a2,b0);
    x30=vcmlaq_f64(x30,a3,b0); y30=vcmlaq_rot90_f64(y30,a3,b0);
    x01=vcmlaq_f64(x01,a0,b1); y01=vcmlaq_rot90_f64(y01,a0,b1);
    x11=vcmlaq_f64(x11,a1,b1); y11=vcmlaq_rot90_f64(y11,a1,b1);
    x21=vcmlaq_f64(x21,a2,b1); y21=vcmlaq_rot90_f64(y21,a2,b1);
    x31=vcmlaq_f64(x31,a3,b1); y31=vcmlaq_rot90_f64(y31,a3,b1);
  }
  { float64x2_t t=vaddq_f64(x00,y00); double*cp=C+2*(0+(size_t)0*ldc); float64x2_t r=b1?vld1q_f64(cp):z; r=vcmlaq_f64(r,al,t); r=vcmlaq_rot90_f64(r,al,t); vst1q_f64(cp,r); }
  { float64x2_t t=vaddq_f64(x10,y10); double*cp=C+2*(1+(size_t)0*ldc); float64x2_t r=b1?vld1q_f64(cp):z; r=vcmlaq_f64(r,al,t); r=vcmlaq_rot90_f64(r,al,t); vst1q_f64(cp,r); }
  { float64x2_t t=vaddq_f64(x20,y20); double*cp=C+2*(2+(size_t)0*ldc); float64x2_t r=b1?vld1q_f64(cp):z; r=vcmlaq_f64(r,al,t); r=vcmlaq_rot90_f64(r,al,t); vst1q_f64(cp,r); }
  { float64x2_t t=vaddq_f64(x30,y30); double*cp=C+2*(3+(size_t)0*ldc); float64x2_t r=b1?vld1q_f64(cp):z; r=vcmlaq_f64(r,al,t); r=vcmlaq_rot90_f64(r,al,t); vst1q_f64(cp,r); }
  { float64x2_t t=vaddq_f64(x01,y01); double*cp=C+2*(0+(size_t)1*ldc); float64x2_t r=b1?vld1q_f64(cp):z; r=vcmlaq_f64(r,al,t); r=vcmlaq_rot90_f64(r,al,t); vst1q_f64(cp,r); }
  { float64x2_t t=vaddq_f64(x11,y11); double*cp=C+2*(1+(size_t)1*ldc); float64x2_t r=b1?vld1q_f64(cp):z; r=vcmlaq_f64(r,al,t); r=vcmlaq_rot90_f64(r,al,t); vst1q_f64(cp,r); }
  { float64x2_t t=vaddq_f64(x21,y21); double*cp=C+2*(2+(size_t)1*ldc); float64x2_t r=b1?vld1q_f64(cp):z; r=vcmlaq_f64(r,al,t); r=vcmlaq_rot90_f64(r,al,t); vst1q_f64(cp,r); }
  { float64x2_t t=vaddq_f64(x31,y31); double*cp=C+2*(3+(size_t)1*ldc); float64x2_t r=b1?vld1q_f64(cp):z; r=vcmlaq_f64(r,al,t); r=vcmlaq_rot90_f64(r,al,t); vst1q_f64(cp,r); }
}
static void edge(int mb,int nb,int K,const double*A,int lda,const double*B,int ldb,double*C,int ldc,float64x2_t al,int b1){
  switch(mb*8+nb){
    case 9: b11(K,A,lda,B,ldb,C,ldc,al,b1); return;
    case 10: b12(K,A,lda,B,ldb,C,ldc,al,b1); return;
    case 17: b21(K,A,lda,B,ldb,C,ldc,al,b1); return;
    case 18: b22(K,A,lda,B,ldb,C,ldc,al,b1); return;
    case 25: b31(K,A,lda,B,ldb,C,ldc,al,b1); return;
    case 26: b32(K,A,lda,B,ldb,C,ldc,al,b1); return;
    case 33: b41(K,A,lda,B,ldb,C,ldc,al,b1); return;
    case 34: b42(K,A,lda,B,ldb,C,ldc,al,b1); return;
  }
}
/* C = alpha*A*B + beta*C for op(A)=op(B)='N', beta==0 or beta==1 (b1). alpha complex (re,im). */
void scilib_zk_gemm_nn(int M,int N,int K,const double*alpha,const void*Av,int lda,const void*Bv,int ldb,int b1,void*Cv,int ldc){
  const double*A=Av,*B=Bv; double*C=Cv; float64x2_t al=vld1q_f64(alpha);
  for(int j=0;j<N;j+=2){ int nb=N-j<2?N-j:2;
    for(int i=0;i<M;i+=4){ int mb=M-i<4?M-i:4;
      const double*Ai=A+2*i,*Bj=B+2*((size_t)j*ldb); double*Cij=C+2*(i+(size_t)j*ldc);
      if(mb==4&&nb==2) b42(K,Ai,lda,Bj,ldb,Cij,ldc,al,b1); else edge(mb,nb,K,Ai,lda,Bj,ldb,Cij,ldc,al,b1); } }
}

/* 1 if the CPU has FCMA (Armv8.3 complex multiply-add); the caller falls back to vendor BLAS otherwise. */
int scilib_zk_available(void){ static int v=-1; if(v<0) v=(getauxval(AT_HWCAP)&HWCAP_FCMA)?1:0; return v; }

/* Helper-thread pool for the small kernel. An OpenMP fork/join costs 0.6-0.8 us (a 25^3 half is 1.6 us); handing a share to a
 * spinning helper costs ~0.25 us. A call is cut into shares; the caller runs share 0, then any share no helper has claimed, so a
 * helper that is asleep or descheduled never delays it. Helpers spin, then yield, then sleep on a futex when no calls arrive. */
#define ZK_MAXT 16
typedef struct { int M,N,K,lda,ldb,ldc,b1,work; const double*al,*A,*B; double*C; } zk_job;
static zk_job J;
static _Alignas(128) _Atomic uint64_t zk_claim;          /* (call number << 8) | next share to claim */
static _Alignas(128) _Atomic int zk_done;
static _Alignas(128) _Atomic uint32_t zk_seq;            /* futex word: changes on every call */
static _Atomic int zk_sleepers;
static atomic_flag zk_busy=ATOMIC_FLAG_INIT;
static int zk_helpers=0; static pid_t zk_pid=0;
static void zk_share(int t){ int np=(J.N+1)/2, p0=(int)(((long)np*t+J.work-1)/J.work), p1=(int)(((long)np*(t+1)+J.work-1)/J.work);
  int j0=2*p0, j1=2*p1<J.N?2*p1:J.N;
  if(j1>j0) scilib_zk_gemm_nn(J.M,j1-j0,J.K,J.al,J.A,J.lda,J.B+2*(size_t)j0*J.ldb,J.ldb,J.b1,J.C+2*(size_t)j0*J.ldc,J.ldc); }
/* claim the next share of call `seq`; -1 if that call has none left (or is over) */
static int zk_take(uint32_t seq){ uint64_t w=atomic_load_explicit(&zk_claim,memory_order_acquire);
  for(;;){ int t=(int)(w&255); if((uint32_t)(w>>8)!=seq||t>=(int)((w>>40)&255)) return -1;
    if(atomic_compare_exchange_weak_explicit(&zk_claim,&w,w+1,memory_order_acq_rel,memory_order_acquire)) return t; } }
static void*zk_helper(void*a){ uint32_t last=(uint32_t)(uintptr_t)a; struct timespec t0,t1;
  for(;;){ uint32_t s; int n=0; 
    while((s=atomic_load_explicit(&zk_seq,memory_order_acquire))==last){
      __asm__ volatile("isb"); n++;
      if(n==200) clock_gettime(CLOCK_MONOTONIC,&t0);
      if(n>200){ sched_yield();
        if((n&15)==0){ clock_gettime(CLOCK_MONOTONIC,&t1);
          if((t1.tv_sec-t0.tv_sec)*1000000L+(t1.tv_nsec-t0.tv_nsec)/1000>200){
            atomic_fetch_add(&zk_sleepers,1);
            syscall(SYS_futex,&zk_seq,FUTEX_WAIT_PRIVATE,last,NULL,NULL,0);
            atomic_fetch_sub(&zk_sleepers,1); n=0; } } } }
    last=s; int t; while((t=zk_take(s&0xffffffffu))>=0){ zk_share(t); atomic_fetch_add_explicit(&zk_done,1,memory_order_release); } }
  return NULL; }
static int zk_start(int want){ if(zk_pid!=getpid()){ zk_helpers=0; zk_pid=getpid(); }      /* helpers do not survive fork() */
  if(zk_helpers<want){ sigset_t all,old; sigfillset(&all); pthread_sigmask(SIG_SETMASK,&all,&old);
    while(zk_helpers<want){ pthread_t th; if(pthread_create(&th,NULL,zk_helper,(void*)(uintptr_t)atomic_load(&zk_seq))) break; pthread_detach(th); zk_helpers++; }
    pthread_sigmask(SIG_SETMASK,&old,NULL); }
  return zk_helpers; }
static void zk_pool_run(int work,int M,int N,int K,const double*al,const void*A,int lda,const void*B,int ldb,int b1,void*C,int ldc){
  J=(zk_job){M,N,K,lda,ldb,ldc,b1,work,al,A,B,C};
  uint32_t s=atomic_load_explicit(&zk_seq,memory_order_relaxed)+1;
  atomic_store_explicit(&zk_done,0,memory_order_relaxed);
  atomic_store_explicit(&zk_claim,((uint64_t)work<<40)|((uint64_t)s<<8)|1,memory_order_release);
  atomic_store(&zk_seq,s);
  if(atomic_load(&zk_sleepers)>0) syscall(SYS_futex,&zk_seq,FUTEX_WAKE_PRIVATE,ZK_MAXT,NULL,NULL,0);
  zk_share(0); int mine=1,t; while((t=zk_take(s))>=0){ zk_share(t); mine++; }
  while(atomic_load_explicit(&zk_done,memory_order_acquire)+mine<work) __asm__ volatile("isb"); }
static int zk_pool_on(void){ static int v=-1; if(v<0){ const char*e=getenv("SCILIB_SMALLK_POOL"); v=e?atoi(e):1; } return v; }

/* Split C's column pairs across OpenMP threads; each runs the single-threaded kernel on its slice.
 * workers = min(nthr, column pairs, flops/32k): one thread per ~32k flops (~1 us on one core) so the
 * fork/join is amortised; calls needing one worker run serially with no parallel region.
 * The team size is always nthr (extra threads idle through the region): shrinking the team per call
 * makes the runtime park/wake threads when small and large calls alternate, which cost MuST FeNi3
 * 40 s (51 -> 89 s zgemm/rank at 18 threads). */
void scilib_zk_gemm_nn_mt(int M,int N,int K,const double*alpha,const void*A,int lda,const void*B,int ldb,int b1,void*C,int ldc,int nthr){
  int npair=(N+1)/2, work=nthr<npair?nthr:npair;
  int byflops=(int)(8.0*M*N*K/32768.0); if(byflops<1) byflops=1;
  if(work>byflops) work=byflops;
  if(work<=1){ scilib_zk_gemm_nn(M,N,K,alpha,A,lda,B,ldb,b1,C,ldc); return; }
  if(zk_pool_on()&&work<=ZK_MAXT&&!omp_in_parallel()&&!atomic_flag_test_and_set_explicit(&zk_busy,memory_order_acquire)){
    if(zk_start(work-1)>0){ zk_pool_run(work,M,N,K,alpha,A,lda,B,ldb,b1,C,ldc); atomic_flag_clear_explicit(&zk_busy,memory_order_release); return; }
    atomic_flag_clear_explicit(&zk_busy,memory_order_release); }
  #pragma omp parallel num_threads(nthr)
  { int t=omp_get_thread_num();
    if(t<work){
      int p0=(int)((long)npair*t/work), p1=(int)((long)npair*(t+1)/work);
      int j0=2*p0, j1=2*p1<N?2*p1:N;
      if(j1>j0) scilib_zk_gemm_nn(M,j1-j0,K,alpha,A,lda,(const double*)B+2*(size_t)j0*ldb,ldb,b1,(double*)C+2*(size_t)j0*ldc,ldc); } }
}
