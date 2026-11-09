/* Unit check for the cuSolver-backed LAPACK hooks: zgetrf+zgetrs, zgesv, zgetri, dpotrf+dpotrs.
 * Build:  pgcc -O2 -o test_lu.x test_lu.c -Mnvpl
 * Run:    LD_PRELOAD=./scilib-dbi.so SCILIB_DEBUG=1 ./test_lu.x 2000  */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <complex.h>
#include <time.h>

void zgetrf_(const int*, const int*, void*, const int*, int*, int*);
void zgetrs_(const char*, const int*, const int*, const void*, const int*, const int*, void*, const int*, int*);
void zgesv_(const int*, const int*, void*, const int*, int*, void*, const int*, int*);
void zgetri_(const int*, void*, const int*, const int*, void*, const int*, int*);
void zgemm_(const char*, const char*, const int*, const int*, const int*, const void*, const void*, const int*, const void*, const int*, const void*, void*, const int*);
void dpotrf_(const char*, const int*, void*, const int*, int*);
void dpotrs_(const char*, const int*, const int*, const void*, const int*, void*, const int*, int*);

static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+1e-9*t.tv_nsec;}

int main(int argc, char **argv) {
    int n = argc > 1 ? atoi(argv[1]) : 2000, nrhs = 50, info, one = 1;
    srand(7);
    double complex *A = malloc(sizeof(*A)*(size_t)n*n), *A0 = malloc(sizeof(*A)*(size_t)n*n);
    double complex *B = malloc(sizeof(*B)*(size_t)n*nrhs), *X = malloc(sizeof(*B)*(size_t)n*nrhs);
    int *ipiv = malloc(sizeof(int)*n);
    for (size_t i = 0; i < (size_t)n*n; i++) A[i] = (rand()/(double)RAND_MAX-0.5) + I*(rand()/(double)RAND_MAX-0.5);
    for (int i = 0; i < n; i++) A[(size_t)i*n+i] += n;   /* diagonally dominant */
    for (size_t i = 0; i < (size_t)n*nrhs; i++) B[i] = (rand()/(double)RAND_MAX) + I*(rand()/(double)RAND_MAX);
    for (size_t i = 0; i < (size_t)n*n; i++) A0[i] = A[i];
    for (size_t i = 0; i < (size_t)n*nrhs; i++) X[i] = B[i];

    /* 1. zgetrf + zgetrs */
    double t = now();
    zgetrf_(&n, &n, A, &n, ipiv, &info);
    double tf = now() - t;
    if (info) { printf("zgetrf info=%d\n", info); return 1; }
    t = now();
    zgetrs_("N", &n, &nrhs, A, &n, ipiv, X, &n, &info);
    double ts = now() - t;
    /* residual R = A0*X - B */
    double complex alpha = 1.0, beta = -1.0;
    double complex *R = malloc(sizeof(*R)*(size_t)n*nrhs);
    for (size_t i = 0; i < (size_t)n*nrhs; i++) R[i] = B[i];
    zgemm_("N","N",&n,&nrhs,&n,&alpha,A0,&n,X,&n,&beta,R,&n);
    double rn = 0, bn = 0;
    for (size_t i = 0; i < (size_t)n*nrhs; i++) { rn += cabs(R[i])*cabs(R[i]); bn += cabs(B[i])*cabs(B[i]); }
    printf("zgetrf %.3fs  zgetrs %.3fs  relative residual ||AX-B||/||B|| = %.3e\n", tf, ts, sqrt(rn/bn));

    /* 2. zgesv on a fresh copy */
    for (size_t i = 0; i < (size_t)n*n; i++) A[i] = A0[i];
    for (size_t i = 0; i < (size_t)n*nrhs; i++) X[i] = B[i];
    t = now(); zgesv_(&n, &nrhs, A, &n, ipiv, X, &n, &info); t = now() - t;
    for (size_t i = 0; i < (size_t)n*nrhs; i++) R[i] = B[i];
    zgemm_("N","N",&n,&nrhs,&n,&alpha,A0,&n,X,&n,&beta,R,&n);
    rn = 0; for (size_t i = 0; i < (size_t)n*nrhs; i++) rn += cabs(R[i])*cabs(R[i]);
    printf("zgesv  %.3fs  info=%d  relative residual = %.3e\n", t, info, sqrt(rn/bn));

    /* 3. zgetri: inv(A)*A0 should be identity */
    for (size_t i = 0; i < (size_t)n*n; i++) A[i] = A0[i];
    zgetrf_(&n, &n, A, &n, ipiv, &info);
    int lwork = -1; double complex wq; zgetri_(&n, A, &n, ipiv, &wq, &lwork, &info);
    lwork = (int)creal(wq); double complex *work = malloc(sizeof(*work)*(size_t)lwork);
    t = now(); zgetri_(&n, A, &n, ipiv, work, &lwork, &info); t = now() - t;
    double complex *P = malloc(sizeof(*P)*(size_t)n*n);
    double complex zero = 0.0;
    zgemm_("N","N",&n,&n,&n,&alpha,A,&n,A0,&n,&zero,P,&n);
    double err = 0;
    for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) { double complex e = P[(size_t)j*n+i] - (i==j ? 1.0 : 0.0); err += cabs(e)*cabs(e); }
    printf("zgetri %.3fs  info=%d  ||inv(A)*A - I||_F = %.3e\n", t, info, sqrt(err));

    /* 4. dpotrf + dpotrs on SPD matrix */
    double *S = malloc(sizeof(double)*(size_t)n*n), *S0 = malloc(sizeof(double)*(size_t)n*n);
    double *Y = malloc(sizeof(double)*(size_t)n*nrhs), *Yb = malloc(sizeof(double)*(size_t)n*nrhs);
    for (int j = 0; j < n; j++) for (int i = 0; i <= j; i++) { double v = rand()/(double)RAND_MAX - 0.5; S[(size_t)j*n+i] = v; S[(size_t)i*n+j] = v; }
    for (int i = 0; i < n; i++) S[(size_t)i*n+i] += n;
    for (size_t i = 0; i < (size_t)n*n; i++) S0[i] = S[i];
    for (size_t i = 0; i < (size_t)n*nrhs; i++) { Y[i] = rand()/(double)RAND_MAX; Yb[i] = Y[i]; }
    t = now(); dpotrf_("L", &n, S, &n, &info); double tp = now() - t;
    t = now(); dpotrs_("L", &n, &nrhs, S, &n, Y, &n, &info); t = now() - t;
    double rr = 0, yb = 0;
    for (int j = 0; j < nrhs; j++) for (int i = 0; i < n; i++) { double s = -Yb[(size_t)j*n+i]; for (int k = 0; k < n; k++) s += S0[(size_t)k*n+i]*Y[(size_t)j*n+k]; rr += s*s; yb += Yb[(size_t)j*n+i]*Yb[(size_t)j*n+i]; }
    printf("dpotrf %.3fs  dpotrs %.3fs  info=%d  relative residual = %.3e\n", tp, t, info, sqrt(rr/yb));
    return 0;
}
