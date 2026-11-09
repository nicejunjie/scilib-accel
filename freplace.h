#ifndef SCILIB_FREPLACE_H
#define SCILIB_FREPLACE_H

typedef struct {
    char f0[20]; // original func
    char f1[20]; // new func 
    void *fptr;  // ptr to the orignal func
    double t0;   // total time for func
    double t1;   // compute only time for func
} scilib_freplace ;

extern scilib_freplace scilib_farray[] ;

enum findex{
  sgemm,
  dgemm,
  cgemm,
  zgemm,
  ssymm,
  dsymm,
  csymm,
  zsymm,
  ssyrk,
  dsyrk,
  csyrk,
  zsyrk,
  ssyr2k,
  dsyr2k,
  csyr2k,
  zsyr2k,
  strmm,
  dtrmm,
  ctrmm,
  ztrmm,
  strsm,
  dtrsm,
  ctrsm,
  ztrsm,
  chemm,
  zhemm,
  cherk,
  zherk,
  cher2k,
  zher2k,
  /* LAPACK drivers (cuSolver-backed, see lapack/NVIDIA) */
  sgetrf, dgetrf, cgetrf, zgetrf,
  sgetrs, dgetrs, cgetrs, zgetrs,
  sgesv,  dgesv,  cgesv,  zgesv,
  sgetri, dgetri, cgetri, zgetri,
  spotrf, dpotrf, cpotrf, zpotrf,
  spotrs, dpotrs, cpotrs, zpotrs,
  sposv,  dposv,  cposv,  zposv

};

#define X(f0_val, f1_val) { f0_val, f1_val, NULL, 0.0, 0.0 }
#define INIT_FARRAY \
    X("sgemm_", "mysgemm"), \
    X("dgemm_", "mydgemm"), \
    X("cgemm_", "mycgemm"), \
    X("zgemm_", "myzgemm"), \
    X("ssymm_", "myssymm"), \
    X("dsymm_", "mydsymm"), \
    X("csymm_", "mycsymm"), \
    X("zsymm_", "myzsymm"), \
    X("ssyrk_", "myssyrk"), \
    X("dsyrk_", "mydsyrk"), \
    X("csyrk_", "mycsyrk"), \
    X("zsyrk_", "myzsyrk"), \
    X("ssyr2k_", "myssyr2k"), \
    X("dsyr2k_", "mydsyr2k"), \
    X("csyr2k_", "mycsyr2k"), \
    X("zsyr2k_", "myzsyr2k"), \
    X("strmm_", "mystrmm"), \
    X("dtrmm_", "mydtrmm"), \
    X("ctrmm_", "myctrmm"), \
    X("ztrmm_", "myztrmm"), \
    X("strsm_", "mystrsm"), \
    X("dtrsm_", "mydtrsm"), \
    X("ctrsm_", "myctrsm"), \
    X("ztrsm_", "myztrsm"), \
    X("chemm_", "mychemm"), \
    X("zhemm_", "myzhemm"), \
    X("cherk_", "mycherk"), \
    X("zherk_", "myzherk"), \
    X("cher2k_", "mycher2k"), \
    X("zher2k_", "myzher2k"), \
    X("sgetrf_", "mysgetrf"), X("dgetrf_", "mydgetrf"), X("cgetrf_", "mycgetrf"), X("zgetrf_", "myzgetrf"), \
    X("sgetrs_", "mysgetrs"), X("dgetrs_", "mydgetrs"), X("cgetrs_", "mycgetrs"), X("zgetrs_", "myzgetrs"), \
    X("sgesv_",  "mysgesv"),  X("dgesv_",  "mydgesv"),  X("cgesv_",  "mycgesv"),  X("zgesv_",  "myzgesv"),  \
    X("sgetri_", "mysgetri"), X("dgetri_", "mydgetri"), X("cgetri_", "mycgetri"), X("zgetri_", "myzgetri"), \
    X("spotrf_", "myspotrf"), X("dpotrf_", "mydpotrf"), X("cpotrf_", "mycpotrf"), X("zpotrf_", "myzpotrf"), \
    X("spotrs_", "myspotrs"), X("dpotrs_", "mydpotrs"), X("cpotrs_", "mycpotrs"), X("zpotrs_", "myzpotrs"), \
    X("sposv_",  "mysposv"),  X("dposv_",  "mydposv"),  X("cposv_",  "mycposv"),  X("zposv_",  "myzposv"),

    // Add more elements as needed

/* ILP64 BLAS entry points with the de-facto `64_` suffix convention (OpenBLAS SYMBOLSUFFIX=64_,
 * NVPL public _64 API, numpy/scipy). Probed at init in main-dbi.c; shims in blas/NVIDIA/ilp64_shims.c
 * narrow the integers to the LP64 wrappers. ILP64 libraries that keep LP64 names (MKL ilp64, ArmPL
 * ilp64, reference BLAS built with -i8) cannot be detected by name: set SCILIB_ILP64=1 for those. */
#define INIT_F64ARRAY \
    X("sgemm_64_", "mysgemm64"), X("dgemm_64_", "mydgemm64"), \
    X("cgemm_64_", "mycgemm64"), X("zgemm_64_", "myzgemm64"), \
    X("strsm_64_", "mystrsm64"), X("dtrsm_64_", "mydtrsm64"), \
    X("ctrsm_64_", "myctrsm64"), X("ztrsm_64_", "myztrsm64"),

#endif /* SCILIB_FREPLACE_H */
