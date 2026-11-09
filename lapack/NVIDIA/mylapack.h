#ifndef SCILIB_MYLAPACK_H
#define SCILIB_MYLAPACK_H

/* Shared helpers for the cuSolver-backed LAPACK driver hooks.
 * See PLAN_LAPACK_HOOKS.md for the rationale. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <complex.h>

#include "nvidia.h"
#include "global.h"
#include "utils.h"
#include "init.h"
#include "freplace.h"

/* nvidia.h declares this with a different capitalisation than nvidia.c defines it */
extern cusolverDnHandle_t scilib_cusolverDn_handle;

cusolverDnParams_t scilib_lapack_params(void);
void    *scilib_lapack_devws(size_t bytes);      /* cached device workspace, grown on demand */
void    *scilib_lapack_hostws(size_t bytes);     /* cached host workspace */
int64_t *scilib_lapack_ipiv64(int64_t n);        /* cached managed int64 pivot buffer */
int     *scilib_lapack_dinfo(void);              /* managed int for cuSolver info */
void    *scilib_lapack_scratch(size_t bytes);    /* cached device scratch matrix (getri identity) */

/* Data movement following SCILIB_OFFLOAD_MODE:
 *  S1: cudaMalloc + H2D copy, returns device pointer; scilib_lapack_out copies back and frees.
 *  S2: returns host pointer unchanged.
 *  S3: migrates pages to HBM if needed, returns host pointer. */
void *scilib_lapack_in(const void *h, size_t bytes, int copy_in);
void  scilib_lapack_out(void *h, void *d, size_t bytes, int copy_back);

#ifdef DBI
#define LAPACK_WRAP(pfx, name) my##pfx##name
#else
#define LAPACK_WRAP(pfx, name) pfx##name##_
#endif
#define LAPACK_IDX(pfx, name) pfx##name
#define LAPACK_STR(x) #x
#define LAPACK_XSTR(x) LAPACK_STR(x)

#endif
