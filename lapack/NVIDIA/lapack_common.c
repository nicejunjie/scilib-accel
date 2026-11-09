#include "mylapack.h"

static cusolverDnParams_t params = NULL;
cusolverDnParams_t scilib_lapack_params(void) {
    if (!params) {
        CUSOLVER_CHECK(cusolverDnCreateParams(&params));
        /* SCILIB_GETRF_ALG selects cuSolver's getrf algorithm (0 default, 1, 2); diagnostic knob */
        const char *e = getenv("SCILIB_GETRF_ALG");
        if (e && atoi(e) > 0)
            CUSOLVER_CHECK(cusolverDnSetAdvOptions(params, CUSOLVERDN_GETRF, (cusolverAlgMode_t)atoi(e)));
    }
    return params;
}

static void *dws = NULL; static size_t dws_sz = 0;
void *scilib_lapack_devws(size_t bytes) {
    if (bytes == 0) return NULL;
    if (bytes > dws_sz) {
        if (dws) CUDA_CHECK(cudaFree(dws));
        CUDA_CHECK(cudaMalloc(&dws, bytes));
        dws_sz = bytes;
    }
    return dws;
}

static void *hws = NULL; static size_t hws_sz = 0;
void *scilib_lapack_hostws(size_t bytes) {
    if (bytes == 0) return NULL;
    if (bytes > hws_sz) {
        free(hws);
        hws = malloc(bytes);
        hws_sz = bytes;
    }
    return hws;
}

static int64_t *ipiv64 = NULL; static int64_t ipiv64_n = 0;
int64_t *scilib_lapack_ipiv64(int64_t n) {
    if (n > ipiv64_n) {
        if (ipiv64) CUDA_CHECK(cudaFree(ipiv64));
        CUDA_CHECK(cudaMallocManaged((void **)&ipiv64, (size_t)n * sizeof(int64_t), cudaMemAttachGlobal));
        ipiv64_n = n;
    }
    return ipiv64;
}

static int *dinfo = NULL;
int *scilib_lapack_dinfo(void) {
    if (!dinfo) CUDA_CHECK(cudaMallocManaged((void **)&dinfo, sizeof(int), cudaMemAttachGlobal));
    return dinfo;
}

static void *scratch = NULL; static size_t scratch_sz = 0;
void *scilib_lapack_scratch(size_t bytes) {
    if (bytes > scratch_sz) {
        if (scratch) CUDA_CHECK(cudaFree(scratch));
        CUDA_CHECK(cudaMalloc(&scratch, bytes));
        scratch_sz = bytes;
    }
    return scratch;
}

void *scilib_lapack_in(const void *h, size_t bytes, int copy_in) {
    if (scilib_offload_mode == 1) {
        void *d;
        CUDA_CHECK(cudaMalloc(&d, bytes));
        if (copy_in) CUDA_CHECK(cudaMemcpy(d, h, bytes, cudaMemcpyHostToDevice));
        return d;
    }
    if (scilib_offload_mode == 3) {
        if (which_numa((void *)h, bytes) == 0) move_numa((void *)h, bytes, scilib_hbm_numa);
    }
    return (void *)h;
}

void scilib_lapack_out(void *h, void *d, size_t bytes, int copy_back) {
    if (scilib_offload_mode == 1) {
        if (copy_back) CUDA_CHECK(cudaMemcpy(h, d, bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(d));
    }
}
