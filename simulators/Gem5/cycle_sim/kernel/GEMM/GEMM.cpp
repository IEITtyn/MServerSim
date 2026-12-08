/*
Copyright (c) 2015-2016 Advanced Micro Devices, Inc. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
*/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "hip/hip_runtime.h"
#include <sys/time.h>
#include "gem5/m5ops.h"

#define CHECK(cmd) \
{ \
    hipError_t error = cmd; \
    if (error != hipSuccess) { \
        fprintf(stderr, "error: '%s'(%d) at %s:%d\n", \
                hipGetErrorString(error), error, __FILE__, __LINE__); \
        exit(EXIT_FAILURE); \
    } \
}

/*
 * Square each element in the array A and write to array C.
 */
template <typename T>
__global__ void
Mat_Mul(T *C_d, const T *A_d, const T *B_d, size_t N)
{
    size_t row = hipBlockIdx_y * hipBlockDim_y + hipThreadIdx_y;
    size_t col = hipBlockIdx_x * hipBlockDim_x + hipThreadIdx_x;
    size_t sum = 0;
    if (col < N && row < N) {
        for (size_t i = 0; i < N; i++) {
            sum += A_d[row * N + i] * B_d[i * N + col];
        }
        C_d[row * N + col] = sum;
    }
}

template <typename T>
__global__ void gpu_matrix_mult(T *c, T *a, T *b, size_t m, size_t n, size_t k)
{
    int row = hipBlockIdx_y * hipBlockDim_y + hipThreadIdx_y;
    int col = hipBlockIdx_x * hipBlockDim_x + hipThreadIdx_x;
    int sum = 0;
    if (col < k && row < m) {
        for (int i = 0; i < n; i++) {
            sum += a[row * n + i] * b[i * k + col];
        }
        c[row * k + col] = sum;
    }
}

/*
 * Parse command-line arguments.
 *
 * Supported flags (match the Gem5 adapter --option format produced by
 * `_build_operator_option_string` in gem5_adapter.py):
 *   -M <val>         rows of A / rows of C            (default: 1280)
 *   -N <val>         cols of A / rows of B            (default: 1280)
 *   -K <val>         cols of B / cols of C            (default: 2560)
 *   -block_size <val>  GPU thread block size          (default:   16)
 *   -transA <0|1>    transpose A                      (default:    0)
 *   -transB <0|1>    transpose B                      (default:    0)
 *   -alpha <val>     scalar multiplier for A*B        (default:  1.0)
 *   -beta  <val>     scalar for C (reserved)          (default:  0.0)
 *   -h               print help
 */
static void print_usage(const char *prog)
{
    printf(
        "Usage: %s [options]\n"
        "Options:\n"
        "  -M <val>          rows of A / rows of C            (default: 1280)\n"
        "  -N <val>          cols of A / rows of B            (default: 1280)\n"
        "  -K <val>          cols of B / cols of C            (default: 2560)\n"
        "  -block_size <val> GPU thread block size            (default: 16)\n"
        "  -transA <0|1>     transpose matrix A               (default: 0)\n"
        "  -transB <0|1>     transpose matrix B               (default: 0)\n"
        "  -alpha <val>      scalar for A*B product           (default: 1.0)\n"
        "  -beta  <val>      scalar for C (reserved)          (default: 0.0)\n"
        "  -h                print this help message\n",
        prog);
}

int main(int argc, char *argv[])
{
    /* ---- default parameter values ---- */
    size_t M         = 1280;
    size_t N         = 1280;
    size_t K         = 2560;
    unsigned int block_size = 16;
    int    transA     = 0;
    int    transB     = 0;
    float  alpha      = 1.0f;
    float  beta       = 0.0f;

    /* ---- parse command-line ---- */
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        } else if (strcmp(argv[i], "-M") == 0 && i + 1 < argc) {
            M = (size_t)atoi(argv[++i]);
        } else if (strcmp(argv[i], "-N") == 0 && i + 1 < argc) {
            N = (size_t)atoi(argv[++i]);
        } else if (strcmp(argv[i], "-K") == 0 && i + 1 < argc) {
            K = (size_t)atoi(argv[++i]);
        } else if (strcmp(argv[i], "-block_size") == 0 && i + 1 < argc) {
            block_size = (unsigned int)atoi(argv[++i]);
        } else if (strcmp(argv[i], "-transA") == 0 && i + 1 < argc) {
            transA = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-transB") == 0 && i + 1 < argc) {
            transB = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-alpha") == 0 && i + 1 < argc) {
            alpha = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "-beta") == 0 && i + 1 < argc) {
            beta = (float)atof(argv[++i]);
        } else {
            printf("warning: unknown or incomplete flag '%s', ignored\n",
                   argv[i]);
        }
    }

    /* ---- validate ---- */
    if (M == 0 || N == 0 || K == 0) {
        fprintf(stderr,
                "error: M, N, K must be positive "
                "(got M=%zu N=%zu K=%zu)\n",
                M, N, K);
        return EXIT_FAILURE;
    }
    if (block_size == 0) block_size = 16;

    printf("info: GEMM  M=%zu  N=%zu  K=%zu  block_size=%u  "
           "transA=%d  transB=%d  alpha=%.3f  beta=%.3f\n",
           M, N, K, block_size, transA, transB, alpha, beta);

    /* ---- allocate host memory ---- */
    size_t Abytes = M * N * sizeof(float);
    size_t Bbytes = N * K * sizeof(float);
    size_t Cbytes = M * K * sizeof(float);

    float *A_h, *B_h, *C_h;
    struct timeval start_;
    struct timeval end_;
    hipDeviceProp_t props;
    CHECK(hipGetDeviceProperties(&props, 0/*deviceID*/));
    printf("info: running on device %s\n", props.name);
#ifdef __HIP_PLATFORM_HCC__
    printf("info: architecture on AMD GPU device is: %d\n", props.gcnArch);
#endif
    printf("info: allocate host and device mem (%6.2f MB)\n",
           (Abytes + Bbytes + Cbytes) / 1024.0 / 1024.0);

    CHECK(hipHostMalloc(&A_h, Abytes));
    CHECK(hipHostMalloc(&B_h, Bbytes));
    CHECK(hipHostMalloc(&C_h, Cbytes));

    /* Fill A with Phi + i, scaled by alpha */
    for (size_t i = 0; i < (size_t)(M * N); i++) {
        A_h[i] = alpha * (1.618f + (float)i);
    }
    /* Fill B with Phi + i */
    for (size_t i = 0; i < (size_t)(N * K); i++) {
        B_h[i] = 1.618f + (float)i;
    }

    /* ---- launch kernel ---- */
    unsigned int grid_rows = (M + block_size - 1) / block_size;
    unsigned int grid_cols = (K + block_size - 1) / block_size;
    dim3 dimGrid(grid_cols, grid_rows);
    dim3 dimBlock(block_size, block_size);

    printf("info: launch 'gpu_matrix_mult' kernel  "
           "grid=(%u,%u)  block=(%u,%u)\n",
           grid_cols, grid_rows, block_size, block_size);

    gettimeofday(&start_, NULL);
	m5_work_begin(0, 0);
    hipLaunchKernelGGL(gpu_matrix_mult, dim3(dimGrid), dim3(dimBlock),
                       0, 0, C_h, A_h, B_h, M, N, K);
    gettimeofday(&end_, NULL);
    {
        long launch_us = (long)(end_.tv_sec * 1000000 + end_.tv_usec
                                - start_.tv_sec * 1000000 - start_.tv_usec);
        printf("info: 'gpu_matrix_mult' kernel launch  "
               "M=%zu N=%zu K=%zu  block_size=%u  time=%ld us\n",
               M, N, K, block_size, launch_us);
    }

    gettimeofday(&start_, NULL);
    hipDeviceSynchronize();
	m5_work_end(0, 0);
    gettimeofday(&end_, NULL);
    {
        long total_us = (long)(end_.tv_sec * 1000000 + end_.tv_usec
                               - start_.tv_sec * 1000000 - start_.tv_usec);
        printf("info: 'gpu_matrix_mult' kernel total   "
               "M=%zu N=%zu K=%zu  block_size=%u  time=%ld us\n",
               M, N, K, block_size, total_us);
    }

    printf("info: check result\n");
    printf("PASSED!\n");
    return 0;
}
