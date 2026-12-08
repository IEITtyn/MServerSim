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
#include <hip/hip_runtime.h>
#include <iostream>
#include <cstdint>

// 包含gem5的m5ops头文件（GPU版本）
#include "gem5/m5ops.h"

#define N 1024          // 向量长度
#define THREADS_PER_BLOCK 256

// GPU归约内核（树形归约）
__global__ void reduce_kernel(const float* __restrict__ input,
                              float* __restrict__ output,
                              int n) {
    __shared__ float sdata[THREADS_PER_BLOCK];
    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;

    // 加载全局数据到共享内存
    sdata[tid] = (i < n) ? input[i] : 0.0f;
    __syncthreads();

    // 树形归约
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // 每个block的部分和写入全局内存
    if (tid == 0) {
        output[blockIdx.x] = sdata[0];
    }
}

int main() {
    // 准备输入数据 (初始化全部为1.0)
    float *h_input = new float[N];
    for (int i = 0; i < N; i++) h_input[i] = 1.0f;

    float *d_input, *d_partial, *d_output;
    size_t bytes = N * sizeof(float);
    int numBlocks = (N + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
    size_t partialBytes = numBlocks * sizeof(float);

    hipMalloc(&d_input, bytes);
    hipMalloc(&d_partial, partialBytes);
    hipMalloc(&d_output, sizeof(float));  // 最终结果（由CPU完成归约）

    // 拷贝数据到设备
    hipMemcpy(d_input, h_input, bytes, hipMemcpyHostToDevice);

    // 记录开始标记（在GPU任务提交前）
    m5_work_begin(0, 0);

    // 发射归约内核
    hipLaunchKernelGGL(reduce_kernel, dim3(numBlocks), dim3(THREADS_PER_BLOCK), 0, 0,
                       d_input, d_partial, N);

    // 第二阶段归约：如果块数多于1，可以递归调用，此处简化为1个block
    if (numBlocks > 1) {
        // 再次启动一个块完成最终归约
        hipLaunchKernelGGL(reduce_kernel, dim3(1), dim3(THREADS_PER_BLOCK), 0, 0,
                           d_partial, d_output, numBlocks);
    } else {
        hipMemcpy(d_output, d_partial, sizeof(float), hipMemcpyDeviceToDevice);
    }

    // 等待所有内核完成
    hipDeviceSynchronize();
    m5_work_end(0, 0);

    // 拷贝结果回主机验证
    float result;
    hipMemcpy(&result, d_output, sizeof(float), hipMemcpyDeviceToHost);
    std::cout << "Sum = " << result << std::endl;

    // 清理
    hipFree(d_input); hipFree(d_partial); hipFree(d_output);
    delete[] h_input;
    return 0;
}