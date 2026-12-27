#include <cuda_runtime.h>
#include <stdio.h>

#define CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(e)); return 1; } } while (0)

/* This runs once for every square of the map, on the GPU */
__global__ void step_kernel(const float *cur, float *next, const float *land,
                            int n, float a, float g)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < 1 || y < 1 || x >= n - 1 || y >= n - 1) return;   /* skip the edge */

    int i = y * n + x;
    float c = cur[i];
    float spread = land[i - n] * (cur[i - n] - c)
                 + land[i + n] * (cur[i + n] - c)
                 + land[i - 1] * (cur[i - 1] - c)
                 + land[i + 1] * (cur[i + 1] - c);
    next[i] = c + land[i] * (a * spread + g * c * (1.0f - c));
}

extern "C" int run_cuda(float *u, const float *land, int n, int steps, float a, float g)
{
    size_t bytes = (size_t)n * n * sizeof(float);
    float *cur, *next, *land_gpu;
    CHECK(cudaMalloc(&cur, bytes));
    CHECK(cudaMalloc(&next, bytes));
    CHECK(cudaMalloc(&land_gpu, bytes));

    /* copy the maps from normal memory to GPU memory */
    CHECK(cudaMemcpy(cur, u, bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(next, u, bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(land_gpu, land, bytes, cudaMemcpyHostToDevice));

    dim3 block(16, 16);                               /* 256 threads per block */
    dim3 grid((n + 15) / 16, (n + 15) / 16);          /* enough blocks for the map */

    for (int s = 0; s < steps; s++) {
        step_kernel<<<grid, block>>>(cur, next, land_gpu, n, a, g);
        float *t = cur; cur = next; next = t;         /* swap the two maps */
    }
    CHECK(cudaGetLastError());

    /* copy the result back (this also waits until the GPU is finished) */
    CHECK(cudaMemcpy(u, cur, bytes, cudaMemcpyDeviceToHost));

    cudaFree(cur); cudaFree(next); cudaFree(land_gpu);
    return 0;
}
