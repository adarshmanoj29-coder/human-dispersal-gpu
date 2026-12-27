
#include <cuda_runtime.h>
#include <stdio.h>

#define CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(e)); return 1; } } while (0)

/* One square, one step. Also notes the first time the square is half full. */
__global__ void spread_kernel(const float *cur, float *next, const float *move,
                              const float *grow, float *arrival,
                              int n, float a, float g, float now)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < 1 || y < 1 || x >= n - 1 || y >= n - 1) return;

    int i = y * n + x;
    float c = cur[i];
    float spread = move[i - n] * (cur[i - n] - c) + move[i + n] * (cur[i + n] - c)
                 + move[i - 1] * (cur[i - 1] - c) + move[i + 1] * (cur[i + 1] - c);
    float v = c + move[i] * a * spread + grow[i] * g * c * (1.0f - c);
    next[i] = v;
    if (arrival[i] < 0.0f && v >= 0.5f) arrival[i] = now;
}

extern "C" int spread_cuda(const float *start, const float *move, const float *grow,
                           float *arrival, int n, int steps, float a, float g, float dt)
{
    size_t bytes = (size_t)n * n * sizeof(float);
    float *cur, *next, *mv, *gr, *arr;
    CHECK(cudaMalloc(&cur, bytes));  CHECK(cudaMalloc(&next, bytes));
    CHECK(cudaMalloc(&mv, bytes));   CHECK(cudaMalloc(&gr, bytes));
    CHECK(cudaMalloc(&arr, bytes));
    CHECK(cudaMemcpy(cur, start, bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(next, start, bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(mv, move, bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(gr, grow, bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(arr, arrival, bytes, cudaMemcpyHostToDevice));

    dim3 block(16, 16), grid((n + 15) / 16, (n + 15) / 16);
    for (int s = 1; s <= steps; s++) {
        spread_kernel<<<grid, block>>>(cur, next, mv, gr, arr, n, a, g, s * dt);
        float *t = cur; cur = next; next = t;
    }
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(arrival, arr, bytes, cudaMemcpyDeviceToHost));

    cudaFree(cur); cudaFree(next); cudaFree(mv); cudaFree(gr); cudaFree(arr);
    return 0;
}
