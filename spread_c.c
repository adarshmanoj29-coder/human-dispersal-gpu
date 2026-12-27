
#include <stdlib.h>
#include <string.h>
#include <xmmintrin.h>

/* The same as spread_cuda, on the CPU. Used to check the GPU version. */
int spread_c(const float *start, const float *move, const float *grow,
             float *arrival, int n, int steps, float a, float g, float dt)
{
    size_t bytes = (size_t)n * n * sizeof(float);
    float *cur = malloc(bytes), *next = malloc(bytes);
    memcpy(cur, start, bytes);
    memcpy(next, start, bytes);
    unsigned int before = _mm_getcsr();
    #pragma omp parallel
    _mm_setcsr(before | 0x8040);            /* numbers below 1e-38 count as zero */

    for (int s = 1; s <= steps; s++) {
        float now = s * dt;
        #pragma omp parallel for
        for (int y = 1; y < n - 1; y++)
            #pragma omp simd                /* several squares at once per core */
            for (int x = 1; x < n - 1; x++) {
                int i = y * n + x;
                float c = cur[i];
                float spread = move[i - n] * (cur[i - n] - c) + move[i + n] * (cur[i + n] - c)
                             + move[i - 1] * (cur[i - 1] - c) + move[i + 1] * (cur[i + 1] - c);
                float v = c + move[i] * a * spread + grow[i] * g * c * (1.0f - c);
                next[i] = v;
                arrival[i] = (arrival[i] < 0.0f && v >= 0.5f) ? now : arrival[i];
            }
        float *t = cur; cur = next; next = t;
    }
    #pragma omp parallel
    _mm_setcsr(before);
    free(cur); free(next);
    return 0;
}
