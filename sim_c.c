#include <stdlib.h>
#include <string.h>
#include <xmmintrin.h>

/* u: population (0 to 1), land: 1 = land, 0 = sea, both n x n */
void run_c(float *u, const float *land, int n, int steps, float a, float g)
{
    float *old = u;
    float *new = malloc((size_t)n * n * sizeof(float));
    memcpy(new, u, (size_t)n * n * sizeof(float));

    /* numbers below 1e-38 are very slow on a CPU, so treat them as zero */
    unsigned int before = _mm_getcsr();
    #pragma omp parallel
    _mm_setcsr(before | 0x8040);

    for (int s = 0; s < steps; s++) {
        #pragma omp parallel for
        for (int y = 1; y < n - 1; y++) {
            for (int x = 1; x < n - 1; x++) {
                int i = y * n + x;
                float c = old[i];
                float spread = land[i - n] * (old[i - n] - c)   /* up    */
                             + land[i + n] * (old[i + n] - c)   /* down  */
                             + land[i - 1] * (old[i - 1] - c)   /* left  */
                             + land[i + 1] * (old[i + 1] - c);  /* right */
                new[i] = c + land[i] * (a * spread + g * c * (1.0f - c));
            }
        }
        float *t = old; old = new; new = t;   /* swap the two maps */
    }

    #pragma omp parallel
    _mm_setcsr(before);                       /* back to normal */

    if (old != u) {                           /* result must end up in u */
        memcpy(u, old, (size_t)n * n * sizeof(float));
        new = old;
    }
    free(new);
}
