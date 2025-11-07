/**
 * Naive reference implementation of single-precision GEMV
 * y = A * x
 *
 * This is a simple, correct implementation with no optimizations.
 * Used as ground truth for correctness validation.
 */

#include <stddef.h>

void kernel_gemv(float* A, float* x, float* y, int M, int N) {
    // Zero initialize output vector
    for (int i = 0; i < M; i++) {
        y[i] = 0.0f;
    }

    // Matrix-vector multiplication
    // y[i] = sum_j(A[i,j] * x[j])
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            y[i] += A[i * N + j] * x[j];
        }
    }
}
