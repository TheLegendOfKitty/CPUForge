/**
 * Naive reference implementation of single-precision GEMM
 * C = A * B
 *
 * This is a simple, correct implementation with no optimizations.
 * Used as ground truth for correctness validation.
 */

#include <stddef.h>

void kernel_gemm(float* A, float* B, float* C, int M, int K, int N) {
    // Zero initialize output matrix
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            C[i * N + j] = 0.0f;
        }
    }

    // Triple loop matrix multiplication
    // C[i,j] = sum_k(A[i,k] * B[k,j])
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            for (int k = 0; k < K; k++) {
                C[i * N + j] += A[i * K + k] * B[k * N + j];
            }
        }
    }
}
