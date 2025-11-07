/**
 * Utility functions for reference kernels
 */

#ifndef CPUFORGE_UTILS_H
#define CPUFORGE_UTILS_H

#include <math.h>
#include <stddef.h>

// Common activation functions
static inline float relu(float x) {
    return x > 0.0f ? x : 0.0f;
}

static inline float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static inline float tanh_approx(float x) {
    return tanhf(x);
}

// Min/max utilities
static inline float fmaxf_custom(float a, float b) {
    return a > b ? a : b;
}

static inline float fminf_custom(float a, float b) {
    return a < b ? a : b;
}

// Vector operations
static inline void vector_add(float* a, float* b, float* c, int n) {
    for (int i = 0; i < n; i++) {
        c[i] = a[i] + b[i];
    }
}

static inline void vector_mul(float* a, float* b, float* c, int n) {
    for (int i = 0; i < n; i++) {
        c[i] = a[i] * b[i];
    }
}

static inline float vector_dot(float* a, float* b, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        sum += a[i] * b[i];
    }
    return sum;
}

#endif // CPUFORGE_UTILS_H
