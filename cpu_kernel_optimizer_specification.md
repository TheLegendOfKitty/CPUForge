# CPUForge: LLM-Driven CPU Kernel Optimization Framework
## Specification Document v1.0

---

## 1. Executive Summary

CPUForge is a training-free, multi-agent framework for automatically generating and optimizing CPU compute kernels (GEMM, GEMV, convolution, etc.) using Large Language Models. Inspired by CudaForge's hardware-aware optimization approach, this framework adapts the methodology for x86-64 architectures with SIMD extensions, using performance profiling feedback to guide iterative kernel refinement.

**Core Philosophy**: Mimic expert CPU optimization workflows through LLM agents that generate code, analyze performance bottlenecks via hardware counters, and iteratively improve implementations while maintaining strict functional correctness.

---

## 2. System Architecture

### 2.1 High-Level Design

```
┌─────────────────────────────────────────────────────────────┐
│                     CPUForge Framework                      │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌──────────┐         ┌──────────┐        ┌─────────────┐ │
│  │  Coder   │◄────────┤  Judge   │◄───────┤  Profiler   │ │
│  │  Agent   │         │  Agent   │        │   Engine    │ │
│  └────┬─────┘         └────▲─────┘        └──────▲──────┘ │
│       │                    │                      │        │
│       │ Kernel             │ Feedback             │ Metrics│
│       │                    │                      │        │
│       v                    │                      │        │
│  ┌────────────────────────────────────────────────┴──────┐ │
│  │          Execution & Validation Engine               │ │
│  │  ┌──────────┐  ┌──────────┐  ┌───────────────────┐  │ │
│  │  │Compiler  │  │Validator │  │Performance Harness│  │ │
│  │  └──────────┘  └──────────┘  └───────────────────┘  │ │
│  └────────────────────────────────────────────────────────┘ │
│                                                             │
└─────────────────────────────────────────────────────────────┘
                              │
                              v
                    ┌──────────────────┐
                    │  Reference Impl  │
                    │  (Ground Truth)  │
                    └──────────────────┘
```

### 2.2 Agent Roles

#### Coder Agent
- **Purpose**: Generate and refine CPU kernel implementations
- **Input**: 
  - Task specification (kernel type, dimensions, data types)
  - Reference implementation (for correctness validation)
  - Judge feedback (corrections or optimizations)
  - Previous kernel candidate (for iterations > 1)
- **Output**: Complete, compilable C/C++ kernel code
- **Memory**: Lightweight (only current round context + task spec)

#### Judge Agent  
- **Purpose**: Analyze kernels and provide actionable feedback
- **Modes**:
  - **Correction Mode**: Diagnose compilation/runtime/correctness errors
  - **Optimization Mode**: Identify performance bottlenecks and suggest improvements
- **Input**:
  - Task specification
  - Current kernel code
  - Profiling metrics (optimization mode)
  - Error messages (correction mode)
  - CPU microarchitecture specifications
- **Output**: Structured JSON feedback with bottleneck analysis and concrete suggestions

---

## 3. Input Specification

### 3.1 Task Definition Format

```json
{
  "task_id": "gemm_001",
  "kernel_type": "GEMM",
  "description": "Matrix multiplication C = A * B",
  "reference_implementation": "<reference_code>",
  
  "interface": {
    "function_name": "kernel_gemm",
    "parameters": [
      {"name": "A", "type": "float*", "shape": ["M", "K"], "layout": "row_major"},
      {"name": "B", "type": "float*", "shape": ["K", "N"], "layout": "row_major"},
      {"name": "C", "type": "float*", "shape": ["M", "N"], "layout": "row_major"},
      {"name": "M", "type": "int"},
      {"name": "K", "type": "int"},
      {"name": "N", "type": "int"}
    ],
    "return_type": "void"
  },
  
  "constraints": {
    "data_types": ["float", "double"],
    "target_arch": "x86-64",
    "simd_extensions": ["AVX2", "AVX-512"],
    "threading": "single_threaded",
    "external_libraries": "none",
    "correctness_tolerance": 1e-5
  },
  
  "test_cases": [
    {"M": 64, "K": 64, "N": 64},
    {"M": 128, "K": 128, "N": 128},
    {"M": 256, "K": 256, "N": 256},
    {"M": 512, "K": 512, "N": 512},
    {"M": 1024, "K": 1024, "N": 1024}
  ]
}
```

### 3.2 Reference Implementation Requirements

- Must be functionally correct (ground truth)
- Can be naive implementation (no optimization required)
- Should compile with standard C/C++ compiler (gcc/clang)
- Must match interface specification exactly

---

## 4. Profiling Strategy

### 4.1 Profiling Engine: Linux `perf` + PAPI

**Rationale**: 
- `perf` provides comprehensive hardware counter access on Linux
- PAPI (Performance API) offers portable interface to hardware counters
- Both are zero-overhead when not profiling, minimal overhead during profiling
- No external library dependencies in generated code

### 4.2 Performance Counter Categories

#### 4.2.1 Core Execution Metrics
```
- cycles                           # Total CPU cycles
- instructions                     # Instructions retired
- IPC (instructions/cycle)         # Computed metric
- cpu_clk_unhalted.thread          # Thread active cycles
```

#### 4.2.2 Memory Hierarchy
```
- L1-dcache-loads                  # L1 data cache loads
- L1-dcache-load-misses            # L1 data cache load misses
- L1-dcache-stores                 # L1 data cache stores
- L1-icache-load-misses            # L1 instruction cache misses
- LLC-loads                        # Last level cache loads
- LLC-load-misses                  # LLC load misses
- LLC-stores                       # LLC stores
- LLC-store-misses                 # LLC store misses
- mem_load_retired.l1_miss         # L1 miss loads retired
- mem_load_retired.l2_miss         # L2 miss loads retired
- mem_load_retired.l3_miss         # L3 miss loads retired
```

#### 4.2.3 SIMD/Vector Utilization
```
- fp_arith_inst_retired.scalar_single      # Scalar FP single ops
- fp_arith_inst_retired.scalar_double      # Scalar FP double ops
- fp_arith_inst_retired.128b_packed_single # 128-bit packed single
- fp_arith_inst_retired.128b_packed_double # 128-bit packed double
- fp_arith_inst_retired.256b_packed_single # 256-bit packed single (AVX)
- fp_arith_inst_retired.256b_packed_double # 256-bit packed double (AVX)
- fp_arith_inst_retired.512b_packed_single # 512-bit packed single (AVX-512)
- fp_arith_inst_retired.512b_packed_double # 512-bit packed double (AVX-512)
```

#### 4.2.4 Branch Prediction & Pipeline
```
- branches                         # Branch instructions
- branch-misses                    # Mispredicted branches
- stalled-cycles-frontend          # Frontend stall cycles
- stalled-cycles-backend           # Backend stall cycles
- resource_stalls.any              # Resource stall cycles
```

#### 4.2.5 Memory Bandwidth & Latency
```
- offcore_response.demand_data_rd.l3_miss.any_response  # DRAM reads
- offcore_response.demand_rfo.l3_miss.any_response      # DRAM writes
- mem_inst_retired.all_loads       # All load instructions
- mem_inst_retired.all_stores      # All store instructions
```

#### 4.2.6 TLB Efficiency
```
- dTLB-loads                       # Data TLB loads
- dTLB-load-misses                 # Data TLB load misses
- dTLB-stores                      # Data TLB stores
- dTLB-store-misses                # Data TLB store misses
- iTLB-loads                       # Instruction TLB loads
- iTLB-load-misses                 # Instruction TLB load misses
```

### 4.3 Derived Metrics

```python
# Computed from raw counters
metrics = {
    "ipc": instructions / cycles,
    "l1_hit_rate": 1 - (l1_misses / l1_accesses),
    "l2_hit_rate": 1 - (l2_misses / l2_accesses),
    "l3_hit_rate": 1 - (l3_misses / l3_accesses),
    "branch_miss_rate": branch_misses / branches,
    "simd_utilization": vector_ops / (vector_ops + scalar_ops),
    "memory_boundedness": memory_stalls / total_cycles,
    "frontend_bound": frontend_stalls / total_cycles,
    "backend_bound": backend_stalls / total_cycles,
    "effective_bandwidth_gb_s": (bytes_read + bytes_written) / time_seconds / 1e9,
    "arithmetic_intensity": flops / bytes_accessed
}
```

### 4.4 Metric Selection Strategy

Instead of overwhelming the Judge with all metrics, use a tiered approach:

**Offline Phase** (one-time per kernel type):
1. Profile 20-30 kernels with wide performance variance
2. Compute Pearson correlation between each metric and execution time
3. Select top-24 metrics with highest |correlation| and consistency across test sizes
4. Store as "critical metric set" for this kernel type

**Online Phase** (during optimization):
1. Collect full critical metric set (24 metrics)
2. Judge selects 3-4 most relevant for current bottleneck
3. Focus optimization on those specific metrics

---

## 5. Workflow Specification

### 5.1 Overall Optimization Loop

```
Input: Task specification, reference implementation
Output: Optimized kernel with best performance among correct candidates

Initialize:
  max_rounds = 10
  candidates = []
  
For round = 1 to max_rounds:
  
  # Code Generation
  if round == 1:
    kernel = Coder.generate_initial(task_spec, reference_impl)
  else:
    kernel = Coder.refine(task_spec, previous_kernel, judge_feedback)
  
  # Compilation Check
  compile_result = Compiler.compile(kernel)
  if compile_result.failed:
    feedback = Judge.correct(kernel, compile_result.errors, "compilation")
    continue
  
  # Correctness Validation
  validation_result = Validator.test(kernel, reference_impl, test_cases)
  if validation_result.failed:
    feedback = Judge.correct(kernel, validation_result.errors, "correctness")
    continue
  
  # Performance Profiling
  profile = Profiler.profile(kernel, test_cases)
  candidates.append((kernel, profile.avg_speedup))
  
  # Performance Analysis
  if round < max_rounds:
    feedback = Judge.optimize(kernel, profile, cpu_specs, task_spec)
  
Return: best_kernel from candidates (highest speedup)
```

### 5.2 Coder Agent Workflow

#### Round 1: Initial Generation
```
Prompt Template:
---
You are a CPU kernel optimization expert. Generate an optimized C/C++ implementation 
for the following task:

TASK: {task_description}

REFERENCE IMPLEMENTATION:
{reference_code}

INTERFACE SPECIFICATION:
{interface_spec}

CONSTRAINTS:
- Target: x86-64 with {simd_extensions}
- Single-threaded execution
- No external libraries
- Must match reference implementation functionality exactly
- Data types: {data_types}

OPTIMIZATION TECHNIQUES TO CONSIDER:
- Loop tiling/blocking for cache locality
- SIMD vectorization (intrinsics)
- Loop unrolling
- Data layout optimization
- Register blocking
- Prefetching hints
- Minimize memory access

OUTPUT REQUIREMENTS:
- Complete, self-contained C/C++ code
- Include necessary intrinsic headers (<immintrin.h>, etc.)
- No external dependencies
- Comment key optimization techniques used

Generate the optimized kernel:
---
```

#### Round 2+: Refinement
```
Prompt Template (Correction Mode):
---
The previous kernel failed {error_type}.

PREVIOUS KERNEL:
{previous_code}

ERROR:
{error_message}

JUDGE ANALYSIS:
{judge_feedback}

Fix the issue and generate a corrected kernel. Maintain all previous optimizations 
that were working.
---

Prompt Template (Optimization Mode):
---
The previous kernel is functionally correct but has performance bottlenecks.

PREVIOUS KERNEL:
{previous_code}

PERFORMANCE: {speedup}x vs reference

JUDGE ANALYSIS:
{judge_feedback}

Apply the suggested optimization and generate an improved kernel. Maintain 
correctness while addressing the identified bottleneck.
---
```

### 5.3 Judge Agent Workflow

#### Correction Mode
```
Prompt Template:
---
You are a CPU performance expert debugging a kernel implementation.

TASK: {task_description}

REFERENCE IMPLEMENTATION:
{reference_code}

CANDIDATE KERNEL:
{candidate_code}

ERROR TYPE: {error_type}
ERROR DETAILS:
{error_details}

Identify the root cause and provide a minimal fix. Output JSON:

{
  "root_cause": "<concise diagnosis, max 30 words>",
  "impact": "<why this breaks correctness, max 25 words>",
  "fix_suggestion": "<specific fix instruction, max 30 words>"
}
---
```

#### Optimization Mode
```
Prompt Template:
---
You are a CPU performance expert analyzing kernel bottlenecks.

TARGET CPU:
- Architecture: {cpu_model}
- Microarchitecture: {microarch}
- L1 cache: {l1_size} (per core)
- L2 cache: {l2_size} (per core)  
- L3 cache: {l3_size} (shared)
- SIMD: {simd_capabilities}
- Memory bandwidth: {peak_bandwidth} GB/s

TASK: {task_description}

CURRENT KERNEL:
{kernel_code}

PERFORMANCE: {speedup}x vs reference

PROFILING METRICS:
{critical_metrics_json}

ANALYSIS INSTRUCTIONS:
1. Identify the PRIMARY bottleneck using 3-4 most relevant metrics
2. Classify bottleneck: memory-bound, compute-bound, cache-bound, 
   frontend-bound, SIMD under-utilization, or other
3. Propose ONE specific optimization addressing this bottleneck
4. Explain expected impact

Output JSON:
{
  "bottleneck_type": "<category>",
  "key_metrics": ["<metric1>", "<metric2>", "<metric3>"],
  "diagnosis": "<bottleneck explanation with metric values, max 35 words>",
  "optimization": "<specific technique to apply, max 30 words>",
  "implementation_hint": "<concrete code-level guidance, max 35 words>",
  "expected_improvement": "<what should improve and why, max 25 words>"
}
---
```

---

## 6. Compilation & Validation

### 6.1 Compilation Strategy

```bash
# Compilation flags (progressive capability detection)
BASE_FLAGS="-O3 -march=native -ffast-math"

# Try in order of preference:
1. gcc/clang with AVX-512: -mavx512f -mavx512dq
2. gcc/clang with AVX2: -mavx2 -mfma
3. gcc/clang with AVX: -mavx
4. Fallback to SSE4.2: -msse4.2

# Compile command
{compiler} {flags} -shared -fPIC -o kernel.so kernel.c -std=c11
```

### 6.2 Correctness Validation

```python
def validate_correctness(kernel_func, reference_func, test_cases, tolerance=1e-5):
    """
    Test kernel against reference implementation
    """
    for test in test_cases:
        # Generate random input with fixed seed
        inputs = generate_inputs(test, seed=42)
        
        # Run reference
        ref_output = reference_func(*inputs)
        
        # Run kernel  
        kernel_output = kernel_func(*inputs)
        
        # Compare with tolerance
        if not np.allclose(ref_output, kernel_output, atol=tolerance, rtol=tolerance):
            return ValidationResult(
                passed=False,
                failed_test=test,
                max_error=np.max(np.abs(ref_output - kernel_output)),
                ref_output=ref_output[:10],  # Sample for debugging
                kernel_output=kernel_output[:10]
            )
    
    return ValidationResult(passed=True)
```

---

## 7. Performance Evaluation

### 7.1 Multi-threaded Benchmarking

**Design Principle**: Generate single-threaded kernels, but benchmark with parallel execution to maximize throughput.

```python
def benchmark_kernel(kernel_func, test_case, num_threads=None):
    """
    Run kernel on all CPU cores simultaneously for aggregate throughput
    """
    if num_threads is None:
        num_threads = os.cpu_count()
    
    # Warmup
    for _ in range(10):
        kernel_func(*generate_inputs(test_case))
    
    # Measure with threading
    def worker():
        inputs = generate_inputs(test_case)
        start = time.perf_counter()
        kernel_func(*inputs)
        return time.perf_counter() - start
    
    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        futures = [executor.submit(worker) for _ in range(num_threads)]
        times = [f.result() for f in futures]
    
    return {
        "avg_time": np.mean(times),
        "min_time": np.min(times),
        "max_time": np.max(times),
        "std_time": np.std(times),
        "throughput": num_threads / np.sum(times)  # ops/sec
    }
```

### 7.2 Profiling Execution

```python
def profile_with_perf(kernel_binary, test_case, events):
    """
    Profile using Linux perf with specified hardware events
    """
    # Build perf command
    event_str = ",".join(events)
    cmd = [
        "perf", "stat",
        "-e", event_str,
        "-o", "perf_output.txt",
        "--", kernel_binary, *test_case_args(test_case)
    ]
    
    # Run with perf
    subprocess.run(cmd, check=True)
    
    # Parse results
    return parse_perf_output("perf_output.txt")
```

### 7.3 Speedup Calculation

```python
def compute_speedup(kernel_time, reference_time):
    """
    Speedup relative to reference implementation
    """
    return reference_time / kernel_time

def aggregate_performance(test_results):
    """
    Aggregate performance across test cases
    """
    return {
        "geometric_mean_speedup": gmean([r.speedup for r in test_results]),
        "arithmetic_mean_speedup": mean([r.speedup for r in test_results]),
        "median_speedup": median([r.speedup for r in test_results]),
        "min_speedup": min([r.speedup for r in test_results]),
        "max_speedup": max([r.speedup for r in test_results])
    }
```

---

## 8. Code Generation Constraints

### 8.1 Allowed Optimizations

**Memory Access Patterns**:
- Loop tiling/blocking (cache blocking)
- Array padding for alignment
- Data layout transformations (AoS ↔ SoA)
- Prefetch hints (`__builtin_prefetch`)
- Alignment directives (`__attribute__((aligned(64)))`)

**Vectorization**:
- Intel intrinsics (SSE, AVX, AVX-512)
  - `<immintrin.h>` for Intel intrinsics
  - `<x86intrin.h>` for x86-specific intrinsics
- Explicit SIMD using `__m256`, `__m512`, etc.
- Horizontal operations where beneficial

**Loop Optimizations**:
- Loop unrolling (manual or `#pragma unroll`)
- Loop fusion/fission
- Loop reordering
- Loop interchange

**Register Optimizations**:
- Register blocking
- Scalar replacement
- Accumulator variables

**Compiler Hints**:
- `__builtin_expect` for branch prediction
- `__restrict` for pointer aliasing
- `const` for read-only data
- `inline` for small functions

### 8.2 Forbidden Techniques

**Strictly Prohibited**:
- External libraries (BLAS, MKL, etc.)
- Multi-threading (pthreads, OpenMP)
- Assembly code (inline or separate)
- Changing algorithm complexity (O(n³) → O(n²⁷) is forbidden)
- Approximations that violate tolerance
- Undefined behavior

### 8.3 Code Quality Requirements

```c
// Example compliant kernel structure

#include <immintrin.h>
#include <stddef.h>

// Function must match exact signature from specification
void kernel_gemm(float* A, float* B, float* C, int M, int K, int N) {
    // Clear, documented optimization strategy
    const int TILE_M = 64;  // Cache blocking parameter
    const int TILE_K = 256;
    const int TILE_N = 64;
    
    // Outer tiling for L3 cache
    for (int i = 0; i < M; i += TILE_M) {
        for (int j = 0; j < N; j += TILE_N) {
            for (int k = 0; k < K; k += TILE_K) {
                // Inner kernel with SIMD
                // ... (optimized implementation)
            }
        }
    }
}
```

---

## 9. LLM Integration

### 9.1 API Configuration

```python
# OpenAI-compatible API setup
llm_config = {
    "coder": {
        "model": "gpt-4",  # or compatible endpoint
        "temperature": 0.2,
        "max_tokens": 4096,
        "top_p": 0.95,
    },
    "judge": {
        "model": "gpt-4",
        "temperature": 0.1,  # Lower for consistent analysis
        "max_tokens": 2048,
        "top_p": 0.9,
        "response_format": {"type": "json_object"}  # Force JSON output
    }
}
```

### 9.2 Rate Limiting & Retry Strategy

```python
retry_config = {
    "max_retries": 3,
    "backoff_factor": 2,  # Exponential backoff
    "initial_delay": 1,  # seconds
    "timeout": 60,  # per request
}
```

### 9.3 Cost Estimation

```python
# Rough cost estimates per kernel optimization (10 rounds)
# Based on typical token counts

coder_tokens_per_round = 3000  # Prompt + completion
judge_tokens_per_round = 2000
total_rounds = 10

estimated_cost = (
    (coder_tokens_per_round * total_rounds * price_per_1k_tokens_gpt4) / 1000 +
    (judge_tokens_per_round * total_rounds * price_per_1k_tokens_gpt4) / 1000
)

# Typical: $0.50 - $1.50 per kernel optimization
```

---

## 10. Output Specification

### 10.1 Per-Kernel Results

```json
{
  "task_id": "gemm_001",
  "status": "success",
  
  "optimization_summary": {
    "total_rounds": 8,
    "correction_rounds": 2,
    "optimization_rounds": 6,
    "final_correctness": true
  },
  
  "performance": {
    "reference_time_ms": 45.2,
    "optimized_time_ms": 3.1,
    "speedup": 14.58,
    "geometric_mean_speedup": 12.34,
    "min_speedup": 8.2,
    "max_speedup": 18.7
  },
  
  "profiling_summary": {
    "ipc_reference": 0.85,
    "ipc_optimized": 2.34,
    "l1_hit_rate": 0.98,
    "l3_hit_rate": 0.92,
    "simd_utilization": 0.87,
    "bottleneck_progression": [
      "memory-bound",
      "cache-bound",
      "compute-bound (balanced)"
    ]
  },
  
  "final_kernel": "<code>",
  "kernel_history": [...],
  
  "api_cost": 0.87,
  "wall_time_minutes": 12.3
}
```

### 10.2 Aggregate Report

```json
{
  "benchmark_name": "cpu_kernels_v1",
  "total_tasks": 50,
  
  "correctness": {
    "passed": 48,
    "failed": 2,
    "success_rate": 0.96
  },
  
  "performance": {
    "geometric_mean_speedup": 8.3,
    "median_speedup": 9.1,
    "speedup_distribution": {
      "1x-2x": 5,
      "2x-5x": 12,
      "5x-10x": 18,
      "10x+": 13
    }
  },
  
  "efficiency": {
    "avg_rounds_per_kernel": 7.2,
    "avg_api_cost": 0.65,
    "avg_wall_time_minutes": 9.8,
    "total_wall_time_hours": 8.2
  },
  
  "common_optimizations": {
    "cache_blocking": 45,
    "simd_vectorization": 48,
    "loop_unrolling": 38,
    "register_blocking": 31,
    "data_prefetching": 22
  }
}
```

---

## 11. Implementation Phases

### Phase 1: Core Infrastructure (Weeks 1-2)
- Task specification parser
- Compilation engine
- Correctness validator
- Basic profiling integration (perf stat)
- Reference implementation runner

### Phase 2: Agent Framework (Weeks 3-4)
- LLM API integration
- Coder agent implementation
- Judge agent implementation  
- Feedback loop orchestration
- Prompt templates

### Phase 3: Profiling Enhancement (Week 5)
- Comprehensive perf event collection
- PAPI integration (optional)
- Metric correlation analysis
- Critical metric selection algorithm
- Profiling result parser

### Phase 4: Optimization & Evaluation (Week 6-7)
- Multi-threaded benchmarking harness
- Statistical analysis tools
- Visualization dashboard
- Extensive testing on kernel suite (GEMM, GEMV, Conv2D, etc.)
- Performance tuning

### Phase 5: Robustness & Documentation (Week 8)
- Error handling and recovery
- Edge case testing
- API documentation
- User guide
- Example kernels and case studies

---

## 12. Success Criteria

### Functional Requirements
✓ Generate functionally correct kernels (>95% success rate)
✓ Achieve measurable speedups (geometric mean >3x)
✓ Support multiple kernel types (GEMM, GEMV, Conv2D, elementwise)
✓ Handle various data types (float, double)
✓ Work across SIMD capabilities (SSE4, AVX, AVX2, AVX-512)

### Performance Requirements
✓ Cost-efficient (<$1 per kernel)
✓ Time-efficient (<15 minutes wall time per kernel)
✓ Competitive with hand-optimized kernels (within 2x of expert code)

### Robustness Requirements
✓ Handle compilation failures gracefully
✓ Recover from correctness errors
✓ Avoid getting stuck in local minima
✓ Produce interpretable optimization reports

---

## 13. Extensions & Future Work

### Possible Enhancements
1. **Auto-tuning**: Search over tiling parameters
2. **Multi-objective optimization**: Balance speedup vs code size
3. **Architecture adaptation**: AMD Zen, ARM NEON support
4. **Kernel fusion**: Combine multiple operations
5. **Mixed precision**: FP16/BF16 kernel variants
6. **Ensemble methods**: Multiple LLMs, voting on optimizations
7. **Learned metric selection**: Train lightweight model to predict critical metrics
8. **Interactive mode**: Human-in-the-loop for difficult kernels

---

## 14. Risk Mitigation

### Technical Risks

**Risk**: LLM generates non-compiling code repeatedly
- Mitigation: Coder agent has few-shot examples of correct syntax
- Mitigation: Judge provides detailed compilation error analysis
- Mitigation: Limit correction rounds, fallback to reference if stuck

**Risk**: Optimized kernel is slower than reference
- Mitigation: Always keep reference as baseline candidate
- Mitigation: Return best-of-N across all rounds

**Risk**: Performance metrics don't guide optimization effectively
- Mitigation: Offline metric selection phase
- Mitigation: Judge focuses on 3-4 most relevant metrics per round

**Risk**: Kernel passes validation but has numerical instability
- Mitigation: Test on wider range of inputs
- Mitigation: Include edge cases (zeros, infinities, denormals)

### Operational Risks

**Risk**: High API costs
- Mitigation: Cost cap per kernel
- Mitigation: Use cheaper models for initial rounds
- Mitigation: Cache common patterns

**Risk**: Long wall times
- Mitigation: Parallelize independent tasks
- Mitigation: Time limits per round
- Mitigation: Early stopping if no improvement

---

## Appendix A: Example Kernel Types

### A.1 Matrix Multiplication (GEMM)
```
C = α * A * B + β * C
Variants: ATB, ABT, ATBT, different data types
```

### A.2 Matrix-Vector Multiplication (GEMV)
```
y = α * A * x + β * y  
Variants: ATV, row-major vs column-major
```

### A.3 Convolution (Conv2D)
```
Output[N,C_out,H_out,W_out] = Conv(Input[N,C_in,H,W], Kernel[C_out,C_in,K_h,K_w])
Variants: stride, padding, dilation
```

### A.4 Element-wise Operations
```
ReLU, GELU, Sigmoid, Add, Mul, etc.
```

### A.5 Reductions
```
Sum, Max, Mean, Variance, etc.
Along specific dimensions
```

---

## Appendix B: CPU Microarchitecture Details

Target CPUs should provide:
- Intel Skylake or newer (Ice Lake, Sapphire Rapids)
- AMD Zen 2 or newer
- ARM Cortex-A76 or newer (future work)

Required capabilities detection at runtime:
```c
#include <cpuid.h>

bool has_avx512() {
    unsigned int eax, ebx, ecx, edx;
    if (__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
        return (ecx & bit_AVX) && (ebx & bit_AVX512F);
    }
    return false;
}
```

---

## Appendix C: Profiling Event Selection Methodology

### Step 1: Representative Kernel Sampling
For each kernel type (GEMM, GEMV, etc.):
1. Generate 30 diverse implementations with varying performance
2. Include naive, moderately optimized, and highly optimized versions
3. Ensure wide speedup distribution (1x to 20x+)

### Step 2: Comprehensive Profiling
- Run all 80+ available perf events on all 30 kernels
- Test on multiple problem sizes (small, medium, large)
- Record raw counts and normalized rates

### Step 3: Correlation Analysis
```python
for metric in all_metrics:
    # Compute Pearson correlation with execution time
    corr = pearsonr(metric_values, execution_times)
    
    # Keep if |corr| > threshold and consistent across sizes
    if abs(corr) > 0.6 and std(corr_across_sizes) < 0.15:
        critical_metrics.add(metric)
```

### Step 4: Redundancy Elimination
- Remove highly correlated metrics (>0.95 correlation)
- Prefer metrics that are:
  - Available across CPU generations
  - Low overhead to collect
  - Interpretable by LLM

Target: 24 metrics per kernel type

---

**End of Specification**

Version: 1.0  
Date: 2025-11-06  
Inspired by: CudaForge (Zhang et al., 2025)
