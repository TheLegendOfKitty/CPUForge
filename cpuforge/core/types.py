"""
Core data structures and types for CPUForge framework.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple, Literal
from enum import Enum
from pathlib import Path


# ============================================================================
# Enumerations
# ============================================================================

class KernelType(str, Enum):
    """Supported kernel types."""
    GEMM = "GEMM"
    GEMV = "GEMV"
    CONV2D = "CONV2D"
    ELEMENTWISE = "ELEMENTWISE"
    REDUCTION = "REDUCTION"


class DataType(str, Enum):
    """Supported data types."""
    FLOAT = "float"
    DOUBLE = "double"
    INT32 = "int32_t"
    INT64 = "int64_t"


class SIMDLevel(str, Enum):
    """SIMD instruction set levels."""
    AVX512 = "AVX-512"
    AVX2 = "AVX2"
    AVX = "AVX"
    SSE42 = "SSE4.2"
    NONE = "none"


class CompilationStatus(str, Enum):
    """Compilation status."""
    SUCCESS = "success"
    FAILED = "failed"
    PENDING = "pending"


class ValidationStatus(str, Enum):
    """Validation status."""
    PASSED = "passed"
    FAILED = "failed"
    PENDING = "pending"


class RoundStatus(str, Enum):
    """Optimization round status."""
    PENDING = "pending"
    GENERATING = "generating"
    COMPILING = "compiling"
    VALIDATING = "validating"
    PROFILING = "profiling"
    ANALYZING = "analyzing"
    COMPLETED = "completed"
    FAILED = "failed"


class BottleneckType(str, Enum):
    """Performance bottleneck categories."""
    MEMORY_BOUND = "memory-bound"
    COMPUTE_BOUND = "compute-bound"
    CACHE_BOUND = "cache-bound"
    FRONTEND_BOUND = "frontend-bound"
    BACKEND_BOUND = "backend-bound"
    SIMD_UNDERUTILIZATION = "simd-underutilization"
    BRANCH_MISPREDICT = "branch-mispredict"
    TLB_MISS = "tlb-miss"
    OTHER = "other"


# ============================================================================
# Task Specification Types
# ============================================================================

@dataclass
class Parameter:
    """Function parameter specification."""
    name: str
    type: str
    shape: Optional[List[str]] = None
    layout: Optional[str] = None  # "row_major", "column_major"


@dataclass
class InterfaceSpec:
    """Function interface specification."""
    function_name: str
    parameters: List[Parameter]
    return_type: str


@dataclass
class Constraints:
    """Optimization constraints."""
    data_types: List[str]
    target_arch: str
    simd_extensions: List[str]
    threading: str  # "single_threaded", "multi_threaded"
    external_libraries: str  # "none", "allowed"
    correctness_tolerance: float


@dataclass
class TestCase:
    """Test case specification."""
    params: Dict[str, int]  # e.g., {"M": 64, "K": 64, "N": 64}

    def __str__(self) -> str:
        return "_".join(f"{k}{v}" for k, v in sorted(self.params.items()))


@dataclass
class TaskSpecification:
    """Complete task specification."""
    task_id: str
    kernel_type: KernelType
    description: str
    reference_implementation: str
    interface: InterfaceSpec
    constraints: Constraints
    test_cases: List[TestCase]


# ============================================================================
# CPU and Hardware Types
# ============================================================================

@dataclass
class CPUFeatures:
    """CPU feature detection results."""
    vendor: str
    model: str
    microarchitecture: Optional[str]
    cores: int
    threads: int
    has_sse42: bool
    has_avx: bool
    has_avx2: bool
    has_avx512f: bool
    has_avx512dq: bool
    has_fma: bool
    max_simd_level: SIMDLevel


@dataclass
class CacheInfo:
    """CPU cache hierarchy information."""
    l1d_size_kb: int
    l1i_size_kb: int
    l2_size_kb: int
    l3_size_kb: int
    cache_line_size: int


@dataclass
class CPUInfo:
    """Complete CPU information."""
    features: CPUFeatures
    cache: CacheInfo
    peak_bandwidth_gb_s: float


# ============================================================================
# Compilation Types
# ============================================================================

@dataclass
class CompilationResult:
    """Result of kernel compilation."""
    status: CompilationStatus
    binary_path: Optional[Path] = None
    simd_level: Optional[SIMDLevel] = None
    compiler_output: str = ""
    error_message: str = ""
    compilation_time_seconds: float = 0.0


# ============================================================================
# Validation Types
# ============================================================================

@dataclass
class ValidationResult:
    """Result of correctness validation."""
    status: ValidationStatus
    passed: bool
    failed_test: Optional[TestCase] = None
    max_error: Optional[float] = None
    error_message: str = ""
    ref_sample: Optional[List[float]] = None
    kernel_sample: Optional[List[float]] = None


# ============================================================================
# Profiling Types
# ============================================================================

@dataclass
class RawCounters:
    """Raw hardware performance counters."""
    cycles: int = 0
    instructions: int = 0
    l1_dcache_loads: int = 0
    l1_dcache_load_misses: int = 0
    l1_dcache_stores: int = 0
    llc_loads: int = 0
    llc_load_misses: int = 0
    branches: int = 0
    branch_misses: int = 0
    stalled_cycles_frontend: int = 0
    stalled_cycles_backend: int = 0
    dtlb_loads: int = 0
    dtlb_load_misses: int = 0
    execution_time_seconds: float = 0.0
    # Add more as needed
    other_counters: Dict[str, int] = field(default_factory=dict)


@dataclass
class DerivedMetrics:
    """Derived performance metrics."""
    ipc: float = 0.0  # Instructions per cycle
    l1_hit_rate: float = 0.0
    l2_hit_rate: float = 0.0
    l3_hit_rate: float = 0.0
    branch_miss_rate: float = 0.0
    simd_utilization: float = 0.0
    memory_boundedness: float = 0.0
    frontend_bound: float = 0.0
    backend_bound: float = 0.0
    effective_bandwidth_gb_s: float = 0.0
    arithmetic_intensity: float = 0.0
    dtlb_miss_rate: float = 0.0


@dataclass
class ProfileResult:
    """Performance profiling result for single test case."""
    test_case: TestCase
    execution_time_seconds: float
    raw_counters: RawCounters
    derived_metrics: DerivedMetrics
    profiling_overhead: float = 0.0


@dataclass
class AggregatedProfile:
    """Aggregated profiling results across multiple test cases."""
    profiles: List[ProfileResult]
    avg_execution_time: float
    avg_derived_metrics: DerivedMetrics
    geometric_mean_time: float


# ============================================================================
# Benchmark Types
# ============================================================================

@dataclass
class BenchmarkResult:
    """Benchmark result for single test case."""
    test_case: TestCase
    avg_time_seconds: float
    min_time_seconds: float
    max_time_seconds: float
    std_time_seconds: float
    num_iterations: int
    throughput_ops_per_sec: float


@dataclass
class PerformanceComparison:
    """Performance comparison between kernel and reference."""
    kernel_time: float
    reference_time: float
    speedup: float
    test_case: TestCase


@dataclass
class AggregatePerformance:
    """Aggregate performance across test cases."""
    comparisons: List[PerformanceComparison]
    geometric_mean_speedup: float
    arithmetic_mean_speedup: float
    median_speedup: float
    min_speedup: float
    max_speedup: float


# ============================================================================
# Agent Types
# ============================================================================

@dataclass
class CorrectionFeedback:
    """Judge agent feedback in correction mode."""
    root_cause: str
    impact: str
    fix_suggestion: str


@dataclass
class OptimizationFeedback:
    """Judge agent feedback in optimization mode."""
    bottleneck_type: BottleneckType
    key_metrics: List[str]
    diagnosis: str
    optimization: str
    implementation_hint: str
    expected_improvement: str


@dataclass
class CoderResponse:
    """Coder agent response."""
    kernel_code: str
    round_number: int
    generation_time_seconds: float
    tokens_used: int
    cost_dollars: float


@dataclass
class JudgeResponse:
    """Judge agent response."""
    feedback: Optional[CorrectionFeedback | OptimizationFeedback]
    round_number: int
    analysis_time_seconds: float
    tokens_used: int
    cost_dollars: float


# ============================================================================
# Optimization Loop Types
# ============================================================================

@dataclass
class KernelCandidate:
    """A candidate kernel during optimization."""
    round_number: int
    kernel_code: str
    compilation_result: CompilationResult
    validation_result: Optional[ValidationResult]
    profile_result: Optional[AggregatedProfile]
    benchmark_result: Optional[AggregatePerformance]
    is_correct: bool
    coder_response: CoderResponse
    judge_response: Optional[JudgeResponse]


@dataclass
class RoundState:
    """State for a single optimization round."""
    round_number: int
    status: RoundStatus
    kernel_code: Optional[str] = None
    compilation_result: Optional[CompilationResult] = None
    validation_result: Optional[ValidationResult] = None
    profile_result: Optional[AggregatedProfile] = None
    benchmark_result: Optional[AggregatePerformance] = None
    feedback: Optional[CorrectionFeedback | OptimizationFeedback] = None
    error_message: str = ""
    start_time: Optional[float] = None
    end_time: Optional[float] = None


@dataclass
class OptimizationSummary:
    """Summary of optimization process."""
    total_rounds: int
    correction_rounds: int
    optimization_rounds: int
    failed_rounds: int
    final_correctness: bool
    total_tokens_used: int
    total_cost_dollars: float
    wall_time_minutes: float


@dataclass
class OptimizationResult:
    """Final result of kernel optimization."""
    task_id: str
    status: Literal["success", "failure"]
    optimization_summary: OptimizationSummary
    best_candidate: Optional[KernelCandidate]
    all_candidates: List[KernelCandidate]
    round_history: List[RoundState]
    reference_performance: AggregatePerformance
    best_performance: Optional[AggregatePerformance]
    profiling_summary: Optional[Dict[str, Any]]
    error_message: str = ""


# ============================================================================
# Configuration Types
# ============================================================================

@dataclass
class LLMConfig:
    """LLM API configuration."""
    api_endpoint: str
    api_key: str
    coder_model: str
    judge_model: str
    coder_temperature: float
    coder_max_tokens: int
    coder_top_p: float
    judge_temperature: float
    judge_max_tokens: int
    judge_top_p: float
    retry_max_attempts: int
    retry_backoff_factor: float
    retry_initial_delay: float
    timeout_seconds: int


@dataclass
class ProfilingConfig:
    """Profiling configuration."""
    event_groups: Dict[str, List[str]]
    critical_metrics: List[str]
    max_metrics_per_round: int
    correlation_threshold: float


@dataclass
class CompilerConfig:
    """Compiler configuration."""
    base_flags: List[str]
    simd_flags: Dict[str, List[str]]
    c_standard: str
    cpp_standard: str
    preferred_compiler: str  # "gcc", "clang"
