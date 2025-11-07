"""
Computes derived performance metrics from raw hardware counters.

This module takes raw counter data and computes higher-level metrics
like IPC, cache hit rates, SIMD utilization, etc.
"""

import logging
import numpy as np
from typing import List, Optional

from cpuforge.core.types import (
    RawCounters,
    DerivedMetrics,
    ProfileResult,
    AggregatedProfile,
    TestCase,
    KernelType
)

logger = logging.getLogger(__name__)


class MetricAnalyzer:
    """
    Computes derived metrics from raw performance counters.
    """

    @staticmethod
    def safe_div(a: float, b: float, default: float = 0.0) -> float:
        """
        Safe division that returns default on division by zero.

        Args:
            a: Numerator
            b: Denominator
            default: Value to return if b is zero

        Returns:
            a / b or default if b is zero
        """
        return a / b if b != 0 else default

    @staticmethod
    def compute_derived_metrics(
        raw: RawCounters,
        test_case: TestCase,
        kernel_type: KernelType
    ) -> DerivedMetrics:
        """
        Compute all derived metrics from raw counters.

        Args:
            raw: Raw performance counters
            test_case: Test case with parameters
            kernel_type: Type of kernel (for FLOP calculation)

        Returns:
            DerivedMetrics instance
        """
        # Core execution metrics
        ipc = MetricAnalyzer.safe_div(raw.instructions, raw.cycles)

        # Cache hit rates
        l1_hit_rate = 1.0 - MetricAnalyzer.safe_div(
            raw.l1_dcache_load_misses,
            raw.l1_dcache_loads
        )
        l3_hit_rate = 1.0 - MetricAnalyzer.safe_div(
            raw.llc_load_misses,
            raw.llc_loads
        )

        # L2 hit rate (requires inferring from L1 misses and L3 loads)
        # Approximate: L2 hit rate = 1 - (L3_loads / L1_misses)
        l2_hit_rate = None  # Not directly measurable without L2-specific counters

        # Branch prediction
        branch_miss_rate = MetricAnalyzer.safe_div(
            raw.branch_misses,
            raw.branches
        )

        # Pipeline bounds
        frontend_bound = MetricAnalyzer.safe_div(
            raw.stalled_cycles_frontend,
            raw.cycles
        )
        backend_bound = MetricAnalyzer.safe_div(
            raw.stalled_cycles_backend,
            raw.cycles
        )

        # Memory boundedness (backend stalls / cycles)
        memory_boundedness = backend_bound  # Approximation

        # TLB
        dtlb_miss_rate = MetricAnalyzer.safe_div(
            raw.dtlb_load_misses,
            raw.dtlb_loads
        )

        # SIMD utilization
        simd_utilization = MetricAnalyzer._compute_simd_utilization(raw)

        # Bandwidth and arithmetic intensity
        effective_bandwidth_gb_s, arithmetic_intensity = MetricAnalyzer._compute_bandwidth_metrics(
            raw, test_case, kernel_type
        )

        return DerivedMetrics(
            ipc=ipc,
            l1_hit_rate=l1_hit_rate,
            l2_hit_rate=l2_hit_rate,
            l3_hit_rate=l3_hit_rate,
            branch_miss_rate=branch_miss_rate,
            simd_utilization=simd_utilization,
            memory_boundedness=memory_boundedness,
            frontend_bound=frontend_bound,
            backend_bound=backend_bound,
            effective_bandwidth_gb_s=effective_bandwidth_gb_s,
            arithmetic_intensity=arithmetic_intensity,
            dtlb_miss_rate=dtlb_miss_rate
        )

    @staticmethod
    def _compute_simd_utilization(raw: RawCounters) -> Optional[float]:
        """
        Compute SIMD utilization from SIMD-specific counters.

        SIMD utilization = vector_ops / (vector_ops + scalar_ops)

        Args:
            raw: Raw counters

        Returns:
            SIMD utilization ratio or None if counters unavailable
        """
        # Extract SIMD counters from other_counters
        scalar_single = raw.other_counters.get('fp_arith_inst_retired.scalar_single', 0)
        scalar_double = raw.other_counters.get('fp_arith_inst_retired.scalar_double', 0)

        vec_128_single = raw.other_counters.get('fp_arith_inst_retired.128b_packed_single', 0)
        vec_128_double = raw.other_counters.get('fp_arith_inst_retired.128b_packed_double', 0)
        vec_256_single = raw.other_counters.get('fp_arith_inst_retired.256b_packed_single', 0)
        vec_256_double = raw.other_counters.get('fp_arith_inst_retired.256b_packed_double', 0)
        vec_512_single = raw.other_counters.get('fp_arith_inst_retired.512b_packed_single', 0)
        vec_512_double = raw.other_counters.get('fp_arith_inst_retired.512b_packed_double', 0)

        scalar_ops = scalar_single + scalar_double
        vector_ops = (vec_128_single + vec_128_double +
                      vec_256_single + vec_256_double +
                      vec_512_single + vec_512_double)

        total_fp_ops = scalar_ops + vector_ops

        if total_fp_ops == 0:
            # No FP operations detected, counters may not be available
            return None

        return MetricAnalyzer.safe_div(vector_ops, total_fp_ops)

    @staticmethod
    def _compute_bandwidth_metrics(
        raw: RawCounters,
        test_case: TestCase,
        kernel_type: KernelType
    ) -> tuple[float, float]:
        """
        Compute memory bandwidth and arithmetic intensity.

        Args:
            raw: Raw counters
            test_case: Test case with parameters
            kernel_type: Kernel type

        Returns:
            Tuple of (effective_bandwidth_gb_s, arithmetic_intensity)
        """
        time_s = raw.execution_time_seconds
        params = test_case.params

        # Determine bytes accessed based on kernel type
        bytes_per_element = 4  # Assume float32 by default

        if kernel_type == KernelType.GEMM:
            # GEMM: C = A * B
            M = params.get('M', 0)
            K = params.get('K', 0)
            N = params.get('N', 0)

            bytes_read = bytes_per_element * (M * K + K * N)  # A + B
            bytes_written = bytes_per_element * M * N  # C
            bytes_total = bytes_read + bytes_written

            # FLOPs for GEMM: 2 * M * N * K
            flops = 2 * M * N * K

        elif kernel_type == KernelType.GEMV:
            # GEMV: y = A * x
            M = params.get('M', 0)
            N = params.get('N', 0)

            bytes_read = bytes_per_element * (M * N + N)  # A + x
            bytes_written = bytes_per_element * M  # y
            bytes_total = bytes_read + bytes_written

            # FLOPs for GEMV: 2 * M * N
            flops = 2 * M * N

        else:
            # Unknown kernel type
            bytes_total = 0
            flops = 0

        # Effective bandwidth (GB/s)
        effective_bandwidth_gb_s = MetricAnalyzer.safe_div(
            bytes_total,
            time_s * 1e9
        )

        # Arithmetic intensity (FLOPs/byte)
        arithmetic_intensity = MetricAnalyzer.safe_div(flops, bytes_total)

        return effective_bandwidth_gb_s, arithmetic_intensity

    @staticmethod
    def aggregate_profiles(profiles: List[ProfileResult]) -> AggregatedProfile:
        """
        Aggregate multiple ProfileResults into summary statistics.

        Computes:
        - Geometric mean for execution time
        - Arithmetic mean for derived metrics

        Args:
            profiles: List of ProfileResult instances

        Returns:
            AggregatedProfile with aggregated statistics
        """
        if not profiles:
            raise ValueError("Cannot aggregate empty profile list")

        # Extract execution times
        times = [p.raw_counters.execution_time_seconds for p in profiles]

        # Geometric mean for time
        geometric_mean_time = float(np.exp(np.mean(np.log(times))))

        # Arithmetic mean for time
        avg_time = float(np.mean(times))

        # Arithmetic mean for all derived metrics
        metric_fields = DerivedMetrics.__dataclass_fields__.keys()
        avg_metric_values = {}

        for field in metric_fields:
            values = []
            for p in profiles:
                value = getattr(p.derived_metrics, field)
                if value is not None:
                    values.append(value)

            if values:
                avg_metric_values[field] = float(np.mean(values))
            else:
                avg_metric_values[field] = None

        avg_derived_metrics = DerivedMetrics(**avg_metric_values)

        return AggregatedProfile(
            profiles=profiles,
            avg_execution_time=avg_time,
            geometric_mean_time=geometric_mean_time,
            avg_derived_metrics=avg_derived_metrics
        )
