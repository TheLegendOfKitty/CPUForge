"""
CPUForge profiling module - Hardware performance counter analysis.

This module provides tools for profiling CPU kernels using Linux perf,
parsing performance counter data, and computing derived metrics.
"""

from .profiler import Profiler
from .event_selector import EventSelector
from .perf_profiler import PerfProfiler
from .metric_parser import MetricParser
from .metric_analyzer import MetricAnalyzer
from .wrapper_generator import WrapperGenerator

__all__ = [
    'Profiler',
    'EventSelector',
    'PerfProfiler',
    'MetricParser',
    'MetricAnalyzer',
    'WrapperGenerator',
]


def profile_kernel(task_spec, compilation_result):
    """
    Convenience function for profiling a kernel.

    Args:
        task_spec: TaskSpecification instance
        compilation_result: CompilationResult instance

    Returns:
        AggregatedProfile with profiling results
    """
    profiler = Profiler()
    return profiler.profile_kernel(task_spec, compilation_result)
