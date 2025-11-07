"""
High-level profiling orchestrator.

This module provides the main Profiler class that coordinates all profiling
components: event selection, wrapper generation, perf execution, and analysis.
"""

import logging
from pathlib import Path
from typing import Optional, List
import tempfile
import time

from cpuforge.core.types import (
    TaskSpecification,
    CompilationResult,
    CompilationStatus,
    ProfileResult,
    AggregatedProfile,
    TestCase
)
from cpuforge.core.exceptions import ProfilingError

from .event_selector import EventSelector
from .wrapper_generator import WrapperGenerator
from .perf_profiler import PerfProfiler
from .metric_parser import MetricParser
from .metric_analyzer import MetricAnalyzer

logger = logging.getLogger(__name__)


class Profiler:
    """
    High-level profiler that orchestrates the complete profiling workflow.

    Workflow:
    1. Validate compilation succeeded
    2. Select events for profiling
    3. For each test case:
       a. Generate C wrapper
       b. Compile wrapper
       c. Run multi-pass profiling with perf
       d. Parse raw counters
       e. Compute derived metrics
    4. Aggregate results
    """

    def __init__(
        self,
        config_path: Optional[Path] = None,
        num_runs: int = 3,
        timeout: int = 60,
        temp_dir: Optional[Path] = None
    ):
        """
        Initialize profiler.

        Args:
            config_path: Path to profiling_events.yaml (uses default if None)
            num_runs: Number of runs for perf averaging
            timeout: Timeout for perf commands in seconds
            temp_dir: Directory for temporary files (created if None)
        """
        self.event_selector = EventSelector(config_path)
        self.perf_profiler = PerfProfiler(timeout=timeout, num_runs=num_runs)
        self.metric_parser = MetricParser()
        self.metric_analyzer = MetricAnalyzer()

        if temp_dir is None:
            self.temp_dir = Path(tempfile.mkdtemp(prefix="cpuforge_profiling_"))
        else:
            self.temp_dir = Path(temp_dir)
            self.temp_dir.mkdir(parents=True, exist_ok=True)

        self.wrapper_generator = WrapperGenerator(temp_dir=self.temp_dir)

        # Validate minimum requirements
        meets_requirements, missing = self.event_selector.check_minimum_requirements()
        if not meets_requirements:
            logger.warning(
                f"Missing required events: {missing}. "
                "Profiling may have limited functionality."
            )

    def profile_kernel(
        self,
        task_spec: TaskSpecification,
        compilation_result: CompilationResult,
        test_cases: Optional[List[TestCase]] = None
    ) -> AggregatedProfile:
        """
        Profile kernel across test cases.

        Args:
            task_spec: Task specification
            compilation_result: Compilation result with binary path
            test_cases: Test cases to profile (uses task_spec test cases if None)

        Returns:
            AggregatedProfile with profiling results

        Raises:
            ProfilingError: If profiling fails
        """
        # Validate compilation succeeded
        if compilation_result.status != CompilationStatus.SUCCESS:
            raise ProfilingError(
                f"Cannot profile failed compilation: {compilation_result.status}"
            )

        if compilation_result.binary_path is None:
            raise ProfilingError("Compilation result missing binary path")

        # Use task spec test cases if not provided
        if test_cases is None:
            test_cases = task_spec.test_cases

        if not test_cases:
            raise ProfilingError("No test cases provided for profiling")

        # Get validated event groups (graceful degradation)
        event_groups = self.event_selector.get_validated_event_groups()

        if not event_groups:
            raise ProfilingError("No available event groups for profiling")

        logger.info(
            f"Profiling kernel with {len(test_cases)} test cases "
            f"and {len(event_groups)} event groups"
        )

        # Profile each test case
        profiles = []
        for i, test_case in enumerate(test_cases):
            logger.info(f"Profiling test case {i+1}/{len(test_cases)}: {test_case}")

            try:
                profile = self._profile_single_test_case(
                    task_spec,
                    compilation_result.binary_path,
                    event_groups,
                    test_case,
                    wrapper_id=f"wrapper_test_{i}"
                )
                profiles.append(profile)

            except ProfilingError as e:
                logger.error(f"Failed to profile test case {test_case}: {e}")
                # Continue with other test cases or re-raise?
                # For now, re-raise to fail fast
                raise

        # Aggregate results
        aggregated = self.metric_analyzer.aggregate_profiles(profiles)

        logger.info(
            f"Profiling complete. Avg time: {aggregated.avg_execution_time:.6f}s, "
            f"IPC: {aggregated.avg_derived_metrics.ipc:.2f}"
        )

        return aggregated

    def _profile_single_test_case(
        self,
        task_spec: TaskSpecification,
        kernel_binary_path: Path,
        event_groups: dict,
        test_case: TestCase,
        wrapper_id: str
    ) -> ProfileResult:
        """
        Profile kernel on a single test case.

        Args:
            task_spec: Task specification
            kernel_binary_path: Path to kernel .so
            event_groups: Dict of event groups
            test_case: Test case to profile
            wrapper_id: Unique wrapper identifier

        Returns:
            ProfileResult for this test case
        """
        # 1. Generate and compile wrapper
        logger.debug(f"Generating wrapper for {test_case}")
        wrapper_exe_path = self.wrapper_generator.generate_and_compile_wrapper(
            task_spec,
            kernel_binary_path,
            test_case,
            wrapper_id=wrapper_id
        )

        # 2. Run multi-pass profiling
        logger.debug(f"Running multi-pass profiling on {wrapper_exe_path}")
        start_time = time.time()

        group_results = self.perf_profiler.profile_multipass(
            wrapper_exe_path,
            event_groups,
            args=None  # Wrapper has no arguments
        )

        end_time = time.time()
        execution_time = end_time - start_time

        # 3. Parse raw counters
        logger.debug("Parsing performance counters")
        merged_counters = self.metric_parser.merge_multipass_results(group_results)

        # Extract execution time from perf output if available
        perf_time = None
        for output in group_results.values():
            perf_time = self.metric_parser.extract_execution_time(output)
            if perf_time is not None:
                break

        # Use perf-reported time if available, otherwise use wall time
        if perf_time is not None:
            execution_time = perf_time
            logger.debug(f"Using perf-reported time: {execution_time:.6f}s")
        else:
            logger.debug(f"Using wall time: {execution_time:.6f}s")

        raw_counters = self.metric_parser.to_raw_counters(
            merged_counters,
            execution_time
        )

        # 4. Compute derived metrics
        logger.debug("Computing derived metrics")
        derived_metrics = self.metric_analyzer.compute_derived_metrics(
            raw_counters,
            test_case,
            task_spec.kernel_type
        )

        return ProfileResult(
            test_case=test_case,
            execution_time_seconds=execution_time,
            raw_counters=raw_counters,
            derived_metrics=derived_metrics
        )

    def cleanup(self):
        """Clean up temporary files."""
        self.wrapper_generator.cleanup()
        logger.debug("Profiler cleanup complete")
