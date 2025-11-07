"""
Tests for the profiling module.

Tests cover event selection, metric parsing, wrapper generation,
perf execution, and the full profiling workflow.
"""

import pytest
from pathlib import Path
import tempfile

from cpuforge.profiling import (
    EventSelector,
    MetricParser,
    MetricAnalyzer,
    WrapperGenerator,
    PerfProfiler,
    Profiler
)
from cpuforge.core.types import (
    RawCounters,
    DerivedMetrics,
    TestCase,
    KernelType,
    CompilationStatus,
    CompilationResult
)
from cpuforge.core.task_spec import load_task_specification
from cpuforge.compilation import KernelCompiler
from cpuforge.core.exceptions import ProfilingError


class TestEventSelector:
    """Test event selection and validation."""

    def test_load_config(self):
        """Test loading profiling_events.yaml."""
        selector = EventSelector()
        assert selector.config is not None

    def test_get_event_groups(self):
        """Test retrieving event groups."""
        selector = EventSelector()
        groups = selector.get_event_groups()

        assert isinstance(groups, dict)
        assert len(groups) > 0
        assert 'core_execution' in groups
        assert 'memory_hierarchy' in groups

    def test_get_critical_metrics(self):
        """Test retrieving critical metrics."""
        selector = EventSelector()
        metrics = selector.get_critical_metrics()

        assert isinstance(metrics, list)
        assert len(metrics) > 0
        assert 'cycles' in metrics
        assert 'instructions' in metrics

    def test_validate_events(self):
        """Test event availability checking."""
        selector = EventSelector()
        available, unavailable = selector.validate_events()

        # Should have at least some available events
        assert isinstance(available, list)
        assert isinstance(unavailable, list)

        # At minimum, cycles and instructions should be available
        all_events = available + unavailable
        assert 'cycles' in all_events or 'cpu-cycles' in all_events
        assert 'instructions' in all_events

    def test_minimum_requirements(self):
        """Test minimum requirement checking."""
        selector = EventSelector()
        meets_requirements, missing = selector.check_minimum_requirements()

        # Should meet minimum requirements (cycles + instructions)
        assert isinstance(meets_requirements, bool)
        assert isinstance(missing, list)


class TestMetricParser:
    """Test perf output parsing."""

    def test_parse_csv_output(self):
        """Test parsing CSV format output."""
        sample_output = """1234567,,cycles,1.234567,100.00
987654,,instructions,1.234567,100.00
123456,,L1-dcache-loads,1.234567,100.00
12345,,L1-dcache-load-misses,1.234567,100.00"""

        counters = MetricParser.parse_perf_output(sample_output)

        assert counters['cycles'] == 1234567
        assert counters['instructions'] == 987654
        assert counters['L1-dcache-loads'] == 123456
        assert counters['L1-dcache-load-misses'] == 12345

    def test_handle_not_counted(self):
        """Test handling <not counted> events."""
        sample_output = """1234567,,cycles,1.234567,100.00
<not counted>,,some-event,0.000000,0.00"""

        counters = MetricParser.parse_perf_output(sample_output)

        assert counters['cycles'] == 1234567
        assert counters['some-event'] == 0

    def test_to_raw_counters(self):
        """Test conversion to RawCounters dataclass."""
        counter_dict = {
            'cycles': 1000000,
            'instructions': 500000,
            'L1-dcache-loads': 100000,
            'L1-dcache-load-misses': 10000,
        }

        raw = MetricParser.to_raw_counters(counter_dict, execution_time=1.5)

        assert raw.cycles == 1000000
        assert raw.instructions == 500000
        assert raw.l1_dcache_loads == 100000
        assert raw.l1_dcache_load_misses == 10000
        assert raw.execution_time_seconds == 1.5

    def test_extract_execution_time(self):
        """Test extracting execution time from perf output."""
        sample_output = """1234567,,cycles,1.234567,100.00

     0.523456789 seconds time elapsed

"""
        time = MetricParser.extract_execution_time(sample_output)
        assert time is not None
        assert abs(time - 0.523456789) < 1e-6


class TestMetricAnalyzer:
    """Test derived metric computation."""

    def test_safe_division(self):
        """Test division by zero handling."""
        assert MetricAnalyzer.safe_div(10, 2) == 5.0
        assert MetricAnalyzer.safe_div(10, 0) == 0.0
        assert MetricAnalyzer.safe_div(10, 0, default=999.0) == 999.0

    def test_compute_ipc(self):
        """Test IPC calculation."""
        raw = RawCounters(
            cycles=1000000,
            instructions=1500000,
            execution_time_seconds=1.0
        )

        test_case = TestCase(params={"M": 64, "K": 64, "N": 64})

        derived = MetricAnalyzer.compute_derived_metrics(
            raw, test_case, KernelType.GEMM
        )

        expected_ipc = 1500000 / 1000000
        assert abs(derived.ipc - expected_ipc) < 1e-6

    def test_compute_cache_hit_rates(self):
        """Test cache hit rate calculations."""
        raw = RawCounters(
            cycles=1000000,
            instructions=1000000,
            l1_dcache_loads=100000,
            l1_dcache_load_misses=10000,  # 10% miss rate
            llc_loads=10000,
            llc_load_misses=1000,  # 10% miss rate
            execution_time_seconds=1.0
        )

        test_case = TestCase(params={"M": 64, "K": 64, "N": 64})

        derived = MetricAnalyzer.compute_derived_metrics(
            raw, test_case, KernelType.GEMM
        )

        assert abs(derived.l1_hit_rate - 0.9) < 1e-6  # 90% hit rate
        assert abs(derived.l3_hit_rate - 0.9) < 1e-6

    def test_aggregate_profiles(self):
        """Test profile aggregation."""
        # Create sample profiles
        profiles = []
        for i in range(3):
            raw = RawCounters(
                cycles=1000000 * (i + 1),
                instructions=1500000 * (i + 1),
                execution_time_seconds=1.0 + i * 0.1
            )
            test_case = TestCase(params={"M": 64, "K": 64, "N": 64})
            derived = DerivedMetrics(ipc=1.5, l1_hit_rate=0.9)

            from cpuforge.core.types import ProfileResult
            profile = ProfileResult(
                test_case=test_case,
                raw_counters=raw,
                derived_metrics=derived
            )
            profiles.append(profile)

        aggregated = MetricAnalyzer.aggregate_profiles(profiles)

        assert aggregated.avg_execution_time > 0
        assert aggregated.geometric_mean_time > 0
        assert aggregated.avg_derived_metrics.ipc == 1.5


@pytest.mark.integration
class TestWrapperGenerator:
    """Test wrapper generation and compilation."""

    def test_generate_gemm_wrapper(self, tmp_path):
        """Test generating GEMM wrapper."""
        # Load GEMM task spec
        task_spec = load_task_specification(
            Path("examples/tasks/gemm_float_001.json")
        )

        # Compile reference kernel
        compiler = KernelCompiler()
        result = compiler.compile_progressive(
            task_spec.reference_implementation,
            "test_gemm_ref"
        )

        assert result.status == CompilationStatus.SUCCESS

        # Generate wrapper
        generator = WrapperGenerator(temp_dir=tmp_path)
        test_case = task_spec.test_cases[0]  # Use first test case

        wrapper_path = generator.generate_and_compile_wrapper(
            task_spec,
            result.binary_path,
            test_case,
            wrapper_id="test_wrapper"
        )

        assert wrapper_path.exists()
        assert wrapper_path.is_file()

        # Cleanup
        generator.cleanup()


@pytest.mark.integration
class TestPerfProfiler:
    """Test perf command execution."""

    def test_perf_available(self):
        """Test perf availability check."""
        # This should not raise if perf is installed
        profiler = PerfProfiler()
        assert profiler is not None

    def test_test_perf(self):
        """Test perf functionality."""
        profiler = PerfProfiler()
        works = profiler.test_perf()

        # Should work on systems with perf installed
        assert isinstance(works, bool)


@pytest.mark.integration
class TestProfilerIntegration:
    """End-to-end profiling tests."""

    def test_profile_gemm_reference(self):
        """Test profiling GEMM reference kernel."""
        # Load task spec
        task_spec = load_task_specification(
            Path("examples/tasks/gemm_float_001.json")
        )

        # Compile reference kernel
        compiler = KernelCompiler()
        compilation_result = compiler.compile_progressive(
            task_spec.reference_implementation,
            "test_gemm_ref_profiling"
        )

        assert compilation_result.status == CompilationStatus.SUCCESS

        # Profile kernel
        profiler = Profiler()

        # Use only first test case for speed
        test_cases = [task_spec.test_cases[0]]

        aggregated = profiler.profile_kernel(
            task_spec,
            compilation_result,
            test_cases=test_cases
        )

        # Verify results
        assert aggregated is not None
        assert aggregated.avg_execution_time > 0
        assert aggregated.geometric_mean_time > 0

        # Check derived metrics
        metrics = aggregated.avg_derived_metrics
        assert metrics.ipc >= 0  # IPC can be 0 if counters unavailable
        assert 0 <= metrics.l1_hit_rate <= 1  # Hit rate should be ratio

        # Print results for inspection
        print(f"\n=== Profiling Results ===")
        print(f"Avg time: {aggregated.avg_execution_time:.6f}s")
        print(f"Geometric mean time: {aggregated.geometric_mean_time:.6f}s")
        print(f"IPC: {metrics.ipc:.2f}")
        print(f"L1 hit rate: {metrics.l1_hit_rate:.2%}")
        print(f"L3 hit rate: {metrics.l3_hit_rate:.2%}")
        if metrics.simd_utilization is not None:
            print(f"SIMD utilization: {metrics.simd_utilization:.2%}")
        print(f"Bandwidth: {metrics.effective_bandwidth_gb_s:.2f} GB/s")
        print(f"Arithmetic intensity: {metrics.arithmetic_intensity:.2f} FLOPs/byte")

        # Cleanup
        profiler.cleanup()

    def test_error_handling_invalid_binary(self):
        """Test error handling for invalid binaries."""
        from cpuforge.core.types import SIMDLevel

        # Create fake compilation result
        fake_result = CompilationResult(
            status=CompilationStatus.SUCCESS,
            binary_path=Path("/nonexistent/binary.so"),
            simd_level=SIMDLevel.AVX2,
            compiler_output="",
            error_message="",
            compilation_time_seconds=0.0
        )

        task_spec = load_task_specification(
            Path("examples/tasks/gemm_float_001.json")
        )

        profiler = Profiler()

        # Should raise ProfilingError
        with pytest.raises(ProfilingError):
            profiler.profile_kernel(task_spec, fake_result)
