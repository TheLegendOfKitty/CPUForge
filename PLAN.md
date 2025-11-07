# CPUForge Implementation Plan & Checklist

## Overview
LLM-driven CPU kernel optimization framework with multi-agent architecture (Coder + Judge), hardware profiling, and iterative refinement.

---

## Phase 1: Core Infrastructure (Weeks 1-2) ✓ COMPLETED

### Project Setup
- [x] Create project directory structure ✓
- [x] Create `requirements.txt` with dependencies ✓
- [x] Create `setup.py` or `pyproject.toml` ✓
- [x] Create `.gitignore` ✓
- [x] Create `README.md` ✓

### Core Module (`cpuforge/core/`)
- [x] Create `cpuforge/__init__.py` ✓
- [x] Create `cpuforge/core/__init__.py` ✓
- [x] Implement `cpuforge/core/types.py` - Data structures (Task, TestCase, ValidationResult, etc.) ✓
- [x] Implement `cpuforge/core/exceptions.py` - Custom exceptions ✓
- [x] Implement `cpuforge/core/task_spec.py` - Task specification parser & validator ✓

### Compilation Module (`cpuforge/compilation/`)
- [x] Create `cpuforge/compilation/__init__.py` ✓
- [x] Implement `cpuforge/compilation/capability_detector.py` - CPU feature detection ✓
- [x] Implement `cpuforge/compilation/compiler.py` - Compilation engine with SIMD fallback ✓
- [x] Create `config/compiler_flags.yaml` - Compiler flag definitions ✓

### Validation Module (`cpuforge/validation/`)
- [x] Create `cpuforge/validation/__init__.py` ✓
- [x] Implement `cpuforge/validation/input_generator.py` - Random input generation ✓
- [x] Implement `cpuforge/validation/reference_runner.py` - Reference implementation execution ✓
- [x] Implement `cpuforge/validation/correctness_validator.py` - Numerical correctness testing ✓

### Utilities (`cpuforge/utils/`)
- [x] Create `cpuforge/utils/__init__.py` ✓
- [ ] Implement `cpuforge/utils/file_utils.py` - Temporary file management (deferred to Phase 2)
- [ ] Implement `cpuforge/utils/system_info.py` - CPU detection, cache sizes (integrated into capability_detector)
- [ ] Implement `cpuforge/utils/retry.py` - Retry logic with exponential backoff (deferred to Phase 3)

### Examples
- [x] Create `examples/tasks/gemm_float_001.json` - GEMM task specification ✓
- [x] Create `examples/tasks/gemv_float_001.json` - GEMV task specification ✓
- [x] Create `examples/reference_kernels/gemm_reference.c` - Naive GEMM reference ✓
- [x] Create `examples/reference_kernels/gemv_reference.c` - GEMV reference ✓
- [x] Create `examples/reference_kernels/utils.h` - Helper functions ✓

### Configuration
- [x] Create `config/llm_config.yaml.example` - LLM configuration template ✓
- [x] Create `config/profiling_events.yaml` - Profiling events configuration ✓
- [x] Create `config/compiler_flags.yaml` - Compiler flags configuration ✓

### Testing
- [x] Create `tests/__init__.py` ✓
- [ ] Implement `tests/test_task_spec.py` (deferred to Phase 2)
- [ ] Implement `tests/test_compiler.py` (deferred to Phase 2)
- [ ] Implement `tests/test_validator.py` (deferred to Phase 2)

---

## Phase 2: Profiling System (Week 3) ✅

### Profiling Module (`cpuforge/profiling/`)
- [x] Create `cpuforge/profiling/__init__.py`
- [x] Implement `cpuforge/profiling/metric_parser.py` - Parse perf output
- [x] Implement `cpuforge/profiling/metric_analyzer.py` - Compute derived metrics
- [x] Implement `cpuforge/profiling/perf_profiler.py` - Linux perf integration
- [x] Implement `cpuforge/profiling/event_selector.py` - Metric selection (predefined)
- [x] Implement `cpuforge/profiling/wrapper_generator.py` - Generate C wrappers for profiling
- [x] Implement `cpuforge/profiling/profiler.py` - High-level profiling orchestrator
- [x] Create `config/profiling_events.yaml` - Event definitions (already existed from Phase 1)

### Testing
- [x] Implement `tests/test_profiler.py`
- [x] Test profiling on example kernels

### Key Features Implemented
- Multi-pass profiling with 5 event groups (core_execution, memory_hierarchy, simd_utilization, branches, tlb)
- C wrapper generation and compilation for accurate profiling
- Linux perf integration with CSV output parsing
- Hybrid CPU architecture support (P-cores and E-cores)
- Derived metrics computation (IPC, cache hit rates, SIMD utilization, bandwidth, etc.)
- Graceful degradation for unavailable hardware counters

---

## Phase 3: Agent Framework (Week 4)

### Configuration
- [ ] Create `config/llm_config.yaml` - LLM API configuration

### Agent Module (`cpuforge/agents/`)
- [ ] Create `cpuforge/agents/__init__.py`
- [ ] Implement `cpuforge/agents/llm_client.py` - OpenAI API client with retry
- [ ] Implement `cpuforge/agents/base_agent.py` - Abstract base for agents
- [ ] Implement `cpuforge/agents/prompts.py` - Prompt templates (Coder & Judge)
- [ ] Implement `cpuforge/agents/coder_agent.py` - Code generation & refinement
- [ ] Implement `cpuforge/agents/judge_agent.py` - Analysis & feedback (correction + optimization modes)

### Testing
- [ ] Implement `tests/test_agents.py`
- [ ] Test with mock LLM responses

---

## Phase 4: Orchestration & Benchmarking (Week 5)

### Orchestration Module (`cpuforge/orchestration/`)
- [ ] Create `cpuforge/orchestration/__init__.py`
- [ ] Implement `cpuforge/orchestration/round_manager.py` - Per-round state management
- [ ] Implement `cpuforge/orchestration/candidate_tracker.py` - Track kernel candidates
- [ ] Implement `cpuforge/orchestration/optimization_loop.py` - Main feedback loop orchestrator

### Benchmarking Module (`cpuforge/benchmarking/`)
- [ ] Create `cpuforge/benchmarking/__init__.py`
- [ ] Implement `cpuforge/benchmarking/performance_metrics.py` - Speedup calculations
- [ ] Implement `cpuforge/benchmarking/statistical_analysis.py` - Geometric mean, aggregation
- [ ] Implement `cpuforge/benchmarking/benchmark_harness.py` - Multi-threaded benchmarking

### Reporting Module (`cpuforge/reporting/`)
- [ ] Create `cpuforge/reporting/__init__.py`
- [ ] Implement `cpuforge/reporting/logger.py` - Structured logging
- [ ] Implement `cpuforge/reporting/result_formatter.py` - JSON output formatting

### Testing
- [ ] Implement `tests/test_benchmarking.py`
- [ ] Implement `tests/test_integration.py` - End-to-end tests

---

## Phase 5: CLI & Documentation (Week 6)

### Scripts
- [ ] Create `scripts/setup_dependencies.sh` - System dependency installation
- [ ] Create `scripts/verify_environment.py` - Environment validation
- [ ] Create `scripts/run_optimization.py` - CLI entry point
- [ ] Create `scripts/analyze_results.py` - Post-processing

### More Examples
- [ ] Create `examples/tasks/gemm_double_001.json` - Double precision GEMM
- [ ] Create `examples/tasks/gemv_float_001.json` - GEMV task
- [ ] Create `examples/reference_kernels/gemv_reference.c` - GEMV reference

### Documentation
- [ ] Create `docs/api_reference.md`
- [ ] Create `docs/usage_guide.md`
- [ ] Create `docs/profiling_guide.md`
- [ ] Create `docs/examples.md`
- [ ] Update `README.md` with quickstart guide

### Testing
- [ ] User acceptance testing with example tasks
- [ ] Verify CLI works correctly
- [ ] Test on different problem sizes

---

## Phase 6: Robustness & Optimization (Week 7 - Stretch)

### Robustness
- [ ] Comprehensive error handling
- [ ] Edge case testing (zeros, infinities, denormals)
- [ ] Timeout handling
- [ ] Resource cleanup

### Optimization
- [ ] Reduce profiling overhead
- [ ] Token usage optimization
- [ ] Early stopping heuristics
- [ ] Cache optimization

### Optional Enhancements
- [ ] PAPI profiler integration (`cpuforge/profiling/papi_profiler.py`)
- [ ] Metric correlation analysis infrastructure
- [ ] HTML report generation (`cpuforge/reporting/html_report.py`)
- [ ] More kernel types (Conv2D, element-wise ops)

### Testing
- [ ] Achieve >80% test coverage
- [ ] Performance regression tests
- [ ] Cost tracking validation

---

## Success Criteria

### Functional Requirements
- [ ] Parse and validate task specifications ✓
- [ ] Compile kernels with progressive SIMD detection ✓
- [ ] Validate correctness against reference ✓
- [ ] Profile with 20+ hardware counters ✓
- [ ] Generate kernels via LLM (Coder agent) ✓
- [ ] Analyze and provide feedback (Judge agent) ✓
- [ ] Complete multi-round optimization loop ✓
- [ ] Output results matching specification format ✓

### Performance Requirements
- [ ] Achieve >3x geometric mean speedup on GEMM
- [ ] >95% correctness success rate
- [ ] <$1.50 API cost per kernel
- [ ] <15 minutes wall time per kernel
- [ ] Profiling overhead <10% of total time

### Code Quality
- [ ] >80% test coverage
- [ ] All modules documented
- [ ] Type hints throughout
- [ ] Passes linting (black, flake8)

---

## Current Progress

**Status**: Phase 2 Complete! ✓
**Current Phase**: Ready to begin Phase 3 - Agent Framework
**Last Updated**: 2025-11-06

### Phase 1 Summary ✅
- ✅ Project structure created with all directories
- ✅ Core types and exceptions implemented
- ✅ Task specification parser with JSON schema validation
- ✅ Progressive SIMD compilation engine (AVX-512 → AVX2 → AVX → SSE4.2)
- ✅ CPU capability detection system
- ✅ Complete validation pipeline (input generation, reference runner, correctness validator)
- ✅ Example tasks (GEMM, GEMV) with reference implementations
- ✅ Configuration files for LLM, profiling, and compilation

### Phase 2 Summary ✅
- ✅ Event selector with config loading and event validation
- ✅ Metric parser with hybrid CPU support (cpu_core/cpu_atom)
- ✅ C wrapper generator for profiling binaries
- ✅ Linux perf integration with multi-pass profiling (5 event groups)
- ✅ Metric analyzer computing derived metrics (IPC, cache hit rates, SIMD utilization, etc.)
- ✅ High-level profiler orchestrator
- ✅ Comprehensive test suite with integration tests
- ✅ Profiling validated on GEMM reference kernel
- ✅ Graceful degradation for unavailable hardware counters

### Next Steps
Start Phase 3: Agent Framework
- Implement LLM client (OpenAI API)
- Create Coder and Judge agents
- Build prompt templates for code generation and analysis

---

## Notes

- **LLM Backend**: OpenAI GPT-4 API
- **Profiling**: Linux perf only (PAPI deferred to Phase 6)
- **Error Recovery**: Aggressive retry until max_rounds
- **Metric Selection**: Predefined critical metrics (literature-based)
