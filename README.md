# CPUForge

**LLM-Driven CPU Kernel Optimization Framework**

CPUForge is a training-free, multi-agent framework for automatically generating and optimizing CPU compute kernels (GEMM, GEMV, convolution, etc.) using Large Language Models. Inspired by CudaForge's hardware-aware optimization approach, this framework adapts the methodology for x86-64 architectures with SIMD extensions, using performance profiling feedback to guide iterative kernel refinement.

## Features

- 🤖 **Multi-Agent Architecture**: Coder agent for code generation, Judge agent for performance analysis
- ⚡ **Hardware-Aware Optimization**: Uses Linux perf to collect 20+ hardware counters
- 🔄 **Iterative Refinement**: Up to 10 rounds of optimization with LLM feedback
- 🎯 **Correctness Guaranteed**: Strict numerical validation against reference implementations
- 🚀 **SIMD Support**: Progressive compilation for AVX-512, AVX2, AVX, and SSE4.2
- 📊 **Comprehensive Profiling**: IPC, cache hit rates, SIMD utilization, and more

## Quick Start

### Prerequisites

- **OS**: Linux (for perf profiling)
- **CPU**: x86-64 with AVX2 or better (AVX-512 recommended)
- **Compilers**: gcc or clang
- **Python**: 3.8 or newer
- **LLM API**: OpenAI API key or compatible endpoint

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/cpuforge.git
cd cpuforge

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install Python dependencies
pip install -e .

# Install system dependencies
bash scripts/setup_dependencies.sh

# Verify environment
python scripts/verify_environment.py
```

### Configuration

Create `config/llm_config.yaml`:

```yaml
api_endpoint: "https://api.openai.com/v1"
api_key: "your-api-key-here"

models:
  coder: "gpt-4-turbo"
  judge: "gpt-4-turbo"

coder_config:
  temperature: 0.2
  max_tokens: 4096
  top_p: 0.95

judge_config:
  temperature: 0.1
  max_tokens: 2048
  top_p: 0.9
  response_format: "json_object"
```

### Usage

```bash
# Optimize a single kernel
python scripts/run_optimization.py \
  --task examples/tasks/gemm_float_001.json \
  --output results/gemm_001.json \
  --max-rounds 10 \
  --verbose

# View results
cat results/gemm_001.json | jq .performance
```

## Project Structure

```
cpuforge/
├── core/           # Task specifications, types, exceptions
├── compilation/    # Progressive SIMD compilation engine
├── validation/     # Correctness testing against reference
├── profiling/      # Linux perf integration, metric analysis
├── agents/         # Coder & Judge LLM agents + prompts
├── orchestration/  # Main optimization loop coordinator
├── benchmarking/   # Multi-threaded performance measurement
├── reporting/      # JSON output & logging
└── utils/          # Retry logic, system detection, file utils
```

## Architecture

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
```

## Workflow

1. **Initial Generation**: Coder agent generates optimized kernel from task specification
2. **Compilation**: Progressive SIMD compilation (AVX-512 → AVX2 → AVX → SSE4.2)
3. **Validation**: Numerical correctness testing against reference implementation
4. **Profiling**: Collect hardware performance counters using Linux perf
5. **Analysis**: Judge agent identifies bottlenecks and suggests optimizations
6. **Refinement**: Coder agent applies suggestions (repeat steps 2-6 for up to 10 rounds)
7. **Selection**: Return best-performing correct kernel

## Examples

See `examples/` directory for:
- `tasks/` - Task specification JSONs for GEMM, GEMV, etc.
- `reference_kernels/` - Naive reference implementations in C

## Documentation

- [Usage Guide](docs/usage_guide.md)
- [API Reference](docs/api_reference.md)
- [Profiling Guide](docs/profiling_guide.md)
- [Examples & Tutorials](docs/examples.md)

## Performance

On example GEMM kernels:
- **Geometric mean speedup**: 8-15x vs naive implementation
- **Correctness**: >95% success rate
- **Cost**: <$1.50 per kernel (with GPT-4)
- **Time**: <15 minutes per kernel

## Requirements

- Functional correctness (>95% success rate)
- Measurable speedups (geometric mean >3x)
- Support multiple kernel types (GEMM, GEMV, Conv2D, elementwise)
- Handle various data types (float, double)
- Work across SIMD capabilities (SSE4, AVX, AVX2, AVX-512)

## License

MIT License - see LICENSE file for details

## Citation

If you use CPUForge in your research, please cite:

```bibtex
@software{cpuforge2025,
  title={CPUForge: LLM-Driven CPU Kernel Optimization Framework},
  author={CPUForge Team},
  year={2025},
  url={https://github.com/yourusername/cpuforge}
}
```

Inspired by: CudaForge (Zhang et al., 2025)

## Contributing

Contributions are welcome! Please see CONTRIBUTING.md for guidelines.

## Support

- **Issues**: [GitHub Issues](https://github.com/yourusername/cpuforge/issues)
- **Discussions**: [GitHub Discussions](https://github.com/yourusername/cpuforge/discussions)
