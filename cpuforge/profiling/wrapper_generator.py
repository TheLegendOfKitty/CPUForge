"""
Generates and compiles C wrapper programs for profiling kernels.

This module creates standalone executables that call kernel functions
with specific test case parameters, allowing perf to profile them.
"""

import subprocess
import tempfile
import logging
from pathlib import Path
from typing import Optional, Dict, Any
import numpy as np

from cpuforge.core.types import TaskSpecification, TestCase, KernelType, Parameter
from cpuforge.core.exceptions import ProfilingError, CompilationError

logger = logging.getLogger(__name__)


class WrapperGenerator:
    """
    Generates C wrapper programs that call kernels for profiling.
    """

    def __init__(self, temp_dir: Optional[Path] = None):
        """
        Initialize wrapper generator.

        Args:
            temp_dir: Directory for temporary files (created if None)
        """
        if temp_dir is None:
            self.temp_dir = Path(tempfile.mkdtemp(prefix="cpuforge_wrapper_"))
        else:
            self.temp_dir = Path(temp_dir)
            self.temp_dir.mkdir(parents=True, exist_ok=True)

    def generate_and_compile_wrapper(
        self,
        task_spec: TaskSpecification,
        kernel_binary_path: Path,
        test_case: TestCase,
        wrapper_id: str = "wrapper"
    ) -> Path:
        """
        Generate C wrapper source, compile it, and return executable path.

        Args:
            task_spec: Task specification
            kernel_binary_path: Path to kernel .so file
            test_case: Test case with parameters
            wrapper_id: Unique identifier for this wrapper

        Returns:
            Path to compiled wrapper executable

        Raises:
            ProfilingError: If generation or compilation fails
        """
        # Generate wrapper source
        wrapper_source = self._generate_wrapper_source(task_spec, test_case)

        # Write to file
        wrapper_c_path = self.temp_dir / f"{wrapper_id}.c"
        try:
            with open(wrapper_c_path, 'w') as f:
                f.write(wrapper_source)
        except Exception as e:
            raise ProfilingError(f"Failed to write wrapper source: {e}") from e

        # Compile wrapper
        wrapper_exe_path = self.temp_dir / wrapper_id
        self._compile_wrapper(wrapper_c_path, kernel_binary_path, wrapper_exe_path)

        return wrapper_exe_path

    def _generate_wrapper_source(
        self,
        task_spec: TaskSpecification,
        test_case: TestCase
    ) -> str:
        """
        Generate C source code for wrapper program.

        Args:
            task_spec: Task specification
            test_case: Test case with parameters

        Returns:
            C source code as string
        """
        kernel_type = task_spec.kernel_type
        func_name = task_spec.interface.function_name
        params = test_case.params

        if kernel_type == KernelType.GEMM:
            return self._generate_gemm_wrapper(func_name, params, task_spec.interface.parameters)
        elif kernel_type == KernelType.GEMV:
            return self._generate_gemv_wrapper(func_name, params, task_spec.interface.parameters)
        else:
            raise ProfilingError(f"Unsupported kernel type for wrapper: {kernel_type}")

    def _generate_gemm_wrapper(
        self,
        func_name: str,
        params: Dict[str, Any],
        param_specs: list[Parameter]
    ) -> str:
        """Generate wrapper for GEMM kernel (C = A * B)."""
        M = params.get('M', 128)
        K = params.get('K', 128)
        N = params.get('N', 128)

        # Determine data type from parameter specs
        dtype_c = self._get_c_type(param_specs)

        source = f"""
#include <stdlib.h>
#include <stdio.h>
#include <time.h>

// External kernel function
extern void {func_name}({dtype_c}* A, {dtype_c}* B, {dtype_c}* C, int M, int K, int N);

int main() {{
    int M = {M};
    int K = {K};
    int N = {N};

    // Allocate matrices
    {dtype_c}* A = ({dtype_c}*)malloc(M * K * sizeof({dtype_c}));
    {dtype_c}* B = ({dtype_c}*)malloc(K * N * sizeof({dtype_c}));
    {dtype_c}* C = ({dtype_c}*)malloc(M * N * sizeof({dtype_c}));

    if (!A || !B || !C) {{
        fprintf(stderr, "Memory allocation failed\\n");
        return 1;
    }}

    // Initialize inputs with simple values
    // Using constant values for reproducibility
    for (int i = 0; i < M * K; i++) {{
        A[i] = 0.5;
    }}
    for (int i = 0; i < K * N; i++) {{
        B[i] = 0.5;
    }}

    // Call kernel (this is what perf will measure)
    {func_name}(A, B, C, M, K, N);

    // Prevent compiler from optimizing away the computation
    volatile {dtype_c} sink = C[0];
    (void)sink;

    // Cleanup
    free(A);
    free(B);
    free(C);

    return 0;
}}
"""
        return source

    def _generate_gemv_wrapper(
        self,
        func_name: str,
        params: Dict[str, Any],
        param_specs: list[Parameter]
    ) -> str:
        """Generate wrapper for GEMV kernel (y = A * x)."""
        M = params.get('M', 1024)
        N = params.get('N', 1024)

        # Determine data type
        dtype_c = self._get_c_type(param_specs)

        source = f"""
#include <stdlib.h>
#include <stdio.h>
#include <time.h>

// External kernel function
extern void {func_name}({dtype_c}* A, {dtype_c}* x, {dtype_c}* y, int M, int N);

int main() {{
    int M = {M};
    int N = {N};

    // Allocate arrays
    {dtype_c}* A = ({dtype_c}*)malloc(M * N * sizeof({dtype_c}));
    {dtype_c}* x = ({dtype_c}*)malloc(N * sizeof({dtype_c}));
    {dtype_c}* y = ({dtype_c}*)malloc(M * sizeof({dtype_c}));

    if (!A || !x || !y) {{
        fprintf(stderr, "Memory allocation failed\\n");
        return 1;
    }}

    // Initialize inputs
    for (int i = 0; i < M * N; i++) {{
        A[i] = 0.5;
    }}
    for (int i = 0; i < N; i++) {{
        x[i] = 0.5;
    }}

    // Call kernel
    {func_name}(A, x, y, M, N);

    // Prevent optimization
    volatile {dtype_c} sink = y[0];
    (void)sink;

    // Cleanup
    free(A);
    free(x);
    free(y);

    return 0;
}}
"""
        return source

    def _get_c_type(self, param_specs: list[Parameter]) -> str:
        """
        Determine C data type from parameter specs.

        Args:
            param_specs: List of parameter specifications

        Returns:
            C type string ('float' or 'double')
        """
        # Check first array parameter
        for param in param_specs:
            if 'float' in param.type.lower():
                return 'float'
            elif 'double' in param.type.lower():
                return 'double'

        # Default to float
        return 'float'

    def _compile_wrapper(
        self,
        wrapper_c_path: Path,
        kernel_so_path: Path,
        output_path: Path
    ):
        """
        Compile wrapper C source into executable.

        Args:
            wrapper_c_path: Path to wrapper.c
            kernel_so_path: Path to kernel .so
            output_path: Path for output executable

        Raises:
            ProfilingError: If compilation fails
        """
        # Compilation command
        # Link with kernel .so and enable optimization
        cmd = [
            'gcc',
            '-O2',  # Moderate optimization for wrapper
            '-o', str(output_path),
            str(wrapper_c_path),
            str(kernel_so_path),
            '-lm',  # Math library
            '-Wl,-rpath,.',  # For finding .so at runtime
            f'-Wl,-rpath,{kernel_so_path.parent}',  # Add kernel dir to rpath
        ]

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=30
            )

            if result.returncode != 0:
                error_msg = f"Wrapper compilation failed:\n{result.stderr}"
                logger.error(error_msg)
                raise ProfilingError(error_msg)

            logger.debug(f"Compiled wrapper: {output_path}")

        except subprocess.TimeoutExpired:
            raise ProfilingError("Wrapper compilation timeout")
        except FileNotFoundError:
            raise ProfilingError("gcc not found. Please install build-essential.")
        except Exception as e:
            raise ProfilingError(f"Unexpected compilation error: {e}") from e

    def cleanup(self):
        """Remove temporary directory and all wrapper files."""
        import shutil
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir)
            logger.debug(f"Cleaned up temp dir: {self.temp_dir}")
