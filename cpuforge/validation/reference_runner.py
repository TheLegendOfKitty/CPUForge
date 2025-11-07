"""
Reference implementation compilation and execution.
"""

import ctypes
import subprocess
import tempfile
import hashlib
from pathlib import Path
from typing import Dict, Any, Optional
import numpy as np

from ..core.types import TaskSpecification, TestCase
from ..core.exceptions import CompilationError, ValidationError


class ReferenceRunner:
    """Compile and execute reference implementations."""

    def __init__(self, cache_dir: Optional[Path] = None):
        """
        Initialize reference runner.

        Args:
            cache_dir: Directory to cache compiled references (uses temp if None)
        """
        self.cache_dir = cache_dir or Path(tempfile.gettempdir()) / "cpuforge_references"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._compiled_cache: Dict[str, ctypes.CDLL] = {}

    def compile_reference(
        self,
        task_spec: TaskSpecification,
        force_recompile: bool = False,
    ) -> Path:
        """
        Compile reference implementation to shared library.

        Args:
            task_spec: Task specification with reference code
            force_recompile: Force recompilation even if cached

        Returns:
            Path to compiled shared library

        Raises:
            CompilationError: If compilation fails
        """
        # Generate cache key from source code hash
        source_hash = hashlib.md5(
            task_spec.reference_implementation.encode()
        ).hexdigest()
        cache_key = f"ref_{task_spec.task_id}_{source_hash}"
        lib_path = self.cache_dir / f"{cache_key}.so"

        # Check cache
        if lib_path.exists() and not force_recompile:
            return lib_path

        # Write source to temporary file
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".c", delete=False
        ) as source_file:
            source_file.write(task_spec.reference_implementation)
            source_path = Path(source_file.name)

        try:
            # Compile with no optimization (for correctness only)
            cmd = [
                "gcc",
                "-O0",  # No optimization
                "-fPIC",
                "-shared",
                "-std=c11",
                "-o", str(lib_path),
                str(source_path),
                "-lm",  # Link math library
            ]

            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=30,
            )

            # Clean up source file
            source_path.unlink()

            if result.returncode != 0:
                error_msg = result.stdout + result.stderr
                raise CompilationError(
                    f"Reference compilation failed:\n{error_msg}",
                    compiler_output=error_msg,
                )

            if not lib_path.exists():
                raise CompilationError("Reference compilation produced no output")

            return lib_path

        except subprocess.TimeoutExpired:
            if source_path.exists():
                source_path.unlink()
            raise CompilationError("Reference compilation timed out")
        except Exception as e:
            if source_path.exists():
                source_path.unlink()
            raise CompilationError(f"Reference compilation error: {e}")

    def load_reference(
        self,
        task_spec: TaskSpecification,
    ) -> ctypes.CDLL:
        """
        Load reference implementation as shared library.

        Args:
            task_spec: Task specification

        Returns:
            Loaded ctypes library

        Raises:
            CompilationError: If compilation fails
            ValidationError: If library cannot be loaded
        """
        cache_key = task_spec.task_id

        # Check memory cache
        if cache_key in self._compiled_cache:
            return self._compiled_cache[cache_key]

        # Compile reference
        lib_path = self.compile_reference(task_spec)

        # Load library
        try:
            lib = ctypes.CDLL(str(lib_path))
            self._compiled_cache[cache_key] = lib
            return lib
        except OSError as e:
            raise ValidationError(f"Failed to load reference library: {e}")

    def execute_reference(
        self,
        task_spec: TaskSpecification,
        test_case: TestCase,
        inputs: Dict[str, Any],
    ) -> Dict[str, np.ndarray]:
        """
        Execute reference implementation on test inputs.

        Args:
            task_spec: Task specification
            test_case: Test case
            inputs: Dictionary of input arrays and scalars

        Returns:
            Dictionary of output arrays

        Raises:
            ValidationError: If execution fails
        """
        # Load reference library
        lib = self.load_reference(task_spec)

        # Get function
        func_name = task_spec.interface.function_name
        try:
            func = getattr(lib, func_name)
        except AttributeError:
            raise ValidationError(
                f"Function '{func_name}' not found in reference implementation"
            )

        # Prepare arguments
        c_args = []
        outputs = {}

        for param in task_spec.interface.parameters:
            if param.name in inputs:
                value = inputs[param.name]

                if isinstance(value, np.ndarray):
                    # Array parameter
                    # Ensure contiguous memory
                    value = np.ascontiguousarray(value)

                    # Convert to ctypes pointer
                    if value.dtype == np.float32:
                        c_ptr = value.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                    elif value.dtype == np.float64:
                        c_ptr = value.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
                    elif value.dtype == np.int32:
                        c_ptr = value.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
                    elif value.dtype == np.int64:
                        c_ptr = value.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
                    else:
                        raise ValidationError(f"Unsupported dtype: {value.dtype}")

                    c_args.append(c_ptr)

                    # If this is an output parameter (typically named C or similar), track it
                    if param.name in ["C", "output", "result", "y"]:
                        outputs[param.name] = value

                elif isinstance(value, (int, float)):
                    # Scalar parameter
                    if "int" in param.type:
                        c_args.append(ctypes.c_int(value))
                    elif "float" in param.type or "double" in param.type:
                        c_args.append(ctypes.c_double(value))
                    else:
                        c_args.append(ctypes.c_int(value))

        # Execute function
        try:
            func(*c_args)
        except Exception as e:
            raise ValidationError(f"Reference execution failed: {e}")

        return outputs

    def cleanup(self):
        """Remove all compiled reference binaries."""
        if self.cache_dir.exists():
            for file in self.cache_dir.glob("*.so"):
                file.unlink()
        self._compiled_cache.clear()
