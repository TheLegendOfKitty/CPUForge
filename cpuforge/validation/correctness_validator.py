"""
Correctness validation for kernels against reference implementations.
"""

import ctypes
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional, List

from ..core.types import (
    TaskSpecification,
    TestCase,
    ValidationResult,
    ValidationStatus,
    CompilationResult,
)
from ..core.exceptions import ValidationError
from .input_generator import InputGenerator
from .reference_runner import ReferenceRunner


class CorrectnessValidator:
    """Validate kernel correctness against reference implementation."""

    def __init__(self, reference_runner: Optional[ReferenceRunner] = None):
        """
        Initialize validator.

        Args:
            reference_runner: Reference runner instance (creates new if None)
        """
        self.reference_runner = reference_runner or ReferenceRunner()
        self.input_generator = InputGenerator()

    def validate_kernel(
        self,
        task_spec: TaskSpecification,
        kernel_binary: Path,
        test_cases: Optional[List[TestCase]] = None,
        tolerance: Optional[float] = None,
        test_edge_cases: bool = False,
    ) -> ValidationResult:
        """
        Validate kernel against reference implementation.

        Args:
            task_spec: Task specification
            kernel_binary: Path to compiled kernel shared library
            test_cases: Test cases to validate (uses task_spec.test_cases if None)
            tolerance: Numerical tolerance (uses task_spec.constraints.correctness_tolerance if None)
            test_edge_cases: Also test edge cases (zeros, ones, large values)

        Returns:
            ValidationResult with status and details
        """
        test_cases = test_cases or task_spec.test_cases
        tolerance = tolerance or task_spec.constraints.correctness_tolerance

        # Load kernel library
        try:
            kernel_lib = ctypes.CDLL(str(kernel_binary))
        except OSError as e:
            return ValidationResult(
                status=ValidationStatus.FAILED,
                passed=False,
                error_message=f"Failed to load kernel library: {e}",
            )

        # Get kernel function
        func_name = task_spec.interface.function_name
        try:
            kernel_func = getattr(kernel_lib, func_name)
        except AttributeError:
            return ValidationResult(
                status=ValidationStatus.FAILED,
                passed=False,
                error_message=f"Function '{func_name}' not found in kernel",
            )

        # Test each test case
        for test_case in test_cases:
            result = self._validate_single_test_case(
                task_spec,
                test_case,
                kernel_func,
                tolerance,
            )

            if not result.passed:
                return result

        # Optionally test edge cases
        if test_edge_cases:
            for test_case in test_cases[:1]:  # Only first test case for edge cases
                edge_cases = self.input_generator.generate_edge_case_inputs(
                    task_spec, test_case
                )

                for i, edge_inputs in enumerate(edge_cases):
                    result = self._validate_with_inputs(
                        task_spec,
                        test_case,
                        kernel_func,
                        edge_inputs,
                        tolerance,
                        f"edge_case_{i}",
                    )

                    if not result.passed:
                        return result

        # All tests passed
        return ValidationResult(
            status=ValidationStatus.PASSED,
            passed=True,
        )

    def _validate_single_test_case(
        self,
        task_spec: TaskSpecification,
        test_case: TestCase,
        kernel_func: Any,
        tolerance: float,
    ) -> ValidationResult:
        """
        Validate kernel on a single test case.

        Args:
            task_spec: Task specification
            test_case: Test case
            kernel_func: Kernel function (ctypes)
            tolerance: Numerical tolerance

        Returns:
            ValidationResult
        """
        # Generate inputs
        inputs = self.input_generator.generate_inputs(task_spec, test_case)

        return self._validate_with_inputs(
            task_spec,
            test_case,
            kernel_func,
            inputs,
            tolerance,
        )

    def _validate_with_inputs(
        self,
        task_spec: TaskSpecification,
        test_case: TestCase,
        kernel_func: Any,
        inputs: Dict[str, Any],
        tolerance: float,
        test_name: str = "standard",
    ) -> ValidationResult:
        """
        Validate kernel with specific inputs.

        Args:
            task_spec: Task specification
            test_case: Test case
            kernel_func: Kernel function (ctypes)
            inputs: Input dictionary
            tolerance: Numerical tolerance
            test_name: Name of test for error reporting

        Returns:
            ValidationResult
        """
        try:
            # Run reference implementation
            ref_outputs = self.reference_runner.execute_reference(
                task_spec, test_case, inputs.copy()
            )

            # Run kernel (need to create fresh inputs for kernel)
            kernel_inputs = inputs.copy()
            kernel_outputs = self._execute_kernel(
                task_spec, test_case, kernel_func, kernel_inputs
            )

            # Compare outputs
            for output_name in ref_outputs.keys():
                ref_output = ref_outputs[output_name]
                kernel_output = kernel_outputs.get(output_name)

                if kernel_output is None:
                    return ValidationResult(
                        status=ValidationStatus.FAILED,
                        passed=False,
                        failed_test=test_case,
                        error_message=f"Kernel did not produce output '{output_name}'",
                    )

                # Check shapes match
                if ref_output.shape != kernel_output.shape:
                    return ValidationResult(
                        status=ValidationStatus.FAILED,
                        passed=False,
                        failed_test=test_case,
                        error_message=f"Output shape mismatch for '{output_name}': "
                        f"reference {ref_output.shape} vs kernel {kernel_output.shape}",
                    )

                # Compare values
                if not np.allclose(
                    ref_output, kernel_output, atol=tolerance, rtol=tolerance
                ):
                    max_error = np.max(np.abs(ref_output - kernel_output))
                    return ValidationResult(
                        status=ValidationStatus.FAILED,
                        passed=False,
                        failed_test=test_case,
                        max_error=float(max_error),
                        error_message=f"Numerical mismatch in '{output_name}' ({test_name}): "
                        f"max error {max_error:.2e} > tolerance {tolerance:.2e}",
                        ref_sample=ref_output.flatten()[:10].tolist(),
                        kernel_sample=kernel_output.flatten()[:10].tolist(),
                    )

            # Test passed
            return ValidationResult(
                status=ValidationStatus.PASSED,
                passed=True,
            )

        except Exception as e:
            return ValidationResult(
                status=ValidationStatus.FAILED,
                passed=False,
                failed_test=test_case,
                error_message=f"Validation error ({test_name}): {str(e)}",
            )

    def _execute_kernel(
        self,
        task_spec: TaskSpecification,
        test_case: TestCase,
        kernel_func: Any,
        inputs: Dict[str, Any],
    ) -> Dict[str, np.ndarray]:
        """
        Execute kernel with given inputs.

        Args:
            task_spec: Task specification
            test_case: Test case
            kernel_func: Kernel function (ctypes)
            inputs: Input dictionary

        Returns:
            Dictionary of output arrays
        """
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

                    # Track output parameters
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

        # Execute kernel
        kernel_func(*c_args)

        return outputs


def validate_kernel(
    task_spec: TaskSpecification,
    kernel_binary: Path,
    tolerance: Optional[float] = None,
) -> ValidationResult:
    """
    Convenience function to validate a kernel.

    Args:
        task_spec: Task specification
        kernel_binary: Path to compiled kernel
        tolerance: Numerical tolerance

    Returns:
        ValidationResult
    """
    validator = CorrectnessValidator()
    return validator.validate_kernel(
        task_spec,
        kernel_binary,
        tolerance=tolerance,
    )
