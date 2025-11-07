"""
Random input generation for kernel testing with fixed seeds.
"""

import numpy as np
from typing import Dict, Any, Tuple
from ..core.types import TestCase, TaskSpecification, Parameter


class InputGenerator:
    """Generate random inputs for kernel testing."""

    DEFAULT_SEED = 42

    @staticmethod
    def generate_inputs(
        task_spec: TaskSpecification,
        test_case: TestCase,
        seed: int = DEFAULT_SEED,
    ) -> Dict[str, Any]:
        """
        Generate random inputs for a test case.

        Args:
            task_spec: Task specification
            test_case: Test case with dimensions
            seed: Random seed for reproducibility

        Returns:
            Dictionary mapping parameter names to numpy arrays or scalars
        """
        np.random.seed(seed)
        inputs = {}

        for param in task_spec.interface.parameters:
            if param.shape is None:
                # Scalar parameter - get from test case
                if param.name in test_case.params:
                    inputs[param.name] = test_case.params[param.name]
                else:
                    # Default value
                    inputs[param.name] = 1
            else:
                # Array parameter - generate random data
                inputs[param.name] = InputGenerator._generate_array(
                    param, test_case, task_spec.constraints.data_types[0]
                )

        return inputs

    @staticmethod
    def _generate_array(
        param: Parameter,
        test_case: TestCase,
        data_type: str,
    ) -> np.ndarray:
        """
        Generate random array for parameter.

        Args:
            param: Parameter specification
            test_case: Test case with dimensions
            data_type: Data type ("float", "double", etc.)

        Returns:
            Numpy array with random values
        """
        # Resolve shape dimensions
        shape = []
        for dim in param.shape:
            if dim in test_case.params:
                shape.append(test_case.params[dim])
            else:
                shape.append(int(dim))  # Assume numeric literal

        # Determine numpy dtype
        if data_type == "float":
            dtype = np.float32
        elif data_type == "double":
            dtype = np.float64
        elif data_type == "int32_t":
            dtype = np.int32
        elif data_type == "int64_t":
            dtype = np.int64
        else:
            dtype = np.float32  # Default

        # Generate random data
        if dtype in [np.float32, np.float64]:
            # Float: random values in [-1, 1] for numerical stability
            data = np.random.uniform(-1.0, 1.0, size=shape).astype(dtype)
        else:
            # Integer: random values in [0, 100]
            data = np.random.randint(0, 100, size=shape, dtype=dtype)

        return data

    @staticmethod
    def generate_edge_case_inputs(
        task_spec: TaskSpecification,
        test_case: TestCase,
    ) -> list[Dict[str, Any]]:
        """
        Generate edge case inputs for robust testing.

        Args:
            task_spec: Task specification
            test_case: Test case with dimensions

        Returns:
            List of input dictionaries with edge cases
        """
        edge_cases = []

        # Case 1: All zeros
        inputs_zeros = InputGenerator._generate_special_inputs(
            task_spec, test_case, value=0.0
        )
        edge_cases.append(inputs_zeros)

        # Case 2: All ones
        inputs_ones = InputGenerator._generate_special_inputs(
            task_spec, test_case, value=1.0
        )
        edge_cases.append(inputs_ones)

        # Case 3: Large values
        inputs_large = InputGenerator._generate_special_inputs(
            task_spec, test_case, value=1000.0
        )
        edge_cases.append(inputs_large)

        # Case 4: Small values
        inputs_small = InputGenerator._generate_special_inputs(
            task_spec, test_case, value=0.001
        )
        edge_cases.append(inputs_small)

        return edge_cases

    @staticmethod
    def _generate_special_inputs(
        task_spec: TaskSpecification,
        test_case: TestCase,
        value: float,
    ) -> Dict[str, Any]:
        """Generate inputs filled with a specific value."""
        inputs = {}

        for param in task_spec.interface.parameters:
            if param.shape is None:
                # Scalar parameter
                if param.name in test_case.params:
                    inputs[param.name] = test_case.params[param.name]
                else:
                    inputs[param.name] = 1
            else:
                # Array parameter
                shape = []
                for dim in param.shape:
                    if dim in test_case.params:
                        shape.append(test_case.params[dim])
                    else:
                        shape.append(int(dim))

                # Determine dtype
                data_type = task_spec.constraints.data_types[0]
                if data_type == "float":
                    dtype = np.float32
                elif data_type == "double":
                    dtype = np.float64
                else:
                    dtype = np.float32

                inputs[param.name] = np.full(shape, value, dtype=dtype)

        return inputs

    @staticmethod
    def create_output_buffer(
        param: Parameter,
        test_case: TestCase,
        data_type: str,
    ) -> np.ndarray:
        """
        Create zero-initialized output buffer.

        Args:
            param: Parameter specification
            test_case: Test case with dimensions
            data_type: Data type

        Returns:
            Zero-initialized numpy array
        """
        # Resolve shape dimensions
        shape = []
        for dim in param.shape:
            if dim in test_case.params:
                shape.append(test_case.params[dim])
            else:
                shape.append(int(dim))

        # Determine numpy dtype
        if data_type == "float":
            dtype = np.float32
        elif data_type == "double":
            dtype = np.float64
        elif data_type == "int32_t":
            dtype = np.int32
        elif data_type == "int64_t":
            dtype = np.int64
        else:
            dtype = np.float32

        return np.zeros(shape, dtype=dtype)
