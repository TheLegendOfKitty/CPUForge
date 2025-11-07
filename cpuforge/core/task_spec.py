"""
Task specification parser and validator.
"""

import json
from pathlib import Path
from typing import Dict, Any
import jsonschema
from jsonschema import validate, ValidationError as JSONSchemaValidationError

from .types import (
    TaskSpecification,
    InterfaceSpec,
    Parameter,
    Constraints,
    TestCase,
    KernelType,
)
from .exceptions import TaskSpecificationError


# JSON Schema for task specification validation
TASK_SPEC_SCHEMA = {
    "type": "object",
    "required": [
        "task_id",
        "kernel_type",
        "description",
        "reference_implementation",
        "interface",
        "constraints",
        "test_cases",
    ],
    "properties": {
        "task_id": {"type": "string"},
        "kernel_type": {"type": "string", "enum": [kt.value for kt in KernelType]},
        "description": {"type": "string"},
        "reference_implementation": {"type": "string"},
        "interface": {
            "type": "object",
            "required": ["function_name", "parameters", "return_type"],
            "properties": {
                "function_name": {"type": "string"},
                "return_type": {"type": "string"},
                "parameters": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": ["name", "type"],
                        "properties": {
                            "name": {"type": "string"},
                            "type": {"type": "string"},
                            "shape": {
                                "type": "array",
                                "items": {"type": "string"},
                            },
                            "layout": {"type": "string"},
                        },
                    },
                },
            },
        },
        "constraints": {
            "type": "object",
            "required": [
                "data_types",
                "target_arch",
                "simd_extensions",
                "threading",
                "external_libraries",
                "correctness_tolerance",
            ],
            "properties": {
                "data_types": {"type": "array", "items": {"type": "string"}},
                "target_arch": {"type": "string"},
                "simd_extensions": {"type": "array", "items": {"type": "string"}},
                "threading": {"type": "string"},
                "external_libraries": {"type": "string"},
                "correctness_tolerance": {"type": "number"},
            },
        },
        "test_cases": {
            "type": "array",
            "minItems": 1,
            "items": {"type": "object"},
        },
    },
}


class TaskSpecificationParser:
    """Parser for task specification JSON files."""

    @staticmethod
    def parse_from_file(file_path: str | Path) -> TaskSpecification:
        """
        Parse task specification from JSON file.

        Args:
            file_path: Path to JSON file

        Returns:
            TaskSpecification object

        Raises:
            TaskSpecificationError: If parsing or validation fails
        """
        file_path = Path(file_path)
        if not file_path.exists():
            raise TaskSpecificationError(f"Task file not found: {file_path}")

        try:
            with open(file_path, "r") as f:
                data = json.load(f)
        except json.JSONDecodeError as e:
            raise TaskSpecificationError(f"Invalid JSON in {file_path}: {e}")

        return TaskSpecificationParser.parse_from_dict(data)

    @staticmethod
    def parse_from_dict(data: Dict[str, Any]) -> TaskSpecification:
        """
        Parse task specification from dictionary.

        Args:
            data: Dictionary containing task specification

        Returns:
            TaskSpecification object

        Raises:
            TaskSpecificationError: If parsing or validation fails
        """
        # Validate against schema
        try:
            validate(instance=data, schema=TASK_SPEC_SCHEMA)
        except JSONSchemaValidationError as e:
            raise TaskSpecificationError(f"Schema validation failed: {e.message}")

        # Parse components
        try:
            # Parse interface
            interface_data = data["interface"]
            parameters = [
                Parameter(
                    name=p["name"],
                    type=p["type"],
                    shape=p.get("shape"),
                    layout=p.get("layout"),
                )
                for p in interface_data["parameters"]
            ]
            interface = InterfaceSpec(
                function_name=interface_data["function_name"],
                parameters=parameters,
                return_type=interface_data["return_type"],
            )

            # Parse constraints
            constraints_data = data["constraints"]
            constraints = Constraints(
                data_types=constraints_data["data_types"],
                target_arch=constraints_data["target_arch"],
                simd_extensions=constraints_data["simd_extensions"],
                threading=constraints_data["threading"],
                external_libraries=constraints_data["external_libraries"],
                correctness_tolerance=constraints_data["correctness_tolerance"],
            )

            # Parse test cases
            test_cases = [TestCase(params=tc) for tc in data["test_cases"]]

            # Create task specification
            task_spec = TaskSpecification(
                task_id=data["task_id"],
                kernel_type=KernelType(data["kernel_type"]),
                description=data["description"],
                reference_implementation=data["reference_implementation"],
                interface=interface,
                constraints=constraints,
                test_cases=test_cases,
            )

            return task_spec

        except (KeyError, ValueError, TypeError) as e:
            raise TaskSpecificationError(f"Failed to parse task specification: {e}")

    @staticmethod
    def validate_reference_code(task_spec: TaskSpecification) -> None:
        """
        Validate that reference implementation is non-empty and looks reasonable.

        Args:
            task_spec: Task specification to validate

        Raises:
            TaskSpecificationError: If validation fails
        """
        ref_code = task_spec.reference_implementation.strip()

        if not ref_code:
            raise TaskSpecificationError("Reference implementation is empty")

        # Check for function name
        func_name = task_spec.interface.function_name
        if func_name not in ref_code:
            raise TaskSpecificationError(
                f"Function '{func_name}' not found in reference implementation"
            )

        # Basic sanity checks
        if "{" not in ref_code or "}" not in ref_code:
            raise TaskSpecificationError(
                "Reference implementation doesn't look like valid C/C++ code"
            )

    @staticmethod
    def validate_test_cases(task_spec: TaskSpecification) -> None:
        """
        Validate that test cases are reasonable.

        Args:
            task_spec: Task specification to validate

        Raises:
            TaskSpecificationError: If validation fails
        """
        if not task_spec.test_cases:
            raise TaskSpecificationError("No test cases provided")

        # Check that all test cases have the same parameter names
        first_params = set(task_spec.test_cases[0].params.keys())
        for i, tc in enumerate(task_spec.test_cases[1:], start=1):
            if set(tc.params.keys()) != first_params:
                raise TaskSpecificationError(
                    f"Test case {i} has different parameters than test case 0"
                )

        # Check for positive values
        for i, tc in enumerate(task_spec.test_cases):
            for key, value in tc.params.items():
                if not isinstance(value, int) or value <= 0:
                    raise TaskSpecificationError(
                        f"Test case {i}: parameter '{key}' must be positive integer"
                    )

    @staticmethod
    def validate(task_spec: TaskSpecification) -> None:
        """
        Perform comprehensive validation of task specification.

        Args:
            task_spec: Task specification to validate

        Raises:
            TaskSpecificationError: If validation fails
        """
        TaskSpecificationParser.validate_reference_code(task_spec)
        TaskSpecificationParser.validate_test_cases(task_spec)


def load_task_specification(file_path: str | Path) -> TaskSpecification:
    """
    Convenience function to load and validate task specification.

    Args:
        file_path: Path to JSON task specification file

    Returns:
        Validated TaskSpecification object

    Raises:
        TaskSpecificationError: If loading or validation fails
    """
    parser = TaskSpecificationParser()
    task_spec = parser.parse_from_file(file_path)
    parser.validate(task_spec)
    return task_spec
