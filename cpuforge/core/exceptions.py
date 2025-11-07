"""
Custom exceptions for CPUForge framework.
"""


class CPUForgeException(Exception):
    """Base exception for all CPUForge errors."""
    pass


class TaskSpecificationError(CPUForgeException):
    """Error in task specification parsing or validation."""
    pass


class CompilationError(CPUForgeException):
    """Error during kernel compilation."""

    def __init__(self, message: str, compiler_output: str = ""):
        super().__init__(message)
        self.compiler_output = compiler_output


class ValidationError(CPUForgeException):
    """Error during correctness validation."""
    pass


class ProfilingError(CPUForgeException):
    """Error during performance profiling."""
    pass


class LLMError(CPUForgeException):
    """Error related to LLM API interaction."""
    pass


class AgentError(CPUForgeException):
    """Error in agent execution (Coder or Judge)."""
    pass


class ConfigurationError(CPUForgeException):
    """Error in configuration files or settings."""
    pass


class SystemRequirementError(CPUForgeException):
    """Missing system requirements (compilers, perf, etc.)."""
    pass


class TimeoutError(CPUForgeException):
    """Operation exceeded allowed time limit."""
    pass
