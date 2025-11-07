"""
CPUForge compilation module.

This module provides kernel compilation with progressive SIMD support.
"""

from .compiler import KernelCompiler
from .capability_detector import CapabilityDetector

__all__ = [
    'KernelCompiler',
    'CapabilityDetector',
]
