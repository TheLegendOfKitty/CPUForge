"""
Kernel compilation engine with progressive SIMD capability detection.
"""

import subprocess
import tempfile
import time
from pathlib import Path
from typing import Optional, List, Tuple

from ..core.types import CompilationResult, CompilationStatus, SIMDLevel
from ..core.exceptions import CompilationError, SystemRequirementError
from .capability_detector import CapabilityDetector


class KernelCompiler:
    """
    Compile CPU kernels with progressive SIMD fallback.

    Tries compilation in order: AVX-512 → AVX2 → AVX → SSE4.2
    """

    # SIMD levels in order of preference
    SIMD_LEVELS = [
        SIMDLevel.AVX512,
        SIMDLevel.AVX2,
        SIMDLevel.AVX,
        SIMDLevel.SSE42,
    ]

    def __init__(
        self,
        preferred_compiler: str = "gcc",
        base_flags: Optional[List[str]] = None,
        output_dir: Optional[Path] = None,
    ):
        """
        Initialize compiler.

        Args:
            preferred_compiler: Preferred compiler ("gcc" or "clang")
            base_flags: Base compilation flags (overrides defaults)
            output_dir: Directory for compiled binaries (uses temp if None)
        """
        self.preferred_compiler = preferred_compiler
        self.base_flags = base_flags or ["-O3", "-ffast-math", "-fPIC", "-shared"]
        self.output_dir = output_dir or Path(tempfile.gettempdir()) / "cpuforge_binaries"
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Detect available compiler
        self.compiler = self._detect_compiler()

        # Detect CPU capabilities
        self.cpu_features = CapabilityDetector.detect_cpu_features()

    def _detect_compiler(self) -> str:
        """
        Detect available compiler.

        Returns:
            Compiler command ("gcc" or "clang")

        Raises:
            SystemRequirementError: If no compiler is available
        """
        # Try preferred compiler first
        for compiler in [self.preferred_compiler, "gcc", "clang"]:
            try:
                result = subprocess.run(
                    [compiler, "--version"],
                    capture_output=True,
                    timeout=5,
                    check=True,
                )
                return compiler
            except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
                continue

        raise SystemRequirementError(
            "No C compiler found. Please install gcc or clang."
        )

    def _get_simd_flags(self, simd_level: SIMDLevel) -> List[str]:
        """
        Get SIMD-specific compilation flags.

        Args:
            simd_level: Target SIMD level

        Returns:
            List of compiler flags
        """
        if simd_level == SIMDLevel.AVX512:
            return ["-mavx512f", "-mavx512dq"]
        elif simd_level == SIMDLevel.AVX2:
            return ["-mavx2", "-mfma"]
        elif simd_level == SIMDLevel.AVX:
            return ["-mavx"]
        elif simd_level == SIMDLevel.SSE42:
            return ["-msse4.2"]
        else:
            return []

    def _compile_with_flags(
        self,
        source_code: str,
        output_path: Path,
        flags: List[str],
        timeout: int = 30,
    ) -> Tuple[bool, str]:
        """
        Attempt compilation with specific flags.

        Args:
            source_code: C/C++ source code
            output_path: Output binary path
            flags: Compilation flags
            timeout: Timeout in seconds

        Returns:
            Tuple of (success, compiler_output)
        """
        # Write source to temporary file
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".c", delete=False
        ) as source_file:
            source_file.write(source_code)
            source_path = Path(source_file.name)

        try:
            # Build compiler command
            cmd = [
                self.compiler,
                *flags,
                "-o", str(output_path),
                str(source_path),
            ]

            # Execute compilation
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout,
            )

            # Clean up source file
            source_path.unlink()

            # Check if compilation succeeded
            if result.returncode == 0 and output_path.exists():
                return True, result.stdout + result.stderr
            else:
                return False, result.stdout + result.stderr

        except subprocess.TimeoutExpired:
            source_path.unlink()
            return False, f"Compilation timed out after {timeout} seconds"
        except Exception as e:
            if source_path.exists():
                source_path.unlink()
            return False, f"Compilation error: {str(e)}"

    def compile_progressive(
        self,
        source_code: str,
        kernel_id: str,
        language: str = "c",
    ) -> CompilationResult:
        """
        Compile kernel with progressive SIMD fallback.

        Tries each SIMD level in order until compilation succeeds.

        Args:
            source_code: Kernel source code
            kernel_id: Unique identifier for this kernel
            language: Source language ("c" or "cpp")

        Returns:
            CompilationResult with status and binary path
        """
        start_time = time.time()

        # Determine language standard
        std_flag = "-std=c11" if language == "c" else "-std=c++17"

        # Filter SIMD levels based on CPU capabilities
        available_levels = []
        for level in self.SIMD_LEVELS:
            if self._is_simd_supported(level):
                available_levels.append(level)

        # If no SIMD support detected, still try to compile
        if not available_levels:
            available_levels = [SIMDLevel.NONE]

        # Try each SIMD level
        last_error = ""
        for simd_level in available_levels:
            # Build output path
            output_filename = f"{kernel_id}_{simd_level.value.replace('-', '').replace('.', '')}.so"
            output_path = self.output_dir / output_filename

            # Build flags
            flags = self.base_flags.copy()
            flags.append(std_flag)
            flags.extend(self._get_simd_flags(simd_level))

            # Attempt compilation
            success, compiler_output = self._compile_with_flags(
                source_code, output_path, flags
            )

            if success:
                compilation_time = time.time() - start_time
                return CompilationResult(
                    status=CompilationStatus.SUCCESS,
                    binary_path=output_path,
                    simd_level=simd_level,
                    compiler_output=compiler_output,
                    compilation_time_seconds=compilation_time,
                )
            else:
                last_error = compiler_output

        # All attempts failed
        compilation_time = time.time() - start_time
        return CompilationResult(
            status=CompilationStatus.FAILED,
            binary_path=None,
            simd_level=None,
            compiler_output=last_error,
            error_message=f"Compilation failed at all SIMD levels. Last error:\n{last_error}",
            compilation_time_seconds=compilation_time,
        )

    def compile_with_simd(
        self,
        source_code: str,
        kernel_id: str,
        simd_level: SIMDLevel,
        language: str = "c",
    ) -> CompilationResult:
        """
        Compile kernel with specific SIMD level (no fallback).

        Args:
            source_code: Kernel source code
            kernel_id: Unique identifier for this kernel
            simd_level: Target SIMD level
            language: Source language ("c" or "cpp")

        Returns:
            CompilationResult with status and binary path
        """
        start_time = time.time()

        # Check if SIMD level is supported
        if not self._is_simd_supported(simd_level) and simd_level != SIMDLevel.NONE:
            return CompilationResult(
                status=CompilationStatus.FAILED,
                binary_path=None,
                simd_level=None,
                error_message=f"SIMD level {simd_level} not supported by CPU",
                compilation_time_seconds=0.0,
            )

        # Determine language standard
        std_flag = "-std=c11" if language == "c" else "-std=c++17"

        # Build output path
        output_filename = f"{kernel_id}_{simd_level.value.replace('-', '').replace('.', '')}.so"
        output_path = self.output_dir / output_filename

        # Build flags
        flags = self.base_flags.copy()
        flags.append(std_flag)
        flags.extend(self._get_simd_flags(simd_level))

        # Attempt compilation
        success, compiler_output = self._compile_with_flags(
            source_code, output_path, flags
        )

        compilation_time = time.time() - start_time

        if success:
            return CompilationResult(
                status=CompilationStatus.SUCCESS,
                binary_path=output_path,
                simd_level=simd_level,
                compiler_output=compiler_output,
                compilation_time_seconds=compilation_time,
            )
        else:
            return CompilationResult(
                status=CompilationStatus.FAILED,
                binary_path=None,
                simd_level=None,
                compiler_output=compiler_output,
                error_message=f"Compilation failed:\n{compiler_output}",
                compilation_time_seconds=compilation_time,
            )

    def _is_simd_supported(self, simd_level: SIMDLevel) -> bool:
        """
        Check if SIMD level is supported by CPU.

        Args:
            simd_level: SIMD level to check

        Returns:
            True if supported
        """
        if simd_level == SIMDLevel.AVX512:
            return self.cpu_features.has_avx512f and self.cpu_features.has_avx512dq
        elif simd_level == SIMDLevel.AVX2:
            return self.cpu_features.has_avx2
        elif simd_level == SIMDLevel.AVX:
            return self.cpu_features.has_avx
        elif simd_level == SIMDLevel.SSE42:
            return self.cpu_features.has_sse42
        elif simd_level == SIMDLevel.NONE:
            return True
        else:
            return False

    def cleanup(self):
        """Remove all compiled binaries."""
        if self.output_dir.exists():
            for file in self.output_dir.glob("*.so"):
                file.unlink()


def compile_kernel(
    source_code: str,
    kernel_id: str = "kernel",
    language: str = "c",
    preferred_compiler: str = "gcc",
) -> CompilationResult:
    """
    Convenience function to compile a kernel with progressive SIMD fallback.

    Args:
        source_code: Kernel source code
        kernel_id: Unique identifier for kernel
        language: Source language ("c" or "cpp")
        preferred_compiler: Preferred compiler ("gcc" or "clang")

    Returns:
        CompilationResult
    """
    compiler = KernelCompiler(preferred_compiler=preferred_compiler)
    return compiler.compile_progressive(source_code, kernel_id, language)
