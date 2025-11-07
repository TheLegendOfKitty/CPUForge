"""
CPU capability detection for SIMD features and cache information.
"""

import subprocess
import re
from typing import Dict, Optional
from pathlib import Path

from ..core.types import CPUFeatures, CacheInfo, SIMDLevel, CPUInfo
from ..core.exceptions import SystemRequirementError


class CapabilityDetector:
    """Detect CPU capabilities and system features."""

    @staticmethod
    def detect_cpu_features() -> CPUFeatures:
        """
        Detect CPU features including SIMD support.

        Returns:
            CPUFeatures object

        Raises:
            SystemRequirementError: If CPU info cannot be read
        """
        try:
            # Read /proc/cpuinfo
            with open("/proc/cpuinfo", "r") as f:
                cpuinfo = f.read()

            # Extract vendor
            vendor_match = re.search(r"vendor_id\s+:\s+(\S+)", cpuinfo)
            vendor = vendor_match.group(1) if vendor_match else "Unknown"

            # Extract model
            model_match = re.search(r"model name\s+:\s+(.+)", cpuinfo)
            model = model_match.group(1).strip() if model_match else "Unknown"

            # Count cores and threads
            cpu_cores = len(re.findall(r"processor\s+:", cpuinfo))
            physical_id_matches = re.findall(r"physical id\s+:\s+(\d+)", cpuinfo)
            cores = len(set(physical_id_matches)) if physical_id_matches else cpu_cores

            # Extract flags
            flags_match = re.search(r"flags\s+:\s+(.+)", cpuinfo)
            flags = flags_match.group(1).split() if flags_match else []
            flags_set = set(flags)

            # Check SIMD support
            has_sse42 = "sse4_2" in flags_set
            has_avx = "avx" in flags_set
            has_avx2 = "avx2" in flags_set
            has_avx512f = "avx512f" in flags_set
            has_avx512dq = "avx512dq" in flags_set
            has_fma = "fma" in flags_set

            # Determine max SIMD level
            if has_avx512f and has_avx512dq:
                max_simd_level = SIMDLevel.AVX512
            elif has_avx2:
                max_simd_level = SIMDLevel.AVX2
            elif has_avx:
                max_simd_level = SIMDLevel.AVX
            elif has_sse42:
                max_simd_level = SIMDLevel.SSE42
            else:
                max_simd_level = SIMDLevel.NONE

            # Try to detect microarchitecture
            microarch = CapabilityDetector._guess_microarchitecture(vendor, model, flags_set)

            return CPUFeatures(
                vendor=vendor,
                model=model,
                microarchitecture=microarch,
                cores=cores,
                threads=cpu_cores,
                has_sse42=has_sse42,
                has_avx=has_avx,
                has_avx2=has_avx2,
                has_avx512f=has_avx512f,
                has_avx512dq=has_avx512dq,
                has_fma=has_fma,
                max_simd_level=max_simd_level,
            )

        except Exception as e:
            raise SystemRequirementError(f"Failed to detect CPU features: {e}")

    @staticmethod
    def _guess_microarchitecture(vendor: str, model: str, flags: set) -> Optional[str]:
        """Guess CPU microarchitecture from vendor, model, and flags."""
        model_lower = model.lower()

        if "GenuineIntel" in vendor or "Intel" in vendor:
            if "sapphire rapids" in model_lower or "spr" in model_lower:
                return "Sapphire Rapids"
            elif "ice lake" in model_lower:
                return "Ice Lake"
            elif "cascade lake" in model_lower:
                return "Cascade Lake"
            elif "skylake" in model_lower or "avx512" in " ".join(flags):
                return "Skylake"
            elif "haswell" in model_lower or "broadwell" in model_lower:
                return "Haswell/Broadwell"
            elif "avx2" in flags:
                return "Haswell or newer"
            elif "avx" in flags:
                return "Sandy Bridge or newer"

        elif "AuthenticAMD" in vendor or "AMD" in vendor:
            if "ryzen" in model_lower or "epyc" in model_lower:
                if "avx512" in " ".join(flags):
                    return "Zen 4 or newer"
                elif "avx2" in flags:
                    return "Zen 2/3"
                else:
                    return "Zen or newer"

        return None

    @staticmethod
    def detect_cache_info() -> CacheInfo:
        """
        Detect CPU cache hierarchy information.

        Returns:
            CacheInfo object

        Raises:
            SystemRequirementError: If cache info cannot be read
        """
        try:
            # Use lscpu for cache information
            result = subprocess.run(
                ["lscpu", "--bytes"],
                capture_output=True,
                text=True,
                check=True,
                timeout=5,
            )
            output = result.stdout

            # Parse cache sizes
            l1d_match = re.search(r"L1d cache:\s+(\d+)", output)
            l1i_match = re.search(r"L1i cache:\s+(\d+)", output)
            l2_match = re.search(r"L2 cache:\s+(\d+)", output)
            l3_match = re.search(r"L3 cache:\s+(\d+)", output)

            l1d_size_bytes = int(l1d_match.group(1)) if l1d_match else 32 * 1024
            l1i_size_bytes = int(l1i_match.group(1)) if l1i_match else 32 * 1024
            l2_size_bytes = int(l2_match.group(1)) if l2_match else 256 * 1024
            l3_size_bytes = int(l3_match.group(1)) if l3_match else 8 * 1024 * 1024

            # Convert to KB
            l1d_size_kb = l1d_size_bytes // 1024
            l1i_size_kb = l1i_size_bytes // 1024
            l2_size_kb = l2_size_bytes // 1024
            l3_size_kb = l3_size_bytes // 1024

            # Cache line size is typically 64 bytes on x86-64
            cache_line_size = 64

            return CacheInfo(
                l1d_size_kb=l1d_size_kb,
                l1i_size_kb=l1i_size_kb,
                l2_size_kb=l2_size_kb,
                l3_size_kb=l3_size_kb,
                cache_line_size=cache_line_size,
            )

        except subprocess.TimeoutExpired:
            raise SystemRequirementError("lscpu command timed out")
        except subprocess.CalledProcessError as e:
            raise SystemRequirementError(f"lscpu command failed: {e}")
        except Exception as e:
            raise SystemRequirementError(f"Failed to detect cache info: {e}")

    @staticmethod
    def estimate_peak_bandwidth() -> float:
        """
        Estimate peak memory bandwidth in GB/s.

        This is a rough estimate based on CPU generation.
        For accurate measurements, use STREAM benchmark or similar.

        Returns:
            Estimated peak bandwidth in GB/s
        """
        features = CapabilityDetector.detect_cpu_features()

        # Rough estimates based on typical values
        if features.has_avx512f:
            # Modern servers: 100-200 GB/s
            return 150.0
        elif features.has_avx2:
            # Mainstream DDR4: 40-60 GB/s
            return 50.0
        elif features.has_avx:
            # Older DDR3: 25-40 GB/s
            return 30.0
        else:
            # Very old systems
            return 20.0

    @staticmethod
    def detect_cpu_info() -> CPUInfo:
        """
        Detect complete CPU information.

        Returns:
            CPUInfo object with features, cache, and bandwidth
        """
        features = CapabilityDetector.detect_cpu_features()
        cache = CapabilityDetector.detect_cache_info()
        bandwidth = CapabilityDetector.estimate_peak_bandwidth()

        return CPUInfo(
            features=features,
            cache=cache,
            peak_bandwidth_gb_s=bandwidth,
        )

    @staticmethod
    def get_optimal_compiler_flags(simd_level: SIMDLevel) -> list[str]:
        """
        Get compiler flags for specified SIMD level.

        Args:
            simd_level: Desired SIMD level

        Returns:
            List of compiler flags
        """
        base_flags = ["-O3", "-march=native", "-ffast-math"]

        if simd_level == SIMDLevel.AVX512:
            return base_flags + ["-mavx512f", "-mavx512dq"]
        elif simd_level == SIMDLevel.AVX2:
            return base_flags + ["-mavx2", "-mfma"]
        elif simd_level == SIMDLevel.AVX:
            return base_flags + ["-mavx"]
        elif simd_level == SIMDLevel.SSE42:
            return base_flags + ["-msse4.2"]
        else:
            return base_flags

    @staticmethod
    def check_system_requirements() -> Dict[str, bool]:
        """
        Check if all system requirements are met.

        Returns:
            Dictionary mapping requirement name to availability
        """
        requirements = {}

        # Check for compilers
        for compiler in ["gcc", "clang"]:
            try:
                subprocess.run(
                    [compiler, "--version"],
                    capture_output=True,
                    check=True,
                    timeout=5,
                )
                requirements[compiler] = True
            except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
                requirements[compiler] = False

        # Check for perf
        try:
            subprocess.run(
                ["perf", "--version"],
                capture_output=True,
                check=True,
                timeout=5,
            )
            requirements["perf"] = True
        except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
            requirements["perf"] = False

        # Check for lscpu
        try:
            subprocess.run(
                ["lscpu"],
                capture_output=True,
                check=True,
                timeout=5,
            )
            requirements["lscpu"] = True
        except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
            requirements["lscpu"] = False

        return requirements
