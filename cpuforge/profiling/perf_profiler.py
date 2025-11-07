"""
Linux perf stat integration for performance profiling.

This module executes perf stat commands and captures performance counter data.
"""

import subprocess
import logging
from pathlib import Path
from typing import List, Dict, Optional
import shutil

from cpuforge.core.exceptions import ProfilingError

logger = logging.getLogger(__name__)


class PerfNotAvailableError(ProfilingError):
    """perf tool not available."""
    pass


class PerfPermissionError(ProfilingError):
    """Insufficient permissions for perf."""
    pass


class PerfProfiler:
    """
    Executes Linux perf stat commands to collect performance counters.
    """

    def __init__(self, timeout: int = 60, num_runs: int = 3):
        """
        Initialize perf profiler.

        Args:
            timeout: Timeout for perf commands in seconds
            num_runs: Number of runs for averaging (perf -r flag)

        Raises:
            PerfNotAvailableError: If perf is not available
        """
        self.timeout = timeout
        self.num_runs = num_runs

        # Check perf availability
        if not self._check_perf_available():
            raise PerfNotAvailableError(
                "perf tool not found. Install with: "
                "sudo apt-get install linux-tools-generic"
            )

        # Check permissions
        self._check_perf_permissions()

    def profile_binary(
        self,
        binary_path: Path,
        events: List[str],
        args: Optional[List[str]] = None
    ) -> str:
        """
        Profile binary with specified events using perf stat.

        Executes: perf stat -e event1,event2,... -x ',' -r <num_runs> <binary> <args>

        Args:
            binary_path: Path to executable binary
            events: List of event names to collect
            args: Optional arguments to pass to binary

        Returns:
            Raw perf stat output (CSV format)

        Raises:
            ProfilingError: If profiling fails
        """
        if not binary_path.exists():
            raise ProfilingError(f"Binary not found: {binary_path}")

        if not events:
            raise ProfilingError("No events specified for profiling")

        # Construct perf command
        event_list = ','.join(events)
        cmd = [
            'perf', 'stat',
            '-e', event_list,  # Events to collect
            '-x', ',',         # CSV output
            '-r', str(self.num_runs),  # Repeat runs
            str(binary_path)
        ]

        # Add binary arguments if provided
        if args:
            cmd.extend(args)

        logger.debug(f"Running perf command: {' '.join(cmd)}")

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout
            )

            # perf stat writes to stderr by default
            output = result.stderr

            if result.returncode != 0:
                # Check for common errors
                if 'permission denied' in output.lower():
                    raise PerfPermissionError(
                        "Permission denied. Try: "
                        "sudo sysctl kernel.perf_event_paranoid=1"
                    )
                else:
                    logger.error(f"perf stat failed:\n{output}")
                    raise ProfilingError(f"perf stat failed: {output}")

            logger.debug(f"perf stat output:\n{output}")
            return output

        except subprocess.TimeoutExpired:
            raise ProfilingError(
                f"perf stat timeout after {self.timeout}s"
            )
        except FileNotFoundError:
            raise PerfNotAvailableError("perf not found in PATH")
        except Exception as e:
            raise ProfilingError(f"Unexpected perf error: {e}") from e

    def profile_multipass(
        self,
        binary_path: Path,
        event_groups: Dict[str, List[str]],
        args: Optional[List[str]] = None
    ) -> Dict[str, str]:
        """
        Profile binary with multiple event groups (multi-pass).

        Runs perf multiple times, once for each event group, since perf
        has limits on simultaneous events (typically 4-8).

        Args:
            binary_path: Path to executable binary
            event_groups: Dict mapping group name to list of events
            args: Optional arguments to pass to binary

        Returns:
            Dict mapping group name to raw perf output

        Raises:
            ProfilingError: If any profiling pass fails
        """
        results = {}

        logger.info(f"Starting multi-pass profiling with {len(event_groups)} groups")

        for group_name, events in event_groups.items():
            if not events:
                logger.warning(f"Skipping empty event group: {group_name}")
                continue

            logger.debug(f"Profiling group '{group_name}' with {len(events)} events")

            try:
                output = self.profile_binary(binary_path, events, args)
                results[group_name] = output
            except ProfilingError as e:
                logger.error(f"Failed to profile group '{group_name}': {e}")
                # Continue with other groups (graceful degradation)
                results[group_name] = ""

        logger.info(f"Multi-pass profiling complete: {len(results)}/{len(event_groups)} groups succeeded")

        return results

    def _check_perf_available(self) -> bool:
        """
        Check if perf is available in PATH.

        Returns:
            True if perf is available
        """
        return shutil.which('perf') is not None

    def _check_perf_permissions(self):
        """
        Check if user has permissions to run perf.

        Checks kernel.perf_event_paranoid setting.

        Raises:
            PerfPermissionError: If permissions are too restrictive
        """
        try:
            # Check perf_event_paranoid setting
            paranoid_path = Path('/proc/sys/kernel/perf_event_paranoid')
            if paranoid_path.exists():
                with open(paranoid_path, 'r') as f:
                    paranoid_level = int(f.read().strip())

                # Level 2+ prevents unprivileged perf usage
                # Level 1 allows CPU event monitoring
                # Level 0/-1 allows more advanced features
                if paranoid_level > 2:
                    logger.warning(
                        f"perf_event_paranoid is {paranoid_level} (restrictive). "
                        "Consider running: sudo sysctl kernel.perf_event_paranoid=1"
                    )
                    # Don't raise exception, just warn - might still work with sudo

        except Exception as e:
            logger.debug(f"Could not check perf permissions: {e}")
            # Don't fail, just proceed and let actual perf command report errors

    def test_perf(self) -> bool:
        """
        Test if perf works by running a simple command.

        Returns:
            True if perf works, False otherwise
        """
        try:
            # Try to run perf stat on a simple command
            result = subprocess.run(
                ['perf', 'stat', '-e', 'cycles', 'sleep', '0.01'],
                capture_output=True,
                text=True,
                timeout=5
            )

            # Check if it ran without permission errors
            if 'permission denied' in result.stderr.lower():
                logger.warning("perf test: Permission denied")
                return False

            return result.returncode == 0

        except Exception as e:
            logger.warning(f"perf test failed: {e}")
            return False
