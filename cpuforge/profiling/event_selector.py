"""
Event selection and validation for performance profiling.

This module loads profiling configuration and validates hardware event availability.
"""

import subprocess
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Set
import yaml

from cpuforge.core.exceptions import ProfilingError

logger = logging.getLogger(__name__)


class EventSelector:
    """
    Selects and validates hardware performance events for profiling.

    This class loads profiling configuration from YAML and validates
    which events are available on the current system.
    """

    def __init__(self, config_path: Optional[Path] = None):
        """
        Initialize event selector.

        Args:
            config_path: Path to profiling_events.yaml. If None, uses default.
        """
        if config_path is None:
            # Default to config/profiling_events.yaml relative to project root
            config_path = Path(__file__).parent.parent.parent / "config" / "profiling_events.yaml"

        self.config_path = Path(config_path)
        if not self.config_path.exists():
            raise ProfilingError(f"Config file not found: {self.config_path}")

        self.config = self._load_config()
        self._available_events_cache: Optional[Set[str]] = None

    def _load_config(self) -> dict:
        """Load YAML configuration."""
        try:
            with open(self.config_path, 'r') as f:
                config = yaml.safe_load(f)
            return config
        except Exception as e:
            raise ProfilingError(f"Failed to load config: {e}") from e

    def get_event_groups(self) -> Dict[str, List[str]]:
        """
        Get all event groups for multi-pass profiling.

        Returns:
            Dict mapping group name to list of events
        """
        return self.config.get('event_groups', {})

    def get_critical_metrics(self) -> List[str]:
        """
        Get list of critical metrics (raw + derived).

        Returns:
            List of critical metric names
        """
        return self.config.get('critical_metrics', [])

    def validate_events(self) -> Tuple[List[str], List[str]]:
        """
        Check which events are available on this system.

        Returns:
            Tuple of (available_events, unavailable_events)
        """
        all_events = self._get_all_events()
        available = []
        unavailable = []

        for event in all_events:
            if self._is_event_available(event):
                available.append(event)
            else:
                unavailable.append(event)
                logger.warning(f"Event '{event}' not available on this system")

        return available, unavailable

    def get_validated_event_groups(self) -> Dict[str, List[str]]:
        """
        Get event groups with only available events (graceful degradation).

        Returns:
            Dict mapping group name to list of available events
        """
        event_groups = self.get_event_groups()
        available_events = self._get_available_events()

        validated_groups = {}
        for group_name, events in event_groups.items():
            validated_events = [e for e in events if e in available_events]
            if validated_events:
                validated_groups[group_name] = validated_events
            else:
                logger.warning(f"Event group '{group_name}' has no available events")

        return validated_groups

    def _get_all_events(self) -> List[str]:
        """Get all events from all groups."""
        all_events = []
        for events in self.get_event_groups().values():
            all_events.extend(events)
        return list(set(all_events))  # Remove duplicates

    def _get_available_events(self) -> Set[str]:
        """Get set of available events (cached)."""
        if self._available_events_cache is None:
            available, _ = self.validate_events()
            self._available_events_cache = set(available)
        return self._available_events_cache

    def _is_event_available(self, event: str) -> bool:
        """
        Check if a specific event is available using perf list.

        Args:
            event: Event name (e.g., 'cycles', 'L1-dcache-loads')

        Returns:
            True if event is available
        """
        try:
            # Run perf list and check if event is in output
            result = subprocess.run(
                ['perf', 'list'],
                capture_output=True,
                text=True,
                timeout=10
            )

            if result.returncode != 0:
                logger.warning(f"perf list failed: {result.stderr}")
                return False

            output = result.stdout.lower()

            # Check for exact event name or common variations
            event_variations = self._get_event_variations(event)
            for variation in event_variations:
                if variation.lower() in output:
                    return True

            return False

        except subprocess.TimeoutExpired:
            logger.warning(f"perf list timeout for event '{event}'")
            return False
        except FileNotFoundError:
            raise ProfilingError("perf tool not found. Please install linux-tools.")
        except Exception as e:
            logger.warning(f"Error checking event '{event}': {e}")
            return False

    def _get_event_variations(self, event: str) -> List[str]:
        """
        Get variations of event name to check.

        Different CPU architectures may use different event names.

        Args:
            event: Base event name

        Returns:
            List of event name variations to check
        """
        variations = [event]

        # Add common variations
        if event == 'cycles':
            variations.extend(['cpu-cycles', 'cpu_core/cycles/'])
        elif event == 'instructions':
            variations.extend(['cpu_core/instructions/'])
        elif event.startswith('L1-dcache'):
            # Some systems use l1d instead of L1-dcache
            variations.append(event.replace('L1-dcache', 'l1d'))
        elif event.startswith('LLC'):
            # Some systems use l3 or last-level-cache
            variations.append(event.replace('LLC', 'l3'))
            variations.append(event.replace('LLC', 'last-level-cache'))
        elif event.startswith('dTLB'):
            # Some systems use different TLB naming
            variations.append(event.replace('dTLB', 'dtlb'))

        # For raw events (e.g., fp_arith_inst_retired.*)
        # These are Intel-specific, so check with 'r' prefix for raw encoding
        if '.' in event and 'fp_' in event:
            # These are hardware-specific, may not be available
            # We'll rely on the base check
            pass

        return variations

    def get_minimum_required_events(self) -> List[str]:
        """
        Get events that are required for profiling (fail if unavailable).

        Returns:
            List of required event names
        """
        # From config, or default to cycles + instructions
        config_min = self.config.get('profiling_config', {}).get('minimum_required_events', [])
        if config_min:
            return config_min
        return ['cycles', 'instructions']

    def check_minimum_requirements(self) -> Tuple[bool, List[str]]:
        """
        Check if minimum required events are available.

        Returns:
            Tuple of (all_available: bool, missing_events: List[str])
        """
        required = self.get_minimum_required_events()
        available_events = self._get_available_events()

        missing = [e for e in required if e not in available_events]
        return len(missing) == 0, missing
