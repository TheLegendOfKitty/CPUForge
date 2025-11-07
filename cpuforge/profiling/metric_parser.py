"""
Parser for Linux perf stat output.

This module parses performance counter data from perf stat and converts
it into structured RawCounters dataclasses.
"""

import re
import logging
from typing import Dict, Optional

from cpuforge.core.types import RawCounters
from cpuforge.core.exceptions import ProfilingError

logger = logging.getLogger(__name__)


class MetricParser:
    """
    Parses perf stat output (CSV format) into RawCounters.
    """

    # Mapping from perf event names to RawCounters fields
    EVENT_MAPPING = {
        # Core execution
        'cycles': 'cycles',
        'cpu-cycles': 'cycles',
        'cpu_core/cycles/': 'cycles',
        'instructions': 'instructions',
        'cpu_core/instructions/': 'instructions',

        # Cache events
        'L1-dcache-loads': 'l1_dcache_loads',
        'l1d-loads': 'l1_dcache_loads',
        'L1-dcache-load-misses': 'l1_dcache_load_misses',
        'l1d-load-misses': 'l1_dcache_load_misses',
        'L1-dcache-stores': 'l1_dcache_stores',
        'l1d-stores': 'l1_dcache_stores',

        # LLC (L3) events
        'LLC-loads': 'llc_loads',
        'l3-loads': 'llc_loads',
        'last-level-cache-loads': 'llc_loads',
        'LLC-load-misses': 'llc_load_misses',
        'l3-load-misses': 'llc_load_misses',
        'last-level-cache-load-misses': 'llc_load_misses',

        # Branch events
        'branches': 'branches',
        'branch-instructions': 'branches',
        'branch-misses': 'branch_misses',

        # Pipeline stalls
        'stalled-cycles-frontend': 'stalled_cycles_frontend',
        'stalled-cycles-backend': 'stalled_cycles_backend',

        # TLB events
        'dTLB-loads': 'dtlb_loads',
        'dtlb-loads': 'dtlb_loads',
        'dTLB-load-misses': 'dtlb_load_misses',
        'dtlb-load-misses': 'dtlb_load_misses',
    }

    @staticmethod
    def parse_perf_output(raw_output: str) -> Dict[str, int]:
        """
        Parse perf stat output (CSV format with -x ',').

        CSV format:
        <value>,<unit>,<event_name>,<runtime>,<pct>

        Args:
            raw_output: Raw perf stat output string

        Returns:
            Dict mapping event names to counter values

        Raises:
            ProfilingError: If parsing fails
        """
        counters = {}

        for line in raw_output.strip().split('\n'):
            if not line.strip():
                continue

            # Skip comment lines
            if line.startswith('#'):
                continue

            try:
                event_name, value = MetricParser._parse_csv_line(line)
                if event_name:
                    counters[event_name] = value
            except Exception as e:
                logger.debug(f"Failed to parse line: {line} - {e}")
                continue

        return counters

    @staticmethod
    def _parse_csv_line(line: str) -> tuple[Optional[str], int]:
        """
        Parse a single CSV line from perf stat.

        Args:
            line: CSV line

        Returns:
            Tuple of (event_name, value) or (None, 0) if parsing fails
        """
        parts = line.strip().split(',')

        if len(parts) < 3:
            return None, 0

        value_str = parts[0].strip()
        # parts[1] is unit (empty for counts)
        event_name = parts[2].strip()

        # Handle special cases
        if '<not' in value_str.lower() or 'counted' in value_str.lower():
            logger.debug(f"Event '{event_name}' not counted")
            return event_name, 0

        # Remove any comma separators in numbers (e.g., "1,234,567")
        value_str = value_str.replace(',', '')

        try:
            # perf can output floats for some metrics, convert to int
            value = int(float(value_str))
        except ValueError:
            logger.debug(f"Failed to parse value '{value_str}' for event '{event_name}'")
            return event_name, 0

        return event_name, value

    @staticmethod
    def merge_multipass_results(group_results: Dict[str, str]) -> Dict[str, int]:
        """
        Merge results from multiple perf runs (multi-pass profiling).

        Args:
            group_results: Dict mapping group name to raw perf output

        Returns:
            Combined counter dictionary
        """
        merged = {}

        for group_name, raw_output in group_results.items():
            counters = MetricParser.parse_perf_output(raw_output)

            for event_name, value in counters.items():
                if event_name in merged:
                    logger.warning(
                        f"Event '{event_name}' appears in multiple groups, "
                        f"using first occurrence"
                    )
                else:
                    merged[event_name] = value

        return merged

    @staticmethod
    def to_raw_counters(counter_dict: Dict[str, int], execution_time: float) -> RawCounters:
        """
        Convert parsed counter dict to RawCounters dataclass.

        Maps event names to RawCounters fields using EVENT_MAPPING.

        Args:
            counter_dict: Dict mapping event names to values
            execution_time: Execution time in seconds

        Returns:
            RawCounters instance
        """
        # Initialize all fields to 0 (only fields that exist in RawCounters)
        raw_counters_data = {
            'cycles': 0,
            'instructions': 0,
            'l1_dcache_loads': 0,
            'l1_dcache_load_misses': 0,
            'l1_dcache_stores': 0,
            'llc_loads': 0,
            'llc_load_misses': 0,
            'branches': 0,
            'branch_misses': 0,
            'stalled_cycles_frontend': 0,
            'stalled_cycles_backend': 0,
            'dtlb_loads': 0,
            'dtlb_load_misses': 0,
            'execution_time_seconds': execution_time,
            'other_counters': {},
        }

        # Map events to fields
        for event_name, value in counter_dict.items():
            field_name = MetricParser._map_event_to_field(event_name)
            if field_name:
                # Aggregate values for the same field (e.g., cpu_core and cpu_atom)
                raw_counters_data[field_name] += value
            else:
                # Store unmapped events in other_counters (e.g., SIMD events)
                raw_counters_data['other_counters'][event_name] = value
                logger.debug(f"Unmapped event '{event_name}' stored in other_counters")

        return RawCounters(**raw_counters_data)

    @staticmethod
    def _map_event_to_field(event_name: str) -> Optional[str]:
        """
        Map event name to RawCounters field name.

        Handles various event name formats including hybrid CPU architectures.

        Args:
            event_name: Event name from perf

        Returns:
            Field name or None if not mapped
        """
        # Direct lookup first
        if event_name in MetricParser.EVENT_MAPPING:
            return MetricParser.EVENT_MAPPING[event_name]

        # Handle hybrid CPU events (e.g., cpu_core/cycles/u, cpu_atom/cycles/u)
        # Extract base event name
        if '/' in event_name:
            # Remove cpu_core/, cpu_atom/ prefix and /u suffix
            parts = event_name.split('/')
            if len(parts) >= 2:
                base_event = parts[1]  # e.g., 'cycles' from 'cpu_core/cycles/u'

                # Try to map base event
                if base_event in MetricParser.EVENT_MAPPING:
                    return MetricParser.EVENT_MAPPING[base_event]

        return None

    @staticmethod
    def extract_execution_time(raw_output: str) -> Optional[float]:
        """
        Extract execution time from perf stat output.

        Perf stat typically includes a line like:
        "0.123456789 seconds time elapsed"

        Args:
            raw_output: Raw perf stat output

        Returns:
            Execution time in seconds, or None if not found
        """
        # Look for timing information
        time_pattern = r'([\d.]+)\s+seconds\s+time\s+elapsed'
        match = re.search(time_pattern, raw_output)

        if match:
            try:
                return float(match.group(1))
            except ValueError:
                logger.warning(f"Failed to parse execution time: {match.group(1)}")
                return None

        logger.debug("Execution time not found in perf output")
        return None
