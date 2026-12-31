"""ML-Guided Cache Eviction (Belady's OPT Approximation) simulation package."""

from .types import CacheMetrics, Trace
from .workloads import (
    generate_looping_scan_trace,
    generate_mixed_trace,
    generate_workload_shift_trace,
    generate_zipf_trace,
)
from .simulator import SimulationResult, profile_policy_memory, run_simulation

__all__ = [
    "CacheMetrics",
    "SimulationResult",
    "Trace",
    "generate_looping_scan_trace",
    "generate_mixed_trace",
    "generate_workload_shift_trace",
    "generate_zipf_trace",
    "profile_policy_memory",
    "run_simulation",
]
