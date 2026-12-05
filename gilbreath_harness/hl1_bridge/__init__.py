"""Track 4: Prime-difference obstruction scanner and HL1 k-tuple bridge."""

from .ktuple_bridge import (
    AdmissibilityResult,
    PatternBridgeResult,
    check_admissibility,
    check_alternating_gap_obstruction,
    check_ap_obstruction,
    difference_triangle,
    find_prime_realization,
    primorial,
    synthesize_obstruction_tuple,
)
from .obstruction_scanner import (
    BlockWitness,
    DepthObstructionSummary,
    PrimeScanReport,
    ZeroRunWitness,
    find_longest_0d_block,
    find_longest_zero_run,
    scan_prime_obstructions,
    segmented_sieve,
)

__all__ = [
    "AdmissibilityResult",
    "BlockWitness",
    "DepthObstructionSummary",
    "PatternBridgeResult",
    "PrimeScanReport",
    "ZeroRunWitness",
    "check_admissibility",
    "check_alternating_gap_obstruction",
    "check_ap_obstruction",
    "difference_triangle",
    "find_longest_0d_block",
    "find_longest_zero_run",
    "find_prime_realization",
    "primorial",
    "scan_prime_obstructions",
    "segmented_sieve",
    "synthesize_obstruction_tuple",
]
