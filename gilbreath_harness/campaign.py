"""Autonomous Chase–Hunter–Tao Obstruction Campaign Runner (Tracks 1 + 4).

Combines:
  (a) Track 1 Sharp Cramér Threshold Sweep:
      Sweeps the constant C in g_n <= C * (log(n + offset))^2, using exact Z3 SMT
      to prove UNSAT below N_min(C) and synthesize minimal-length counterexamples
      breaking d_k(1) = 1, escalating to seeded evolutionary search at larger N.
  (b) Track 4 Deep Prime Obstruction Scan + HL1 Comparison:
      Scans prime difference triangles across scales up to x = 10^8 at depths
      k = 1..20, tracking Odlyzko's collapse ratio K(x) / max g_n, record-length
      zero runs, and record-length {0, d}-blocks (d >= 4), and directly compares
      observed shallow records against what HL1-admissible k-tuples can force.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Any, Sequence

from gilbreath_harness.adversarial.oracle import (
    StructuralConstraints,
    analyze_sequence,
    cramer_gap_profile,
    evolve_adversarial_sequence,
    synthesize_counterexample_z3,
)
from gilbreath_harness.hl1_bridge.ktuple_bridge import synthesize_obstruction_tuple
from gilbreath_harness.hl1_bridge.obstruction_scanner import scan_prime_obstructions

DEFAULT_CAMPAIGN_PATH = Path("gilbreath_harness/results/obstruction_campaign.json")


@dataclass(frozen=True)
class CramerSweepPoint:
    """Result for a single Cramér constant C in the threshold sweep."""

    c: float
    offset: int
    fixed_prefix: tuple[int, ...]
    status: str  # "found_z3" | "found_evo" | "unsat_up_to_cap"
    min_counterexample_length: int | None
    unsat_certified_up_to: int
    method: str
    first_violation_row: int | None
    first_violation_value: int | None
    max_gap_used: int | None
    sequence: tuple[int, ...] | None
    elapsed_s: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_cramer_threshold_sweep(
    c_values: Sequence[float] = (0.4, 0.6, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.8, 2.0),
    *,
    offset: int = 3,
    fixed_prefix: tuple[int, ...] = (2, 3),
    z3_min_length: int = 5,
    z3_max_length: int = 14,
    z3_timeout_ms: int = 2_500,
    evo_lengths: Sequence[int] = (18, 26),
    evo_population: int = 40,
    evo_generations: int = 60,
    seed: int = 202607,
) -> dict[str, Any]:
    """Sweep Cramér constant C to map minimal counterexample length N_min(C) vs. C."""
    points: list[CramerSweepPoint] = []
    constraints = StructuralConstraints(fixed_prefix=fixed_prefix)
    start_len = max(z3_min_length, len(fixed_prefix) + 2)

    for idx, c_val in enumerate(c_values):
        t0 = time.perf_counter()
        profile = cramer_gap_profile(c=c_val, offset=offset, min_cap=2)
        unsat_up_to = start_len - 1
        found_point: CramerSweepPoint | None = None

        prefix_ok, _prefix_msg = profile.satisfies(fixed_prefix)
        if not prefix_ok:
            points.append(
                CramerSweepPoint(
                    c=round(float(c_val), 4),
                    offset=offset,
                    fixed_prefix=fixed_prefix,
                    status="prefix_exceeds_profile",
                    min_counterexample_length=None,
                    unsat_certified_up_to=0,
                    method="profile_check",
                    first_violation_row=None,
                    first_violation_value=None,
                    max_gap_used=None,
                    sequence=None,
                    elapsed_s=round(time.perf_counter() - t0, 3),
                )
            )
            continue

        # Phase 1: Exact Z3 SMT sweep from smallest length upward
        for length in range(start_len, z3_max_length + 1):
            res = synthesize_counterexample_z3(
                length=length,
                profile=profile,
                constraints=constraints,
                timeout_ms=z3_timeout_ms,
            )
            if res.status == "found" and res.analysis is not None:
                ok, msg = profile.satisfies(res.analysis.sequence)
                if not ok:
                    raise RuntimeError(f"Synthesized witness failed profile check: {msg}")
                verified = analyze_sequence(res.analysis.sequence)
                if not verified.breaks_gilbreath:
                    raise RuntimeError("Synthesized witness did not break Gilbreath property.")
                found_point = CramerSweepPoint(
                    c=round(float(c_val), 4),
                    offset=offset,
                    fixed_prefix=fixed_prefix,
                    status="found_z3",
                    min_counterexample_length=length,
                    unsat_certified_up_to=unsat_up_to,
                    method="z3_smt",
                    first_violation_row=verified.first_violation_row,
                    first_violation_value=verified.first_violation_value,
                    max_gap_used=max(verified.gaps) if verified.gaps else None,
                    sequence=verified.sequence,
                    elapsed_s=round(time.perf_counter() - t0, 3),
                )
                break
            if res.status == "unsat":
                unsat_up_to = length
            else:
                # Timeout — stop exact Z3 growth and escalate to evolutionary search
                break

        # Phase 2: Evolutionary search fallback for larger lengths
        if found_point is None:
            for evo_len in evo_lengths:
                if evo_len <= len(fixed_prefix) + 1:
                    continue
                evo_res = evolve_adversarial_sequence(
                    length=evo_len,
                    profile=profile,
                    objective="break_gilbreath",
                    constraints=constraints,
                    population_size=evo_population,
                    generations=evo_generations,
                    seed=seed + idx * 100 + evo_len,
                )
                if evo_res.status == "found" and evo_res.analysis is not None:
                    ok, msg = profile.satisfies(evo_res.analysis.sequence)
                    if not ok:
                        raise RuntimeError(f"Evolutionary witness failed profile check: {msg}")
                    verified = analyze_sequence(evo_res.analysis.sequence)
                    if not verified.breaks_gilbreath:
                        raise RuntimeError("Evolutionary witness did not break Gilbreath property.")
                    found_point = CramerSweepPoint(
                        c=round(float(c_val), 4),
                        offset=offset,
                        fixed_prefix=fixed_prefix,
                        status="found_evo",
                        min_counterexample_length=evo_len,
                        unsat_certified_up_to=unsat_up_to,
                        method="evolutionary_search",
                        first_violation_row=verified.first_violation_row,
                        first_violation_value=verified.first_violation_value,
                        max_gap_used=max(verified.gaps) if verified.gaps else None,
                        sequence=verified.sequence,
                        elapsed_s=round(time.perf_counter() - t0, 3),
                    )
                    break

        if found_point is None:
            found_point = CramerSweepPoint(
                c=round(float(c_val), 4),
                offset=offset,
                fixed_prefix=fixed_prefix,
                status="unsat_up_to_cap",
                min_counterexample_length=None,
                unsat_certified_up_to=unsat_up_to,
                method="z3_plus_evo",
                first_violation_row=None,
                first_violation_value=None,
                max_gap_used=None,
                sequence=None,
                elapsed_s=round(time.perf_counter() - t0, 3),
            )
        points.append(found_point)

    found_cs = [p.c for p in points if p.min_counterexample_length is not None]
    unbroken_cs = [p.c for p in points if p.status == "unsat_up_to_cap"]
    infeasible_prefix_cs = [p.c for p in points if p.status == "prefix_exceeds_profile"]
    return {
        "offset": offset,
        "fixed_prefix": list(fixed_prefix),
        "z3_max_length": z3_max_length,
        "evo_lengths": list(evo_lengths),
        "critical_threshold_c_min_broken": min(found_cs) if found_cs else None,
        "highest_c_unbroken": max(unbroken_cs) if unbroken_cs else None,
        "infeasible_prefix_cs": infeasible_prefix_cs,
        "points": [p.to_dict() for p in points],
    }


def _compare_shallow_records_with_hl1(depths_list: Sequence[Any]) -> list[dict[str, Any]]:
    """Compare observed prime records at depths k = 1, 2, 3 against HL1 k-tuple constructions."""
    comparisons: list[dict[str, Any]] = []
    for row in depths_list:
        if row.depth not in (1, 2, 3):
            continue
        entry: dict[str, Any] = {"depth": row.depth}
        if row.longest_0d_block_min2 is not None:
            blk = row.longest_0d_block_min2
            obs_hl1 = synthesize_obstruction_tuple(
                depth=row.depth,
                pattern_kind="0d_block",
                length=blk.length,
                d=blk.d,
                fixed_step=True,
            )
            next_hl1 = synthesize_obstruction_tuple(
                depth=row.depth,
                pattern_kind="0d_block",
                length=blk.length + 1,
                d=blk.d,
                fixed_step=False,
            )
            entry["observed_0d_block_min2"] = {
                "length": blk.length,
                "d": blk.d,
                "nonzero_count": blk.nonzero_count,
                "start_prime": blk.start_prime,
            }
            entry["hl1_exact_step_admissible"] = obs_hl1.realizable_by_admissible_tuple
            entry["hl1_exact_step_obstruction_primes"] = list(obs_hl1.obstruction_primes)
            entry["hl1_minimal_admissible_step"] = obs_hl1.minimal_admissible_step
            entry["hl1_next_record_length"] = blk.length + 1
            entry["hl1_next_record_admissible"] = next_hl1.realizable_by_admissible_tuple
            entry["hl1_next_record_diameter"] = (
                next_hl1.admissibility.diameter if next_hl1.admissibility is not None else None
            )
            entry["hl1_next_record_construction"] = next_hl1.construction
        if row.longest_zero_run is not None:
            zr = row.longest_zero_run
            zr_hl1 = synthesize_obstruction_tuple(
                depth=row.depth,
                pattern_kind="zero_run",
                length=zr.length + 1,
                d=6 if row.depth == 2 else 4,
                fixed_step=False,
            )
            entry["observed_zero_run"] = {
                "length": zr.length,
                "start_prime": zr.start_prime,
            }
            entry["hl1_next_zero_run_admissible"] = zr_hl1.realizable_by_admissible_tuple
            entry["hl1_next_zero_run_diameter"] = (
                zr_hl1.admissibility.diameter if zr_hl1.admissibility is not None else None
            )
        comparisons.append(entry)
    return comparisons


def run_deep_prime_obstruction_scan(
    limits: Sequence[int] = (10_000, 100_000, 1_000_000, 10_000_000, 100_000_000),
    *,
    max_scan_depth: int = 20,
    max_collapse_depth: int = 2_000,
) -> dict[str, Any]:
    """Run prime-difference obstruction scans across increasing scales x with HL1 comparison."""
    scale_reports: list[dict[str, Any]] = []
    deepest_hl1_comparison: list[dict[str, Any]] = []

    for lim in limits:
        t0 = time.perf_counter()
        rep = scan_prime_obstructions(
            limit=int(lim),
            max_scan_depth=max_scan_depth,
            max_collapse_depth=max_collapse_depth,
        )
        dt = round(time.perf_counter() - t0, 3)

        depth_records = [
            {
                "depth": d.depth,
                "max_entry": d.max_entry,
                "count_gt_2": d.count_gt_2,
                "longest_zero_run_len": d.longest_zero_run.length if d.longest_zero_run else 0,
                "longest_zero_run_prime": d.longest_zero_run.start_prime if d.longest_zero_run else None,
                "longest_0d_any": (
                    {
                        "length": d.longest_0d_block.length,
                        "d": d.longest_0d_block.d,
                        "nonzero_count": d.longest_0d_block.nonzero_count,
                        "start_prime": d.longest_0d_block.start_prime,
                    }
                    if d.longest_0d_block
                    else None
                ),
                "longest_0d_min2": (
                    {
                        "length": d.longest_0d_block_min2.length,
                        "d": d.longest_0d_block_min2.d,
                        "nonzero_count": d.longest_0d_block_min2.nonzero_count,
                        "start_prime": d.longest_0d_block_min2.start_prime,
                    }
                    if d.longest_0d_block_min2
                    else None
                ),
            }
            for d in rep.depths
        ]

        scale_reports.append(
            {
                "limit": rep.limit,
                "prime_count": rep.prime_count,
                "max_prime": rep.max_prime,
                "max_gap": rep.max_gap,
                "max_gap_prime": rep.max_gap_prime,
                "collapse_depth": rep.collapse_depth,
                "collapse_to_max_gap_ratio": rep.collapse_to_max_gap_ratio,
                "gilbreath_verified": rep.gilbreath_verified,
                "elapsed_s": dt,
                "depths": depth_records,
            }
        )
        deepest_hl1_comparison = _compare_shallow_records_with_hl1(rep.depths)

    return {
        "max_scan_depth": max_scan_depth,
        "scales": scale_reports,
        "deepest_scale_hl1_comparison": deepest_hl1_comparison,
    }


def run_full_campaign(
    *,
    output_path: Path | str | None = DEFAULT_CAMPAIGN_PATH,
    c_values: Sequence[float] = (0.4, 0.6, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.8, 2.0),
    prime_limits: Sequence[int] = (10_000, 100_000, 1_000_000, 10_000_000, 100_000_000),
    max_scan_depth: int = 20,
    z3_max_length: int = 14,
) -> dict[str, Any]:
    """Run the full Tracks 1 + 4 Chase–Hunter–Tao obstruction campaign and export JSON."""
    t0 = time.perf_counter()
    cramer_standard = run_cramer_threshold_sweep(
        c_values=c_values,
        fixed_prefix=(2, 3),
        z3_max_length=z3_max_length,
    )
    cramer_prime_prefix = run_cramer_threshold_sweep(
        c_values=c_values,
        fixed_prefix=(2, 3, 5, 7, 11),
        z3_max_length=z3_max_length,
    )
    prime_scan = run_deep_prime_obstruction_scan(
        limits=prime_limits,
        max_scan_depth=max_scan_depth,
    )

    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "campaign": "chase_hunter_tao_obstruction_campaign",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "cramer_threshold_sweep_prefix_2_3": cramer_standard,
        "cramer_threshold_sweep_prefix_primes_5": cramer_prime_prefix,
        "deep_prime_obstruction_scan": prime_scan,
    }

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    return payload


def main() -> None:
    report = run_full_campaign()
    print(f"Exported obstruction campaign report to {DEFAULT_CAMPAIGN_PATH} ({report['elapsed_s']}s)")
    s1 = report["cramer_threshold_sweep_prefix_2_3"]
    s2 = report["cramer_threshold_sweep_prefix_primes_5"]
    print(
        f"Cramér threshold (prefix (2,3)): min broken C = {s1['critical_threshold_c_min_broken']}, "
        f"highest unbroken C = {s1['highest_c_unbroken']}"
    )
    print(
        f"Cramér threshold (prefix (2,3,5,7,11)): min broken C = {s2['critical_threshold_c_min_broken']}, "
        f"highest unbroken C = {s2['highest_c_unbroken']}"
    )
    for sc in report["deep_prime_obstruction_scan"]["scales"]:
        print(
            f"  x={sc['limit']:>11,}: pi={sc['prime_count']:>9,}, max_gap={sc['max_gap']:>3}, "
            f"K={sc['collapse_depth']:>3}, K/max_gap={sc['collapse_to_max_gap_ratio']:.4f} ({sc['elapsed_s']}s)"
        )


if __name__ == "__main__":
    main()
