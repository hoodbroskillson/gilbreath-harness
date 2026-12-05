"""Unified CLI for the 4-track Gilbreath's Conjecture harness.

Usage:
    uv run python -m gilbreath_harness.cli scan-primes --limit 1000000
    uv run python -m gilbreath_harness.cli check-ktuple --offsets 0,2,6,8
    uv run python -m gilbreath_harness.cli check-ktuple --depth 2 --kind 0d_block --length 6 --step 4
    uv run python -m gilbreath_harness.cli adversarial --help
    uv run python -m gilbreath_harness.cli continuous --help
    uv run python -m gilbreath_harness.cli verify --help
"""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, Sequence

from .hl1_bridge.ktuple_bridge import (
    check_admissibility,
    check_alternating_gap_obstruction,
    find_prime_realization,
    synthesize_obstruction_tuple,
)
from .hl1_bridge.obstruction_scanner import scan_prime_obstructions


def _parse_int_csv(raw: str) -> tuple[int, ...]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("Expected comma-separated integers")
    try:
        return tuple(int(p) for p in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid integer list: {raw!r}") from exc


def _cmd_scan_primes(args: argparse.Namespace) -> int:
    report = scan_prime_obstructions(
        limit=args.limit,
        max_scan_depth=args.max_depth,
        max_collapse_depth=args.max_collapse_depth,
    )
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
        return 0

    print(f"=== Gilbreath Prime-Difference Obstruction Scan (x = {report.limit:,}) ===")
    print(f"Primes pi(x):      {report.prime_count:,} (max prime = {report.max_prime})")
    print(f"Max prime gap:     {report.max_gap} (at p = {report.max_gap_prime})")
    print(f"Collapse depth K:  {report.collapse_depth}")
    if report.collapse_to_max_gap_ratio is not None:
        print(f"Ratio K / max_gap: {report.collapse_to_max_gap_ratio:.4f}")
    print(f"Gilbreath holds:   {report.gilbreath_verified}")
    print()
    print(
        f"{'k':>3} | {'max':>5} | {'#>2':>7} | {'zero_run':>12} | "
        f"{'{0,d} any (d>=4)':>20} | {'{0,d} >=2x d':>20}"
    )
    print("-" * 82)
    for row in report.depths:
        zr = (
            f"{row.longest_zero_run.length} @ p={row.longest_zero_run.start_prime}"
            if row.longest_zero_run is not None
            else "0"
        )
        b1 = (
            f"L={row.longest_0d_block.length} (d={row.longest_0d_block.d}, x{row.longest_0d_block.nonzero_count})"
            if row.longest_0d_block is not None
            else "-"
        )
        b2 = (
            f"L={row.longest_0d_block_min2.length} (d={row.longest_0d_block_min2.d}, x{row.longest_0d_block_min2.nonzero_count})"
            if row.longest_0d_block_min2 is not None
            else "-"
        )
        print(
            f"{row.depth:>3} | {row.max_entry:>5} | {row.count_gt_2:>7} | "
            f"{zr:>12} | {b1:>20} | {b2:>20}"
        )
    return 0


def _cmd_check_ktuple(args: argparse.Namespace) -> int:
    payload: dict[str, Any]

    if args.offsets is not None:
        adm = check_admissibility(args.offsets)
        realization = (
            find_prime_realization(args.offsets, search_limit=args.search_limit)
            if args.find_primes and adm.is_admissible
            else None
        )
        payload = {
            "mode": "admissibility",
            "result": adm.to_dict(),
            "prime_realization": list(realization) if realization is not None else None,
        }
        if args.json:
            print(json.dumps(payload, indent=2))
            return 0
        print(f"Tuple H = {adm.offsets} (k={adm.k}, diameter={adm.diameter})")
        print(f"HL1-admissible: {adm.is_admissible}")
        if not adm.is_admissible:
            print(f"Modular obstruction prime(s): {adm.obstruction_primes}")
        if realization is not None:
            print(f"Smallest prime realization <= {args.search_limit}: {realization}")
        return 0

    if args.alt_gaps is not None:
        if len(args.alt_gaps) != 2:
            print("Error: --alt-gaps expects exactly two even integers a,b", file=sys.stderr)
            return 2
        res = check_alternating_gap_obstruction(
            num_primes=args.length + 2,
            gap_a=args.alt_gaps[0],
            gap_b=args.alt_gaps[1],
        )
    else:
        res = synthesize_obstruction_tuple(
            depth=args.depth,
            pattern_kind=args.kind,
            length=args.length,
            d=args.step,
            fixed_step=not args.allow_primorial_step,
        )

    if args.json:
        print(json.dumps(res.to_dict(), indent=2))
        return 0

    print(f"Target: depth={res.depth}, kind={res.pattern_kind}, length={res.target_length}, d={res.d}")
    print(f"Construction:   {res.construction}")
    print(f"HL1-admissible: {res.realizable_by_admissible_tuple}")
    if res.structural_obstruction:
        print(f"Structural obstruction: {res.structural_obstruction}")
    if res.obstruction_primes:
        print(f"Modular obstruction prime(s): {res.obstruction_primes}")
    if res.minimal_admissible_step is not None:
        print(f"Minimal admissible AP step:   {res.minimal_admissible_step}")
    if res.witness_offsets is not None:
        print(f"Witness offsets H: {res.witness_offsets}")
        print(f"Witness gaps:      {res.witness_gaps}")
        print(f"Row k={res.depth} slice:    {res.target_row_slice}")
    return 0


def _lazy_import(module_name: str) -> Any | None:
    try:
        return importlib.import_module(module_name)
    except Exception:
        return None


def _cmd_adversarial(args: argparse.Namespace) -> int:
    """Lazy-imported hook into Track 1 (gilbreath_harness.adversarial)."""
    mod = _lazy_import("gilbreath_harness.adversarial")
    if mod is None:
        print(
            "Track 1 (gilbreath_harness.adversarial) is not available yet.",
            file=sys.stderr,
        )
        return 1
    if hasattr(mod, "cli_main"):
        return int(mod.cli_main(args.extra) or 0)
    oracle = _lazy_import("gilbreath_harness.adversarial.oracle")
    lyap = _lazy_import("gilbreath_harness.adversarial.lyapunov")
    available = [
        name
        for name, m in (("oracle", oracle), ("lyapunov", lyap))
        if m is not None
    ]
    print(f"Track 1 (adversarial) loaded. Available modules: {', '.join(available) or 'package only'}")
    print("Run `uv run pytest gilbreath_harness/tests/test_adversarial.py -v` for full Track 1 verification.")
    return 0


def _cmd_continuous(args: argparse.Namespace) -> int:
    """Lazy-imported hook into Track 2 (gilbreath_harness.continuous)."""
    mod = _lazy_import("gilbreath_harness.continuous")
    if mod is None:
        print(
            "Track 2 (gilbreath_harness.continuous) is not available yet.",
            file=sys.stderr,
        )
        return 1
    if hasattr(mod, "cli_main"):
        return int(mod.cli_main(args.extra) or 0)
    interval_mod = _lazy_import("gilbreath_harness.continuous.interval_model")
    cramer_mod = _lazy_import("gilbreath_harness.continuous.cramer_model")
    available = [
        name
        for name, m in (("interval_model", interval_mod), ("cramer_model", cramer_mod))
        if m is not None
    ]
    print(f"Track 2 (continuous) loaded. Available modules: {', '.join(available) or 'package only'}")
    print("Run `uv run pytest gilbreath_harness/tests/test_continuous.py -v` for full Track 2 verification.")
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    """Lazy-imported hook into Track 3 (Lean 4 formal barrier & Rust/streaming verifier)."""
    root = Path(__file__).resolve().parent
    lean_dir = root / "lean"
    rust_dir = root / "rust_verifier"
    status: dict[str, Any] = {
        "lean_dir_present": lean_dir.is_dir(),
        "rust_verifier_present": (rust_dir / "Cargo.toml").is_file(),
        "lean_available": shutil.which("lean") is not None,
        "cargo_available": shutil.which("cargo") is not None,
    }
    if args.run_lean and status["lean_dir_present"] and status["lean_available"]:
        lean_file = lean_dir / "OdlyzkoBarrier.lean"
        if lean_file.is_file():
            proc = subprocess.run(["lean", str(lean_file)], check=False)
            return proc.returncode
    if args.json:
        print(json.dumps(status, indent=2))
        return 0
    print("=== Track 3 (Formal Lean 4 + Streaming Verifier) Status ===")
    for k, v in status.items():
        print(f"  {k}: {v}")
    print("Run `uv run pytest gilbreath_harness/tests/test_formal_verifier.py -v` for Track 3 verification.")
    return 0


def _cmd_campaign(args: argparse.Namespace) -> int:
    """Run the autonomous Tracks 1 + 4 Chase-Hunter-Tao obstruction campaign."""
    from .campaign import run_full_campaign

    c_vals = tuple(float(x.strip()) for x in args.c_values.split(",") if x.strip())
    limits = _parse_int_csv(args.limits)
    out = None if args.no_save else args.output
    report = run_full_campaign(
        output_path=out,
        c_values=c_vals,
        prime_limits=limits,
        max_scan_depth=args.max_depth,
        z3_max_length=args.z3_max_length,
    )
    if args.json:
        print(json.dumps(report, indent=2))
        return 0
    s1 = report["cramer_threshold_sweep_prefix_2_3"]
    s2 = report["cramer_threshold_sweep_prefix_primes_5"]
    print(f"=== Chase-Hunter-Tao Obstruction Campaign ({report['elapsed_s']}s) ===")
    print(f"Cramer threshold (2,3):          min broken C = {s1['critical_threshold_c_min_broken']} (unbroken <= {s1['highest_c_unbroken']})")
    print(f"Cramer threshold (2,3,5,7,11):   min broken C = {s2['critical_threshold_c_min_broken']} (unbroken <= {s2['highest_c_unbroken']})")
    for sc in report["deep_prime_obstruction_scan"]["scales"]:
        print(
            f"  x={sc['limit']:>11,}: pi={sc['prime_count']:>9,}, max_gap={sc['max_gap']:>3}, "
            f"K={sc['collapse_depth']:>3}, K/max_gap={sc['collapse_to_max_gap_ratio']:.4f}"
        )
    if out is not None:
        print(f"Saved JSON report to {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gilbreath_harness",
        description="Unified CLI for the 4-track Gilbreath's Conjecture harness.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # Track 4a: scan-primes
    p_scan = sub.add_parser(
        "scan-primes",
        help="Scan prime differences up to x for Odlyzko collapse depth and Chase-Hunter-Tao obstructions.",
    )
    p_scan.add_argument("--limit", type=int, default=1_000_000, help="Upper bound x for prime sieve (default: 1000000).")
    p_scan.add_argument("--max-depth", type=int, default=10, help="Max row depth to scan for zero runs & {0,d}-blocks (default: 10).")
    p_scan.add_argument("--max-collapse-depth", type=int, default=2_000, help="Max row depth to search for {0,2}-collapse (default: 2000).")
    p_scan.add_argument("--json", action="store_true", help="Output structured JSON.")
    p_scan.set_defaults(func=_cmd_scan_primes)

    # Track 4b: check-ktuple
    p_kt = sub.add_parser(
        "check-ktuple",
        help="Test HL1 admissibility of a k-tuple or synthesize an admissible witness for a depth 1-3 obstruction.",
    )
    p_kt.add_argument("--offsets", type=_parse_int_csv, default=None, help="Comma-separated offsets to test for HL1 admissibility (e.g. 0,2,6,8).")
    p_kt.add_argument("--find-primes", action="store_true", help="When used with --offsets, search for a concrete prime realization.")
    p_kt.add_argument("--search-limit", type=int, default=200_000, help="Upper limit for --find-primes search (default: 200000).")
    p_kt.add_argument("--depth", type=int, choices=(1, 2, 3), default=2, help="Target Gilbreath depth k in {1, 2, 3} (default: 2).")
    p_kt.add_argument("--kind", choices=("zero_run", "0d_block"), default="0d_block", help="Target obstruction kind (default: 0d_block).")
    p_kt.add_argument("--length", type=int, default=5, help="Target block/run length L >= 1 (default: 5).")
    p_kt.add_argument("--step", type=int, default=4, help="Amplitude d (even >= 4 for 0d_block; AP step for depth-2 zero_run).")
    p_kt.add_argument("--allow-primorial-step", action="store_true", help="Scale AP step to primorial multiple to guarantee admissibility.")
    p_kt.add_argument("--alt-gaps", type=_parse_int_csv, default=None, help="Test explicit alternating gaps a,b (e.g. 2,6).")
    p_kt.add_argument("--json", action="store_true", help="Output structured JSON.")
    p_kt.set_defaults(func=_cmd_check_ktuple)

    # Track 1 hook
    p_adv = sub.add_parser("adversarial", help="Hook into Track 1 (Z3/SAT adversarial oracle & Lyapunov certifier).")
    p_adv.add_argument("extra", nargs=argparse.REMAINDER)
    p_adv.set_defaults(func=_cmd_adversarial)

    # Track 2 hook
    p_cont = sub.add_parser("continuous", help="Hook into Track 2 (interval arithmetic & Cramér random model).")
    p_cont.add_argument("extra", nargs=argparse.REMAINDER)
    p_cont.set_defaults(func=_cmd_continuous)

    # Track 3 hook
    p_ver = sub.add_parser("verify", help="Hook into Track 3 (Lean 4 formal barrier & streaming verifier).")
    p_ver.add_argument("--run-lean", action="store_true", help="Type-check OdlyzkoBarrier.lean with lean if installed.")
    p_ver.add_argument("--json", action="store_true", help="Output structured JSON.")
    p_ver.set_defaults(func=_cmd_verify)

    # Tracks 1 + 4 Autonomous Campaign
    p_camp = sub.add_parser(
        "campaign",
        help="Run the Tracks 1+4 Cramér threshold sweep and deep prime obstruction scan.",
    )
    p_camp.add_argument(
        "--c-values",
        type=str,
        default="0.4,0.6,0.8,0.9,1.0,1.1,1.2,1.3,1.4,1.5,1.6,1.8,2.0",
        help="Comma-separated Cramér constants C to sweep.",
    )
    p_camp.add_argument(
        "--limits",
        type=str,
        default="10000,100000,1000000,10000000",
        help="Comma-separated prime limits x to scan.",
    )
    p_camp.add_argument("--max-depth", type=int, default=20, help="Max row depth for obstruction scan (default: 20).")
    p_camp.add_argument("--z3-max-length", type=int, default=14, help="Max sequence length for exact Z3 sweep (default: 14).")
    p_camp.add_argument("--output", type=str, default="gilbreath_harness/results/obstruction_campaign.json", help="Output JSON path.")
    p_camp.add_argument("--no-save", action="store_true", help="Do not write JSON report to disk.")
    p_camp.add_argument("--json", action="store_true", help="Print JSON report to stdout.")
    p_camp.set_defaults(func=_cmd_campaign)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
