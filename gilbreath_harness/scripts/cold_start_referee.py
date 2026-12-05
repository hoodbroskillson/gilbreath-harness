"""Cold-Start Hostile Referee for the 4-track `gilbreath_harness/` build.

Standalone, zero-shared-code verification script that audits:
  - Track 1 (`adversarial`): Z3/SAT counterexamples, gadgets, Lyapunov certifier, pytest
  - Track 2 (`continuous`): outward-rounded interval enclosures, Cramér determinism, JSON report, pytest
  - Track 3 (`verifier-formal`): zero-sorry/zero-axiom Lean 4 proofs, Rust/streaming verifier vs naive triangle, pi(x), pytest
  - Track 4 (`hl1-bridge`): prime obstruction scanner vs independent sieve/triangle, HL1 k-tuple bridge, CLI, pytest

Exits 0 if and only if EVERY independent check and pytest suite passes.
"""

from __future__ import annotations

from decimal import Decimal
from fractions import Fraction
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
HARNESS_DIR = REPO_ROOT / "gilbreath_harness"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# ---------------------------------------------------------------------------
# Zero-shared-code independent reference primitives (pure Python stdlib)
# ---------------------------------------------------------------------------


def _ref_triangle(seq: Sequence[int]) -> list[list[int]]:
    """Exact pure-Python iterated absolute difference triangle."""
    rows: list[list[int]] = [[int(x) for x in seq]]
    while len(rows[-1]) > 1:
        prev = rows[-1]
        rows.append([abs(prev[i + 1] - prev[i]) for i in range(len(prev) - 1)])
    return rows


def _ref_sieve(limit: int) -> list[int]:
    """Exact pure-Python Sieve of Eratosthenes returning all primes <= limit."""
    if limit < 2:
        return []
    is_p = bytearray(b"\x01") * (limit + 1)
    is_p[0] = 0
    is_p[1] = 0
    for p in range(2, math.isqrt(limit) + 1):
        if is_p[p]:
            for m in range(p * p, limit + 1, p):
                is_p[m] = 0
    return [i for i in range(2, limit + 1) if is_p[i]]


def _ref_check_admissible(offsets: Sequence[int]) -> tuple[bool, list[int]]:
    """Independent HL1 admissibility check: |H mod p| < p for all primes p <= |H|."""
    h = sorted({int(x) for x in offsets})
    assert len(h) == len(offsets), "Offsets must be pairwise distinct."
    k = len(h)
    blocking = [p for p in _ref_sieve(k) if len({x % p for x in h}) == p]
    return len(blocking) == 0, blocking


def _ref_strip_lean_comments(src: str) -> str:
    """Strip nested Lean 4 block comments `/- ... -/` and line comments `-- ...`."""
    out: list[str] = []
    i = 0
    n = len(src)
    depth = 0
    while i < n:
        if depth == 0 and src[i : i + 2] == "--":
            while i < n and src[i] != "\n":
                i += 1
        elif src[i : i + 2] == "/-":
            depth += 1
            i += 2
        elif depth > 0 and src[i : i + 2] == "-/":
            depth -= 1
            i += 2
        else:
            if depth == 0:
                out.append(src[i])
            i += 1
    return "".join(out)


def _ref_assert_interval_contains(iv_dict: dict[str, Any], exact: Fraction, label: str) -> None:
    """Verify exact rational containment in BOTH float and decimal-string outward enclosures."""
    assert iv_dict.get("certified") is True, f"{label}: interval not marked certified"
    lo_f = Fraction(float(iv_dict["lo"]))
    hi_f = Fraction(float(iv_dict["hi"]))
    lo_d = Fraction(Decimal(str(iv_dict["lo_str"])))
    hi_d = Fraction(Decimal(str(iv_dict["hi_str"])))
    assert lo_f <= exact <= hi_f, f"{label}: exact {exact} not in float [{lo_f}, {hi_f}]"
    assert lo_d <= exact <= hi_d, f"{label}: exact {exact} not in decimal [{lo_d}, {hi_d}]"
    assert float(iv_dict["width"]) >= 0.0, f"{label}: negative width"


def _ref_audit_all_intervals(obj: Any, path: str = "root") -> int:
    """Recursively audit every certified interval dict in a JSON payload."""
    count = 0
    if isinstance(obj, dict):
        if {"lo", "hi", "lo_str", "hi_str", "width", "certified"}.issubset(obj.keys()):
            assert obj["certified"] is True, f"{path}: certified != True"
            lo_f = float(obj["lo"])
            hi_f = float(obj["hi"])
            assert math.isfinite(lo_f) and math.isfinite(hi_f), f"{path}: non-finite endpoint"
            assert lo_f <= hi_f, f"{path}: float lo {lo_f} > hi {hi_f}"
            lo_d = Fraction(Decimal(str(obj["lo_str"])))
            hi_d = Fraction(Decimal(str(obj["hi_str"])))
            assert lo_d <= hi_d, f"{path}: decimal lo_str > hi_str"
            assert float(obj["width"]) >= 0.0, f"{path}: width < 0"
            # Outward rounding check: float endpoints must enclose decimal or vice versa?
            # Both enclose raw._mpi_, so float [lo, hi] and decimal [lo_str, hi_str] must intersect!
            assert Fraction(lo_f) <= hi_d and lo_d <= Fraction(hi_f), (
                f"{path}: float and decimal enclosures disjoint!"
            )
            return 1
        for k, v in obj.items():
            count += _ref_audit_all_intervals(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            count += _ref_audit_all_intervals(item, f"{path}[{idx}]")
    return count


def _run_pytest(test_path: str) -> str:
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", test_path, "-v", "--tb=short"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"pytest failed for {test_path} (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
        )
    # Extract summary line (e.g. "19 passed in 1.50s")
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    return lines[-1] if lines else "passed"


# ---------------------------------------------------------------------------
# Track 1 Audit: Adversarial Oracle, Lyapunov Certifier, Obstruction Ledger
# ---------------------------------------------------------------------------


def audit_track1_adversarial() -> dict[str, Any]:
    pytest_summary = _run_pytest("gilbreath_harness/tests/test_adversarial.py")

    from gilbreath_harness.adversarial import (
        StructuralConstraints,
        build_zero_d_block_gadget,
        certify_potential_z3,
        constant_gap_profile,
        cramer_gap_profile,
        max_entry_potential,
        synthesize_counterexample_z3,
    )

    # 1. Odlyzko barrier UNSAT check for constant gap G=2
    unsat_res = synthesize_counterexample_z3(length=10, profile=constant_gap_profile(2, max_first_gap=1))
    assert unsat_res.status == "unsat", f"Expected unsat for G=2, got {unsat_res.status}"

    # 2. Prime-prefix Cramér counterexample independently verified with zero shared code
    profile = cramer_gap_profile(c=1.6, offset=3, min_cap=2)
    constraints = StructuralConstraints(fixed_prefix=(2, 3, 5, 7, 11))
    ce_res = synthesize_counterexample_z3(length=12, profile=profile, constraints=constraints)
    assert ce_res.status == "found" and ce_res.analysis is not None
    seq = list(ce_res.analysis.sequence)

    assert seq[0] == 2 and seq[:5] == [2, 3, 5, 7, 11]
    for i in range(1, len(seq)):
        assert seq[i] % 2 == 1 and seq[i] > seq[i - 1], f"Invalid sequence at {i}: {seq}"
    for i in range(1, len(seq) - 1):
        g = seq[i + 1] - seq[i]
        cap = max(2, int(math.floor(1.6 * (math.log(i + 3) ** 2))))
        if cap % 2 == 1:
            cap -= 1
        assert g <= cap, f"Gap {g} at {i} exceeds Cramér cap {cap}"

    tri = _ref_triangle(seq)
    first_viol = next(((k, tri[k][0]) for k in range(1, len(tri)) if tri[k][0] != 1), None)
    assert first_viol is not None, f"Sequence {seq} did not break d_k(1) = 1!"
    assert first_viol == (ce_res.analysis.first_violation_row, ce_res.analysis.first_violation_value)

    # 3. {0, 4}-block gadget independently verified
    gadget = build_zero_d_block_gadget(d=4, block_length=10, prefix_twos=2, pattern="single_pulse")
    gtri = _ref_triangle(gadget)
    assert 4 in gtri[2][1:]
    g_viol = next(((k, gtri[k][0]) for k in range(1, len(gtri)) if gtri[k][0] != 1), None)
    assert g_viol is not None and g_viol[1] == 3

    # 4. Lyapunov certifier weak=pass, strict=fail with independent check
    weak = certify_potential_z3(max_entry_potential(), max_half_val=3, row_length=5, mode="weak")
    strict = certify_potential_z3(max_entry_potential(), max_half_val=3, row_length=5, mode="strict")
    assert weak.certified is True and strict.certified is False
    assert strict.counterexample_row is not None
    ce_row = list(strict.counterexample_row)
    tx_row = [abs(ce_row[i + 1] - ce_row[i]) for i in range(len(ce_row) - 1)]
    assert max(ce_row) > 2 and max(tx_row) >= max(ce_row)

    return {
        "status": "PASS",
        "pytest": pytest_summary,
        "cramer_counterexample": seq,
        "cramer_violation": {"row": first_viol[0], "value": first_viol[1]},
        "gadget_violation": {"row": g_viol[0], "value": g_viol[1]},
        "lyapunov_strict_ce": {"row": ce_row, "next": tx_row},
    }


# ---------------------------------------------------------------------------
# Track 2 Audit: Certified Interval Arithmetic & Cramér Random Model
# ---------------------------------------------------------------------------


def audit_track2_continuous() -> dict[str, Any]:
    pytest_summary = _run_pytest("gilbreath_harness/tests/test_continuous.py")

    from gilbreath_harness.continuous.cramer_model import simulate_cramer_trial
    from gilbreath_harness.continuous.interval_model import (
        certify_bin_operator_step,
        exact_gilbreath_expectations,
        uniform_mean_field_exact,
    )

    # 1. Audit exported JSON report recursively
    report_path = HARNESS_DIR / "results" / "continuous_certified.json"
    assert report_path.is_file(), f"Missing {report_path}"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    interval_count = _ref_audit_all_intervals(report)
    assert interval_count >= 25, f"Expected >= 25 certified intervals, found {interval_count}"

    # 2. Exact rational containment checks (zero floating-point approximation)
    exp_res = exact_gilbreath_expectations("exponential", rate=1)
    for k, exact_q in enumerate((Fraction(1, 1), Fraction(1, 1), Fraction(7, 9))):
        _ref_assert_interval_contains(exp_res.expectations[k].to_dict(), exact_q, f"Exp(1) e_{k}")
    assert exp_res.decay_ratios[1].hi_float < 1.0

    unif_res = exact_gilbreath_expectations("uniform")
    for k, exact_q in enumerate((Fraction(1, 2), Fraction(1, 3), Fraction(1, 4))):
        _ref_assert_interval_contains(unif_res.expectations[k].to_dict(), exact_q, f"Uniform e_{k}")

    geom_res = exact_gilbreath_expectations("geometric_scaled", p=Fraction(1, 10))
    _ref_assert_interval_contains(geom_res.expectations[0].to_dict(), Fraction(1, 1), "Geom(1/10) e_0")
    _ref_assert_interval_contains(geom_res.expectations[1].to_dict(), Fraction(18, 19), "Geom(1/10) e_1")

    mf = uniform_mean_field_exact(steps=4)
    assert mf["mass_conserved"] is True and mf["monotone_decay_certified"] is True
    for k, exact_q in enumerate((Fraction(1, 2), Fraction(1, 3), Fraction(4, 15))):
        _ref_assert_interval_contains(mf["expectations"][k]["interval"], exact_q, f"MeanField mu_{k}")
    for r in mf["decay_ratios"]:
        assert r["certified_strictly_less_than_one"] is True and float(r["interval"]["hi"]) < 1.0

    # Bin operator rigorous enclosures
    unif_bin = certify_bin_operator_step("uniform", num_bins=64)
    _ref_assert_interval_contains(unif_bin.expectation_enclosure.to_dict(), Fraction(1, 3), "Bin(Uniform)")
    exp_bin = certify_bin_operator_step("exponential", num_bins=64, cutoff=12.0)
    _ref_assert_interval_contains(exp_bin.expectation_enclosure.to_dict(), Fraction(1, 1), "Bin(Exp)")

    # 3. Cramér model determinism & independent verification
    t1 = simulate_cramer_trial(n_terms=400, seed=202607, mode="logarithmic")
    t2 = simulate_cramer_trial(n_terms=400, seed=202607, mode="logarithmic")
    assert t1.to_dict() == t2.to_dict(), "Cramér trial is not deterministic!"
    assert t1.gilbreath_holds and t1.parity_invariant_holds and t1.collapsed_to_02
    assert t1.collapse_depth is not None and t1.collapse_depth >= 1

    return {
        "status": "PASS",
        "pytest": pytest_summary,
        "intervals_audited": interval_count,
        "cramer_determinism": "verified",
        "cramer_sample_collapse_depth": t1.collapse_depth,
        "cramer_sample_max_gap": t1.max_initial_gap,
    }


# ---------------------------------------------------------------------------
# Track 3 Audit: Lean 4 Core Proofs & Streaming Odlyzko Verifier
# ---------------------------------------------------------------------------


def audit_track3_verifier_formal() -> dict[str, Any]:
    pytest_summary = _run_pytest("gilbreath_harness/tests/test_formal_verifier.py")

    lean_dir = HARNESS_DIR / "lean"
    rust_dir = HARNESS_DIR / "rust_verifier"
    odlyzko_lean = lean_dir / "OdlyzkoBarrier.lean"
    cert100_lean = lean_dir / "GilbreathCert100.lean"
    assert odlyzko_lean.is_file(), f"Missing {odlyzko_lean}"
    assert cert100_lean.is_file(), f"Missing {cert100_lean}"

    # 1. Static hostile audit of Lean files (zero sorry, zero axiom, zero admit, zero Mathlib)
    for lean_file in (odlyzko_lean, cert100_lean):
        raw_src = lean_file.read_text(encoding="utf-8")
        code_only = _ref_strip_lean_comments(raw_src)
        for forbidden in (r"\bsorry\b", r"\baxiom\b", r"\badmit\b", r"\bimport\s+Mathlib\b"):
            assert not re.search(forbidden, code_only), (
                f"Forbidden token {forbidden!r} found in {lean_file.name}"
            )

    lean_exe = shutil.which("lean")
    lean_status = "not_installed_static_audit_passed"
    if lean_exe:
        for lean_file in (odlyzko_lean, cert100_lean):
            proc = subprocess.run([lean_exe, str(lean_file)], capture_output=True, text=True, check=False)
            assert proc.returncode == 0, f"lean failed on {lean_file.name}: {proc.stderr}"
        lean_status = "typechecked_ok"

    cargo_exe = shutil.which("cargo")
    cargo_status = "not_installed_python_fallback_audited"
    if cargo_exe:
        proc = subprocess.run([cargo_exe, "test"], cwd=str(rust_dir), capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"cargo test failed: {proc.stdout}\n{proc.stderr}"
        cargo_status = "cargo_test_ok"

    # 2. Independent cross-check of streaming verifier vs zero-shared-code naive triangle
    import importlib.util

    spec = importlib.util.spec_from_file_location("ref_sv", rust_dir / "streaming_verifier.py")
    assert spec is not None and spec.loader is not None
    sv = importlib.util.module_from_spec(spec)
    sys.modules["ref_sv"] = sv
    spec.loader.exec_module(sv)

    ref_primes_200 = _ref_sieve(1223)
    assert len(ref_primes_200) == 200 and ref_primes_200[-1] == 1223
    tri = _ref_triangle(ref_primes_200)
    assert all(tri[k][0] == 1 for k in range(1, len(tri)))
    ref_min_k = next(k for k in range(1, len(tri)) if all(v in (0, 2) for v in tri[k][1:]))

    rep_scalar = sv.verify_streaming_scalar(1223, barrier_k=ref_min_k + 4, segment_odds=1024)
    rep_numpy = sv.verify_streaming_numpy(1223, barrier_k=ref_min_k + 4, segment_odds=1024)
    for rep in (rep_scalar, rep_numpy):
        assert rep.prime_count == 200
        assert rep.max_prime == 1223
        assert rep.minimal_k_observed == ref_min_k
        assert rep.prefix_ok and rep.barrier_ok and rep.parity_ok and rep.pi_checks_ok
        assert rep.verified_rows == 199

    # Negative check: K=4 on primes <= 541 must match naive triangle's exact first violation
    ref_primes_100 = _ref_sieve(541)
    tri100 = _ref_triangle(ref_primes_100)
    ref_viol_col = next(j for j in range(1, len(tri100[4])) if tri100[4][j] > 2)
    ref_viol_val = tri100[4][ref_viol_col]
    neg_scalar = sv.verify_streaming_scalar(541, barrier_k=4, segment_odds=1024)
    neg_numpy = sv.verify_streaming_numpy(541, barrier_k=4, segment_odds=1024)
    for neg in (neg_scalar, neg_numpy):
        assert not neg.barrier_ok and neg.prefix_ok and neg.parity_ok
        assert neg.first_violation == {
            "prime_index": ref_viol_col + 4,
            "column": ref_viol_col,
            "value": ref_viol_val,
        }

    # Exact pi(10^6) = 78,498 cross-check
    rep_1m = sv.verify_odlyzko(limit_x=1_000_000, barrier_k=128)
    assert rep_1m.prime_count == 78_498
    assert rep_1m.prefix_ok and rep_1m.barrier_ok and rep_1m.parity_ok and rep_1m.pi_checks_ok
    assert rep_1m.verified_rows == 78_497

    return {
        "status": "PASS",
        "pytest": pytest_summary,
        "lean_status": lean_status,
        "cargo_status": cargo_status,
        "naive_200_minimal_k": ref_min_k,
        "pi_1e6_verified": rep_1m.prime_count,
        "minimal_k_1e6": rep_1m.minimal_k_observed,
    }


# ---------------------------------------------------------------------------
# Track 4 Audit: HL1 Bridge, Prime Obstruction Scanner, Unified CLI
# ---------------------------------------------------------------------------


def audit_track4_hl1_bridge() -> dict[str, Any]:
    pytest_summary = _run_pytest("gilbreath_harness/tests/test_hl1_bridge.py")

    from gilbreath_harness.hl1_bridge import (
        scan_prime_obstructions,
        synthesize_obstruction_tuple,
    )

    # 1. Independently verify prime scanner on x = 1000 against pure-Python sieve + triangle
    ref_primes = _ref_sieve(1000)
    assert len(ref_primes) == 168
    tri = _ref_triangle(ref_primes)
    ref_max_gap = max(tri[1])
    ref_collapse = next(k for k in range(1, len(tri)) if all(v in (0, 2) for v in tri[k][1:]))

    scan_1k = scan_prime_obstructions(limit=1000, max_scan_depth=5)
    assert scan_1k.prime_count == 168
    assert scan_1k.max_gap == ref_max_gap
    assert scan_1k.collapse_depth == ref_collapse
    assert scan_1k.gilbreath_verified is True
    for d_sum in scan_1k.depths:
        k = d_sum.depth
        assert d_sum.first_entry == tri[k][0] == 1
        assert d_sum.max_entry == max(tri[k])

    # 2. Verify x = 10^6 key metrics
    scan_1m = scan_prime_obstructions(limit=1_000_000, max_scan_depth=3)
    assert scan_1m.prime_count == 78_498
    assert scan_1m.max_gap == 114
    assert scan_1m.collapse_depth == 95
    assert scan_1m.gilbreath_verified is True

    # 3. Independently verify HL1 k-tuple bridge witnesses & obstructions
    d1_bad = synthesize_obstruction_tuple(depth=1, pattern_kind="0d_block", length=2, d=4, fixed_step=True)
    assert not d1_bad.realizable_by_admissible_tuple and d1_bad.obstruction_primes == (3,)

    d1_ok = synthesize_obstruction_tuple(depth=1, pattern_kind="0d_block", length=2, d=6, fixed_step=True)
    assert d1_ok.realizable_by_admissible_tuple and d1_ok.witness_offsets is not None
    adm, blocking = _ref_check_admissible(d1_ok.witness_offsets)
    assert adm and not blocking
    assert _ref_triangle(d1_ok.witness_offsets)[1] == [6, 6]

    d2_0d = synthesize_obstruction_tuple(depth=2, pattern_kind="0d_block", length=6, d=4)
    assert d2_0d.realizable_by_admissible_tuple and d2_0d.witness_offsets is not None
    adm2, _ = _ref_check_admissible(d2_0d.witness_offsets)
    assert adm2
    row2 = _ref_triangle(d2_0d.witness_offsets)[2]
    assert len(row2) == 6 and all(v == 4 for v in row2)

    d3_0d = synthesize_obstruction_tuple(depth=3, pattern_kind="0d_block", length=6, d=6)
    assert d3_0d.realizable_by_admissible_tuple and d3_0d.witness_offsets is not None
    adm3, _ = _ref_check_admissible(d3_0d.witness_offsets)
    assert adm3
    row3 = _ref_triangle(d3_0d.witness_offsets)[3]
    assert len(row3) == 6 and set(row3) <= {0, 6} and 6 in row3

    # 4. Verify unified CLI subprocess invocation
    cli_proc = subprocess.run(
        [sys.executable, "-m", "gilbreath_harness.cli", "scan-primes", "--limit", "1000", "--json"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_proc.returncode == 0, f"CLI scan-primes failed: {cli_proc.stderr}"
    cli_data = json.loads(cli_proc.stdout)
    assert cli_data["prime_count"] == 168 and cli_data["collapse_depth"] == ref_collapse

    return {
        "status": "PASS",
        "pytest": pytest_summary,
        "scan_1e6": {
            "pi": scan_1m.prime_count,
            "max_gap": scan_1m.max_gap,
            "collapse_depth": scan_1m.collapse_depth,
        },
        "hl1_witnesses_verified": ["depth1_ap6", "depth2_0d_4", "depth3_0d_6"],
    }


def main() -> int:
    t0 = time.perf_counter()
    audits = {
        "track1_adversarial": audit_track1_adversarial,
        "track2_continuous": audit_track2_continuous,
        "track3_verifier_formal": audit_track3_verifier_formal,
        "track4_hl1_bridge": audit_track4_hl1_bridge,
    }
    results: dict[str, Any] = {}
    all_ok = True
    for name, fn in audits.items():
        try:
            results[name] = fn()
        except Exception as exc:
            all_ok = False
            results[name] = {"status": "FAIL", "error": f"{type(exc).__name__}: {exc}"}

    summary = {
        "cold_start_referee": "PASS" if all_ok else "FAIL",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "tracks": results,
    }
    print(json.dumps(summary, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
