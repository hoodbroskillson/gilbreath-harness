"""Deterministic pytest suite for Track 2 (continuous interval models & Cramér simulator)."""

from __future__ import annotations

from fractions import Fraction
import json
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from mpmath import mp
import numpy as np
import pytest

from gilbreath_harness.continuous.cramer_model import (
    certify_collapse_ratio_hoeffding,
    certify_cramer_max_gap_bound,
    certify_geometric_chernoff_tail,
    run_cramer_ensemble,
    simulate_cramer_trial,
)
from gilbreath_harness.continuous.interval_model import (
    CertifiedInterval,
    certify_bin_operator_step,
    certify_exp_tail_bounds,
    certify_geom_tail_bounds,
    certify_hoeffding_interval,
    certify_uniform_gilbreath_hoeffding,
    exact_gilbreath_expectations,
    iv_exp,
    iv_log,
    iv_sqrt,
    uniform_mean_field_exact,
)
from gilbreath_harness.continuous.report import (
    export_certified_report,
    render_markdown_summary,
)


# ---------------------------------------------------------------------------
# 1. Outward-rounding interval arithmetic soundness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "q",
    [Fraction(1, 3), Fraction(7, 9), Fraction(1, 7), Fraction(4, 15), Fraction(22, 7)],
)
def test_certified_interval_outward_rounding_soundness(q: Fraction) -> None:
    ci = CertifiedInterval.from_fraction(q, dps=30)
    # Exact mpmath.iv containment.
    assert ci.contains_fraction(q)
    # Exact IEEE-754 outward rounding: Fraction(lo_float) <= q <= Fraction(hi_float).
    assert Fraction(ci.lo_float) <= q <= Fraction(ci.hi_float)
    # Non-dyadic rationals must have strictly outward-rounded IEEE-754 endpoints.
    assert ci.lo_float < ci.hi_float
    # High-precision decimal string endpoints must also bracket q outward.
    with mp.workdps(60):
        lo_mp = mp.mpf(ci.lo_str)
        hi_mp = mp.mpf(ci.hi_str)
        q_mp = mp.mpf(q.numerator) / mp.mpf(q.denominator)
        assert lo_mp <= q_mp <= hi_mp
    # Width sanity at dps=30.
    assert 0.0 <= ci.width < 1e-25


def test_certified_interval_transcendentals_and_ops() -> None:
    two = CertifiedInterval.from_int(2, dps=30)
    s2 = iv_sqrt(two)
    s2_sq = s2 * s2
    assert s2_sq.contains_fraction(Fraction(2, 1))
    assert s2_sq.width < 1e-25

    three = CertifiedInterval.from_int(3, dps=30)
    roundtrip = iv_exp(iv_log(three))
    assert roundtrip.contains_fraction(Fraction(3, 1))
    assert roundtrip.width < 1e-25

    a = CertifiedInterval.from_fraction(Fraction(1, 3), dps=30)
    b = CertifiedInterval.from_fraction(Fraction(1, 2), dps=30)
    assert a.is_strictly_less_than(b)
    assert (a + b).contains_fraction(Fraction(5, 6))
    assert (b - a).contains_fraction(Fraction(1, 6))
    assert (a / b).contains_fraction(Fraction(2, 3))


# ---------------------------------------------------------------------------
# 2. Exact Gilbreath expectations & mean-field recurrence
# ---------------------------------------------------------------------------


def test_exact_gilbreath_expectations_exponential_uniform_geometric() -> None:
    exp_res = exact_gilbreath_expectations("exponential", rate=1, dps=30)
    assert exp_res.exact_rationals == [Fraction(1, 1), Fraction(1, 1), Fraction(7, 9)]
    for iv_val, q in zip(exp_res.expectations, exp_res.exact_rationals):
        assert q is not None and iv_val.contains_fraction(q)
    # Memorylessness gives e_1 / e_0 = 1; correlation drives strict decay at k=2 (7/9 < 1).
    assert exp_res.strict_decay_from_k == 2
    assert exp_res.decay_ratios[1].contains_fraction(Fraction(7, 9))
    assert exp_res.decay_ratios[1].hi_float < 1.0

    unif_res = exact_gilbreath_expectations("uniform", dps=30)
    assert unif_res.exact_rationals == [Fraction(1, 2), Fraction(1, 3), Fraction(1, 4)]
    assert unif_res.strict_decay_from_k == 1
    assert unif_res.decay_ratios[0].contains_fraction(Fraction(2, 3))
    assert unif_res.decay_ratios[1].contains_fraction(Fraction(3, 4))

    g10 = exact_gilbreath_expectations("geometric_scaled", p=Fraction(1, 10), dps=30)
    g100 = exact_gilbreath_expectations("geometric_scaled", p=Fraction(1, 100), dps=30)
    assert g10.exact_rationals == [Fraction(1, 1), Fraction(18, 19)]
    assert g100.exact_rationals == [Fraction(1, 1), Fraction(198, 199)]
    assert g10.decay_ratios[0].hi_float < 1.0
    # As p -> 0+, e_1(p) = 2(1-p)/(2-p) approaches Exp(1)'s e_1 = 1 from below.
    assert g10.expectations[1].is_strictly_less_than(g100.expectations[1])
    assert g100.expectations[1].is_strictly_less_than(exp_res.expectations[1])


def test_exact_e2_matches_independent_monte_carlo() -> None:
    """Sanity-check exact derivations e_2(Exp(1)) = 7/9 and e_2(Uniform(0,1)) = 1/4."""
    rng = np.random.default_rng(12345)
    n = 50_000

    x_exp = rng.exponential(scale=1.0, size=(n, 3))
    d1_exp = np.abs(np.diff(x_exp, axis=1))
    d2_exp = np.abs(np.diff(d1_exp, axis=1))[:, 0]
    assert abs(float(np.mean(d2_exp)) - 7.0 / 9.0) < 0.02

    x_unif = rng.random(size=(n, 3))
    d1_unif = np.abs(np.diff(x_unif, axis=1))
    d2_unif = np.abs(np.diff(d1_unif, axis=1))[:, 0]
    assert abs(float(np.mean(d2_unif)) - 0.25) < 0.01


def test_uniform_mean_field_exact_monotone_decay() -> None:
    res = uniform_mean_field_exact(steps=4, dps=30)
    assert res["mass_conserved"] is True
    assert res["monotone_decay_certified"] is True
    assert res["expectations"][0]["exact_rational"] == "1/2"
    assert res["expectations"][1]["exact_rational"] == "1/3"
    assert res["expectations"][2]["exact_rational"] == "4/15"
    for r in res["decay_ratios"]:
        assert r["certified_strictly_less_than_one"] is True
        assert 0.0 < r["interval"]["lo"] <= r["interval"]["hi"] < 1.0


# ---------------------------------------------------------------------------
# 3. Certified bin operator, tail bounds, and Hoeffding sequence
# ---------------------------------------------------------------------------


def test_bin_operator_enclosures_contain_exact_values() -> None:
    u_coarse = certify_bin_operator_step("uniform", num_bins=32, dps=30)
    u_fine = certify_bin_operator_step("uniform", num_bins=64, dps=30)
    assert u_coarse.expectation_enclosure.contains_fraction(Fraction(1, 3))
    assert u_fine.expectation_enclosure.contains_fraction(Fraction(1, 3))
    assert u_fine.expectation_enclosure.width < u_coarse.expectation_enclosure.width

    e_bin = certify_bin_operator_step("exponential", num_bins=64, cutoff=12.0, dps=30)
    assert e_bin.expectation_enclosure.contains_fraction(Fraction(1, 1))
    assert e_bin.tail_probability.hi_float < 1e-5
    assert e_bin.expectation_enclosure.width < 0.45


def test_certified_tail_bounds_monotone_and_sound() -> None:
    exp_tails = certify_exp_tail_bounds([5, 10, 15], rate=1, dps=30)
    probs = [t["tail_probability"]["hi"] for t in exp_tails]
    assert probs[0] > probs[1] > probs[2] > 0.0
    # Check exp(-10) ~= 4.539992976248485e-5
    assert 4.53999e-5 < exp_tails[1]["tail_probability"]["lo"]
    assert exp_tails[1]["tail_probability"]["hi"] < 4.54e-5

    geom_tails = certify_geom_tail_bounds(Fraction(1, 10), [10, 20], dps=30)
    exact_q10 = Fraction(9, 10) ** 10
    assert Fraction(geom_tails[0]["tail_probability"]["lo"]) <= exact_q10
    assert exact_q10 <= Fraction(geom_tails[0]["tail_probability"]["hi"])
    assert geom_tails[1]["tail_probability"]["hi"] < geom_tails[0]["tail_probability"]["lo"]


def test_correlated_uniform_hoeffding_sequence() -> None:
    r1 = certify_uniform_gilbreath_hoeffding(max_depth=6, num_samples=5000, delta=1e-4, seed=202607)
    r2 = certify_uniform_gilbreath_hoeffding(max_depth=6, num_samples=5000, delta=1e-4, seed=202607)
    assert r1.empirical_means == r2.empirical_means
    # Exact e_0 = 1/2, e_1 = 1/3, e_2 = 1/4 must lie inside certified Hoeffding intervals.
    assert r1.certified_intervals[0].contains_fraction(Fraction(1, 2))
    assert r1.certified_intervals[1].contains_fraction(Fraction(1, 3))
    assert r1.certified_intervals[2].contains_fraction(Fraction(1, 4))
    assert 1 in r1.certified_strict_decay_steps
    assert 2 in r1.certified_strict_decay_steps


# ---------------------------------------------------------------------------
# 4. Cramér random model simulator & certified tail bounds
# ---------------------------------------------------------------------------


def test_cramer_trial_determinism_and_naive_crosscheck() -> None:
    t1 = simulate_cramer_trial(n_terms=500, seed=777, mode="logarithmic")
    t2 = simulate_cramer_trial(n_terms=500, seed=777, mode="logarithmic")
    assert t1 == t2
    assert t1.gilbreath_holds is True
    assert t1.parity_invariant_holds is True
    assert t1.collapsed_to_02 is True
    assert t1.collapse_depth is not None and t1.collapse_depth >= 1
    assert t1.max_entry_by_row[0] == t1.max_initial_gap
    assert t1.max_entry_by_row[-1] <= 2

    # Independent naive full-triangle verification on a small Cramér draw.
    small = simulate_cramer_trial(n_terms=40, seed=99, mode="homogeneous", p=0.25)
    rng = np.random.default_rng(99)
    gaps = 2 * rng.geometric(0.25, size=38)
    seq = [2, 3]
    for g in gaps:
        seq.append(seq[-1] + int(g))
    row = [abs(seq[i + 1] - seq[i]) for i in range(len(seq) - 1)]
    naive_collapse = None
    naive_gilbreath = True
    for k in range(1, len(seq) - 1):
        if row[0] != 1:
            naive_gilbreath = False
        if max(row[1:]) <= 2:
            naive_collapse = k
            break
        row = [abs(row[i + 1] - row[i]) for i in range(len(row) - 1)]
    assert small.collapse_depth == naive_collapse
    assert small.gilbreath_holds == naive_gilbreath


def test_cramer_ensemble_and_tail_certificates() -> None:
    ens = run_cramer_ensemble(n_terms=800, num_trials=12, base_seed=202607, mode="logarithmic")
    assert ens.all_parity_hold is True
    assert ens.all_collapsed is True
    assert ens.gilbreath_hold_rate > 0.5
    assert 0.0 < ens.mean_odlyzko_ratio < 3.0
    assert ens.mean_decay_per_row > 0.0

    # Certified max-gap union bound.
    mg = certify_cramer_max_gap_bound(800, delta=1e-3, mode="logarithmic")
    assert mg["certified_tail_probability_upper_bound"]["hi"] <= 1e-3
    assert mg["certified_max_gap_bound"] >= 2

    # Certified geometric Chernoff tail bound.
    ch1 = certify_geometric_chernoff_tail(Fraction(1, 4), num_gaps=100, mean_multiplier=Fraction(3, 2))
    ch2 = certify_geometric_chernoff_tail(Fraction(1, 4), num_gaps=200, mean_multiplier=Fraction(3, 2))
    assert ch1["certified_rate_positive"] is True
    assert 0.0 < ch1["certified_tail_bound"]["lo"] <= ch1["certified_tail_bound"]["hi"] < 1.0
    # Doubling num_gaps strictly decreases the Chernoff upper bound.
    assert ch2["certified_tail_bound"]["hi"] < ch1["certified_tail_bound"]["lo"]

    # Certified Hoeffding interval on Odlyzko collapse ratio.
    hf = certify_collapse_ratio_hoeffding(ens.trials, odlyzko_c=2.0, delta=1e-3)
    ci = hf["hoeffding_confidence_interval"]
    assert 0.0 <= ci["lo"] <= hf["empirical_success_rate"] <= ci["hi"] <= 1.0


def test_hoeffding_interval_bounds_validation() -> None:
    ci = certify_hoeffding_interval(0.5, 1000, delta=1e-3, lower_bound=0.0, upper_bound=1.0)
    assert 0.0 <= ci.lo_float < 0.5 < ci.hi_float <= 1.0


# ---------------------------------------------------------------------------
# 5. Certified report exporter & recursive JSON interval audit
# ---------------------------------------------------------------------------


def _collect_certified_intervals(obj: Any) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    if isinstance(obj, dict):
        if obj.get("certified") is True and "lo" in obj and "hi" in obj:
            found.append(obj)
        for v in obj.values():
            found.extend(_collect_certified_intervals(v))
    elif isinstance(obj, list):
        for item in obj:
            found.extend(_collect_certified_intervals(item))
    return found


def test_report_export_and_recursive_interval_audit(tmp_path: Path) -> None:
    json_path = tmp_path / "continuous_certified.json"
    md_path = tmp_path / "continuous_certified.md"
    report = export_certified_report(
        output_path=json_path,
        markdown_path=md_path,
        cramer_n_terms=400,
        cramer_trials=6,
        hoeffding_samples=500,
        hoeffding_max_depth=4,
        bin_count=32,
    )
    assert json_path.exists()
    assert md_path.exists()

    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["schema_version"] == "1.0"
    assert "mpmath.iv" in loaded["interval_backend"]

    intervals = _collect_certified_intervals(loaded)
    assert len(intervals) >= 20
    for iv_d in intervals:
        assert iv_d["lo"] <= iv_d["hi"]
        assert iv_d["width"] >= 0.0
        assert isinstance(iv_d["lo_str"], str) and len(iv_d["lo_str"]) > 0
        assert isinstance(iv_d["hi_str"], str) and len(iv_d["hi_str"]) > 0

    md_text = render_markdown_summary(report)
    assert "Gilbreath Continuous & Cramér Model Certified Report" in md_text
    assert "Odlyzko ratio" in md_text
