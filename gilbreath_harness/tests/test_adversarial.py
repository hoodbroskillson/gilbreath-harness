"""Deterministic pytest suite for Track 1 (Adversarial Oracle, Lyapunov Certifier, Ledger)."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
import sys
from typing import Sequence

import pytest

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from gilbreath_harness.adversarial import (
    ObstructionLedger,
    StructuralConstraints,
    analyze_sequence,
    build_zero_d_block_gadget,
    build_zero_run_gadget,
    certify_potential_z3,
    compute_witness_sha256,
    constant_gap_profile,
    count_above_2_potential,
    cramer_gap_profile,
    evolve_adversarial_sequence,
    excess_over_2_potential,
    max_entry_potential,
    max_plus_length_potential,
    maximize_collapse_depth_z3,
    sum_entries_potential,
    sum_squares_potential,
    synthesize_additive_lyapunov_lp,
    synthesize_counterexample_z3,
    weighted_additive_potential,
)


# ---------------------------------------------------------------------------
# Independent reference verifier (zero shared code with oracle.py / lyapunov.py)
# ---------------------------------------------------------------------------


def _independent_triangle(seq: Sequence[int]) -> list[list[int]]:
    rows = [list(seq)]
    while len(rows[-1]) > 1:
        prev = rows[-1]
        rows.append([abs(prev[i + 1] - prev[i]) for i in range(len(prev) - 1)])
    return rows


def _assert_independent_counterexample(seq: Sequence[int]) -> tuple[int, int]:
    """Independently verify seq is a valid 2-then-odd strictly increasing sequence breaking d_k(1)=1."""
    assert len(seq) >= 3
    assert seq[0] == 2
    for i in range(1, len(seq)):
        assert seq[i] % 2 == 1
        assert seq[i] > seq[i - 1]
    tri = _independent_triangle(seq)
    for k in range(1, len(tri)):
        if tri[k][0] != 1:
            return k, tri[k][0]
    raise AssertionError(f"Sequence {seq} did NOT break d_k(1) = 1.")


# ---------------------------------------------------------------------------
# 1. Z3 Adversarial Oracle Tests
# ---------------------------------------------------------------------------


def test_z3_constant_gap_4_breaks_gilbreath() -> None:
    profile = constant_gap_profile(4)
    res = synthesize_counterexample_z3(length=6, profile=profile)
    assert res.status == "found"
    assert res.analysis is not None
    seq = res.analysis.sequence
    ok, msg = profile.satisfies(seq)
    assert ok, msg
    k, val = _assert_independent_counterexample(seq)
    assert k == res.analysis.first_violation_row
    assert val == res.analysis.first_violation_value
    assert val >= 3 and val % 2 == 1


def test_z3_constant_gap_2_is_unsat_odlyzko_barrier() -> None:
    """With g_0 = 1 and g_n <= 2, row 1 is [1, 2, 2, ..., 2], so d_k(1) = 1 is unbreakable."""
    profile = constant_gap_profile(2, max_first_gap=1)
    res = synthesize_counterexample_z3(length=10, profile=profile)
    assert res.status == "unsat"
    assert res.analysis is None


def test_z3_prime_prefix_cramer_profile_counterexample() -> None:
    """Even matching the first 5 primes [2, 3, 5, 7, 11] and Cramér gap bounds, d_k(1)=1 breaks."""
    profile = cramer_gap_profile(c=1.6, offset=3, min_cap=2)
    constraints = StructuralConstraints(fixed_prefix=(2, 3, 5, 7, 11))
    res = synthesize_counterexample_z3(length=12, profile=profile, constraints=constraints)
    assert res.status == "found"
    assert res.analysis is not None
    seq = res.analysis.sequence
    assert seq[:5] == (2, 3, 5, 7, 11)
    ok, msg = profile.satisfies(seq)
    assert ok, msg
    k, val = _assert_independent_counterexample(seq)
    assert k == res.analysis.first_violation_row
    assert val == res.analysis.first_violation_value
    assert k >= 5  # Cannot break before the prime prefix runs out


def test_z3_maximize_collapse_depth_preserving_gilbreath() -> None:
    profile = constant_gap_profile(6)
    constraints = StructuralConstraints(fixed_prefix=(2, 3, 5))
    res = maximize_collapse_depth_z3(
        length=10,
        profile=profile,
        constraints=constraints,
        preserve_gilbreath=True,
    )
    assert res.status == "found"
    assert res.analysis is not None
    seq = res.analysis.sequence
    ok, msg = profile.satisfies(seq)
    assert ok, msg
    tri = _independent_triangle(seq)
    # Every row must still have d_k(1) == 1
    assert all(tri[k][0] == 1 for k in range(1, len(tri)))
    assert res.analysis.collapse_depth is not None
    assert res.analysis.collapse_depth >= 5
    # Verify independently that row K-1 has an entry > 2 in its tail
    k = res.analysis.collapse_depth
    assert any(v > 2 for v in tri[k - 1][1:])
    assert all(v in (0, 2) for v in tri[k][1:])


# ---------------------------------------------------------------------------
# 2. Constructive Chase-Hunter-Tao (2026) Gadget Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("d", [4, 6])
def test_zero_d_block_gadget_delays_collapse_and_breaks(d: int) -> None:
    seq = build_zero_d_block_gadget(d=d, block_length=10, prefix_twos=2, pattern="single_pulse")
    an = analyze_sequence(seq)
    assert an.valid_sequence
    tri = _independent_triangle(seq)
    # Row 2 tail contains entries from {0, d} with d >= 4
    assert d in tri[2][1:]
    # Amplitude d persists across multiple rows before reaching the left edge
    assert all(max(tri[r][1:]) >= d for r in range(2, 7))
    # Ultimately breaks Gilbreath when d hits the leading 1
    k, val = _assert_independent_counterexample(seq)
    assert k == an.first_violation_row
    assert val == d - 1


def test_zero_run_gadget_shields_large_gap() -> None:
    seq_short = build_zero_run_gadget(zero_run_length=3, shielded_gap=8, plateau_gap=2)
    seq_long = build_zero_run_gadget(zero_run_length=9, shielded_gap=8, plateau_gap=2)

    an_short = analyze_sequence(seq_short)
    an_long = analyze_sequence(seq_long)

    assert an_short.valid_sequence and an_long.valid_sequence
    assert an_long.longest_zero_run_by_row[2] >= 9
    assert an_short.breaks_gilbreath and an_long.breaks_gilbreath
    # Longer zero-run delays the row where the shielded jump hits the left edge
    assert an_short.first_violation_row is not None
    assert an_long.first_violation_row is not None
    assert an_long.first_violation_row > an_short.first_violation_row


# ---------------------------------------------------------------------------
# 3. Seeded Evolutionary / Local Search Tests
# ---------------------------------------------------------------------------


def test_evolutionary_search_deterministic_cramer_counterexample() -> None:
    profile = cramer_gap_profile(c=1.5, offset=3, min_cap=4)
    constraints = StructuralConstraints(fixed_prefix=(2, 3, 5, 7))

    res1 = evolve_adversarial_sequence(
        length=20,
        profile=profile,
        objective="break_gilbreath",
        constraints=constraints,
        population_size=30,
        generations=40,
        seed=12345,
    )
    res2 = evolve_adversarial_sequence(
        length=20,
        profile=profile,
        objective="break_gilbreath",
        constraints=constraints,
        population_size=30,
        generations=40,
        seed=12345,
    )
    assert res1.status == "found"
    assert res1.analysis is not None and res2.analysis is not None
    assert res1.analysis.sequence == res2.analysis.sequence
    ok, msg = profile.satisfies(res1.analysis.sequence)
    assert ok, msg
    _assert_independent_counterexample(res1.analysis.sequence)


def test_evolutionary_search_maximize_collapse_depth() -> None:
    profile = constant_gap_profile(8)
    res = evolve_adversarial_sequence(
        length=18,
        profile=profile,
        objective="maximize_collapse_depth",
        preserve_gilbreath=True,
        population_size=30,
        generations=35,
        seed=7,
    )
    assert res.status == "found"
    assert res.analysis is not None
    assert not res.analysis.breaks_gilbreath
    assert res.analysis.collapse_depth is not None
    assert res.analysis.collapse_depth >= 6


# ---------------------------------------------------------------------------
# 4. Lyapunov / Potential-Functional Certifier Tests (Z3 + LP)
# ---------------------------------------------------------------------------


def test_lyapunov_max_entry_weak_pass_strict_fail() -> None:
    # Weak decay of max_entry is CERTIFIED on {0, 2, 4, 6}^5
    weak_res = certify_potential_z3(
        max_entry_potential(),
        max_half_val=3,
        row_length=5,
        mode="weak",
        boundary="open",
    )
    assert weak_res.certified
    assert weak_res.status == "certified"

    # Strict decay of max_entry is FALSIFIED (due to {0, d} invariance)
    strict_res = certify_potential_z3(
        max_entry_potential(),
        max_half_val=3,
        row_length=5,
        mode="strict",
        boundary="open",
    )
    assert not strict_res.certified
    assert strict_res.status == "falsified"
    assert strict_res.counterexample_row is not None
    assert strict_res.transformed_row is not None
    ce = strict_res.counterexample_row
    tx = tuple(abs(ce[i + 1] - ce[i]) for i in range(len(ce) - 1))
    assert tx == strict_res.transformed_row
    assert max(ce) > 2
    assert max(tx) >= max(ce)


def test_lyapunov_max_plus_length_strict_certified_open() -> None:
    res = certify_potential_z3(
        max_plus_length_potential(),
        max_half_val=3,
        row_length=5,
        mode="strict",
        boundary="open",
    )
    assert res.certified
    assert res.status == "certified"


@pytest.mark.parametrize(
    "spec",
    [
        sum_entries_potential(),
        sum_squares_potential(),
        excess_over_2_potential(),
        count_above_2_potential(),
    ],
)
def test_lyapunov_additive_candidates_falsified_for_weak_decay(spec) -> None:
    res = certify_potential_z3(
        spec,
        max_half_val=2,
        row_length=4,
        mode="weak",
        boundary="open",
    )
    assert not res.certified
    assert res.status == "falsified"
    assert res.counterexample_row is not None
    assert res.transformed_row is not None
    # Independently verify Phi(T(r)) > Phi(r) in exact rational arithmetic
    p_before = spec.evaluate_exact(res.counterexample_row)
    p_after = spec.evaluate_exact(res.transformed_row)
    assert p_after > p_before
    assert str(p_before) == res.phi_before_exact
    assert str(p_after) == res.phi_after_exact


def test_lp_additive_lyapunov_infeasible_with_zero_anchor() -> None:
    lp_res = synthesize_additive_lyapunov_lp(
        max_half_val=2,
        row_length=3,
        mode="weak",
        boundary="open",
        zero_anchor=True,
    )
    assert not lp_res.feasible
    assert lp_res.obstruction_row == (0, 4, 0)
    assert lp_res.obstruction_next_row == (4, 4)


def test_lp_additive_lyapunov_feasible_without_zero_anchor_and_z3_crosscheck() -> None:
    """Without zero_anchor on open boundaries, constant weight w(x) = 1 decays because |T(r)| = |r| - 1."""
    lp_res = synthesize_additive_lyapunov_lp(
        max_half_val=2,
        row_length=3,
        mode="weak",
        boundary="open",
        mean_normalized=False,
        zero_anchor=False,
    )
    assert lp_res.feasible
    assert lp_res.exact_weights is not None
    # Cross-check exact rationalized LP weights with Z3 exact certifier
    spec = weighted_additive_potential(lp_res.exact_weights, name="lp_synthesized")
    z3_res = certify_potential_z3(spec, max_half_val=2, row_length=3, mode="weak", boundary="open")
    assert z3_res.certified


def test_lp_additive_lyapunov_strict_infeasible_circular() -> None:
    lp_res = synthesize_additive_lyapunov_lp(
        max_half_val=2,
        row_length=4,
        mode="strict",
        boundary="circular",
        mean_normalized=True,
        zero_anchor=False,
    )
    assert not lp_res.feasible
    assert lp_res.obstruction_row is not None


# ---------------------------------------------------------------------------
# 5. Obstruction Ledger & SHA-256 Deduplication Tests
# ---------------------------------------------------------------------------


def test_obstruction_ledger_deduplication_and_persistence(tmp_path: Path) -> None:
    ledger_path = tmp_path / "obstructions.jsonl"
    ledger = ObstructionLedger(path=ledger_path)

    # 1. Log a Z3 counterexample
    profile = constant_gap_profile(4)
    oracle_res = synthesize_counterexample_z3(length=5, profile=profile)
    rec1, added1 = ledger.log_oracle_result(oracle_res, claim_name="gap4_length5")
    assert added1 is True
    assert ledger.count() == 1
    assert ledger.contains(rec1.sha256)

    # Duplicate log must be deduplicated
    rec1_dup, added1_dup = ledger.log_oracle_result(oracle_res, claim_name="gap4_length5")
    assert added1_dup is False
    assert rec1_dup.sha256 == rec1.sha256
    assert ledger.count() == 1

    # 2. Log a Lyapunov falsification
    lyap_res = certify_potential_z3(
        sum_entries_potential(),
        max_half_val=2,
        row_length=4,
        mode="weak",
    )
    rec2, added2 = ledger.log_lyapunov_falsification(lyap_res)
    assert added2 is True
    assert ledger.count() == 2

    # 3. Log an LP infeasibility
    lp_res = synthesize_additive_lyapunov_lp(max_half_val=2, row_length=3, zero_anchor=True)
    rec3, added3 = ledger.log_lp_infeasibility(lp_res)
    assert added3 is True
    assert ledger.count() == 3

    # 4. Reload ledger in a fresh instance and verify deduplication persists across sessions
    reloaded = ObstructionLedger(path=ledger_path)
    assert reloaded.count() == 3
    _, added_again = reloaded.log_oracle_result(oracle_res, claim_name="gap4_length5")
    assert added_again is False
    assert len(reloaded.load_all()) == 3
    assert len(reloaded.filter_by_category("gilbreath_counterexample")) == 1
    assert len(reloaded.filter_by_category("lyapunov_falsification")) == 1
    assert len(reloaded.filter_by_category("lp_additive_infeasibility")) == 1

    # Verify SHA-256 determinism directly
    expected_hash = compute_witness_sha256(rec1.category, rec1.claim_name, rec1.witness)
    assert expected_hash == rec1.sha256
