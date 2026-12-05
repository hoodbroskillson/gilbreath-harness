"""Tests for upgraded capabilities across all 4 tracks:
  - Track 1: Pairwise 2-window LP+Z3 Lyapunov search, Dirichlet/TV/Shannon-entropy audits
  - Track 2: Exact simplicial-cone correlated e_3, e_4 for Exp(1) & Uniform(0,1), Exp(1) Hoeffding
  - Track 3: Tail-recursive O(K*N) Lean 4 kernel, DeepMind FormalConjectures compatibility, N=10,000 cert
  - Tracks 1+4: Autonomous Chase-Hunter-Tao Cramér threshold sweep & deep prime obstruction campaign
"""

from __future__ import annotations

from fractions import Fraction
import json
from pathlib import Path
import re
import subprocess
import sys

from gilbreath_harness.adversarial import (
    apply_difference_map,
    audit_non_additive_functional,
    certify_potential_z3,
    dirichlet_energy_potential,
    evaluate_shannon_entropy,
    evaluate_spectral_hf_energy,
    run_non_additive_lyapunov_suite,
    synthesize_pairwise_lyapunov_lp,
    total_variation_potential,
)
from gilbreath_harness.campaign import (
    run_cramer_threshold_sweep,
    run_deep_prime_obstruction_scan,
)
from gilbreath_harness.continuous import (
    certify_exp_gilbreath_hoeffding,
    exact_gilbreath_expectations,
)
from gilbreath_harness.lean import cert_exporter

REPO_ROOT = Path(__file__).resolve().parents[2]
LEAN_DIR = Path(__file__).resolve().parents[1] / "lean"


# ---------------------------------------------------------------------------
# Track 1: Pairwise 2-Window & Non-Additive Lyapunov Tests
# ---------------------------------------------------------------------------


def test_total_variation_and_dirichlet_energy_falsified_by_z3():
    tv = certify_potential_z3(total_variation_potential(), max_half_val=2, row_length=4, mode="weak")
    assert tv.status == "falsified" and not tv.certified and tv.counterexample_row is not None
    assert tv.phi_after is not None and tv.phi_before is not None and tv.phi_after > tv.phi_before

    # Circular boundary must evaluate circular pairs (not open pairs):
    # On (4,0,0,0) -> (4,0,0,4), circular TV is 8 -> 8 (not 4 -> 8).
    tv_spec = total_variation_potential()
    assert tv_spec.evaluate_exact((4, 0, 0, 0), boundary="circular") == Fraction(8)
    assert tv_spec.evaluate_exact((4, 0, 0, 4), boundary="circular") == Fraction(8)
    tv_circ = certify_potential_z3(
        tv_spec, max_half_val=2, row_length=4, mode="weak", boundary="circular"
    )
    assert tv_circ.status == "falsified" and tv_circ.counterexample_row is not None
    assert tv_spec.evaluate_exact(tv_circ.transformed_row, boundary="circular") > tv_spec.evaluate_exact(
        tv_circ.counterexample_row, boundary="circular"
    )

    de = certify_potential_z3(dirichlet_energy_potential(), max_half_val=2, row_length=4, mode="weak")
    assert de.status == "falsified" and not de.certified and de.counterexample_row is not None
    assert de.phi_after is not None and de.phi_before is not None and de.phi_after > de.phi_before


def test_pairwise_2window_lp_and_z3_verification():
    # Open-boundary weak pairwise 2-window potential is FEASIBLE at L=4 (boundary artifact)
    # and Z3-certified, but becomes INFEASIBLE in the bulk at L >= 5!
    open_weak_l4 = synthesize_pairwise_lyapunov_lp(
        max_half_val=2, row_length=4, mode="weak", boundary="open", mean_normalized=False
    )
    assert open_weak_l4.feasible is True
    assert open_weak_l4.z3_verified is True
    assert open_weak_l4.exact_pair_weights is not None and len(open_weak_l4.exact_pair_weights) > 0

    open_weak_l5 = synthesize_pairwise_lyapunov_lp(
        max_half_val=2, row_length=5, mode="weak", boundary="open", mean_normalized=False
    )
    assert open_weak_l5.feasible is False

    # Strict, mean-normalized, and circular pairwise 2-window potentials are INFEASIBLE
    open_strict = synthesize_pairwise_lyapunov_lp(
        max_half_val=2, row_length=4, mode="strict", boundary="open", mean_normalized=False
    )
    assert open_strict.feasible is False

    mean_weak = synthesize_pairwise_lyapunov_lp(
        max_half_val=2, row_length=4, mode="weak", boundary="open", mean_normalized=True
    )
    assert mean_weak.feasible is False

    circ_weak = synthesize_pairwise_lyapunov_lp(
        max_half_val=2,
        row_length=4,
        mode="weak",
        boundary="circular",
        mean_normalized=False,
        verify_with_z3=True,
    )
    assert circ_weak.feasible is False


def test_entropy_and_spectral_functional_audits():
    ent = audit_non_additive_functional(
        "shannon_entropy", evaluate_shannon_entropy, max_half_val=2, row_length=4
    )
    assert ent.weak_decay_holds is False
    assert ent.strict_decay_holds is False
    assert ent.value_after > ent.value_before
    assert apply_difference_map(ent.worst_row, steps=1, boundary="open") == ent.worst_next_row

    # DFT high-frequency energy passes weak decay at L=4 (boundary artifact) but fails at L=5!
    spec_l4 = audit_non_additive_functional(
        "dft_hf", evaluate_spectral_hf_energy, max_half_val=2, row_length=4
    )
    assert spec_l4.strict_decay_holds is False
    spec_l5 = audit_non_additive_functional(
        "dft_hf", evaluate_spectral_hf_energy, max_half_val=2, row_length=5
    )
    assert spec_l5.weak_decay_holds is False
    assert spec_l5.value_after > spec_l5.value_before

    suite = run_non_additive_lyapunov_suite(max_half_val=2, row_length=5)
    assert suite["lp_pairwise_open_weak"]["feasible"] is False
    assert suite["lp_pairwise_circular_weak"]["feasible"] is False
    assert suite["shannon_entropy"]["weak_decay_holds"] is False
    assert suite["dft_high_freq_energy"]["weak_decay_holds"] is False


# ---------------------------------------------------------------------------
# Track 2: Exact Correlated e_3, e_4 & Truncated Exp(1) Hoeffding
# ---------------------------------------------------------------------------


def test_exact_correlated_exp_and_uniform_through_k4():
    exp_res = exact_gilbreath_expectations("exponential", rate=1, max_k=4)
    expected_exp = [
        Fraction(1, 1),
        Fraction(1, 1),
        Fraction(7, 9),
        Fraction(227, 288),
        Fraction(778959731701, 1447295850000),
    ]
    assert exp_res.exact_rationals == expected_exp
    for iv_val, q in zip(exp_res.expectations, expected_exp):
        assert iv_val.contains_fraction(q)
    # Certified non-monotonicity: e_3 = 227/288 > 7/9 = e_2 by +1/96, then e_4 < e_3
    assert exp_res.expectations[2].is_strictly_less_than(exp_res.expectations[3])
    assert exp_res.expectations[4].is_strictly_less_than(exp_res.expectations[3])

    # Non-unit exponential rate scales exactly by 1/rate
    exp_scaled = exact_gilbreath_expectations("exponential", rate=Fraction(3, 2), max_k=4)
    assert exp_scaled.exact_rationals == [q * Fraction(2, 3) for q in expected_exp]

    unif_res = exact_gilbreath_expectations("uniform", max_k=4)
    expected_unif = [
        Fraction(1, 2),
        Fraction(1, 3),
        Fraction(1, 4),
        Fraction(53, 270),
        Fraction(2977, 19200),
    ]
    assert unif_res.exact_rationals == expected_unif
    for iv_val, q in zip(unif_res.expectations, expected_unif):
        assert iv_val.contains_fraction(q)
    # Strictly monotonic decay across all transitions e_0 > e_1 > e_2 > e_3 > e_4
    for k in range(4):
        assert unif_res.expectations[k + 1].is_strictly_less_than(unif_res.expectations[k])


def test_exp_correlated_hoeffding_encloses_exact_values():
    res = certify_exp_gilbreath_hoeffding(max_depth=5, cutoff=16.0, num_samples=6000, delta=1e-4, seed=202607)
    assert len(res.certified_intervals) == 6
    exact_qs = [
        Fraction(1, 1),
        Fraction(1, 1),
        Fraction(7, 9),
        Fraction(227, 288),
        Fraction(778959731701, 1447295850000),
    ]
    for k, q in enumerate(exact_qs):
        assert res.certified_intervals[k].contains_fraction(q), f"Exp(1) Hoeffding CI missed exact e_{k}"


# ---------------------------------------------------------------------------
# Track 3: Scaled Lean 4 Pipeline (N=10,000) & DeepMind Compatibility
# ---------------------------------------------------------------------------


def test_odlyzko_barrier_fast_kernel_and_deepmind_compatibility():
    src = (LEAN_DIR / "OdlyzkoBarrier.lean").read_text(encoding="utf-8")
    for sym in (
        "def nextRowTR",
        "def verifyOdlyzkoCertFast",
        "theorem verifyOdlyzkoCertFast_sound",
        "def dFormalConjectures",
        "theorem d_eq_dFormalConjectures",
        "theorem d_agree_on_prefix",
        "def GilbreathPrefixHolds",
        "theorem verifyOdlyzkoCertFast_sound_formal_conjectures",
    ):
        assert sym in src, f"Missing symbol in OdlyzkoBarrier.lean: {sym}"


def test_gilbreath_cert_10000_static_audit_and_exporter_chunking(tmp_path: Path):
    cert10k = LEAN_DIR / "GilbreathCert10000.lean"
    assert cert10k.is_file(), "Missing scaled GilbreathCert10000.lean"
    src = cert10k.read_text(encoding="utf-8")
    assert not cert_exporter._contains_sorry_token(src)
    assert "import Mathlib" not in src
    assert not re.search(r"\baxiom\b", src)
    assert "verifyOdlyzkoCertFast primes_10000 65 9934 = true" in src
    assert "theorem gilbreath_verified_10000_formal_conjectures" in src
    assert "List.flatten [" in src

    res500 = cert_exporter.export_certificate(
        n_primes=500,
        output_path=tmp_path / "Cert500.lean",
        tactic="native_decide",
        standalone=False,
        run_lean=False,
        use_fast_kernel=True,
    )
    assert res500.n_primes == 500
    assert res500.max_prime == 3571
    assert not res500.has_sorry
    src500 = (tmp_path / "Cert500.lean").read_text(encoding="utf-8")
    assert "List.flatten [" in src500
    assert "verifyOdlyzkoCertFast" in src500
    assert "gilbreath_verified_500_formal_conjectures" in src500


# ---------------------------------------------------------------------------
# Tracks 1 + 4: Obstruction Campaign Runner & CLI
# ---------------------------------------------------------------------------


def test_cramer_threshold_sweep_and_prefix_validation():
    sweep = run_cramer_threshold_sweep(
        c_values=(0.4, 1.6),
        fixed_prefix=(2, 3, 5, 7, 11),
        z3_max_length=12,
        evo_lengths=(14,),
        evo_population=15,
        evo_generations=15,
    )
    pts = {p["c"]: p for p in sweep["points"]}
    assert pts[0.4]["status"] == "prefix_exceeds_profile"
    assert pts[0.4]["unsat_certified_up_to"] == 0
    assert pts[1.6]["status"] == "found_z3"
    assert pts[1.6]["min_counterexample_length"] is not None
    assert sweep["critical_threshold_c_min_broken"] == 1.6
    assert sweep["highest_c_unbroken"] is None
    assert sweep["infeasible_prefix_cs"] == [0.4]


def test_deep_prime_scan_and_cli_campaign():
    scan = run_deep_prime_obstruction_scan(limits=(10_000, 100_000), max_scan_depth=5)
    assert len(scan["scales"]) == 2
    assert scan["scales"][0]["prime_count"] == 1_229
    assert scan["scales"][1]["prime_count"] == 9_592
    assert all(s["gilbreath_verified"] for s in scan["scales"])
    assert len(scan["deepest_scale_hl1_comparison"]) == 3

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "gilbreath_harness.cli",
            "campaign",
            "--c-values",
            "1.6",
            "--limits",
            "10000",
            "--max-depth",
            "4",
            "--z3-max-length",
            "12",
            "--no-save",
            "--json",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["cramer_threshold_sweep_prefix_2_3"]["critical_threshold_c_min_broken"] == 1.6
    assert data["deep_prime_obstruction_scan"]["scales"][0]["prime_count"] == 1_229


# ---------------------------------------------------------------------------
# Phase 2 Upgrades: Exact e_5 + Bernstein k=0..25, Multi-Step/3-Window Lyapunov,
# and Parallel Bit-Packed Checkpointed Rust Verifier
# ---------------------------------------------------------------------------


def test_bernstein_k25_encloses_exact_e0_through_e5_and_beats_hoeffding():
    from gilbreath_harness.continuous.interval_model import (
        certify_gilbreath_bernstein_sequence,
        certify_uniform_gilbreath_hoeffding,
    )

    exp_b = certify_gilbreath_bernstein_sequence(
        "exponential", max_depth=25, num_samples=25_000, cutoff=16.0, delta=1e-4, seed=202607
    )
    unif_b = certify_gilbreath_bernstein_sequence(
        "uniform", max_depth=25, num_samples=25_000, delta=1e-4, seed=202607
    )
    assert len(exp_b.certified_intervals) == 26
    assert len(unif_b.certified_intervals) == 26
    assert exp_b.effective_decay_factor_interval is not None
    assert exp_b.effective_decay_factor_interval.hi_float < 1.0
    assert unif_b.effective_decay_factor_interval is not None
    assert unif_b.effective_decay_factor_interval.hi_float < 1.0

    # Certified exact rationals through k = 5 (including exact e_5!)
    exact_exp_e5 = [
        Fraction(1, 1),
        Fraction(1, 1),
        Fraction(7, 9),
        Fraction(227, 288),
        Fraction(778959731701, 1447295850000),
        Fraction(14008668886481596262550223816901, 25320304994525128311856832700000),
    ]
    exact_unif_e5 = [
        Fraction(1, 2),
        Fraction(1, 3),
        Fraction(1, 4),
        Fraction(53, 270),
        Fraction(2977, 19200),
        Fraction(67049206137770159, 538067137608000000),
    ]
    for k, q in enumerate(exact_exp_e5):
        assert exp_b.certified_intervals[k].contains_fraction(q), f"Exp Bernstein missed e_{k}"
    for k, q in enumerate(exact_unif_e5):
        assert unif_b.certified_intervals[k].contains_fraction(q), f"Unif Bernstein missed e_{k}"

    # Verify Empirical-Bernstein is strictly tighter than Hoeffding at k = 8
    unif_h = certify_uniform_gilbreath_hoeffding(
        max_depth=8, num_samples=25_000, delta=1e-4, seed=202607
    )
    assert unif_b.certified_intervals[8].width < unif_h.certified_intervals[8].width


def test_multistep_and_3window_lyapunov_modulo_zero_d_blocks():
    from gilbreath_harness.adversarial.lyapunov import (
        is_zero_d_invariant_row,
        run_multistep_and_3window_suite,
    )

    assert is_zero_d_invariant_row((0, 4, 4, 0, 4))
    assert not is_zero_d_invariant_row((0, 2, 2, 0, 2))
    assert not is_zero_d_invariant_row((0, 4, 2, 0, 4))

    suite = run_multistep_and_3window_suite(max_half_val=2, row_length=5)
    # 2-step pairwise and 1-step 3-window potentials become Z3-certified feasible!
    assert suite["pairwise_step2_open_unrestricted"]["feasible"] is True
    assert suite["pairwise_step2_open_unrestricted"]["z3_verified"] is True
    assert suite["pairwise_step2_circular_mod_0d"]["feasible"] is True
    assert suite["pairwise_step2_circular_mod_0d"]["z3_verified"] is True
    assert suite["three_window_step1_open_mod_0d"]["feasible"] is True
    assert suite["three_window_step1_open_mod_0d"]["z3_verified"] is True
    assert suite["three_window_step1_circular_mod_0d"]["feasible"] is True
    assert suite["three_window_step1_circular_mod_0d"]["z3_verified"] is True


def test_rust_verifier_parallel_bitpacked_checkpoint_symbols():
    rust_src = (REPO_ROOT / "gilbreath_harness" / "rust_verifier" / "src" / "main.rs").read_text(
        encoding="utf-8"
    )
    for sym in (
        "fn sha256_bytes",
        "fn sieve_segment_bitpacked",
        "thread::scope",
        "pub fn save_checkpoint",
        "pub fn load_checkpoint",
        "pub fn verify_up_to_parallel",
        "test_parallel_matches_single_thread_hash_identically",
        "test_checkpoint_save_and_resume_exact_continuity",
    ):
        assert sym in rust_src, f"Missing upgraded Rust symbol: {sym}"
