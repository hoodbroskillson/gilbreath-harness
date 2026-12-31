"""
test_formal_verifier.py
Pytest suite for Track 3 of `gilbreath_harness/`:
  1. Zero-Mathlib Core Lean 4 proofs (`OdlyzkoBarrier.lean`) and certificate exporter (`cert_exporter.py`)
  2. Rust crate (`gilbreath_harness/rust_verifier/`) build/test (when `cargo` is available) & structural checks
  3. Exact agreement between streaming Odlyzko verifiers (NumPy & scalar) and naive full-triangle computation
  4. Exact pi(10^e) cross-checks (including pi(10^6) = 78,498 and pi(10^7) = 664,579)
  5. Negative/adversarial checks (insufficient K detection, exact first_violation agreement)
"""

from __future__ import annotations

import dataclasses
import importlib.util
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest


HARNESS_DIR = Path(__file__).resolve().parents[1]
LEAN_DIR = HARNESS_DIR / "lean"
RUST_DIR = HARNESS_DIR / "rust_verifier"
ODLYZKO_LEAN = LEAN_DIR / "OdlyzkoBarrier.lean"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


cert_exporter = _load_module("gilbreath_cert_exporter", LEAN_DIR / "cert_exporter.py")
streaming_verifier = _load_module("gilbreath_streaming_verifier", RUST_DIR / "streaming_verifier.py")


# ---------------------------------------------------------------------------
# 1. Lean 4 Core Proofs & Certificate Exporter Tests
# ---------------------------------------------------------------------------


def test_odlyzko_barrier_lean_zero_mathlib_zero_sorry():
    """OdlyzkoBarrier.lean must be zero-Mathlib, zero-sorry, and define all required theorems."""
    assert ODLYZKO_LEAN.exists(), f"Missing {ODLYZKO_LEAN}"
    src = ODLYZKO_LEAN.read_text(encoding="utf-8")

    # Zero Mathlib imports
    assert "import Mathlib" not in src
    assert not re.search(r"^\s*import\s+", src, flags=re.MULTILINE), (
        "OdlyzkoBarrier.lean must rely only on Core Lean 4 Init (no external imports)"
    )

    # Zero `sorry` outside comments
    assert not cert_exporter._contains_sorry_token(src), "Found `sorry` in OdlyzkoBarrier.lean"

    # Required definitions and theorems matching DeepMind FormalConjectures convention
    for symbol in (
        "def absDiff",
        "def d (seq : Nat → Nat) : Nat → (Nat → Nat)",
        "theorem parity_invariant",
        "theorem odlyzko_barrier",
        "theorem gilbreath_prefix_and_barrier",
        "def verifyOdlyzkoCert",
        "theorem verifyOdlyzkoCert_sound",
    ):
        assert symbol in src, f"Missing expected Lean declaration: {symbol}"


def test_cert_exporter_generates_valid_lean_certificates(tmp_path: Path):
    """cert_exporter.py emits sorry-free Lean 4 certificates for N=50 and N=100."""
    res50 = cert_exporter.export_certificate(
        n_primes=50,
        output_path=tmp_path / "Cert50.lean",
        tactic="decide",
        standalone=True,
        run_lean=False,
    )
    assert res50.n_primes == 50
    assert res50.max_prime == 229
    assert res50.barrier_k >= 1
    assert res50.barrier_k + res50.barrier_m == 49
    assert not res50.has_sorry
    cert50_src = (tmp_path / "Cert50.lean").read_text(encoding="utf-8")
    assert "theorem gilbreath_verified_50" in cert50_src
    assert "verifyOdlyzkoCert_sound primes_50" in cert50_src

    res100 = cert_exporter.export_certificate(
        n_primes=100,
        output_path=tmp_path / "Cert100.lean",
        tactic="native_decide",
        standalone=False,
        run_lean=False,
    )
    assert res100.n_primes == 100
    assert res100.max_prime == 541
    assert res100.barrier_k == 11
    assert res100.barrier_m == 88
    assert not res100.has_sorry
    cert100_src = (tmp_path / "Cert100.lean").read_text(encoding="utf-8")
    assert "import OdlyzkoBarrier" in cert100_src
    assert "native_decide" in cert100_src


def test_lean_typecheck_if_installed(tmp_path: Path):
    """If `lean` is installed on PATH, type-check OdlyzkoBarrier.lean and a generated certificate."""
    if shutil.which("lean") is None:
        pytest.skip("lean is not installed on PATH; static syntax/zero-sorry checks already passed")

    avail, _ver, ok, rc, stderr = cert_exporter.check_lean_file(ODLYZKO_LEAN)
    assert avail and ok, f"OdlyzkoBarrier.lean failed lean type-check (rc={rc}): {stderr}"

    res = cert_exporter.export_certificate(
        n_primes=50,
        output_path=tmp_path / "GilbreathCert50.lean",
        tactic="decide",
        standalone=True,
        run_lean=True,
    )
    assert res.typechecked is True, f"Certificate failed lean type-check: {res.stderr}"


# ---------------------------------------------------------------------------
# 2. Rust Crate Structure & Build/Test
# ---------------------------------------------------------------------------


def test_rust_crate_structure():
    """Verify standalone zero-dependency Rust crate layout."""
    cargo_toml = RUST_DIR / "Cargo.toml"
    main_rs = RUST_DIR / "src" / "main.rs"
    assert cargo_toml.exists()
    assert main_rs.exists()

    toml_text = cargo_toml.read_text(encoding="utf-8")
    assert 'name = "gilbreath-verifier"' in toml_text
    assert 'edition = "2021"' in toml_text

    rs_text = main_rs.read_text(encoding="utf-8")
    for required in (
        "struct StreamingOdlyzkoState",
        "pub fn verify_up_to",
        "PI_CHECKPOINTS",
        "#[cfg(test)]",
    ):
        assert required in rs_text


def test_rust_json_keys_match_python_audit_report():
    """The Rust JSON report and the Python AuditReport must have the same fields (no cargo needed)."""
    rs_text = (RUST_DIR / "src" / "main.rs").read_text(encoding="utf-8")
    to_json = rs_text.split("pub fn to_json", 1)[1].split("concat!(", 1)[1].split("),", 1)[0]
    rust_keys = set(re.findall(r'^\s*"  \\"(\w+)\\":', to_json, flags=re.MULTILINE))
    python_keys = {f.name for f in dataclasses.fields(streaming_verifier.AuditReport)}
    assert rust_keys == python_keys


def test_rust_cargo_test_if_installed():
    """If `cargo` is installed on PATH, run `cargo test` and cross-check Rust vs Python."""
    cargo_exe = shutil.which("cargo")
    if cargo_exe is None:
        pytest.skip("cargo is not installed on PATH; Python NumPy/scalar fallback verified below")

    proc = subprocess.run(
        [cargo_exe, "test"],
        cwd=str(RUST_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"cargo test failed:\n{proc.stdout}\n{proc.stderr}"

    # True minimal barrier depth for x = 100,000 (pi = 9,592) is K = 65.
    rust_rep = streaming_verifier.verify_with_rust(limit_x=100_000, barrier_k=70)
    py_rep = streaming_verifier.verify_streaming_numpy(limit_x=100_000, barrier_k=70)
    assert rust_rep.prime_count == py_rep.prime_count == 9_592
    assert rust_rep.minimal_k_observed == py_rep.minimal_k_observed == 65
    assert rust_rep.max_gap_observed == 72  # largest prime gap below 100,000 (31,397 to 31,469)
    assert len(rust_rep.audit_sha256) == 64
    assert rust_rep.prefix_ok and rust_rep.barrier_ok and rust_rep.parity_ok and rust_rep.pi_checks_ok


# ---------------------------------------------------------------------------
# 3. Streaming Verifier vs Naive Full Triangle & pi(x) Cross-Checks
# ---------------------------------------------------------------------------


def test_streaming_agrees_with_naive_full_triangle():
    """Exact agreement between naive O(N^2) triangle, scalar O(K) streaming, and NumPy streaming."""
    primes = cert_exporter.first_n_primes(200)
    max_p = primes[-1]  # 1223
    naive_heads = streaming_verifier.naive_full_triangle_heads(primes)
    assert len(naive_heads) == 199
    assert all(h == 1 for h in naive_heads)

    expected_k, _expected_m = cert_exporter.compute_minimal_barrier_k(primes)

    # Use small segment_odds=1024 to exercise segment boundary stitching
    scalar_rep = streaming_verifier.verify_streaming_scalar(max_p, barrier_k=expected_k + 5, segment_odds=1024)
    numpy_rep = streaming_verifier.verify_streaming_numpy(max_p, barrier_k=expected_k + 5, segment_odds=1024)

    for rep in (scalar_rep, numpy_rep):
        assert rep.prime_count == 200
        assert rep.max_prime == max_p
        assert rep.minimal_k_observed == expected_k
        assert rep.prefix_ok is True
        assert rep.barrier_ok is True
        assert rep.parity_ok is True
        assert rep.pi_checks_ok is True
        assert rep.verified_rows == 199


def test_scalar_and_numpy_multi_segment_exact_agreement():
    """Scalar and NumPy engines agree exactly across multiple sieve segments up to X = 25,000."""
    scalar_rep = streaming_verifier.verify_streaming_scalar(25_000, barrier_k=40, segment_odds=1024)
    numpy_rep = streaming_verifier.verify_streaming_numpy(25_000, barrier_k=40, segment_odds=1024)

    assert scalar_rep.prime_count == numpy_rep.prime_count == 2_762
    assert scalar_rep.max_prime == numpy_rep.max_prime
    assert scalar_rep.minimal_k_observed == numpy_rep.minimal_k_observed
    assert scalar_rep.barrier_violations == numpy_rep.barrier_violations == 0
    assert scalar_rep.pi_checkpoints == numpy_rep.pi_checkpoints
    assert scalar_rep.prefix_ok and numpy_rep.prefix_ok
    assert scalar_rep.parity_ok and numpy_rep.parity_ok


def test_insufficient_barrier_k_detected_identically():
    """When K is intentionally below the minimal barrier depth, both engines report identical first violation."""
    # For primes <= 541 (N=100), minimal K is 11; K=4 must fail barrier check while keeping prefix_ok & parity_ok
    scalar_rep = streaming_verifier.verify_streaming_scalar(541, barrier_k=4, segment_odds=1024)
    numpy_rep = streaming_verifier.verify_streaming_numpy(541, barrier_k=4, segment_odds=1024)

    for rep in (scalar_rep, numpy_rep):
        assert rep.prime_count == 100
        assert rep.prefix_ok is True
        assert rep.parity_ok is True
        assert rep.barrier_ok is False
        assert rep.barrier_violations > 0
        assert rep.verified_rows == 0
        assert rep.minimal_k_observed is None

    assert scalar_rep.barrier_violations == numpy_rep.barrier_violations
    assert scalar_rep.first_violation == numpy_rep.first_violation


def test_pi_million_and_ten_million_cross_checks():
    """Verify Gilbreath's conjecture and exact pi(10^e) checkpoints up to X = 10^6 and X = 10^7."""
    rep_1m = streaming_verifier.verify_odlyzko(limit_x=1_000_000, barrier_k=128)
    assert rep_1m.prime_count == 78_498
    assert rep_1m.prefix_ok is True
    assert rep_1m.barrier_ok is True
    assert rep_1m.parity_ok is True
    assert rep_1m.pi_checks_ok is True
    assert rep_1m.verified_rows == 78_497
    cp_map_1m = {c["x"]: c["observed_pi"] for c in rep_1m.pi_checkpoints}
    assert cp_map_1m[1_000_000] == 78_498

    rep_10m = streaming_verifier.verify_odlyzko(limit_x=10_000_000, barrier_k=200)
    assert rep_10m.prime_count == 664_579
    assert rep_10m.prefix_ok is True
    assert rep_10m.barrier_ok is True
    assert rep_10m.parity_ok is True
    assert rep_10m.pi_checks_ok is True
    assert rep_10m.verified_rows == 664_578
    assert rep_10m.minimal_k_observed is not None and rep_10m.minimal_k_observed <= 200
    cp_map_10m = {c["x"]: c["observed_pi"] for c in rep_10m.pi_checkpoints}
    assert cp_map_10m[10_000_000] == 664_579
