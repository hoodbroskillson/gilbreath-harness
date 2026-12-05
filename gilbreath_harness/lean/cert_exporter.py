"""
cert_exporter.py
Exports a `sorry`-free Core Lean 4 finite verification certificate for the first N primes
using Odlyzko's {0, 2} Barrier Lemma (`OdlyzkoBarrier.lean`) and `decide` / `native_decide`.
If `lean` is installed on PATH, runs `lean` to type-check the certificate.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal


LEAN_DIR = Path(__file__).resolve().parent
ODLYZKO_BARRIER_PATH = LEAN_DIR / "OdlyzkoBarrier.lean"


@dataclass
class CertificateResult:
    n_primes: int
    max_prime: int
    barrier_k: int
    barrier_m: int
    tactic: str
    standalone: bool
    cert_path: str
    has_sorry: bool
    lean_available: bool
    lean_version: str | None
    typechecked: bool | None
    returncode: int | None
    stderr: str


def first_n_primes(n: int) -> list[int]:
    """Return the first `n` prime numbers using a simple deterministic sieve."""
    if n <= 0:
        return []
    if n == 1:
        return [2]
    # Rosser-Schoenfeld upper bound for p_n (valid for n >= 6; small n handled by floor)
    import math

    if n < 6:
        limit = 15
    else:
        limit = int(n * (math.log(n) + math.log(math.log(n))) + 10)
    while True:
        sieve = bytearray(b"\x01") * (limit + 1)
        sieve[0] = sieve[1] = 0
        for p in range(2, int(math.isqrt(limit)) + 1):
            if sieve[p]:
                sieve[p * p : limit + 1 : p] = b"\x00" * ((limit - p * p) // p + 1)
        primes = [i for i, is_p in enumerate(sieve) if is_p]
        if len(primes) >= n:
            return primes[:n]
        limit *= 2


def compute_minimal_barrier_k(primes: list[int]) -> tuple[int, int]:
    """
    Find the smallest row depth K >= 1 such that:
      - d_k(0) = 1 for all 1 <= k <= K, and
      - d_K(n) in {0, 2} for all 1 <= n <= len(primes) - 1 - K.

    Returns (K, m) where m = len(primes) - 1 - K.
    Raises ValueError if Gilbreath's conjecture fails or no barrier exists.
    """
    n = len(primes)
    if n < 3:
        raise ValueError("Need at least 3 primes to form a non-trivial barrier.")

    row = list(primes)
    for k in range(1, n):
        row = [abs(row[i + 1] - row[i]) for i in range(len(row) - 1)]
        if row[0] != 1:
            raise ValueError(f"Gilbreath failure at row k={k}: d_k(0) = {row[0]}")
        tail = row[1:]
        if all(v in (0, 2) for v in tail):
            return k, len(tail)
    raise ValueError("No {0, 2} barrier found within the provided primes.")


def _render_prime_list_defs(n_primes: int, primes: list[int], chunk_size: int = 400) -> str:
    """Render `primes_{n_primes} : List Nat`.

    For small N (<= chunk_size), emits a single flat list literal.
    For large N (> chunk_size, e.g. N = 10,000+), emits chunked sublists concatenated via
    `List.flatten` so Lean 4 elaborates cleanly without hitting `maxRecDepth`.
    """
    if len(primes) <= chunk_size:
        lines = [
            ", ".join(str(p) for p in primes[i : i + 10])
            for i in range(0, len(primes), 10)
        ]
        body = ",\n  ".join(lines)
        return (
            f"/-- The first {n_primes} prime numbers (0-indexed: `p_0 = 2`, ..., `p_{n_primes - 1} = {primes[-1]}`). -/\n"
            f"def primes_{n_primes} : List Nat := [\n"
            f"  {body}\n"
            f"]"
        )

    chunk_defs: list[str] = []
    chunk_names: list[str] = []
    for idx, start in enumerate(range(0, len(primes), chunk_size)):
        sub = primes[start : start + chunk_size]
        cname = f"primes_{n_primes}_chunk_{idx}"
        chunk_names.append(cname)
        lines = [
            ", ".join(str(p) for p in sub[i : i + 10])
            for i in range(0, len(sub), 10)
        ]
        body = ",\n  ".join(lines)
        chunk_defs.append(f"private def {cname} : List Nat := [\n  {body}\n]")

    chunk_list = ", ".join(chunk_names)
    return (
        "\n\n".join(chunk_defs)
        + "\n\n"
        + f"/-- The first {n_primes} prime numbers (0-indexed: `p_0 = 2`, ..., `p_{n_primes - 1} = {primes[-1]}`). -/\n"
        + f"def primes_{n_primes} : List Nat :=\n"
        + f"  List.flatten [{chunk_list}]"
    )


def render_lean_certificate(
    n_primes: int = 100,
    tactic: Literal["decide", "native_decide"] = "decide",
    standalone: bool = True,
    use_fast_kernel: bool | None = None,
) -> tuple[str, int, int, int]:
    """
    Render a `sorry`-free Core Lean 4 finite verification certificate for the first `n_primes` primes.

    When `use_fast_kernel` is True (default for `n_primes > 200`), uses the tail-recursive
    O(K * N) `verifyOdlyzkoCertFast` kernel and chunked prime lists so `N = 10,000+` primes
    type-check smoothly under `native_decide`, and also emits a DeepMind
    `FormalConjectures/Wikipedia/Gilbreath.lean`-compatible theorem.

    Returns (lean_source, max_prime, barrier_k, barrier_m).
    """
    if tactic not in ("decide", "native_decide"):
        raise ValueError(f"Unsupported tactic: {tactic}")

    fast = (n_primes > 200) if use_fast_kernel is None else use_fast_kernel

    primes = first_n_primes(n_primes)
    barrier_k, barrier_m = compute_minimal_barrier_k(primes)
    max_prime = primes[-1]

    prime_defs = _render_prime_list_defs(n_primes, primes)

    header = (
        "/-\n"
        f"  Auto-generated Core Lean 4 Gilbreath Finite Verification Certificate (N = {n_primes})\n"
        f"  Primes: p_0 = 2 .. p_{n_primes - 1} = {max_prime}\n"
        f"  Odlyzko {{0, 2}} Barrier Depth: K = {barrier_k}, Barrier Length: m = {barrier_m}\n"
        f"  Certified Rows: 1 <= k <= {barrier_k + barrier_m} (= N - 1)\n"
        f"  Kernel: {'verifyOdlyzkoCertFast (O(K*N) tail-recursive)' if fast else 'verifyOdlyzkoCert'}\n"
        "  Zero Mathlib dependencies, zero `sorry`.\n"
        "-/\n\n"
    )

    if standalone:
        core_source = ODLYZKO_BARRIER_PATH.read_text(encoding="utf-8")
        prelude = header + core_source + "\n\nnamespace GilbreathCert\nopen Gilbreath\n\n"
    else:
        prelude = header + "import OdlyzkoBarrier\n\nnamespace GilbreathCert\nopen Gilbreath\n\n"

    checker = "verifyOdlyzkoCertFast" if fast else "verifyOdlyzkoCert"
    sound_thm = "verifyOdlyzkoCertFast_sound" if fast else "verifyOdlyzkoCert_sound"

    fc_block = ""
    if fast:
        fc_block = f"""
/-- DeepMind `FormalConjectures/Wikipedia/Gilbreath.lean`-compatible theorem:
    for any infinite prime sequence `p : Nat → Nat` agreeing with `primes_{n_primes}`,
    `GilbreathPrefixHolds p {n_primes - 1}` holds. -/
theorem gilbreath_verified_{n_primes}_formal_conjectures
    (p : Nat → Nat)
    (hagree : ∀ n, n < primes_{n_primes}.length → p n = listGet primes_{n_primes} n) :
    GilbreathPrefixHolds p {n_primes - 1} := by
  exact verifyOdlyzkoCertFast_sound_formal_conjectures p primes_{n_primes} {barrier_k} {barrier_m} primes_{n_primes}_cert_ok hagree
"""

    cert_body = f"""{prime_defs}

/-- Computable certificate check via Odlyzko's {{0, 2}} Barrier at row `K = {barrier_k}`. -/
theorem primes_{n_primes}_cert_ok :
    {checker} primes_{n_primes} {barrier_k} {barrier_m} = true := by
  {tactic}

/-- Machine-checked finite verification of Gilbreath's Conjecture for the first {n_primes} primes:
    for every `1 ≤ k ≤ {n_primes - 1}`, `d (listGet primes_{n_primes}) k 0 = 1`. -/
theorem gilbreath_verified_{n_primes} :
    ∀ k, 1 ≤ k → k ≤ {n_primes - 1} → d (listGet primes_{n_primes}) k 0 = 1 := by
  exact {sound_thm} primes_{n_primes} {barrier_k} {barrier_m} primes_{n_primes}_cert_ok
{fc_block}
end GilbreathCert
"""
    return prelude + cert_body, max_prime, barrier_k, barrier_m


def check_lean_file(lean_path: Path) -> tuple[bool, str | None, bool | None, int | None, str]:
    """
    If `lean` is installed, invoke `lean <lean_path>` to type-check it.
    Returns (lean_available, lean_version, typechecked, returncode, stderr).
    """
    lean_exe = shutil.which("lean")
    if not lean_exe:
        return False, None, None, None, "lean not found on PATH"

    ver_proc = subprocess.run(
        [lean_exe, "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    lean_version = (ver_proc.stdout or ver_proc.stderr).strip() or None

    proc = subprocess.run(
        [lean_exe, str(lean_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    return True, lean_version, proc.returncode == 0, proc.returncode, proc.stderr.strip()


def export_certificate(
    n_primes: int = 100,
    output_path: Path | None = None,
    tactic: Literal["decide", "native_decide"] = "decide",
    standalone: bool = True,
    run_lean: bool = True,
    use_fast_kernel: bool | None = None,
) -> CertificateResult:
    """Export the Lean 4 certificate to disk and optionally type-check with `lean`."""
    source, max_prime, barrier_k, barrier_m = render_lean_certificate(
        n_primes=n_primes,
        tactic=tactic,
        standalone=standalone,
        use_fast_kernel=use_fast_kernel,
    )
    if output_path is None:
        output_path = LEAN_DIR / f"GilbreathCert{n_primes}.lean"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(source, encoding="utf-8")

    # Strip Lean comments before checking for `sorry`
    has_sorry = _contains_sorry_token(source)

    if run_lean:
        lean_avail, lean_ver, typechecked, rc, stderr = check_lean_file(output_path)
    else:
        lean_avail, lean_ver, typechecked, rc, stderr = (
            shutil.which("lean") is not None,
            None,
            None,
            None,
            "",
        )

    return CertificateResult(
        n_primes=n_primes,
        max_prime=max_prime,
        barrier_k=barrier_k,
        barrier_m=barrier_m,
        tactic=tactic,
        standalone=standalone,
        cert_path=str(output_path),
        has_sorry=has_sorry,
        lean_available=lean_avail,
        lean_version=lean_ver,
        typechecked=typechecked,
        returncode=rc,
        stderr=stderr,
    )


def _contains_sorry_token(lean_source: str) -> bool:
    """Return True if `sorry` appears outside comments in Lean 4 source."""
    import re

    # Remove block comments /- ... -/ (non-nested approximation sufficient for our generated files)
    no_block = re.sub(r"/-.*?-/", "", lean_source, flags=re.DOTALL)
    # Remove line comments -- ...
    no_comments = re.sub(r"--[^\n]*", "", no_block)
    return bool(re.search(r"\bsorry\b", no_comments))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export a zero-Mathlib Core Lean 4 finite verification certificate for Gilbreath's Conjecture."
    )
    parser.add_argument("-n", "--n-primes", type=int, default=100, help="Number of primes N to certify (default: 100).")
    parser.add_argument("-o", "--output", type=Path, default=None, help="Output .lean file path.")
    parser.add_argument("--tactic", choices=("decide", "native_decide"), default="decide", help="Proof tactic for kernel check.")
    parser.add_argument("--no-standalone", action="store_true", help="Import OdlyzkoBarrier instead of inlining.")
    parser.add_argument("--no-check", action="store_true", help="Skip running `lean` even if installed.")
    parser.add_argument("--fast-kernel", action="store_true", help="Force tail-recursive O(K*N) verifyOdlyzkoCertFast kernel.")
    args = parser.parse_args()

    res = export_certificate(
        n_primes=args.n_primes,
        output_path=args.output,
        tactic=args.tactic,
        standalone=not args.no_standalone,
        run_lean=not args.no_check,
        use_fast_kernel=True if args.fast_kernel else None,
    )
    print(json.dumps(asdict(res), indent=2))


if __name__ == "__main__":
    main()
