"""
streaming_verifier.py
Python wrapper for the Rust `gilbreath-verifier` crate with a high-speed NumPy
segmented-sieve + streaming Odlyzko {0, 2} barrier fallback (plus an exact
scalar O(K) anti-diagonal reference implementation and naive full-triangle checker).

Works seamlessly whether or not `cargo` is installed.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np


RUST_DIR = Path(__file__).resolve().parent

# Exact reference values of pi(10^e) for e = 1..9
PI_CHECKPOINTS: tuple[tuple[int, int], ...] = (
    (10, 4),
    (100, 25),
    (1_000, 168),
    (10_000, 1_229),
    (100_000, 9_592),
    (1_000_000, 78_498),
    (10_000_000, 664_579),
    (100_000_000, 5_761_455),
    (1_000_000_000, 50_847_534),
)


@dataclass
class CheckpointRecord:
    x: int
    observed_pi: int
    expected_pi: int
    matched: bool


@dataclass
class AuditReport:
    backend: str
    limit_x: int
    prime_count: int
    max_prime: int
    barrier_k: int
    minimal_k_observed: int | None
    prefix_ok: bool
    barrier_ok: bool
    parity_ok: bool
    pi_checks_ok: bool
    barrier_violations: int
    first_violation: dict[str, int] | None
    verified_rows: int
    pi_checkpoints: list[dict[str, Any]]
    elapsed_ms: float
    # Reported only by the Rust backend; None for the Python backends.
    max_gap_observed: int | None = None
    odlyzko_ratio: float | None = None
    threads_used: int | None = None
    segments_processed: int | None = None
    audit_sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _simple_odd_primes(limit: int) -> np.ndarray:
    """Return all odd primes <= limit as a 1D int64 numpy array."""
    if limit < 3:
        return np.empty(0, dtype=np.int64)
    size = (limit - 1) // 2
    sieve = np.ones(size, dtype=np.bool_)
    sqrt_limit = math.isqrt(limit)
    for i in range((sqrt_limit - 1) // 2):
        if sieve[i]:
            p = 2 * i + 3
            start = (p * p - 3) // 2
            sieve[start::p] = False
    return 2 * np.flatnonzero(sieve).astype(np.int64) + 3


def iter_prime_segments(limit_x: int, segment_odds: int = 262_144):
    """
    Yield contiguous ascending numpy int64 arrays of primes <= limit_x
    using an odd-only segmented Sieve of Eratosthenes.
    """
    if limit_x < 2:
        return
    if limit_x == 2:
        yield np.array([2], dtype=np.int64)
        return

    base_primes = _simple_odd_primes(math.isqrt(limit_x))
    seg_size = max(1024, segment_odds)
    total_odds = (limit_x - 1) // 2
    first_segment = True

    for seg_start in range(0, total_odds, seg_size):
        seg_len = min(seg_size, total_odds - seg_start)
        low = 2 * seg_start + 3
        high = low + 2 * (seg_len - 1)

        sieve = np.ones(seg_len, dtype=np.bool_)
        for p in base_primes:
            p_int = int(p)
            p_sq = p_int * p_int
            if p_sq > high:
                break
            if p_sq >= low:
                first = p_sq
            else:
                rem = low % p_int
                first = low if rem == 0 else low + (p_int - rem)
                if (first & 1) == 0:
                    first += p_int
            idx = (first - low) // 2
            sieve[idx::p_int] = False

        odd_primes = low + 2 * np.flatnonzero(sieve).astype(np.int64)
        if first_segment:
            first_segment = False
            if odd_primes.size > 0:
                yield np.concatenate((np.array([2], dtype=np.int64), odd_primes))
            else:
                yield np.array([2], dtype=np.int64)
        elif odd_primes.size > 0:
            yield odd_primes


def naive_full_triangle_heads(primes: list[int] | np.ndarray) -> list[int]:
    """Compute all N - 1 leading diagonal entries d_k(0) via the full O(N^2) Gilbreath triangle."""
    row = np.asarray(primes, dtype=np.int64)
    heads: list[int] = []
    while row.size > 1:
        row = np.abs(np.diff(row))
        heads.append(int(row[0]))
    return heads


def verify_streaming_scalar(limit_x: int, barrier_k: int = 64, segment_odds: int = 32_768) -> AuditReport:
    """
    Exact O(K) memory scalar anti-diagonal streaming verifier mirroring the Rust implementation.
    Best for small/medium ranges and cross-checking the vectorized engine.
    """
    if barrier_k < 1:
        raise ValueError("barrier_k must be >= 1")

    t0 = time.perf_counter()
    diag = [0] * (barrier_k + 1)
    row_exceeded_two = [False] * (barrier_k + 1)
    prime_count = 0
    max_prime = 0
    prefix_ok = True
    parity_ok = True
    barrier_violations = 0
    first_violation: dict[str, int] | None = None
    next_cp = 0
    pi_checkpoints: list[dict[str, Any]] = []

    for seg in iter_prime_segments(limit_x, segment_odds=segment_odds):
        for p_val in seg.tolist():
            while next_cp < len(PI_CHECKPOINTS) and p_val > PI_CHECKPOINTS[next_cp][0]:
                cx, expected = PI_CHECKPOINTS[next_cp]
                pi_checkpoints.append(
                    {
                        "x": cx,
                        "observed_pi": prime_count,
                        "expected_pi": expected,
                        "matched": prime_count == expected,
                    }
                )
                next_cp += 1

            t = prime_count
            prime_count += 1
            max_prime = p_val
            lim = t if t < barrier_k else barrier_k
            val = p_val
            for k in range(lim):
                prev = diag[k]
                diag[k] = val
                val = abs(val - prev)
                row = k + 1
                if t > row:
                    if (val & 1) != 0:
                        parity_ok = False
                    if val > 2:
                        row_exceeded_two[row] = True

            if t <= barrier_k:
                diag[t] = val
                if t >= 1 and val != 1:
                    prefix_ok = False
            else:
                diag[barrier_k] = val
                if (val & 1) != 0:
                    parity_ok = False
                if val > 2:
                    row_exceeded_two[barrier_k] = True
                    barrier_violations += 1
                    if first_violation is None:
                        first_violation = {
                            "prime_index": t,
                            "column": t - barrier_k,
                            "value": val,
                        }

    while next_cp < len(PI_CHECKPOINTS) and PI_CHECKPOINTS[next_cp][0] <= limit_x:
        cx, expected = PI_CHECKPOINTS[next_cp]
        pi_checkpoints.append(
            {
                "x": cx,
                "observed_pi": prime_count,
                "expected_pi": expected,
                "matched": prime_count == expected,
            }
        )
        next_cp += 1

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    max_valid_k = min(barrier_k, max(0, prime_count - 1))
    minimal_k = next((k for k in range(1, max_valid_k + 1) if not row_exceeded_two[k]), None) if prime_count > 2 else None
    barrier_ok = barrier_violations == 0
    pi_checks_ok = all(c["matched"] for c in pi_checkpoints)
    verified_rows = (prime_count - 1) if (prefix_ok and barrier_ok and prime_count > 1) else 0

    return AuditReport(
        backend="python-scalar",
        limit_x=limit_x,
        prime_count=prime_count,
        max_prime=max_prime,
        barrier_k=barrier_k,
        minimal_k_observed=minimal_k,
        prefix_ok=prefix_ok,
        barrier_ok=barrier_ok,
        parity_ok=parity_ok,
        pi_checks_ok=pi_checks_ok,
        barrier_violations=barrier_violations,
        first_violation=first_violation,
        verified_rows=verified_rows,
        pi_checkpoints=pi_checkpoints,
        elapsed_ms=round(elapsed_ms, 3),
    )


def verify_streaming_numpy(limit_x: int, barrier_k: int = 64, segment_odds: int = 262_144) -> AuditReport:
    """
    High-speed segmented-sieve + vectorized O(K * N) Odlyzko {0, 2} barrier verifier
    with O(K) inter-segment overlap state, parity checks, and pi(10^e) cross-checks.
    """
    if barrier_k < 1:
        raise ValueError("barrier_k must be >= 1")

    t0 = time.perf_counter()
    prime_count = 0
    max_prime = 0
    prefix_ok = True
    parity_ok = True
    barrier_violations = 0
    first_violation: dict[str, int] | None = None
    row_exceeded_two = [False] * (barrier_k + 1)

    next_cp = 0
    pi_checkpoints: list[dict[str, Any]] = []

    # Pending primes buffer (holds overlap of K primes from previous chunk + new segment)
    overlap = np.empty(0, dtype=np.int64)
    is_first_chunk = True
    columns_processed = 0  # number of tail columns checked at row K (starts at 1)

    def _process_chunk(buf: np.ndarray, first_chunk: bool) -> None:
        nonlocal prefix_ok, parity_ok, barrier_violations, first_violation, columns_processed
        row = buf
        max_k = min(barrier_k, row.size - 1)
        for k in range(1, max_k + 1):
            row = np.abs(np.diff(row))
            if first_chunk:
                if int(row[0]) != 1:
                    prefix_ok = False
                tail = row[1:]
            else:
                tail = row
            if tail.size > 0:
                if np.any((tail & 1) != 0):
                    parity_ok = False
                if np.any(tail > 2):
                    row_exceeded_two[k] = True

        if max_k == barrier_k:
            barrier_tail = row[1:] if first_chunk else row
            if barrier_tail.size > 0:
                bad_mask = barrier_tail > 2
                bad_count = int(np.count_nonzero(bad_mask))
                if bad_count > 0:
                    barrier_violations += bad_count
                    if first_violation is None:
                        local_idx = int(np.flatnonzero(bad_mask)[0])
                        col = columns_processed + 1 + local_idx
                        first_violation = {
                            "prime_index": col + barrier_k,
                            "column": col,
                            "value": int(barrier_tail[local_idx]),
                        }
                columns_processed += int(barrier_tail.size)

    for seg in iter_prime_segments(limit_x, segment_odds=segment_odds):
        seg_len = int(seg.size)
        if seg_len == 0:
            continue

        # Update pi(10^e) checkpoints inside this segment
        seg_max = int(seg[-1])
        while next_cp < len(PI_CHECKPOINTS) and PI_CHECKPOINTS[next_cp][0] <= seg_max:
            cx, expected = PI_CHECKPOINTS[next_cp]
            count_in_seg = int(np.searchsorted(seg, cx, side="right"))
            observed = prime_count + count_in_seg
            pi_checkpoints.append(
                {
                    "x": cx,
                    "observed_pi": observed,
                    "expected_pi": expected,
                    "matched": observed == expected,
                }
            )
            next_cp += 1

        prime_count += seg_len
        max_prime = seg_max

        buf = np.concatenate((overlap, seg)) if overlap.size > 0 else seg
        if buf.size > barrier_k:
            _process_chunk(buf, is_first_chunk)
            is_first_chunk = False
            overlap = buf[-barrier_k:]
        else:
            overlap = buf

    # If the entire sequence had <= barrier_k primes, process the prefix directly
    if is_first_chunk and overlap.size > 1:
        _process_chunk(overlap, True)

    while next_cp < len(PI_CHECKPOINTS) and PI_CHECKPOINTS[next_cp][0] <= limit_x:
        cx, expected = PI_CHECKPOINTS[next_cp]
        pi_checkpoints.append(
            {
                "x": cx,
                "observed_pi": prime_count,
                "expected_pi": expected,
                "matched": prime_count == expected,
            }
        )
        next_cp += 1

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    max_valid_k = min(barrier_k, max(0, prime_count - 1))
    minimal_k = next((k for k in range(1, max_valid_k + 1) if not row_exceeded_two[k]), None) if prime_count > 2 else None
    barrier_ok = barrier_violations == 0
    pi_checks_ok = all(c["matched"] for c in pi_checkpoints)
    verified_rows = (prime_count - 1) if (prefix_ok and barrier_ok and prime_count > 1) else 0

    return AuditReport(
        backend="python-numpy",
        limit_x=limit_x,
        prime_count=prime_count,
        max_prime=max_prime,
        barrier_k=barrier_k,
        minimal_k_observed=minimal_k,
        prefix_ok=prefix_ok,
        barrier_ok=barrier_ok,
        parity_ok=parity_ok,
        pi_checks_ok=pi_checks_ok,
        barrier_violations=barrier_violations,
        first_violation=first_violation,
        verified_rows=verified_rows,
        pi_checkpoints=pi_checkpoints,
        elapsed_ms=round(elapsed_ms, 3),
    )


def cargo_available() -> bool:
    return shutil.which("cargo") is not None


def verify_with_rust(limit_x: int, barrier_k: int = 64, segment_odds: int = 262_144) -> AuditReport:
    """Build and invoke the Rust `gilbreath-verifier` crate and parse its JSON audit report."""
    cargo_exe = shutil.which("cargo")
    if not cargo_exe:
        raise RuntimeError("cargo is not installed on PATH")

    proc = subprocess.run(
        [
            cargo_exe,
            "run",
            "--release",
            "--quiet",
            "--",
            "--limit",
            str(limit_x),
            "--barrier-k",
            str(barrier_k),
            "--segment-odds",
            str(segment_odds),
        ],
        cwd=str(RUST_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    if not proc.stdout.strip():
        raise RuntimeError(f"Rust verifier failed (rc={proc.returncode}): {proc.stderr}")
    data = json.loads(proc.stdout)
    return AuditReport(**data)


def verify_odlyzko(
    limit_x: int,
    barrier_k: int = 64,
    segment_odds: int = 262_144,
    prefer_rust: bool = True,
) -> AuditReport:
    """
    Unified entry point: uses the Rust verifier when `cargo` is available and
    `prefer_rust=True`, otherwise falls back to the high-speed NumPy streaming verifier.
    """
    if prefer_rust and cargo_available():
        return verify_with_rust(limit_x=limit_x, barrier_k=barrier_k, segment_odds=segment_odds)
    return verify_streaming_numpy(limit_x=limit_x, barrier_k=barrier_k, segment_odds=segment_odds)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Streaming Odlyzko {0, 2} barrier verifier for Gilbreath's Conjecture."
    )
    parser.add_argument("-x", "--limit", type=int, default=1_000_000, help="Upper bound X on primes (default: 1,000,000).")
    parser.add_argument("-k", "--barrier-k", type=int, default=128, help="Odlyzko barrier row depth K (default: 128).")
    parser.add_argument("--segment-odds", type=int, default=262_144, help="Odd integers per sieve segment.")
    parser.add_argument("--backend", choices=("auto", "rust", "numpy", "scalar"), default="auto")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to write JSON audit report.")
    args = parser.parse_args()

    if args.backend == "auto":
        report = verify_odlyzko(args.limit, args.barrier_k, args.segment_odds, prefer_rust=True)
    elif args.backend == "rust":
        report = verify_with_rust(args.limit, args.barrier_k, args.segment_odds)
    elif args.backend == "numpy":
        report = verify_streaming_numpy(args.limit, args.barrier_k, args.segment_odds)
    else:
        report = verify_streaming_scalar(args.limit, args.barrier_k, args.segment_odds)

    payload = json.dumps(report.to_dict(), indent=2)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(payload, encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
