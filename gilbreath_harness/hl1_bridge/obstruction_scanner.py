"""Prime-difference obstruction scanner for Gilbreath's conjecture.

Implements a fast NumPy segmented prime sieve and vectorized Gilbreath
difference-triangle scanner that measures:
  1. Empirical Odlyzko {0, 2}-collapse depth K(x) vs. max_{p_n <= x} g_n.
  2. Longest zero runs at depths k = 1..max_scan_depth.
  3. Longest shallow {0, d}-valued blocks (d >= 4) at depths k = 1..max_scan_depth
     (the exact deterministic obstructions isolated by Chase-Hunter-Tao 2026).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ZeroRunWitness:
    """A maximal contiguous run of zeros in row k (for column n >= 2)."""

    length: int
    column_1based: int
    start_prime: int


@dataclass(frozen=True)
class BlockWitness:
    """A maximal contiguous {0, d}-valued block (d >= 4) in row k (column n >= 2)."""

    length: int
    d: int
    nonzero_count: int
    column_1based: int
    start_prime: int
    values_preview: tuple[int, ...]


@dataclass(frozen=True)
class DepthObstructionSummary:
    """Summary of Gilbreath difference row k for 1 <= k <= max_scan_depth."""

    depth: int
    row_length: int
    first_entry: int
    max_entry: int
    count_gt_2: int
    parity_invariant_holds: bool
    longest_zero_run: ZeroRunWitness | None
    longest_0d_block: BlockWitness | None
    longest_0d_block_min2: BlockWitness | None


@dataclass(frozen=True)
class PrimeScanReport:
    """Full prime-difference obstruction scan report up to x."""

    limit: int
    prime_count: int
    max_prime: int | None
    max_gap: int
    max_gap_prime: int | None
    collapse_depth: int | None
    collapse_to_max_gap_ratio: float | None
    gilbreath_verified: bool
    depths: tuple[DepthObstructionSummary, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _simple_sieve_odd(limit: int) -> np.ndarray:
    """Simple sieve of Eratosthenes returning all primes <= limit as int64."""
    if limit < 2:
        return np.empty(0, dtype=np.int64)
    if limit == 2:
        return np.array([2], dtype=np.int64)

    # Represent odd numbers 3, 5, ..., limit by index i -> 2*i + 3
    size = (limit - 1) // 2
    is_prime = np.ones(size, dtype=np.bool_)
    root = math.isqrt(limit)
    for i in range((root - 1) // 2):
        if is_prime[i]:
            p = 2 * i + 3
            start = (p * p - 3) // 2
            is_prime[start::p] = False
    odd_primes = (np.flatnonzero(is_prime) * 2 + 3).astype(np.int64)
    return np.concatenate((np.array([2], dtype=np.int64), odd_primes))


def segmented_sieve(limit: int, segment_size: int = 1 << 18) -> np.ndarray:
    """Return all primes p <= limit as a sorted 1D int64 NumPy array.

    Uses a cache-friendly odd-only segmented sieve of Eratosthenes.
    """
    if limit < 2:
        return np.empty(0, dtype=np.int64)
    if limit <= 65_536:
        return _simple_sieve_odd(limit)

    root = math.isqrt(limit)
    base_primes = _simple_sieve_odd(root)
    odd_base = base_primes[1:]  # exclude 2

    chunks: list[np.ndarray] = [base_primes]

    # Sieve odd integers in (root, limit]
    low = root + 1
    if low % 2 == 0:
        low += 1
    # Each segment spans `segment_size` odd integers (value span 2 * segment_size)
    step = 2 * max(segment_size, 1024)
    seg_buf = np.empty(step // 2, dtype=np.bool_)

    while low <= limit:
        high = min(low + step - 2, limit)
        if high % 2 == 0:
            high -= 1
        if high < low:
            break
        n_odds = (high - low) // 2 + 1
        seg = seg_buf[:n_odds]
        seg.fill(True)

        for p_val in odd_base:
            p = int(p_val)
            p_sq = p * p
            if p_sq > high:
                break
            # First odd multiple of p >= max(p*p, low)
            start_val = p_sq if p_sq >= low else ((low + p - 1) // p) * p
            if start_val % 2 == 0:
                start_val += p
            if start_val <= high:
                seg[(start_val - low) // 2 :: p] = False

        primes_in_seg = (np.flatnonzero(seg) * 2 + low).astype(np.int64)
        if primes_in_seg.size:
            chunks.append(primes_in_seg)
        low = high + 2

    return np.concatenate(chunks)


def _rle_int64(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run-length encode a 1D integer NumPy array into (values, starts, lengths)."""
    n = arr.size
    if n == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty, empty
    changes = np.flatnonzero(arr[1:] != arr[:-1]) + 1
    starts = np.empty(changes.size + 1, dtype=np.int64)
    starts[0] = 0
    starts[1:] = changes
    ends = np.empty(changes.size + 1, dtype=np.int64)
    ends[:-1] = changes
    ends[-1] = n
    lengths = ends - starts
    values = arr[starts]
    return values, starts, lengths


def find_longest_zero_run(
    row_tail: np.ndarray,
    primes: np.ndarray | None = None,
) -> ZeroRunWitness | None:
    """Find the longest contiguous run of zeros in ``row_tail`` (columns n >= 2).

    ``row_tail[i]`` corresponds to 1-based column ``n = i + 2`` (and prime ``p_{i+2}``).
    """
    if row_tail.size == 0:
        return None
    vals, starts, lengths = _rle_int64(row_tail)
    zero_mask = vals == 0
    if not np.any(zero_mask):
        return None
    zero_indices = np.flatnonzero(zero_mask)
    best_rel = zero_indices[int(np.argmax(lengths[zero_indices]))]
    best_len = int(lengths[best_rel])
    best_idx = int(starts[best_rel])
    col_1based = best_idx + 2
    start_prime = int(primes[best_idx + 1]) if primes is not None else -1
    return ZeroRunWitness(
        length=best_len,
        column_1based=col_1based,
        start_prime=start_prime,
    )


def find_longest_0d_block(
    row_tail: np.ndarray,
    primes: np.ndarray | None = None,
    min_d: int = 4,
    min_nonzero_count: int = 1,
    preview_cap: int = 24,
) -> BlockWitness | None:
    """Find the longest contiguous {0, d}-valued block (d >= min_d) in ``row_tail``.

    Requires at least ``min_nonzero_count`` occurrences of ``d`` inside the block so
    pure zero runs are not misclassified as {0, d}-blocks. Runs in O(N) time via RLE.
    """
    if row_tail.size == 0:
        return None

    vals, starts, lengths = _rle_int64(row_tail)
    vals_list = vals.tolist()
    starts_list = starts.tolist()
    lengths_list = lengths.tolist()

    best_len = 0
    best_d = 0
    best_start = 0
    best_d_count = 0

    active_d: int | None = None
    cur_start = 0
    cur_len = 0
    cur_d_count = 0
    prev_zero_len = 0
    prev_zero_start = 0

    for v, s, ln in zip(vals_list, starts_list, lengths_list):
        if v == 0:
            prev_zero_len = ln
            prev_zero_start = s
            if active_d is not None:
                cur_len += ln
                if cur_d_count >= min_nonzero_count and cur_len > best_len:
                    best_len = cur_len
                    best_d = active_d
                    best_start = cur_start
                    best_d_count = cur_d_count
        elif v < min_d:
            # Entries like 2 (or 1) cannot belong to any {0, d}-block with d >= min_d.
            active_d = None
            cur_len = 0
            cur_d_count = 0
            prev_zero_len = 0
        else:
            if active_d == v:
                cur_len += ln
                cur_d_count += ln
            else:
                active_d = v
                if prev_zero_len > 0:
                    cur_start = prev_zero_start
                    cur_len = prev_zero_len + ln
                else:
                    cur_start = s
                    cur_len = ln
                cur_d_count = ln
            prev_zero_len = 0
            if cur_d_count >= min_nonzero_count and cur_len > best_len:
                best_len = cur_len
                best_d = active_d
                best_start = cur_start
                best_d_count = cur_d_count

    if best_len == 0:
        return None

    col_1based = best_start + 2
    start_prime = int(primes[best_start + 1]) if primes is not None else -1
    preview_end = best_start + min(best_len, preview_cap)
    preview = tuple(int(x) for x in row_tail[best_start:preview_end])
    return BlockWitness(
        length=best_len,
        d=best_d,
        nonzero_count=best_d_count,
        column_1based=col_1based,
        start_prime=start_prime,
        values_preview=preview,
    )


def scan_prime_obstructions(
    limit: int = 1_000_000,
    max_scan_depth: int = 10,
    max_collapse_depth: int = 2_000,
) -> PrimeScanReport:
    """Scan the Gilbreath difference triangle for primes p <= limit.

    Computes:
      - Exact Odlyzko {0, 2}-collapse depth K(x) and ratio K(x) / max_gap;
      - Verification of d_k(1) = 1 for all 1 <= k < pi(x) via the {0, 2} barrier;
      - Longest zero runs and longest {0, d}-valued blocks (d >= 4) at depths
        k = 1..max_scan_depth.
    """
    primes = segmented_sieve(limit)
    n_primes = int(primes.size)

    if n_primes < 2:
        return PrimeScanReport(
            limit=limit,
            prime_count=n_primes,
            max_prime=int(primes[-1]) if n_primes == 1 else None,
            max_gap=0,
            max_gap_prime=None,
            collapse_depth=None,
            collapse_to_max_gap_ratio=None,
            gilbreath_verified=True,
            depths=(),
        )

    # Row 1: prime gaps d_1(n) = p_{n+1} - p_n
    row = np.diff(primes)
    gap_idx = int(np.argmax(row))
    max_gap = int(row[gap_idx])
    max_gap_prime = int(primes[gap_idx])

    collapse_depth: int | None = None
    gilbreath_ok = True
    depth_summaries: list[DepthObstructionSummary] = []

    depth = 1
    while row.size > 0 and depth <= max(max_scan_depth, max_collapse_depth):
        first_entry = int(row[0])
        if first_entry != 1:
            gilbreath_ok = False

        tail = row[1:]
        max_tail = int(tail.max()) if tail.size > 0 else 0

        if collapse_depth is None and gilbreath_ok and max_tail <= 2:
            collapse_depth = depth

        if depth <= max_scan_depth:
            parity_ok = bool(np.all((tail & 1) == 0)) if tail.size > 0 else True
            count_gt_2 = int(np.count_nonzero(tail > 2)) if tail.size > 0 else 0
            zero_run = find_longest_zero_run(tail, primes=primes)
            block_any = find_longest_0d_block(tail, primes=primes, min_d=4, min_nonzero_count=1)
            block_min2 = find_longest_0d_block(tail, primes=primes, min_d=4, min_nonzero_count=2)
            depth_summaries.append(
                DepthObstructionSummary(
                    depth=depth,
                    row_length=int(row.size),
                    first_entry=first_entry,
                    max_entry=max(first_entry, max_tail),
                    count_gt_2=count_gt_2,
                    parity_invariant_holds=parity_ok,
                    longest_zero_run=zero_run,
                    longest_0d_block=block_any,
                    longest_0d_block_min2=block_min2,
                )
            )

        if depth >= max_scan_depth and collapse_depth is not None:
            break
        if row.size <= 1:
            break

        row = np.abs(np.diff(row))
        depth += 1

    ratio = (
        round(collapse_depth / max_gap, 6)
        if collapse_depth is not None and max_gap > 0
        else None
    )

    return PrimeScanReport(
        limit=limit,
        prime_count=n_primes,
        max_prime=int(primes[-1]),
        max_gap=max_gap,
        max_gap_prime=max_gap_prime,
        collapse_depth=collapse_depth,
        collapse_to_max_gap_ratio=ratio,
        gilbreath_verified=gilbreath_ok and (collapse_depth is not None or n_primes <= max_collapse_depth + 1),
        depths=tuple(depth_summaries),
    )
