"""Deterministic pytest suite for Track 4: HL1 Bridge, Prime Obstruction Scanner & CLI."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pytest

from gilbreath_harness.cli import main as cli_main
from gilbreath_harness.hl1_bridge import (
    check_admissibility,
    check_alternating_gap_obstruction,
    check_ap_obstruction,
    difference_triangle,
    find_longest_0d_block,
    find_longest_zero_run,
    find_prime_realization,
    primorial,
    scan_prime_obstructions,
    segmented_sieve,
    synthesize_obstruction_tuple,
)


# ---------------------------------------------------------------------------
# 1. Segmented Sieve & Exact OEIS Small-Range Checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "limit,expected_pi",
    [
        (0, 0),
        (1, 0),
        (2, 1),
        (3, 2),
        (10, 4),
        (100, 25),
        (1_000, 168),
        (10_000, 1_229),
        (100_000, 9_592),
        (1_000_000, 78_498),
    ],
)
def test_segmented_sieve_exact_pi(limit: int, expected_pi: int) -> None:
    primes = segmented_sieve(limit)
    assert int(primes.size) == expected_pi
    if expected_pi > 0:
        assert int(primes[0]) == 2
        assert int(primes[-1]) <= limit
        assert np.all(np.diff(primes) > 0)


def test_oeis_a036262_small_triangle() -> None:
    """Verify exact OEIS A036262 rows k = 0..5 on the first 11 primes."""
    first_11 = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31]
    assert segmented_sieve(31).tolist() == first_11

    tri = difference_triangle(first_11, max_depth=5)
    assert tri[0] == [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31]
    assert tri[1] == [1, 2, 2, 4, 2, 4, 2, 4, 6, 2]
    assert tri[2] == [1, 0, 2, 2, 2, 2, 2, 2, 4]
    assert tri[3] == [1, 2, 0, 0, 0, 0, 0, 2]
    assert tri[4] == [1, 2, 0, 0, 0, 0, 2]
    assert tri[5] == [1, 2, 0, 0, 0, 2]


def test_scanner_matches_naive_triangle_on_small_ranges() -> None:
    """Cross-check collapse depth K(x) and row stats against naive full-triangle."""
    for limit in (100, 1_000, 5_000):
        primes = segmented_sieve(limit).tolist()
        tri = difference_triangle(primes, max_depth=100)
        # Naive collapse depth
        naive_k = None
        for k in range(1, len(tri)):
            assert tri[k][0] == 1
            if all(v in (0, 2) for v in tri[k][1:]):
                naive_k = k
                break
        assert naive_k is not None

        report = scan_prime_obstructions(limit=limit, max_scan_depth=10)
        assert report.prime_count == len(primes)
        assert report.gilbreath_verified is True
        assert report.collapse_depth == naive_k
        assert report.max_gap == max(tri[1])

        # Verify depth summaries match naive rows
        for summary in report.depths:
            naive_row = tri[summary.depth]
            assert summary.first_entry == naive_row[0] == 1
            assert summary.max_entry == max(naive_row)
            assert summary.count_gt_2 == sum(1 for v in naive_row[1:] if v > 2)
            assert summary.parity_invariant_holds is True


# ---------------------------------------------------------------------------
# 2. Exact Zero-Run & {0, d}-Block Scanner Unit Tests (vs. Brute Force)
# ---------------------------------------------------------------------------


def _bruteforce_longest_0d_block(
    arr: list[int], min_d: int = 4, min_nonzero_count: int = 1
) -> tuple[int, int, int] | None:
    """Reference O(N^2) checker returning (length, d, start_idx) or None."""
    best: tuple[int, int, int] | None = None
    n = len(arr)
    for i in range(n):
        active_d: int | None = None
        d_count = 0
        for j in range(i, n):
            v = arr[j]
            if v == 0:
                pass
            elif v < min_d:
                break
            elif active_d is None:
                active_d = v
                d_count = 1
            elif v == active_d:
                d_count += 1
            else:
                break
            if active_d is not None and d_count >= min_nonzero_count:
                length = j - i + 1
                if best is None or length > best[0]:
                    best = (length, active_d, i)
    return best


@pytest.mark.parametrize(
    "arr",
    [
        [0, 0, 4, 0, 4, 0, 0, 6, 0, 0, 0],
        [2, 0, 0, 4, 0, 6, 0, 6, 0, 2, 8, 8, 8],
        [0, 0, 0, 2, 2, 0, 0],
        [4, 2, 0, 0, 4, 0, 0, 0],
        [6, 0, 6, 0, 4, 0, 4, 0, 4],
        [0, 0, 4, 0, 0, 6, 0, 0, 0, 0],
    ],
)
@pytest.mark.parametrize("min_nonzero_count", [1, 2])
def test_find_longest_0d_block_matches_bruteforce(
    arr: list[int], min_nonzero_count: int
) -> None:
    ref = _bruteforce_longest_0d_block(arr, min_d=4, min_nonzero_count=min_nonzero_count)
    got = find_longest_0d_block(
        np.array(arr, dtype=np.int64), min_d=4, min_nonzero_count=min_nonzero_count
    )
    if ref is None:
        assert got is None
    else:
        assert got is not None
        assert got.length == ref[0]
        assert got.d == ref[1]
        assert got.column_1based == ref[2] + 2


def test_find_longest_zero_run_synthetic() -> None:
    arr = np.array([2, 0, 0, 4, 0, 0, 0, 0, 2, 0], dtype=np.int64)
    got = find_longest_zero_run(arr)
    assert got is not None
    assert got.length == 4
    assert got.column_1based == 6  # index 4 -> 1-based column 6


def test_prime_scan_up_to_one_million() -> None:
    """Fast real-prime obstruction scan up to x = 10^6."""
    report = scan_prime_obstructions(limit=1_000_000, max_scan_depth=10)
    assert report.prime_count == 78_498
    assert report.max_prime == 999_983
    assert report.max_gap == 114
    assert report.max_gap_prime == 492_113
    assert report.gilbreath_verified is True
    assert report.collapse_depth is not None
    assert 1 < report.collapse_depth <= 200
    assert report.collapse_to_max_gap_ratio is not None
    assert len(report.depths) == 10

    # Depth 1 has strictly positive prime gaps -> no zero runs
    assert report.depths[0].longest_zero_run is None
    # Depth 2 must have zero runs of length >= 2 (e.g. 251, 257, 263, 269 has gaps 6, 6, 6)
    assert report.depths[1].longest_zero_run is not None
    assert report.depths[1].longest_zero_run.length >= 2
    # Every depth 1..10 preserves parity invariant
    assert all(d.parity_invariant_holds for d in report.depths)


# ---------------------------------------------------------------------------
# 3. HL1 Admissible k-Tuple -> Gilbreath Bridge Theorems
# ---------------------------------------------------------------------------


def test_check_admissibility_classic_tuples() -> None:
    assert check_admissibility((0, 2)).is_admissible is True
    assert check_admissibility((0, 2, 6)).is_admissible is True
    assert check_admissibility((0, 2, 6, 8)).is_admissible is True
    assert check_admissibility((0, 4, 6, 10, 12)).is_admissible is True

    # (0, 2, 4) covers all residues mod 3
    bad3 = check_admissibility((0, 2, 4))
    assert bad3.is_admissible is False
    assert bad3.first_obstruction_prime == 3
    assert bad3.obstruction_primes == (3,)

    # (0, 2, 4, 6, 8) covers mod 3 and mod 5
    bad35 = check_admissibility((0, 2, 4, 6, 8))
    assert bad35.is_admissible is False
    assert bad35.obstruction_primes == (3, 5)

    # Duplicate offsets rejected
    with pytest.raises(ValueError, match="distinct"):
        check_admissibility((0, 2, 2))


def test_find_prime_realization_consecutive_ap() -> None:
    # (0, 6, 12, 18) is an admissible 4-AP -> smallest consecutive prime realization is (251, 257, 263, 269)
    real = find_prime_realization((0, 6, 12, 18), search_limit=500, consecutive=True)
    assert real == (251, 257, 263, 269)


def test_depth1_obstructions_and_ap_theorem() -> None:
    # Depth 1 zero run is structurally impossible
    z1 = synthesize_obstruction_tuple(depth=1, pattern_kind="zero_run", length=3)
    assert z1.realizable_by_admissible_tuple is False
    assert z1.structural_obstruction is not None

    # Depth 1 {0, 4}-block of length 2 -> AP of 3 primes with step 4 -> blocked by p = 3
    b1_bad = synthesize_obstruction_tuple(depth=1, pattern_kind="0d_block", length=2, d=4, fixed_step=True)
    assert b1_bad.realizable_by_admissible_tuple is False
    assert b1_bad.obstruction_primes == (3,)
    assert b1_bad.minimal_admissible_step == primorial(3) == 6

    # Depth 1 {0, 6}-block of length 3 -> AP of 4 primes with step 6 -> admissible (primorial(4)=6 | 6)
    b1_ok = synthesize_obstruction_tuple(depth=1, pattern_kind="0d_block", length=3, d=6, fixed_step=True)
    assert b1_ok.realizable_by_admissible_tuple is True
    assert b1_ok.witness_offsets == (0, 6, 12, 18)
    assert b1_ok.target_row_slice == (6, 6, 6)

    # Depth 1 {0, 6}-block of length 4 -> AP of 5 primes with step 6 -> blocked by p = 5
    b1_p5 = synthesize_obstruction_tuple(depth=1, pattern_kind="0d_block", length=4, d=6, fixed_step=True)
    assert b1_p5.realizable_by_admissible_tuple is False
    assert b1_p5.obstruction_primes == (5,)
    assert b1_p5.minimal_admissible_step == primorial(5) == 30


def test_depth2_zero_run_ap_theorem() -> None:
    # AP of 5 primes with step 6 -> depth-2 zero run of length 3 -> blocked by p = 5
    res_bad = check_ap_obstruction(length=5, step=6)
    assert res_bad.realizable_by_admissible_tuple is False
    assert res_bad.obstruction_primes == (5,)
    assert res_bad.minimal_admissible_step == 30

    # Allowing primorial scaling yields admissible witness with exact zero run at depth 2
    res_ok = synthesize_obstruction_tuple(
        depth=2, pattern_kind="zero_run", length=4, d=6, fixed_step=False
    )
    assert res_ok.realizable_by_admissible_tuple is True
    assert res_ok.witness_offsets is not None
    assert check_admissibility(res_ok.witness_offsets).is_admissible is True
    tri = difference_triangle(res_ok.witness_offsets, max_depth=2)
    assert tri[2] == [0, 0, 0, 0]


def test_alternating_gaps_explicit_obstructions() -> None:
    # Gaps (2, 6, 2) -> offsets (0, 2, 8, 10) -> mod 3: {0, 2, 2, 1} -> blocked by p = 3!
    r_bad = check_alternating_gap_obstruction(num_primes=4, gap_a=2, gap_b=6)
    assert r_bad.realizable_by_admissible_tuple is False
    assert r_bad.obstruction_primes == (3,)

    # Gaps (2, 4, 2, 4) -> offsets (0, 2, 6, 8, 12) -> admissible (avoids 1 mod 3 and 4 mod 5)
    r_ok5 = check_alternating_gap_obstruction(num_primes=5, gap_a=2, gap_b=4)
    assert r_ok5.realizable_by_admissible_tuple is True
    assert r_ok5.target_row_slice == (2, 2, 2)

    # Extending to 6 primes: offsets (0, 2, 6, 8, 12, 14) -> hits all 5 residues mod 5!
    r_bad6 = check_alternating_gap_obstruction(num_primes=6, gap_a=2, gap_b=4)
    assert r_bad6.realizable_by_admissible_tuple is False
    assert r_bad6.obstruction_primes == (5,)


@pytest.mark.parametrize("d", [4, 6, 8, 10])
@pytest.mark.parametrize("length", [4, 7, 12])
def test_depth2_0d_block_crt_always_admissible(d: int, length: int) -> None:
    """Every depth-2 {0, d}-block (even d >= 4) is HL1-admissible via CRT alternating gaps."""
    res = synthesize_obstruction_tuple(depth=2, pattern_kind="0d_block", length=length, d=d)
    assert res.realizable_by_admissible_tuple is True
    assert res.witness_offsets is not None
    assert len(res.witness_offsets) == length + 2
    assert check_admissibility(res.witness_offsets).is_admissible is True

    # Independently recompute triangle
    tri = difference_triangle(res.witness_offsets, max_depth=3)
    assert tri[2] == [d] * length
    assert tri[3] == [0] * (length - 1)


@pytest.mark.parametrize("d", [4, 6, 8])
@pytest.mark.parametrize("length", [5, 9])
def test_depth3_zero_run_and_0d_block_always_admissible(d: int, length: int) -> None:
    """Depth-3 zero runs and {0, d}-blocks are always HL1-admissible."""
    zr = synthesize_obstruction_tuple(depth=3, pattern_kind="zero_run", length=length, d=d)
    assert zr.realizable_by_admissible_tuple is True
    assert zr.witness_offsets is not None
    assert check_admissibility(zr.witness_offsets).is_admissible is True
    assert difference_triangle(zr.witness_offsets, max_depth=3)[3] == [0] * length

    blk = synthesize_obstruction_tuple(depth=3, pattern_kind="0d_block", length=length, d=d)
    assert blk.realizable_by_admissible_tuple is True
    assert blk.witness_offsets is not None
    assert check_admissibility(blk.witness_offsets).is_admissible is True
    row3 = difference_triangle(blk.witness_offsets, max_depth=3)[3]
    assert len(row3) == length
    assert set(row3).issubset({0, d})
    assert d in row3


# ---------------------------------------------------------------------------
# 4. Unified CLI Invocations
# ---------------------------------------------------------------------------


def test_cli_scan_primes_and_check_ktuple_json(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli_main(["scan-primes", "--limit", "10000", "--max-depth", "5", "--json"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["prime_count"] == 1229
    assert data["gilbreath_verified"] is True
    assert len(data["depths"]) == 5

    rc2 = cli_main(["check-ktuple", "--offsets", "0,2,6,8", "--find-primes", "--json"])
    assert rc2 == 0
    data2 = json.loads(capsys.readouterr().out)
    assert data2["result"]["is_admissible"] is True
    assert data2["prime_realization"] == [5, 7, 11, 13]

    rc3 = cli_main(
        ["check-ktuple", "--depth", "1", "--kind", "0d_block", "--length", "3", "--step", "4", "--json"]
    )
    assert rc3 == 0
    data3 = json.loads(capsys.readouterr().out)
    assert data3["realizable_by_admissible_tuple"] is False
    assert data3["obstruction_primes"] == [3]

    rc4 = cli_main(["verify", "--json"])
    assert rc4 == 0
    data4 = json.loads(capsys.readouterr().out)
    assert "lean_dir_present" in data4


def test_cli_module_invocation_subprocess() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "gilbreath_harness.cli",
            "check-ktuple",
            "--depth",
            "2",
            "--kind",
            "0d_block",
            "--length",
            "5",
            "--step",
            "4",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    parsed = json.loads(proc.stdout)
    assert parsed["realizable_by_admissible_tuple"] is True
    assert parsed["target_row_slice"] == [4, 4, 4, 4, 4]
