"""HL1 Admissible k-Tuple -> Gilbreath Obstruction Bridge.

Self-contained Hardy-Littlewood (HL1) admissibility checker and constructive
bridge to the shallow {0, d}-block and zero-run obstructions in rows k = 1, 2, 3
of the Gilbreath difference triangle (Chase-Hunter-Tao 2026).

Key exact results implemented and verified here:
  - Depth 1 zero run: structurally impossible (prime gaps g_n >= 2).
  - Depth 1 {0, d}-block of length L (fixed even d >= 4): equivalent to an
    arithmetic progression of L + 1 primes with step d; HL1-admissible iff
    primorial(L + 1) | d. Otherwise the smallest prime p <= L + 1 with p nmid d
    is an exact modular obstruction.
  - Depth 2 zero run of length L (fixed gap g): equivalent to an AP of L + 2
    primes with step g; HL1-admissible iff primorial(L + 2) | g.
  - Depth 2 {0, d}-block of length L (any even d >= 4) & Depth 3 zero run:
    ALWAYS HL1-admissible via CRT-aligned alternating gaps (a, a+d, a, a+d, ...),
    choosing even a >= 2 with 2a + d == 0 (mod odd_primorial(L + 2)).
  - Depth 3 {0, d}-block of length L (any even d >= 4):
    ALWAYS HL1-admissible via the period-6 gap pattern (a, a, a+d, a, a, a-d)
    with primorial(L + 3) | a and a > d, yielding row 3 = (d, 0, d, d, 0, d, ...)
    while occupying at most 2 residue classes modulo every prime p <= L + 3.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Literal, Sequence

from .obstruction_scanner import segmented_sieve


@dataclass(frozen=True)
class AdmissibilityResult:
    """Exact HL1 admissibility certificate for a finite integer tuple H."""

    offsets: tuple[int, ...]
    k: int
    diameter: int
    is_admissible: bool
    obstruction_primes: tuple[int, ...]
    first_obstruction_prime: int | None
    residue_counts: dict[int, int]
    avoided_residues: dict[int, tuple[int, ...]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PatternBridgeResult:
    """Result of testing/synthesizing an HL1 k-tuple for a Gilbreath obstruction."""

    depth: int
    pattern_kind: str
    target_length: int
    d: int
    realizable_by_admissible_tuple: bool
    admissibility: AdmissibilityResult | None
    witness_offsets: tuple[int, ...] | None
    witness_gaps: tuple[int, ...] | None
    target_row_slice: tuple[int, ...] | None
    obstruction_primes: tuple[int, ...]
    structural_obstruction: str | None
    minimal_admissible_step: int | None
    construction: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _small_primes_up_to(n: int) -> list[int]:
    """Self-contained exact sieve returning all primes <= n."""
    if n < 2:
        return []
    is_prime = bytearray(b"\x01") * (n + 1)
    is_prime[0] = 0
    is_prime[1] = 0
    for p in range(2, math.isqrt(n) + 1):
        if is_prime[p]:
            is_prime[p * p : n + 1 : p] = bytearray(len(range(p * p, n + 1, p)))
    return [i for i in range(2, n + 1) if is_prime[i]]


def primorial(n: int) -> int:
    """Return the primorial P#(n) = prod_{p <= n, p prime} p."""
    prod = 1
    for p in _small_primes_up_to(n):
        prod *= p
    return prod


def difference_triangle(
    seq: Sequence[int],
    max_depth: int | None = None,
) -> list[list[int]]:
    """Compute exact integer iterated absolute differences starting at row 0."""
    if not seq:
        return []
    rows: list[list[int]] = [[int(x) for x in seq]]
    limit = len(seq) - 1 if max_depth is None else min(max_depth, len(seq) - 1)
    cur = rows[0]
    for _ in range(limit):
        cur = [abs(cur[i + 1] - cur[i]) for i in range(len(cur) - 1)]
        rows.append(cur)
    return rows


def check_admissibility(offsets: Sequence[int]) -> AdmissibilityResult:
    """Check whether H = {h_1, ..., h_k} is HL1-admissible.

    A tuple H of size k is admissible iff for every prime p <= k,
    |{h mod p : h in H}| < p.
    """
    if not offsets:
        raise ValueError("offsets must be non-empty")
    ints = [int(x) for x in offsets]
    if len(set(ints)) != len(ints):
        raise ValueError("offsets must be pairwise distinct")
    sorted_h = tuple(sorted(ints))
    k = len(sorted_h)
    diameter = sorted_h[-1] - sorted_h[0]

    primes = _small_primes_up_to(k)
    obstructions: list[int] = []
    residue_counts: dict[int, int] = {}
    avoided: dict[int, tuple[int, ...]] = {}

    for p in primes:
        seen = {h % p for h in sorted_h}
        residue_counts[p] = len(seen)
        if len(seen) == p:
            obstructions.append(p)
        else:
            avoided[p] = tuple(r for r in range(p) if r not in seen)

    return AdmissibilityResult(
        offsets=sorted_h,
        k=k,
        diameter=diameter,
        is_admissible=(len(obstructions) == 0),
        obstruction_primes=tuple(obstructions),
        first_obstruction_prime=obstructions[0] if obstructions else None,
        residue_counts=residue_counts,
        avoided_residues=avoided,
    )


def find_prime_realization(
    offsets: Sequence[int],
    search_limit: int = 200_000,
    consecutive: bool = False,
) -> tuple[int, ...] | None:
    """Search for the smallest prime constellation n + H with max(n + H) <= search_limit.

    If ``consecutive=True``, requires that n + h_1, ..., n + h_k are *consecutive* primes
    (so their depth-1 differences are literally the gaps of H).
    """
    if not offsets:
        return None
    sorted_h = tuple(sorted(int(x) for x in offsets))
    base_shift = sorted_h[0]
    rel_h = tuple(h - base_shift for h in sorted_h)
    diam = rel_h[-1]
    if search_limit < 2 + diam:
        return None

    primes = segmented_sieve(search_limit)
    if primes.size < len(rel_h):
        return None

    if consecutive:
        k = len(rel_h)
        target_gaps = tuple(rel_h[i + 1] - rel_h[i] for i in range(k - 1))
        primes_list = primes.tolist()
        for idx in range(len(primes_list) - k + 1):
            p0 = primes_list[idx]
            if p0 + diam > search_limit:
                break
            ok = True
            for j, g in enumerate(target_gaps):
                if primes_list[idx + j + 1] - primes_list[idx + j] != g:
                    ok = False
                    break
            if ok:
                return tuple(primes_list[idx : idx + k])
        return None

    prime_set = set(primes.tolist())
    for p in primes.tolist():
        if p + diam > search_limit:
            break
        if all((p + h) in prime_set for h in rel_h[1:]):
            return tuple(p + h for h in rel_h)
    return None


def _offsets_from_gaps(gaps: Sequence[int]) -> tuple[int, ...]:
    offsets = [0]
    acc = 0
    for g in gaps:
        acc += int(g)
        offsets.append(acc)
    return tuple(offsets)


def check_ap_obstruction(length: int, step: int) -> PatternBridgeResult:
    """Test admissibility of an arithmetic progression of ``length`` primes with step ``step``.

    An AP of ``length`` primes produces:
      - Depth 1: constant ``step`` block of length ``length - 1`` (a {0, step}-block).
      - Depth 2: zero run of length ``length - 2``.
    """
    if length < 2:
        raise ValueError("AP length must be >= 2")
    if step <= 0 or step % 2 != 0:
        raise ValueError("AP step must be a positive even integer")

    gaps = tuple([step] * (length - 1))
    offsets = _offsets_from_gaps(gaps)
    adm = check_admissibility(offsets)
    tri = difference_triangle(offsets, max_depth=2)
    row2 = tuple(tri[2]) if len(tri) > 2 else ()
    min_step = primorial(length)

    return PatternBridgeResult(
        depth=2,
        pattern_kind="zero_run",
        target_length=max(0, length - 2),
        d=step,
        realizable_by_admissible_tuple=adm.is_admissible,
        admissibility=adm,
        witness_offsets=offsets if adm.is_admissible else None,
        witness_gaps=gaps if adm.is_admissible else None,
        target_row_slice=row2,
        obstruction_primes=adm.obstruction_primes,
        structural_obstruction=None,
        minimal_admissible_step=min_step,
        construction=f"AP of {length} primes with step {step}",
    )


def check_alternating_gap_obstruction(
    num_primes: int,
    gap_a: int,
    gap_b: int,
) -> PatternBridgeResult:
    """Test admissibility of alternating prime gaps (gap_a, gap_b, gap_a, gap_b, ...).

    Produces:
      - Depth 1: alternating {gap_a, gap_b} block of length num_primes - 1;
      - Depth 2: constant d = |gap_b - gap_a| block of length num_primes - 2;
      - Depth 3: zero run of length num_primes - 3.
    """
    if num_primes < 3:
        raise ValueError("num_primes must be >= 3")
    if gap_a <= 0 or gap_b <= 0 or gap_a % 2 != 0 or gap_b % 2 != 0:
        raise ValueError("gap_a and gap_b must be positive even integers")

    gaps = tuple(gap_a if i % 2 == 0 else gap_b for i in range(num_primes - 1))
    offsets = _offsets_from_gaps(gaps)
    adm = check_admissibility(offsets)
    d = abs(gap_b - gap_a)
    tri = difference_triangle(offsets, max_depth=3)
    row2 = tuple(tri[2])

    return PatternBridgeResult(
        depth=2,
        pattern_kind="0d_block" if d > 0 else "zero_run",
        target_length=num_primes - 2,
        d=d,
        realizable_by_admissible_tuple=adm.is_admissible,
        admissibility=adm,
        witness_offsets=offsets if adm.is_admissible else None,
        witness_gaps=gaps if adm.is_admissible else None,
        target_row_slice=row2,
        obstruction_primes=adm.obstruction_primes,
        structural_obstruction=None,
        minimal_admissible_step=None,
        construction=f"Alternating gaps ({gap_a}, {gap_b}) for {num_primes} primes",
    )


def _find_admissible_alternating_gaps(
    num_primes: int,
    d: int,
    small_search_cap: int = 200,
) -> tuple[int, ...]:
    """Find an HL1-admissible alternating gap sequence (a, a+d, a, a+d, ...) of num_primes - 1 gaps.

    First searches small even base gaps ``a`` in [2, small_search_cap] for minimal diameter,
    then falls back to the exact CRT construction choosing even ``a >= 2`` with
    ``2a + d == 0 (mod odd_primorial(num_primes))``.
    """
    for a in range(2, small_search_cap + 1, 2):
        gaps = tuple(a if i % 2 == 0 else a + d for i in range(num_primes - 1))
        if check_admissibility(_offsets_from_gaps(gaps)).is_admissible:
            return gaps

    odd_primorial = primorial(num_primes) // 2 if num_primes >= 2 else 1
    if odd_primorial == 1:
        a = 2
    else:
        # Solve 2a == -d (mod odd_primorial) with a even and >= 2
        inv2 = pow(2, -1, odd_primorial)
        a_mod = ((-d) * inv2) % odd_primorial
        a = a_mod if a_mod % 2 == 0 else a_mod + odd_primorial
        if a < 2:
            a += 2 * odd_primorial
    return tuple(a if i % 2 == 0 else a + d for i in range(num_primes - 1))


def _find_admissible_depth3_0d_gaps(
    num_primes: int,
    d: int,
    small_search_cap: int = 200,
) -> tuple[int, ...]:
    """Find an HL1-admissible period-6 gap sequence (a, a, a+d, a, a, a-d) yielding a depth-3 {0, d}-block.

    Row 2 is (0, d, d, 0, d, d, ...) and Row 3 is (d, 0, d, d, 0, d, ...).
    Because the period sum is 6a, choosing any multiple a > d of primorial(num_primes)
    guarantees every offset is congruent to 0 or d mod p for all p <= num_primes,
    so nu_H(p) <= 2 < p for all odd p <= num_primes and nu_H(2) = 1 < 2.
    """
    pattern_delta = (0, 0, d, 0, 0, -d)

    # First try small even a > d for compact witnesses
    start_a = d + 2
    for a in range(start_a, max(start_a + 2, small_search_cap + 1), 2):
        gaps = tuple(a + pattern_delta[i % 6] for i in range(num_primes - 1))
        if check_admissibility(_offsets_from_gaps(gaps)).is_admissible:
            return gaps

    p_sharp = primorial(num_primes)
    step = p_sharp if p_sharp % 2 == 0 else 2 * p_sharp
    mult = (d // step) + 1
    a = mult * step
    if a <= d:
        a += step
    return tuple(a + pattern_delta[i % 6] for i in range(num_primes - 1))


def synthesize_obstruction_tuple(
    depth: int,
    pattern_kind: Literal["zero_run", "0d_block"],
    length: int,
    d: int = 4,
    fixed_step: bool = True,
) -> PatternBridgeResult:
    """Test or synthesize an HL1-admissible k-tuple realizing a target Gilbreath obstruction.

    Args:
        depth: Target Gilbreath triangle depth in {1, 2, 3}.
        pattern_kind: Either ``"zero_run"`` or ``"0d_block"``.
        length: Target length L >= 1 of the obstruction block at ``depth``.
        d: Block amplitude (even >= 4 for ``0d_block``; step size for fixed-step
           ``zero_run`` at depth 2, or depth-2 amplitude for depth-3 ``zero_run``).
        fixed_step: For depth-1 ``0d_block`` and depth-2 ``zero_run``, if True tests
           the exact step ``d`` (reporting modular obstructions if inadmissible);
           if False scales up to a primorial multiple to emit an admissible witness.
    """
    if depth not in (1, 2, 3):
        raise ValueError("depth must be in {1, 2, 3}")
    if pattern_kind not in ("zero_run", "0d_block"):
        raise ValueError("pattern_kind must be 'zero_run' or '0d_block'")
    if length < 1:
        raise ValueError("length must be >= 1")
    if pattern_kind == "0d_block" and (d < 4 or d % 2 != 0):
        raise ValueError("d must be an even integer >= 4 for 0d_block")
    if pattern_kind == "zero_run" and (d < 0 or d % 2 != 0):
        raise ValueError("d must be a non-negative even integer for zero_run")

    # --- Depth 1 ---
    if depth == 1:
        if pattern_kind == "zero_run":
            return PatternBridgeResult(
                depth=1,
                pattern_kind="zero_run",
                target_length=length,
                d=0,
                realizable_by_admissible_tuple=False,
                admissibility=None,
                witness_offsets=None,
                witness_gaps=None,
                target_row_slice=None,
                obstruction_primes=(),
                structural_obstruction=(
                    "Consecutive primes are strictly increasing (g_n >= 2 for n >= 2); "
                    "a zero run at depth 1 is structurally impossible."
                ),
                minimal_admissible_step=None,
                construction="Structural impossibility at depth 1",
            )

        # Depth 1 {0, d}-block: since g_n > 0, must be constant d (AP of length + 1 primes)
        num_primes = length + 1
        min_step = primorial(num_primes)
        step = d if fixed_step else math.lcm(d, min_step)
        gaps = tuple([step] * length)
        offsets = _offsets_from_gaps(gaps)
        adm = check_admissibility(offsets)
        tri = difference_triangle(offsets, max_depth=1)
        return PatternBridgeResult(
            depth=1,
            pattern_kind="0d_block",
            target_length=length,
            d=step,
            realizable_by_admissible_tuple=adm.is_admissible,
            admissibility=adm,
            witness_offsets=offsets if adm.is_admissible else None,
            witness_gaps=gaps if adm.is_admissible else None,
            target_row_slice=tuple(tri[1]),
            obstruction_primes=adm.obstruction_primes,
            structural_obstruction=None,
            minimal_admissible_step=min_step,
            construction=f"Depth-1 constant-{step} AP of {num_primes} primes",
        )

    # --- Depth 2 ---
    if depth == 2:
        num_primes = length + 2
        if pattern_kind == "zero_run":
            min_step = primorial(num_primes)
            if fixed_step:
                step = d if d > 0 else 2
            else:
                step = math.lcm(d, min_step) if d > 0 else min_step
            gaps = tuple([step] * (num_primes - 1))
            offsets = _offsets_from_gaps(gaps)
            adm = check_admissibility(offsets)
            tri = difference_triangle(offsets, max_depth=2)
            return PatternBridgeResult(
                depth=2,
                pattern_kind="zero_run",
                target_length=length,
                d=step,
                realizable_by_admissible_tuple=adm.is_admissible,
                admissibility=adm,
                witness_offsets=offsets if adm.is_admissible else None,
                witness_gaps=gaps if adm.is_admissible else None,
                target_row_slice=tuple(tri[2]),
                obstruction_primes=adm.obstruction_primes,
                structural_obstruction=None,
                minimal_admissible_step=min_step,
                construction=f"Depth-2 zero run via AP of {num_primes} primes (step {step})",
            )

        # Depth 2 {0, d}-block via CRT-aligned alternating gaps
        gaps = _find_admissible_alternating_gaps(num_primes=num_primes, d=d)
        offsets = _offsets_from_gaps(gaps)
        adm = check_admissibility(offsets)
        tri = difference_triangle(offsets, max_depth=2)
        return PatternBridgeResult(
            depth=2,
            pattern_kind="0d_block",
            target_length=length,
            d=d,
            realizable_by_admissible_tuple=adm.is_admissible,
            admissibility=adm,
            witness_offsets=offsets if adm.is_admissible else None,
            witness_gaps=gaps if adm.is_admissible else None,
            target_row_slice=tuple(tri[2]),
            obstruction_primes=adm.obstruction_primes,
            structural_obstruction=None,
            minimal_admissible_step=None,
            construction=(
                f"Depth-2 constant-{d} block via alternating gaps "
                f"({gaps[0]}, {gaps[1]}) for {num_primes} primes"
            ),
        )

    # --- Depth 3 ---
    num_primes = length + 3
    if pattern_kind == "zero_run":
        if d == 0:
            min_step = primorial(num_primes)
            step = min_step
            gaps = tuple([step] * (num_primes - 1))
            offsets = _offsets_from_gaps(gaps)
            adm = check_admissibility(offsets)
            tri = difference_triangle(offsets, max_depth=3)
            return PatternBridgeResult(
                depth=3,
                pattern_kind="zero_run",
                target_length=length,
                d=0,
                realizable_by_admissible_tuple=adm.is_admissible,
                admissibility=adm,
                witness_offsets=offsets if adm.is_admissible else None,
                witness_gaps=gaps if adm.is_admissible else None,
                target_row_slice=tuple(tri[3]),
                obstruction_primes=adm.obstruction_primes,
                structural_obstruction=None,
                minimal_admissible_step=min_step,
                construction=f"Depth-3 zero run via AP of {num_primes} primes (step {step})",
            )

        gaps = _find_admissible_alternating_gaps(num_primes=num_primes, d=d)
        offsets = _offsets_from_gaps(gaps)
        adm = check_admissibility(offsets)
        tri = difference_triangle(offsets, max_depth=3)
        return PatternBridgeResult(
            depth=3,
            pattern_kind="zero_run",
            target_length=length,
            d=d,
            realizable_by_admissible_tuple=adm.is_admissible,
            admissibility=adm,
            witness_offsets=offsets if adm.is_admissible else None,
            witness_gaps=gaps if adm.is_admissible else None,
            target_row_slice=tuple(tri[3]),
            obstruction_primes=adm.obstruction_primes,
            structural_obstruction=None,
            minimal_admissible_step=None,
            construction=(
                f"Depth-3 zero run via alternating gaps ({gaps[0]}, {gaps[1]}) "
                f"for {num_primes} primes (constant {d} at depth 2)"
            ),
        )

    # Depth 3 {0, d}-block via period-6 pattern (a, a, a+d, a, a, a-d)
    gaps = _find_admissible_depth3_0d_gaps(num_primes=num_primes, d=d)
    offsets = _offsets_from_gaps(gaps)
    adm = check_admissibility(offsets)
    tri = difference_triangle(offsets, max_depth=3)
    return PatternBridgeResult(
        depth=3,
        pattern_kind="0d_block",
        target_length=length,
        d=d,
        realizable_by_admissible_tuple=adm.is_admissible,
        admissibility=adm,
        witness_offsets=offsets if adm.is_admissible else None,
        witness_gaps=gaps if adm.is_admissible else None,
        target_row_slice=tuple(tri[3]),
        obstruction_primes=adm.obstruction_primes,
        structural_obstruction=None,
        minimal_admissible_step=None,
        construction=(
            f"Depth-3 {{0, {d}}}-block via period-6 gaps "
            f"({gaps[0]}, {gaps[0]}, {gaps[0]+d}, {gaps[0]}, {gaps[0]}, {gaps[0]-d}) "
            f"for {num_primes} primes"
        ),
    )
