"""Gilbreath Adversarial Oracle.

Synthesizes deterministic sequences starting with 2 followed by odd integers
subject to gap-bound profiles (constant or Cramér-type) and optional structural
constraints that either:
  (a) break Gilbreath's property d_k(1) = 1, or
  (b) maximize the {0, 2}-collapse depth K (including Chase-Hunter-Tao 2026
      {0, d}-invariant block gadgets for d >= 4 and long zero-run gadgets).

Combines exact Z3 SMT synthesis with seeded evolutionary/local search for
longer sequences.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
from typing import Callable, Literal, Sequence

import z3


# ---------------------------------------------------------------------------
# Exact Gilbreath triangle evaluation (pure Python, integer arithmetic)
# ---------------------------------------------------------------------------


def compute_triangle(seq: Sequence[int], max_rows: int | None = None) -> list[list[int]]:
    """Compute the exact iterated absolute difference triangle for `seq`.

    Row 0 is `list(seq)`. Row k+1 has length len(row k) - 1 with
    `row[k+1][j] = abs(row[k][j+1] - row[k][j])`.
    """
    if not seq:
        return []
    row = [int(x) for x in seq]
    rows = [row]
    limit = len(row) - 1 if max_rows is None else min(len(row) - 1, max_rows)
    for _ in range(limit):
        row = [abs(row[j + 1] - row[j]) for j in range(len(row) - 1)]
        rows.append(row)
    return rows


def validate_gilbreath_sequence(seq: Sequence[int]) -> tuple[bool, str]:
    """Check that `seq` starts with 2, followed by strictly increasing odd integers."""
    if len(seq) < 2:
        return False, "Sequence must have length >= 2."
    if seq[0] != 2:
        return False, f"First element must be 2, got {seq[0]}."
    for i in range(1, len(seq)):
        if seq[i] % 2 != 1:
            return False, f"Element at index {i} must be odd, got {seq[i]}."
        if seq[i] <= seq[i - 1]:
            return (
                False,
                f"Sequence must be strictly increasing at index {i}: {seq[i - 1]} >= {seq[i]}.",
            )
    return True, "ok"


@dataclass(frozen=True)
class TriangleAnalysis:
    """Exact analysis of a sequence's Gilbreath triangle."""

    sequence: tuple[int, ...]
    gaps: tuple[int, ...]
    valid_sequence: bool
    breaks_gilbreath: bool
    first_violation_row: int | None  # 1-indexed row k where d_k(1) != 1
    first_violation_value: int | None
    collapse_depth: int | None  # smallest k >= 1 with d_k[1:] subset of {0, 2} (None if breaks first)
    max_leading_value: int
    row_max_tails: tuple[int, ...]
    longest_zero_run_by_row: dict[int, int] = field(default_factory=dict)


def _longest_run_of_value(row: Sequence[int], target: int) -> int:
    best = 0
    cur = 0
    for v in row:
        if v == target:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best


def analyze_sequence(seq: Sequence[int]) -> TriangleAnalysis:
    """Analyze a sequence's exact Gilbreath triangle, violation, and {0, 2}-collapse depth."""
    valid, _ = validate_gilbreath_sequence(seq)
    seq_t = tuple(int(x) for x in seq)
    gaps_t = tuple(seq_t[i + 1] - seq_t[i] for i in range(len(seq_t) - 1))
    tri = compute_triangle(seq_t)

    first_violation_row: int | None = None
    first_violation_value: int | None = None
    collapse_depth: int | None = None
    max_leading = 0
    row_max_tails: list[int] = []
    zero_runs: dict[int, int] = {}

    for k in range(1, len(tri)):
        row = tri[k]
        lead = row[0]
        if lead > max_leading:
            max_leading = lead
        if first_violation_row is None and lead != 1:
            first_violation_row = k
            first_violation_value = lead

        tail = row[1:]
        tail_max = max(tail) if tail else 0
        row_max_tails.append(tail_max)

        if k <= 10 and tail:
            zero_runs[k] = _longest_run_of_value(tail, 0)

        if collapse_depth is None and first_violation_row is None:
            if all(v in (0, 2) for v in tail):
                collapse_depth = k

    return TriangleAnalysis(
        sequence=seq_t,
        gaps=gaps_t,
        valid_sequence=valid,
        breaks_gilbreath=first_violation_row is not None,
        first_violation_row=first_violation_row,
        first_violation_value=first_violation_value,
        collapse_depth=collapse_depth,
        max_leading_value=max_leading,
        row_max_tails=tuple(row_max_tails),
        longest_zero_run_by_row=zero_runs,
    )


# ---------------------------------------------------------------------------
# Gap-bound profiles
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GapProfile:
    """Upper-bound profile on consecutive gaps g_n = a_{n+1} - a_n.

    Index convention:
      n = 0: g_0 = a_1 - a_0 (odd, >= 1, since a_0 = 2 and a_1 is odd).
      n >= 1: g_n = a_{n+1} - a_n (even, >= 2).
    """

    name: str
    bound_fn: Callable[[int], int]
    max_first_gap: int = 1
    params: dict[str, float | int | str] = field(default_factory=dict)

    def max_gap_at(self, gap_index: int) -> int:
        if gap_index == 0:
            cap = max(1, int(self.max_first_gap))
            return cap if cap % 2 == 1 else cap - 1
        raw = int(math.floor(self.bound_fn(gap_index)))
        even_cap = raw if raw % 2 == 0 else raw - 1
        return max(2, even_cap)

    def satisfies(self, seq: Sequence[int]) -> tuple[bool, str]:
        ok, msg = validate_gilbreath_sequence(seq)
        if not ok:
            return False, msg
        for i in range(len(seq) - 1):
            g = seq[i + 1] - seq[i]
            cap = self.max_gap_at(i)
            if g > cap:
                return False, f"Gap g_{i}={g} exceeds profile bound {cap}."
        return True, "ok"


def constant_gap_profile(max_gap: int, max_first_gap: int = 1) -> GapProfile:
    """Constant gap bound g_n <= max_gap for all n >= 1."""
    if max_gap < 2:
        raise ValueError("max_gap must be >= 2.")
    even_max = max_gap if max_gap % 2 == 0 else max_gap - 1
    return GapProfile(
        name=f"constant_G{even_max}",
        bound_fn=lambda _n, g=even_max: g,
        max_first_gap=max_first_gap,
        params={"max_gap": even_max, "max_first_gap": max_first_gap},
    )


def cramer_gap_profile(
    c: float = 1.5,
    offset: int = 3,
    min_cap: int = 2,
    max_first_gap: int = 1,
) -> GapProfile:
    """Cramér-type gap bound g_n <= C * (log(n + offset))^2 (floored to even >= min_cap)."""
    if c <= 0:
        raise ValueError("Cramér constant c must be positive.")

    def _bound(n: int) -> int:
        val = c * (math.log(n + offset) ** 2)
        return max(min_cap, int(math.floor(val)))

    return GapProfile(
        name=f"cramer_C{c:.2f}_off{offset}",
        bound_fn=_bound,
        max_first_gap=max_first_gap,
        params={"c": c, "offset": offset, "min_cap": min_cap, "max_first_gap": max_first_gap},
    )


# ---------------------------------------------------------------------------
# Structural constraints & Oracle result
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StructuralConstraints:
    """Optional structural constraints on synthesized sequences."""

    fixed_prefix: tuple[int, ...] = (2, 3)
    min_violation_row: int = 1
    forbid_consecutive_equal_gaps: bool = False
    max_zero_run_row2: int | None = None  # max consecutive equal gaps in d_1[1:]


@dataclass(frozen=True)
class OracleResult:
    """Result from Z3 or evolutionary adversarial synthesis."""

    status: Literal["found", "unsat", "timeout", "best_effort"]
    method: str
    objective: str
    profile_name: str
    analysis: TriangleAnalysis | None
    metadata: dict[str, object] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Z3 SMT Exact Synthesizer
# ---------------------------------------------------------------------------


def _z3_abs_diff(x: z3.ArithRef, y: z3.ArithRef) -> z3.ArithRef:
    return z3.If(x >= y, x - y, y - x)


def _build_z3_triangle_model(
    length: int,
    profile: GapProfile,
    constraints: StructuralConstraints,
) -> tuple[z3.Solver, list[z3.ArithRef], list[list[z3.ArithRef]]]:
    """Encode sequence `a_0..a_{N-1}` and its exact Gilbreath triangle in Z3."""
    if length < 3:
        raise ValueError("length must be >= 3.")

    solver = z3.Solver()
    a = [z3.Int(f"a_{i}") for i in range(length)]

    # Base parity and ordering via integer gap multipliers
    # a_0 = 2; g_0 = 2*k_0 + 1; g_i = 2*k_i (i >= 1)
    solver.add(a[0] == 2)
    g0_cap = profile.max_gap_at(0)
    k0 = z3.Int("k_0")
    solver.add(k0 >= 0, 2 * k0 + 1 <= g0_cap, a[1] == a[0] + 2 * k0 + 1)

    gaps: list[z3.ArithRef] = [a[1] - a[0]]
    for i in range(1, length - 1):
        cap = profile.max_gap_at(i)
        ki = z3.Int(f"k_{i}")
        solver.add(ki >= 1, 2 * ki <= cap, a[i + 1] == a[i] + 2 * ki)
        gaps.append(a[i + 1] - a[i])

    # Fixed prefix constraints
    for idx, val in enumerate(constraints.fixed_prefix):
        if idx < length:
            solver.add(a[idx] == int(val))

    # Optional structural constraints on consecutive equal gaps (row-2 zeros)
    if constraints.forbid_consecutive_equal_gaps:
        for i in range(1, len(gaps) - 1):
            solver.add(gaps[i] != gaps[i + 1])

    if constraints.max_zero_run_row2 is not None:
        max_run = constraints.max_zero_run_row2
        # A run of (max_run + 1) consecutive zeros in d_2[1:] means (max_run + 2) equal consecutive gaps
        span = max_run + 1
        for i in range(1, len(gaps) - span):
            solver.add(z3.Not(z3.And([gaps[i + j] == gaps[i + j + 1] for j in range(span)])))

    # Build triangle rows
    tri: list[list[z3.ArithRef]] = [a]
    for k in range(1, length):
        prev = tri[k - 1]
        row_k = [z3.Int(f"d_{k}_{j}") for j in range(length - k)]
        for j in range(length - k):
            solver.add(row_k[j] == _z3_abs_diff(prev[j + 1], prev[j]))
        tri.append(row_k)

    return solver, a, tri


def synthesize_counterexample_z3(
    length: int,
    profile: GapProfile,
    constraints: StructuralConstraints | None = None,
    timeout_ms: int = 10_000,
) -> OracleResult:
    """Use Z3 to synthesize a sequence of `length` breaking d_k(1) = 1.

    Returns `status="found"` with an independently verified `TriangleAnalysis`
    if satisfiable, or `status="unsat"` if no counterexample exists at `length`
    under the given gap profile and structural constraints.
    """
    c = constraints or StructuralConstraints()
    solver, a, tri = _build_z3_triangle_model(length, profile, c)
    solver.set("timeout", timeout_ms)

    start_row = max(1, c.min_violation_row)
    if start_row >= length:
        raise ValueError("min_violation_row must be < length.")

    # Enforce d_k(1) == 1 before min_violation_row if requested
    for k in range(1, start_row):
        solver.add(tri[k][0] == 1)

    solver.add(z3.Or([tri[k][0] != 1 for k in range(start_row, length)]))

    res = solver.check()
    if res == z3.sat:
        model = solver.model()
        seq = [model.eval(v, model_completion=True).as_long() for v in a]
        analysis = analyze_sequence(seq)
        return OracleResult(
            status="found",
            method="z3_smt",
            objective="break_gilbreath",
            profile_name=profile.name,
            analysis=analysis,
            metadata={"length": length, "min_violation_row": start_row},
        )
    if res == z3.unsat:
        return OracleResult(
            status="unsat",
            method="z3_smt",
            objective="break_gilbreath",
            profile_name=profile.name,
            analysis=None,
            metadata={"length": length, "min_violation_row": start_row},
        )
    return OracleResult(
        status="timeout",
        method="z3_smt",
        objective="break_gilbreath",
        profile_name=profile.name,
        analysis=None,
        metadata={"length": length, "timeout_ms": timeout_ms},
    )


def maximize_collapse_depth_z3(
    length: int,
    profile: GapProfile,
    constraints: StructuralConstraints | None = None,
    preserve_gilbreath: bool = True,
    timeout_ms: int = 10_000,
) -> OracleResult:
    """Use incremental Z3 binary search to maximize {0, 2}-collapse depth K.

    If `preserve_gilbreath=True`, enforces d_k(1) = 1 for all 1 <= k < length.
    A sequence has collapse depth >= K iff for every row 1 <= r < K, there is
    at least one tail entry d_r[j] > 2 (j >= 1).
    """
    c = constraints or StructuralConstraints()
    solver, a, tri = _build_z3_triangle_model(length, profile, c)
    solver.set("timeout", timeout_ms)

    if preserve_gilbreath:
        for k in range(1, length):
            solver.add(tri[k][0] == 1)

    # Collapse depth K can be at most length - 1 (at row length - 1, tail is empty)
    lo = 1
    hi = length - 1
    best_seq: list[int] | None = None
    best_k = 0

    while lo <= hi:
        mid = (lo + hi) // 2
        solver.push()
        # Require that rows 1 .. mid-1 have NOT collapsed to {0, 2}
        for r in range(1, mid):
            tail = tri[r][1:]
            if not tail:
                solver.add(z3.BoolVal(False))
            else:
                solver.add(z3.Or([entry > 2 for entry in tail]))
        res = solver.check()
        if res == z3.sat:
            model = solver.model()
            best_seq = [model.eval(v, model_completion=True).as_long() for v in a]
            best_k = mid
            solver.pop()
            lo = mid + 1
        else:
            solver.pop()
            hi = mid - 1

    if best_seq is None:
        return OracleResult(
            status="unsat",
            method="z3_smt_max_collapse",
            objective="maximize_collapse_depth",
            profile_name=profile.name,
            analysis=None,
            metadata={"length": length, "preserve_gilbreath": preserve_gilbreath},
        )

    analysis = analyze_sequence(best_seq)
    return OracleResult(
        status="found",
        method="z3_smt_max_collapse",
        objective="maximize_collapse_depth",
        profile_name=profile.name,
        analysis=analysis,
        metadata={
            "length": length,
            "preserve_gilbreath": preserve_gilbreath,
            "certified_max_k": best_k,
        },
    )


# ---------------------------------------------------------------------------
# Constructive Chase-Hunter-Tao (2026) Obstruction Gadgets
# ---------------------------------------------------------------------------


def build_zero_d_block_gadget(
    d: int,
    block_length: int,
    prefix_twos: int = 2,
    base_gap: int = 2,
    pattern: Literal["single_pulse", "alternating", "edge_pulses"] = "single_pulse",
) -> list[int]:
    """Construct a deterministic sequence embedding a {0, d}-invariant block at row 2.

    For even d >= 4 and even base_gap >= 2, gaps drawn from {base_gap, base_gap + d}
    produce a row-2 block taking values strictly in {0, d}. Because {0, d} is closed
    under |x - y| (acting as d * XOR), amplitude d propagates without decay across
    ~block_length rows, delaying {0, 2}-collapse (and breaking d_k(1) = 1 when it
    reaches the left diagonal).
    """
    if d < 4 or d % 2 != 0:
        raise ValueError("d must be an even integer >= 4.")
    if block_length < 2:
        raise ValueError("block_length must be >= 2.")
    if base_gap < 2 or base_gap % 2 != 0:
        raise ValueError("base_gap must be an even integer >= 2.")

    gaps: list[int] = [1] + [2] * prefix_twos
    if pattern == "single_pulse":
        # base_gap repeated, then a single (base_gap + d) pulse, then base_gap repeated
        half = max(1, block_length // 2)
        gaps.extend([base_gap] * half)
        gaps.append(base_gap + d)
        gaps.extend([base_gap] * (block_length - half))
    elif pattern == "alternating":
        for i in range(block_length + 1):
            gaps.append(base_gap + d if i % 2 == 1 else base_gap)
    elif pattern == "edge_pulses":
        gaps.append(base_gap + d)
        gaps.extend([base_gap] * (block_length - 1))
        gaps.append(base_gap + d)
    else:
        raise ValueError(f"Unknown pattern: {pattern}")

    seq = [2]
    for g in gaps:
        seq.append(seq[-1] + g)
    return seq


def build_zero_run_gadget(
    zero_run_length: int,
    shielded_gap: int = 6,
    plateau_gap: int = 2,
    prefix_twos: int = 2,
) -> list[int]:
    """Construct a deterministic sequence with a long zero-run at row 2 shielding a large gap.

    A run of `zero_run_length + 1` equal gaps (`plateau_gap`) generates `zero_run_length`
    consecutive zeros at row 2. Placing `shielded_gap` (>= plateau_gap + 4) after the
    zero run causes the jump `|shielded_gap - plateau_gap| >= 4` to propagate across
    the zero run without decaying for at least `zero_run_length` rows.
    """
    if zero_run_length < 2:
        raise ValueError("zero_run_length must be >= 2.")
    if plateau_gap < 2 or plateau_gap % 2 != 0:
        raise ValueError("plateau_gap must be an even integer >= 2.")
    if shielded_gap <= plateau_gap + 2 or shielded_gap % 2 != 0:
        raise ValueError("shielded_gap must be an even integer >= plateau_gap + 4.")

    gaps: list[int] = [1] + [2] * prefix_twos
    gaps.extend([plateau_gap] * (zero_run_length + 1))
    gaps.append(shielded_gap)
    gaps.extend([plateau_gap] * (zero_run_length + 1))

    seq = [2]
    for g in gaps:
        seq.append(seq[-1] + g)
    return seq


# ---------------------------------------------------------------------------
# Seeded Evolutionary / Local Search Synthesizer
# ---------------------------------------------------------------------------


def _gaps_to_sequence(gaps: Sequence[int]) -> list[int]:
    seq = [2]
    for g in gaps:
        seq.append(seq[-1] + g)
    return seq


def _score_candidate(
    analysis: TriangleAnalysis,
    objective: Literal["break_gilbreath", "maximize_collapse_depth"],
    preserve_gilbreath: bool,
) -> tuple[int, int, int]:
    if objective == "break_gilbreath":
        if analysis.breaks_gilbreath:
            # Prefer breaking with higher leading value, and earlier violation
            return (1, analysis.max_leading_value, -(analysis.first_violation_row or 0))
        depth = analysis.collapse_depth or len(analysis.sequence)
        return (0, depth, max(analysis.row_max_tails, default=0))

    # maximize_collapse_depth
    if preserve_gilbreath and analysis.breaks_gilbreath:
        return (-1, 0, 0)
    depth = analysis.collapse_depth if analysis.collapse_depth is not None else len(analysis.sequence)
    return (1, depth, sum(1 for m in analysis.row_max_tails if m > 2))


def evolve_adversarial_sequence(
    length: int,
    profile: GapProfile,
    objective: Literal["break_gilbreath", "maximize_collapse_depth"] = "break_gilbreath",
    constraints: StructuralConstraints | None = None,
    preserve_gilbreath: bool = False,
    population_size: int = 40,
    generations: int = 80,
    seed: int = 42,
) -> OracleResult:
    """Seeded evolutionary + local search over gap vectors respecting `profile`.

    Uses mutation operators tailored to Gilbreath obstructions:
      - single-gap perturbation
      - block-constant (zero-run) injection
      - {b, b+d}-block injection
      - one-point crossover
    """
    if length < 4:
        raise ValueError("length must be >= 4.")
    rng = random.Random(seed)
    c = constraints or StructuralConstraints()
    num_gaps = length - 1

    fixed_gaps: dict[int, int] = {}
    if c.fixed_prefix:
        if c.fixed_prefix[0] != 2:
            raise ValueError("fixed_prefix must start with 2.")
        for i in range(len(c.fixed_prefix) - 1):
            if i < num_gaps:
                fixed_gaps[i] = c.fixed_prefix[i + 1] - c.fixed_prefix[i]

    caps = [profile.max_gap_at(i) for i in range(num_gaps)]

    def random_gap(idx: int) -> int:
        if idx in fixed_gaps:
            return fixed_gaps[idx]
        cap = caps[idx]
        if idx == 0:
            choices = list(range(1, cap + 1, 2))
            return rng.choice(choices)
        choices = list(range(2, cap + 1, 2))
        return rng.choice(choices)

    def repair(gaps: list[int]) -> list[int]:
        out = list(gaps)
        for i in range(num_gaps):
            if i in fixed_gaps:
                out[i] = fixed_gaps[i]
            elif i == 0:
                val = max(1, min(caps[0], out[0]))
                out[0] = val if val % 2 == 1 else max(1, val - 1)
            else:
                val = max(2, min(caps[i], out[i]))
                out[i] = val if val % 2 == 0 else max(2, val - 1)
        return out

    def mutate(gaps: list[int]) -> list[int]:
        child = list(gaps)
        op = rng.random()
        mutable = [i for i in range(num_gaps) if i not in fixed_gaps]
        if not mutable:
            return child

        if op < 0.45:
            # Point mutation (1-3 positions)
            for _ in range(rng.randint(1, min(3, len(mutable)))):
                idx = rng.choice(mutable)
                child[idx] = random_gap(idx)
        elif op < 0.72:
            # Zero-run block injection (constant gap segment)
            start = rng.choice(mutable)
            span = rng.randint(2, max(2, min(8, num_gaps - start)))
            val = random_gap(start)
            for j in range(start, min(num_gaps, start + span)):
                if j not in fixed_gaps and j > 0:
                    child[j] = min(caps[j], val)
        else:
            # {b, b+d} gadget injection
            start = rng.choice(mutable)
            span = rng.randint(3, max(3, min(10, num_gaps - start)))
            d = rng.choice([4, 6, 8])
            for offset, j in enumerate(range(start, min(num_gaps, start + span))):
                if j not in fixed_gaps and j > 0:
                    target = 2 + d if offset % 2 == 1 else 2
                    child[j] = min(caps[j], target)
        return repair(child)

    # Initialize population
    pop: list[list[int]] = [
        repair([random_gap(i) for i in range(num_gaps)]) for _ in range(population_size)
    ]

    best_analysis: TriangleAnalysis | None = None
    best_score: tuple[int, int, int] = (-10**9, -10**9, -10**9)

    for gen in range(generations):
        scored: list[tuple[tuple[int, int, int], list[int], TriangleAnalysis]] = []
        for indiv in pop:
            seq = _gaps_to_sequence(indiv)
            an = analyze_sequence(seq)
            sc = _score_candidate(an, objective, preserve_gilbreath)
            scored.append((sc, indiv, an))
            if sc > best_score:
                best_score = sc
                best_analysis = an

        if objective == "break_gilbreath" and best_analysis is not None and best_analysis.breaks_gilbreath:
            return OracleResult(
                status="found",
                method="evolutionary_search",
                objective=objective,
                profile_name=profile.name,
                analysis=best_analysis,
                metadata={"length": length, "generation": gen, "seed": seed},
            )

        scored.sort(key=lambda item: item[0], reverse=True)
        elite_count = max(4, population_size // 4)
        elites = [item[1] for item in scored[:elite_count]]

        next_pop: list[list[int]] = list(elites)
        while len(next_pop) < population_size:
            p1 = rng.choice(elites)
            if rng.random() < 0.4:
                p2 = rng.choice(elites)
                cut = rng.randint(1, num_gaps - 1)
                child = repair(p1[:cut] + p2[cut:])
                child = mutate(child)
            else:
                child = mutate(p1)
            next_pop.append(child)
        pop = next_pop

    status: Literal["found", "best_effort"] = "best_effort"
    if best_analysis is not None:
        if objective == "break_gilbreath" and best_analysis.breaks_gilbreath:
            status = "found"
        elif objective == "maximize_collapse_depth" and (
            not preserve_gilbreath or not best_analysis.breaks_gilbreath
        ):
            status = "found"

    return OracleResult(
        status=status,
        method="evolutionary_search",
        objective=objective,
        profile_name=profile.name,
        analysis=best_analysis,
        metadata={"length": length, "generations": generations, "seed": seed},
    )
