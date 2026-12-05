"""Lyapunov / Potential-Functional Certifier for Gilbreath Difference Rows.

Uses Z3 SMT and SciPy LP (HiGHS) to test candidate row-potential functionals
Phi(r) on finite-alphabet difference rows r in {0, 2, ..., 2M}^L for weak
(Phi(T^s(r)) <= Phi(r)) or strict (Phi(T^s(r)) < Phi(r)) decay under the
iterated absolute-difference map T(r)_j = |r_{j+1} - r_j|.

When a candidate fails, returns an explicit, independently verified
counterexample row r and its image T^s(r).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import itertools
import math
from typing import Any, Literal, Mapping, Sequence

import numpy as np
from scipy.optimize import linprog
import z3


BoundaryMode = Literal["open", "circular"]
DecayMode = Literal["weak", "strict"]


# ---------------------------------------------------------------------------
# Pure-Python exact difference map & potential evaluation
# ---------------------------------------------------------------------------


def apply_difference_map(
    row: Sequence[int],
    steps: int = 1,
    boundary: BoundaryMode = "open",
) -> tuple[int, ...]:
    """Apply iterated absolute differencing `steps` times."""
    if steps < 1:
        raise ValueError("steps must be >= 1.")
    cur = [int(x) for x in row]
    for _ in range(steps):
        if boundary == "open":
            if len(cur) < 2:
                raise ValueError("Row too short for open-boundary difference step.")
            cur = [abs(cur[i + 1] - cur[i]) for i in range(len(cur) - 1)]
        elif boundary == "circular":
            if len(cur) < 2:
                raise ValueError("Row too short for circular-boundary difference step.")
            n = len(cur)
            cur = [abs(cur[(i + 1) % n] - cur[i]) for i in range(n)]
        else:
            raise ValueError(f"Unknown boundary mode: {boundary}")
    return tuple(cur)


@dataclass(frozen=True)
class PotentialSpec:
    """Specification of a candidate row-potential functional Phi(r)."""

    name: str
    kind: Literal[
        "max_entry",
        "sum_entries",
        "sum_squares",
        "excess_over_2",
        "count_above_2",
        "max_plus_length",
        "weighted_additive",
        "mean_weighted_additive",
        "total_variation",
        "dirichlet_energy",
        "pairwise_2window",
        "mean_pairwise_2window",
        "three_window",
        "mean_three_window",
    ]
    weights: dict[int, float | Fraction] = field(default_factory=dict)
    pair_weights: dict[tuple[int, int], float | Fraction] = field(default_factory=dict)
    triple_weights: dict[tuple[int, int, int], float | Fraction] = field(default_factory=dict)

    def _weight_frac(self, x: int) -> Fraction:
        raw = self.weights.get(x, 0)
        if isinstance(raw, Fraction):
            return raw
        return Fraction(str(raw))

    def _pair_weight_frac(self, a: int, b: int) -> Fraction:
        raw = self.pair_weights.get((a, b), 0)
        if isinstance(raw, Fraction):
            return raw
        return Fraction(str(raw))

    def _triple_weight_frac(self, a: int, b: int, c: int) -> Fraction:
        raw = self.triple_weights.get((a, b, c), 0)
        if isinstance(raw, Fraction):
            return raw
        return Fraction(str(raw))

    def evaluate_exact(self, row: Sequence[int], boundary: BoundaryMode = "open") -> Fraction:
        """Evaluate Phi(row) using exact rational arithmetic."""
        if not row:
            return Fraction(0)
        if self.kind == "max_entry":
            return Fraction(max(row))
        if self.kind == "sum_entries":
            return Fraction(sum(row))
        if self.kind == "sum_squares":
            return Fraction(sum(x * x for x in row))
        if self.kind == "excess_over_2":
            return Fraction(sum(max(0, x - 2) for x in row))
        if self.kind == "count_above_2":
            return Fraction(sum(1 for x in row if x > 2))
        if self.kind == "max_plus_length":
            return Fraction(max(row) + len(row))
        if self.kind == "weighted_additive":
            return sum((self._weight_frac(x) for x in row), Fraction(0))
        if self.kind == "mean_weighted_additive":
            total = sum((self._weight_frac(x) for x in row), Fraction(0))
            return total / Fraction(len(row))
        if self.kind == "total_variation":
            if len(row) < 2:
                return Fraction(0)
            pairs = _row_pairs(row, boundary)
            return Fraction(sum(abs(b - a) for a, b in pairs))
        if self.kind == "dirichlet_energy":
            if len(row) < 2:
                return Fraction(0)
            pairs = _row_pairs(row, boundary)
            return Fraction(sum((b - a) ** 2 for a, b in pairs))
        if self.kind == "pairwise_2window":
            if len(row) < 2:
                return Fraction(0)
            pairs = _row_pairs(row, boundary)
            return sum((self._pair_weight_frac(a, b) for a, b in pairs), Fraction(0))
        if self.kind == "mean_pairwise_2window":
            if len(row) < 2:
                return Fraction(0)
            pairs = _row_pairs(row, boundary)
            total = sum((self._pair_weight_frac(a, b) for a, b in pairs), Fraction(0))
            return total / Fraction(len(pairs))
        if self.kind == "three_window":
            if len(row) < 3:
                return Fraction(0)
            triples = _row_triples(row, boundary)
            return sum((self._triple_weight_frac(a, b, c) for a, b, c in triples), Fraction(0))
        if self.kind == "mean_three_window":
            if len(row) < 3:
                return Fraction(0)
            triples = _row_triples(row, boundary)
            total = sum((self._triple_weight_frac(a, b, c) for a, b, c in triples), Fraction(0))
            return total / Fraction(len(triples))
        raise ValueError(f"Unsupported potential kind: {self.kind}")


def max_entry_potential() -> PotentialSpec:
    return PotentialSpec(name="max_entry", kind="max_entry")


def sum_entries_potential() -> PotentialSpec:
    return PotentialSpec(name="sum_entries", kind="sum_entries")


def sum_squares_potential() -> PotentialSpec:
    return PotentialSpec(name="sum_squares", kind="sum_squares")


def excess_over_2_potential() -> PotentialSpec:
    return PotentialSpec(name="excess_over_2", kind="excess_over_2")


def count_above_2_potential() -> PotentialSpec:
    return PotentialSpec(name="count_above_2", kind="count_above_2")


def max_plus_length_potential() -> PotentialSpec:
    return PotentialSpec(name="max_plus_length", kind="max_plus_length")


def weighted_additive_potential(
    weights: Mapping[int, float | Fraction],
    name: str = "weighted_additive",
    mean_normalized: bool = False,
) -> PotentialSpec:
    kind: Literal["weighted_additive", "mean_weighted_additive"] = (
        "mean_weighted_additive" if mean_normalized else "weighted_additive"
    )
    cleaned: dict[int, float | Fraction] = {
        int(k): (v if isinstance(v, Fraction) else float(v)) for k, v in weights.items()
    }
    return PotentialSpec(
        name=name,
        kind=kind,
        weights=cleaned,
    )


def total_variation_potential() -> PotentialSpec:
    """Total variation TV(r) = sum_i |r_{i+1} - r_i|."""
    return PotentialSpec(name="total_variation", kind="total_variation")


def dirichlet_energy_potential() -> PotentialSpec:
    """Discrete Dirichlet / high-frequency spectral energy E(r) = sum_i (r_{i+1} - r_i)^2."""
    return PotentialSpec(name="dirichlet_energy", kind="dirichlet_energy")


def pairwise_2window_potential(
    pair_weights: Mapping[tuple[int, int], float | Fraction],
    name: str = "pairwise_2window",
    mean_normalized: bool = False,
) -> PotentialSpec:
    """Pairwise / 2-window potential Phi_W(r) = sum_i W(r_i, r_{i+1}) (or mean-normalized)."""
    kind: Literal["pairwise_2window", "mean_pairwise_2window"] = (
        "mean_pairwise_2window" if mean_normalized else "pairwise_2window"
    )
    cleaned: dict[tuple[int, int], float | Fraction] = {
        (int(k[0]), int(k[1])): (v if isinstance(v, Fraction) else float(v))
        for k, v in pair_weights.items()
    }
    return PotentialSpec(
        name=name,
        kind=kind,
        pair_weights=cleaned,
    )


def three_window_potential(
    triple_weights: Mapping[tuple[int, int, int], float | Fraction],
    name: str = "three_window",
    mean_normalized: bool = False,
) -> PotentialSpec:
    """3-window potential Phi_W(r) = sum_i W(r_i, r_{i+1}, r_{i+2}) (or mean-normalized)."""
    kind: Literal["three_window", "mean_three_window"] = (
        "mean_three_window" if mean_normalized else "three_window"
    )
    cleaned: dict[tuple[int, int, int], float | Fraction] = {
        (int(k[0]), int(k[1]), int(k[2])): (v if isinstance(v, Fraction) else float(v))
        for k, v in triple_weights.items()
    }
    return PotentialSpec(
        name=name,
        kind=kind,
        triple_weights=cleaned,
    )


def is_zero_d_invariant_row(row: Sequence[int]) -> bool:
    """Return True iff `row` is a Chase-Hunter-Tao {0, d}-invariant obstruction row (d >= 4).

    Specifically, all entries lie in {0, d} for a single integer d >= 4, and d appears
    at least once. Such rows are closed under |a - b| and cannot decay in max-amplitude.
    """
    nonzero = {int(x) for x in row if int(x) > 0}
    if len(nonzero) != 1:
        return False
    d = next(iter(nonzero))
    return d >= 4


def _row_triples(row: Sequence[Any], boundary: BoundaryMode) -> list[tuple[Any, Any, Any]]:
    n = len(row)
    if n < 3:
        return []
    if boundary == "open":
        return [(row[i], row[i + 1], row[i + 2]) for i in range(n - 2)]
    return [(row[i], row[(i + 1) % n], row[(i + 2) % n]) for i in range(n)]


def _z3_not_zero_d_invariant(row: Sequence[z3.ArithRef], alphabet: Sequence[int]) -> z3.BoolRef:
    """Z3 constraint excluding all {0, d}-invariant obstruction rows (d >= 4)."""
    clauses = []
    for d in alphabet:
        if d >= 4:
            all_in_0_d = z3.And([z3.Or(x == 0, x == d) for x in row])
            has_d = z3.Or([x == d for x in row])
            clauses.append(z3.Not(z3.And(all_in_0_d, has_d)))
    return z3.And(clauses) if clauses else z3.BoolVal(True)


# ---------------------------------------------------------------------------
# Z3 Potential-Functional Certifier
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LyapunovResult:
    """Result of Z3 Lyapunov / potential-functional certification."""

    potential_name: str
    status: Literal["certified", "falsified", "timeout"]
    certified: bool
    mode: DecayMode
    boundary: BoundaryMode
    max_half_val: int  # alphabet is {0, 2, ..., 2*max_half_val}
    row_length: int
    steps: int
    counterexample_row: tuple[int, ...] | None = None
    transformed_row: tuple[int, ...] | None = None
    phi_before: float | None = None
    phi_after: float | None = None
    phi_before_exact: str | None = None
    phi_after_exact: str | None = None
    diagnostics: str = ""


def _z3_abs_diff(x: z3.ArithRef, y: z3.ArithRef) -> z3.ArithRef:
    return z3.If(x >= y, x - y, y - x)


def _z3_max(exprs: Sequence[z3.ArithRef]) -> z3.ArithRef:
    acc = exprs[0]
    for e in exprs[1:]:
        acc = z3.If(e > acc, e, acc)
    return acc


def _z3_weight_lookup(
    val: z3.ArithRef,
    alphabet: Sequence[int],
    weights: Mapping[int, float | Fraction],
) -> z3.ArithRef:
    # Build exact rational Z3 expression via nested If
    expr: z3.ArithRef = z3.RealVal(0)
    for a in reversed(alphabet):
        raw = weights.get(a, 0)
        w = raw if isinstance(raw, Fraction) else Fraction(str(raw))
        w_z3 = z3.Q(w.numerator, w.denominator)
        expr = z3.If(val == a, w_z3, expr)
    return expr


def _z3_pair_weight_lookup(
    v1: z3.ArithRef,
    v2: z3.ArithRef,
    alphabet: Sequence[int],
    pair_weights: Mapping[tuple[int, int], float | Fraction],
) -> z3.ArithRef:
    expr: z3.ArithRef = z3.RealVal(0)
    for a in reversed(alphabet):
        for b in reversed(alphabet):
            raw = pair_weights.get((a, b), 0)
            w = raw if isinstance(raw, Fraction) else Fraction(str(raw))
            if w != 0:
                w_z3 = z3.Q(w.numerator, w.denominator)
                expr = z3.If(z3.And(v1 == a, v2 == b), w_z3, expr)
    return expr


def _z3_triple_weight_lookup(
    v1: z3.ArithRef,
    v2: z3.ArithRef,
    v3: z3.ArithRef,
    triple_weights: Mapping[tuple[int, int, int], float | Fraction],
) -> z3.ArithRef:
    expr: z3.ArithRef = z3.RealVal(0)
    for (a, b, c), raw in reversed(list(triple_weights.items())):
        w = raw if isinstance(raw, Fraction) else Fraction(str(raw))
        if w != 0:
            w_z3 = z3.Q(w.numerator, w.denominator)
            expr = z3.If(z3.And(v1 == a, v2 == b, v3 == c), w_z3, expr)
    return expr


def _encode_potential_z3(
    row: Sequence[z3.ArithRef],
    spec: PotentialSpec,
    alphabet: Sequence[int],
    boundary: BoundaryMode = "open",
) -> z3.ArithRef:
    if spec.kind == "max_entry":
        return z3.ToReal(_z3_max(row))
    if spec.kind == "sum_entries":
        return z3.ToReal(z3.Sum(row))
    if spec.kind == "sum_squares":
        return z3.ToReal(z3.Sum([x * x for x in row]))
    if spec.kind == "excess_over_2":
        return z3.ToReal(z3.Sum([z3.If(x > 2, x - 2, 0) for x in row]))
    if spec.kind == "count_above_2":
        return z3.ToReal(z3.Sum([z3.If(x > 2, 1, 0) for x in row]))
    if spec.kind == "max_plus_length":
        return z3.ToReal(_z3_max(row) + len(row))
    if spec.kind == "weighted_additive":
        return z3.Sum([_z3_weight_lookup(x, alphabet, spec.weights) for x in row])
    if spec.kind == "mean_weighted_additive":
        total = z3.Sum([_z3_weight_lookup(x, alphabet, spec.weights) for x in row])
        return total / z3.RealVal(len(row))
    if spec.kind == "total_variation":
        if len(row) < 2:
            return z3.RealVal(0)
        pairs = _row_pairs(row, boundary)
        return z3.ToReal(z3.Sum([_z3_abs_diff(b, a) for a, b in pairs]))
    if spec.kind == "dirichlet_energy":
        if len(row) < 2:
            return z3.RealVal(0)
        pairs = _row_pairs(row, boundary)
        return z3.ToReal(z3.Sum([(b - a) * (b - a) for a, b in pairs]))
    if spec.kind == "pairwise_2window":
        if len(row) < 2:
            return z3.RealVal(0)
        pairs = _row_pairs(row, boundary)
        return z3.Sum(
            [_z3_pair_weight_lookup(a, b, alphabet, spec.pair_weights) for a, b in pairs]
        )
    if spec.kind == "mean_pairwise_2window":
        if len(row) < 2:
            return z3.RealVal(0)
        pairs = _row_pairs(row, boundary)
        total = z3.Sum(
            [_z3_pair_weight_lookup(a, b, alphabet, spec.pair_weights) for a, b in pairs]
        )
        return total / z3.RealVal(len(pairs))
    if spec.kind == "three_window":
        if len(row) < 3:
            return z3.RealVal(0)
        triples = _row_triples(row, boundary)
        return z3.Sum(
            [_z3_triple_weight_lookup(a, b, c, spec.triple_weights) for a, b, c in triples]
        )
    if spec.kind == "mean_three_window":
        if len(row) < 3:
            return z3.RealVal(0)
        triples = _row_triples(row, boundary)
        total = z3.Sum(
            [_z3_triple_weight_lookup(a, b, c, spec.triple_weights) for a, b, c in triples]
        )
        return total / z3.RealVal(len(triples))
    raise ValueError(f"Unsupported potential kind: {spec.kind}")


def certify_potential_z3(
    spec: PotentialSpec,
    max_half_val: int = 3,
    row_length: int = 5,
    steps: int = 1,
    mode: DecayMode = "weak",
    boundary: BoundaryMode = "open",
    require_above_two: bool = True,
    exclude_zero_d_blocks: bool = False,
    timeout_ms: int = 10_000,
) -> LyapunovResult:
    """Certify or falsify decay of `spec` on {0, 2, ..., 2*max_half_val}^row_length.

    - `mode="weak"`: checks forall r, Phi(T^s(r)) <= Phi(r).
    - `mode="strict"`: checks forall r (with max(r) > 2 if `require_above_two`),
      Phi(T^s(r)) < Phi(r).
    """
    if max_half_val < 1:
        raise ValueError("max_half_val must be >= 1.")
    if boundary == "open" and row_length <= steps:
        raise ValueError("For open boundary, row_length must be > steps.")
    if boundary == "circular" and row_length < 2:
        raise ValueError("For circular boundary, row_length must be >= 2.")

    alphabet = [2 * k for k in range(max_half_val + 1)]
    solver = z3.Solver()
    solver.set("timeout", timeout_ms)

    # Row 0 variables: r_j = 2 * h_j with 0 <= h_j <= max_half_val
    r0: list[z3.ArithRef] = []
    for j in range(row_length):
        h = z3.Int(f"h_{j}")
        r = z3.Int(f"r_0_{j}")
        solver.add(h >= 0, h <= max_half_val, r == 2 * h)
        r0.append(r)

    if mode == "strict" and require_above_two:
        if max_half_val < 2:
            raise ValueError("require_above_two=True requires max_half_val >= 2 (alphabet contains >= 4).")
        solver.add(z3.Or([x > 2 for x in r0]))

    if exclude_zero_d_blocks:
        solver.add(_z3_not_zero_d_invariant(r0, alphabet))

    # Unroll `steps` applications of T
    cur = r0
    for s in range(1, steps + 1):
        if boundary == "open":
            nxt = [z3.Int(f"r_{s}_{j}") for j in range(len(cur) - 1)]
            for j in range(len(cur) - 1):
                solver.add(nxt[j] == _z3_abs_diff(cur[j + 1], cur[j]))
        else:
            n = len(cur)
            nxt = [z3.Int(f"r_{s}_{j}") for j in range(n)]
            for j in range(n):
                solver.add(nxt[j] == _z3_abs_diff(cur[(j + 1) % n], cur[j]))
        cur = nxt

    phi_0 = _encode_potential_z3(r0, spec, alphabet, boundary=boundary)
    phi_s = _encode_potential_z3(cur, spec, alphabet, boundary=boundary)

    # Search for a counterexample violating the claimed decay
    if mode == "weak":
        solver.add(phi_s > phi_0)
    else:
        solver.add(phi_s >= phi_0)

    res = solver.check()
    if res == z3.unsat:
        return LyapunovResult(
            potential_name=spec.name,
            status="certified",
            certified=True,
            mode=mode,
            boundary=boundary,
            max_half_val=max_half_val,
            row_length=row_length,
            steps=steps,
            diagnostics=(
                f"CERTIFIED {mode} decay over {{0, 2, ..., {2 * max_half_val}}}^{row_length} "
                f"({boundary}, steps={steps})."
            ),
        )
    if res == z3.sat:
        model = solver.model()
        ce_row = tuple(model.eval(v, model_completion=True).as_long() for v in r0)
        tx_row = apply_difference_map(ce_row, steps=steps, boundary=boundary)
        p0 = spec.evaluate_exact(ce_row, boundary=boundary)
        ps = spec.evaluate_exact(tx_row, boundary=boundary)
        return LyapunovResult(
            potential_name=spec.name,
            status="falsified",
            certified=False,
            mode=mode,
            boundary=boundary,
            max_half_val=max_half_val,
            row_length=row_length,
            steps=steps,
            counterexample_row=ce_row,
            transformed_row=tx_row,
            phi_before=float(p0),
            phi_after=float(ps),
            phi_before_exact=str(p0),
            phi_after_exact=str(ps),
            diagnostics=(
                f"FALSIFIED {mode} decay: r={list(ce_row)} -> T^{steps}(r)={list(tx_row)} "
                f"has Phi_before={p0}, Phi_after={ps}."
            ),
        )
    return LyapunovResult(
        potential_name=spec.name,
        status="timeout",
        certified=False,
        mode=mode,
        boundary=boundary,
        max_half_val=max_half_val,
        row_length=row_length,
        steps=steps,
        diagnostics=f"Z3 timed out after {timeout_ms} ms.",
    )


# ---------------------------------------------------------------------------
# LP Additive Lyapunov Weight Synthesizer (SciPy HiGHS)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LPAdditiveResult:
    """Result of LP search for an additive row-potential Phi_w(r) = sum_i w(r_i)."""

    feasible: bool
    mode: DecayMode
    boundary: BoundaryMode
    mean_normalized: bool
    max_half_val: int
    row_length: int
    weights: dict[int, float] | None
    exact_weights: dict[int, Fraction] | None
    margin: float | None
    obstruction_row: tuple[int, ...] | None
    obstruction_next_row: tuple[int, ...] | None
    diagnostics: str
    exclude_zero_d_blocks: bool = False


def synthesize_additive_lyapunov_lp(
    max_half_val: int = 2,
    row_length: int = 3,
    mode: DecayMode = "weak",
    boundary: BoundaryMode = "open",
    mean_normalized: bool = False,
    zero_anchor: bool = True,
    two_anchor: bool = False,
    strict_margin: float = 1e-3,
) -> LPAdditiveResult:
    """Test via Linear Programming whether ANY non-trivial additive potential exists.

    Variables: w_0, w_2, ..., w_{2M} >= 0, normalized by w_{2M} == 1.
    If `zero_anchor=True`, fixes w_0 = 0 (natural for measuring excess amplitude).
    If `two_anchor=True`, fixes w_2 = 0 (zero cost on collapsed {0, 2} rows).
    Enforces Phi_w(T(r)) - Phi_w(r) <= 0 (or <= -strict_margin on rows with max(r) > 2).

    Note: On {0, 2, ..., 2M}^L with L >= 3 and zero_anchor=True, the row (0, 2M, 0)
    maps to (2M, 2M), giving 2*w_{2M} <= w_{2M} + 2*w_0 = w_{2M}, which is
    IMMEDIATELY infeasible for w_{2M} = 1!
    """
    if max_half_val < 1:
        raise ValueError("max_half_val must be >= 1.")
    if row_length < 2:
        raise ValueError("row_length must be >= 2.")
    alphabet = [2 * k for k in range(max_half_val + 1)]
    num_states = len(alphabet)
    if num_states**row_length > 200_000:
        raise ValueError(
            f"State space ({num_states}^{row_length}) too large for explicit LP enumeration."
        )

    idx_of = {val: i for i, val in enumerate(alphabet)}
    rows_a: list[list[float]] = []
    rows_b: list[float] = []

    out_len = row_length - 1 if boundary == "open" else row_length
    in_scale = 1.0 / row_length if mean_normalized else 1.0
    out_scale = 1.0 / out_len if mean_normalized else 1.0

    for r in itertools.product(alphabet, repeat=row_length):
        tr = apply_difference_map(r, steps=1, boundary=boundary)
        coeff = [0.0] * num_states
        for x in tr:
            coeff[idx_of[x]] += out_scale
        for x in r:
            coeff[idx_of[x]] -= in_scale

        # Skip identically zero constraints
        if all(abs(c) < 1e-15 for c in coeff):
            if mode == "strict" and max(r) > 2:
                # Strict decay is immediately impossible on this row (e.g. invariant {0, d} row)
                return LPAdditiveResult(
                    feasible=False,
                    mode=mode,
                    boundary=boundary,
                    mean_normalized=mean_normalized,
                    max_half_val=max_half_val,
                    row_length=row_length,
                    weights=None,
                    exact_weights=None,
                    margin=None,
                    obstruction_row=r,
                    obstruction_next_row=tr,
                    diagnostics=(
                        f"INFEASIBLE (identical histogram): r={list(r)} -> T(r)={list(tr)} "
                        f"has identical state counts, making strict additive decay impossible."
                    ),
                )
            continue

        rows_a.append(coeff)
        rhs = -strict_margin if (mode == "strict" and max(r) > 2) else 0.0
        rows_b.append(rhs)

    # Equality constraints: w_{2M} == 1, plus optional anchors
    a_eq: list[list[float]] = []
    b_eq: list[float] = []
    top_eq = [0.0] * num_states
    top_eq[-1] = 1.0
    a_eq.append(top_eq)
    b_eq.append(1.0)

    if zero_anchor:
        z_eq = [0.0] * num_states
        z_eq[0] = 1.0
        a_eq.append(z_eq)
        b_eq.append(0.0)
    if two_anchor and num_states >= 2:
        t_eq = [0.0] * num_states
        t_eq[1] = 1.0
        a_eq.append(t_eq)
        b_eq.append(0.0)

    c_obj = [1.0] * num_states
    bounds = [(0.0, None) for _ in range(num_states)]

    res = linprog(
        c=c_obj,
        A_ub=np.array(rows_a, dtype=float) if rows_a else None,
        b_ub=np.array(rows_b, dtype=float) if rows_b else None,
        A_eq=np.array(a_eq, dtype=float),
        b_eq=np.array(b_eq, dtype=float),
        bounds=bounds,
        method="highs",
    )

    if res.success and res.x is not None:
        exact_weights = {
            alphabet[i]: Fraction(float(res.x[i])).limit_denominator(10_000)
            for i in range(num_states)
        }
        weights = {k: float(v) for k, v in exact_weights.items()}
        return LPAdditiveResult(
            feasible=True,
            mode=mode,
            boundary=boundary,
            mean_normalized=mean_normalized,
            max_half_val=max_half_val,
            row_length=row_length,
            weights=weights,
            exact_weights=exact_weights,
            margin=strict_margin if mode == "strict" else 0.0,
            obstruction_row=None,
            obstruction_next_row=None,
            diagnostics=f"FEASIBLE additive Lyapunov weights found: {exact_weights}",
        )

    # Construct explicit obstruction witness (e.g. isolated spike (0, 2M, 0, ...))
    top_val = 2 * max_half_val
    if row_length >= 3:
        ob_row = tuple([0, top_val] + [0] * (row_length - 2))
    else:
        ob_row = (0, top_val)
    ob_next = apply_difference_map(ob_row, steps=1, boundary=boundary)
    return LPAdditiveResult(
        feasible=False,
        mode=mode,
        boundary=boundary,
        mean_normalized=mean_normalized,
        max_half_val=max_half_val,
        row_length=row_length,
        weights=None,
        exact_weights=None,
        margin=None,
        obstruction_row=ob_row,
        obstruction_next_row=ob_next,
        diagnostics=(
            f"INFEASIBLE ({res.message}): no non-trivial additive Lyapunov functional exists "
            f"on {{0, ..., {top_val}}}^{row_length} ({boundary}, mode={mode}). "
            f"Canonical obstruction: {list(ob_row)} -> {list(ob_next)}."
        ),
    )


# ---------------------------------------------------------------------------
# LP Pairwise / 2-Window Lyapunov Synthesizer (w(x_i, x_{i+1})) + Z3 Cross-Check
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LPPairwiseResult:
    """Result of LP search for a pairwise / 2-window potential Phi_W(r) = sum_i W(r_i, r_{i+1})."""

    feasible: bool
    z3_verified: bool | None
    mode: DecayMode
    boundary: BoundaryMode
    mean_normalized: bool
    symmetric: bool
    zero_two_anchor: bool
    max_half_val: int
    row_length: int
    steps: int
    pair_weights: dict[tuple[int, int], float] | None
    exact_pair_weights: dict[tuple[int, int], Fraction] | None
    obstruction_row: tuple[int, ...] | None
    obstruction_next_row: tuple[int, ...] | None
    diagnostics: str
    exclude_zero_d_blocks: bool = False


def _row_pairs(row: Sequence[Any], boundary: BoundaryMode) -> list[tuple[Any, Any]]:
    if boundary == "open":
        return [(row[i], row[i + 1]) for i in range(len(row) - 1)]
    n = len(row)
    return [(row[i], row[(i + 1) % n]) for i in range(n)]


def synthesize_pairwise_lyapunov_lp(
    max_half_val: int = 2,
    row_length: int = 4,
    steps: int = 1,
    mode: DecayMode = "weak",
    boundary: BoundaryMode = "open",
    mean_normalized: bool = False,
    symmetric: bool = False,
    zero_two_anchor: bool = True,
    exclude_zero_d_blocks: bool = False,
    strict_margin: float = 1e-3,
    verify_with_z3: bool = True,
) -> LPPairwiseResult:
    """Search via Linear Programming for a non-trivial pairwise / 2-window potential
    Phi_W(r) = sum_i W(r_i, r_{i+1}) (or mean-normalized) on {0, 2, ..., 2M}^L.

    Variables: W(a, b) >= 0 for (a, b) in A x A, normalized by sum_{max(a,b)>2} W(a, b) == 1.
    If `zero_two_anchor=True`, fixes W(a, b) == 0 for all (a, b) in {0, 2}^2.
    If feasible and `verify_with_z3=True` (for open boundary), independently certifies
    the rationalized weights via `certify_potential_z3`.
    """
    if max_half_val < 2:
        raise ValueError("max_half_val must be >= 2 (alphabet must contain >= 4).")
    if boundary == "open" and row_length < steps + 2:
        raise ValueError("For open-boundary 2-window potential, row_length must be >= steps + 2.")
    if boundary == "circular" and row_length < 2:
        raise ValueError("For circular boundary, row_length must be >= 2.")

    alphabet = [2 * k for k in range(max_half_val + 1)]
    num_states = len(alphabet)
    if num_states**row_length > 200_000:
        raise ValueError(
            f"State space ({num_states}^{row_length}) too large for explicit LP enumeration."
        )

    pairs = [(a, b) for a in alphabet for b in alphabet]
    pair_idx = {pair: i for i, pair in enumerate(pairs)}
    num_vars = len(pairs)

    in_pair_count = row_length - 1 if boundary == "open" else row_length
    out_row_len = row_length - steps if boundary == "open" else row_length
    out_pair_count = out_row_len - 1 if boundary == "open" else out_row_len
    in_scale = 1.0 / in_pair_count if mean_normalized else 1.0
    out_scale = 1.0 / out_pair_count if mean_normalized else 1.0

    rows_a: list[list[float]] = []
    rows_b: list[float] = []

    for r in itertools.product(alphabet, repeat=row_length):
        if exclude_zero_d_blocks and is_zero_d_invariant_row(r):
            continue
        tr = apply_difference_map(r, steps=steps, boundary=boundary)
        coeff = [0.0] * num_vars
        for pair in _row_pairs(tr, boundary):
            coeff[pair_idx[pair]] += out_scale
        for pair in _row_pairs(r, boundary):
            coeff[pair_idx[pair]] -= in_scale

        if all(abs(c) < 1e-15 for c in coeff):
            if mode == "strict" and max(r) > 2:
                return LPPairwiseResult(
                    feasible=False,
                    z3_verified=None,
                    mode=mode,
                    boundary=boundary,
                    mean_normalized=mean_normalized,
                    symmetric=symmetric,
                    zero_two_anchor=zero_two_anchor,
                    max_half_val=max_half_val,
                    row_length=row_length,
                    steps=steps,
                    pair_weights=None,
                    exact_pair_weights=None,
                    obstruction_row=r,
                    obstruction_next_row=tr,
                    diagnostics=(
                        f"INFEASIBLE (identical 2-window histogram): r={list(r)} -> "
                        f"T^{steps}(r)={list(tr)} has identical adjacent-pair counts."
                    ),
                )
            continue

        rows_a.append(coeff)
        rhs = -strict_margin if (mode == "strict" and max(r) > 2) else 0.0
        rows_b.append(rhs)

    a_eq: list[list[float]] = []
    b_eq: list[float] = []

    # Non-triviality normalization: sum_{max(a,b) > 2} W(a, b) == 1
    norm_eq = [1.0 if max(a, b) > 2 else 0.0 for (a, b) in pairs]
    a_eq.append(norm_eq)
    b_eq.append(1.0)

    if zero_two_anchor:
        for (a, b), idx in pair_idx.items():
            if max(a, b) <= 2:
                eq = [0.0] * num_vars
                eq[idx] = 1.0
                a_eq.append(eq)
                b_eq.append(0.0)

    if symmetric:
        for i, a in enumerate(alphabet):
            for b in alphabet[i + 1 :]:
                eq = [0.0] * num_vars
                eq[pair_idx[(a, b)]] = 1.0
                eq[pair_idx[(b, a)]] = -1.0
                a_eq.append(eq)
                b_eq.append(0.0)

    c_obj = [1.0] * num_vars
    bounds = [(0.0, None) for _ in range(num_vars)]

    res = linprog(
        c=c_obj,
        A_ub=np.array(rows_a, dtype=float) if rows_a else None,
        b_ub=np.array(rows_b, dtype=float) if rows_b else None,
        A_eq=np.array(a_eq, dtype=float),
        b_eq=np.array(b_eq, dtype=float),
        bounds=bounds,
        method="highs",
    )

    if res.success and res.x is not None:
        exact_w = {
            pairs[i]: Fraction(float(res.x[i])).limit_denominator(10_000)
            for i in range(num_vars)
            if abs(float(res.x[i])) > 1e-12
        }
        float_w = {k: float(v) for k, v in exact_w.items()}
        z3_ok: bool | None = None
        if verify_with_z3:
            spec = pairwise_2window_potential(
                exact_w, name="lp_synthesized_pairwise", mean_normalized=mean_normalized
            )
            z3_res = certify_potential_z3(
                spec,
                max_half_val=max_half_val,
                row_length=row_length,
                steps=steps,
                mode=mode,
                boundary=boundary,
                exclude_zero_d_blocks=exclude_zero_d_blocks,
            )
            z3_ok = z3_res.certified
        return LPPairwiseResult(
            feasible=True,
            z3_verified=z3_ok,
            mode=mode,
            boundary=boundary,
            mean_normalized=mean_normalized,
            symmetric=symmetric,
            zero_two_anchor=zero_two_anchor,
            max_half_val=max_half_val,
            row_length=row_length,
            steps=steps,
            pair_weights=float_w,
            exact_pair_weights=exact_w,
            obstruction_row=None,
            obstruction_next_row=None,
            diagnostics=(
                f"FEASIBLE pairwise 2-window potential found ({len(exact_w)} nonzero weights; "
                f"z3_verified={z3_ok})."
            ),
            exclude_zero_d_blocks=exclude_zero_d_blocks,
        )

    top_val = 2 * max_half_val
    ob_row = tuple(top_val if i % 2 == 1 else 0 for i in range(row_length))
    ob_next = apply_difference_map(ob_row, steps=steps, boundary=boundary)
    return LPPairwiseResult(
        feasible=False,
        z3_verified=None,
        mode=mode,
        boundary=boundary,
        mean_normalized=mean_normalized,
        symmetric=symmetric,
        zero_two_anchor=zero_two_anchor,
        max_half_val=max_half_val,
        row_length=row_length,
        steps=steps,
        pair_weights=None,
        exact_pair_weights=None,
        obstruction_row=ob_row,
        obstruction_next_row=ob_next,
        diagnostics=(
            f"INFEASIBLE ({res.message}): no non-trivial pairwise 2-window Lyapunov functional "
            f"exists on {{0, ..., {top_val}}}^{row_length} ({boundary}, mode={mode}, "
            f"mean_normalized={mean_normalized})."
        ),
        exclude_zero_d_blocks=exclude_zero_d_blocks,
    )


# ---------------------------------------------------------------------------
# Non-Additive Spectral & Information-Theoretic (Entropy) Functional Audits
# ---------------------------------------------------------------------------


def evaluate_shannon_entropy(row: Sequence[int]) -> float:
    """Empirical Shannon entropy H(r) = -sum_v p_v log_2(p_v) in bits."""
    n = len(row)
    if n == 0:
        return 0.0
    counts: dict[int, int] = {}
    for x in row:
        counts[x] = counts.get(x, 0) + 1
    entropy = 0.0
    for c in counts.values():
        p = c / n
        entropy -= p * math.log2(p)
    return entropy


def evaluate_spectral_hf_energy(row: Sequence[int]) -> float:
    """High-frequency DFT spectral energy sum_{k=1}^{L-1} sin^2(pi*k/L) |r_hat[k]|^2 / L."""
    n = len(row)
    if n < 2:
        return 0.0
    arr = np.asarray(row, dtype=np.float64)
    fft_vals = np.fft.fft(arr)
    k = np.arange(n, dtype=np.float64)
    weights = np.sin(math.pi * k / n) ** 2
    return float(np.sum(weights * (np.abs(fft_vals) ** 2)) / n)


@dataclass(frozen=True)
class FunctionalAuditResult:
    """Exact exhaustive audit of a non-additive functional on {0, ..., 2M}^L."""

    name: str
    weak_decay_holds: bool
    strict_decay_holds: bool
    max_increase: float
    worst_row: tuple[int, ...]
    worst_next_row: tuple[int, ...]
    value_before: float
    value_after: float
    rows_checked: int


def audit_non_additive_functional(
    name: str,
    fn,
    *,
    max_half_val: int = 2,
    row_length: int = 5,
    steps: int = 1,
    boundary: BoundaryMode = "open",
    tol: float = 1e-12,
) -> FunctionalAuditResult:
    """Exhaustively audit weak and strict decay of a real-valued functional on {0,..,2M}^L."""
    alphabet = [2 * k for k in range(max_half_val + 1)]
    if len(alphabet) ** row_length > 200_000:
        raise ValueError("State space too large for exhaustive audit.")

    weak_ok = True
    strict_ok = True
    max_inc = -float("inf")
    worst_r: tuple[int, ...] = ()
    worst_tr: tuple[int, ...] = ()
    worst_b = 0.0
    worst_a = 0.0
    checked = 0

    for r in itertools.product(alphabet, repeat=row_length):
        checked += 1
        tr = apply_difference_map(r, steps=steps, boundary=boundary)
        vb = float(fn(r))
        va = float(fn(tr))
        diff = va - vb
        if diff > tol:
            weak_ok = False
        if max(r) > 2 and diff >= -tol:
            strict_ok = False
        if diff > max_inc:
            max_inc = diff
            worst_r = r
            worst_tr = tr
            worst_b = vb
            worst_a = va

    return FunctionalAuditResult(
        name=name,
        weak_decay_holds=weak_ok,
        strict_decay_holds=strict_ok,
        max_increase=max_inc,
        worst_row=worst_r,
        worst_next_row=worst_tr,
        value_before=worst_b,
        value_after=worst_a,
        rows_checked=checked,
    )


def run_non_additive_lyapunov_suite(
    max_half_val: int = 2,
    row_length: int = 5,
) -> dict[str, Any]:
    """Run Z3 + LP + exhaustive audit across pairwise 2-window, spectral, and entropy functionals."""
    tv_weak = certify_potential_z3(
        total_variation_potential(), max_half_val=max_half_val, row_length=row_length, mode="weak"
    )
    dir_weak = certify_potential_z3(
        dirichlet_energy_potential(), max_half_val=max_half_val, row_length=row_length, mode="weak"
    )
    pw_open_weak = synthesize_pairwise_lyapunov_lp(
        max_half_val=max_half_val,
        row_length=row_length,
        mode="weak",
        boundary="open",
        mean_normalized=False,
        zero_two_anchor=True,
    )
    pw_open_strict = synthesize_pairwise_lyapunov_lp(
        max_half_val=max_half_val,
        row_length=row_length,
        mode="strict",
        boundary="open",
        mean_normalized=False,
        zero_two_anchor=True,
    )
    pw_mean_weak = synthesize_pairwise_lyapunov_lp(
        max_half_val=max_half_val,
        row_length=row_length,
        mode="weak",
        boundary="open",
        mean_normalized=True,
        zero_two_anchor=True,
    )
    pw_circ_weak = synthesize_pairwise_lyapunov_lp(
        max_half_val=max_half_val,
        row_length=row_length,
        mode="weak",
        boundary="circular",
        mean_normalized=False,
        zero_two_anchor=True,
        verify_with_z3=False,
    )
    entropy_audit = audit_non_additive_functional(
        "shannon_entropy",
        evaluate_shannon_entropy,
        max_half_val=max_half_val,
        row_length=row_length,
        boundary="open",
    )
    spectral_audit = audit_non_additive_functional(
        "dft_high_freq_energy",
        evaluate_spectral_hf_energy,
        max_half_val=max_half_val,
        row_length=row_length,
        boundary="open",
    )
    return {
        "max_half_val": max_half_val,
        "row_length": row_length,
        "z3_total_variation_weak": tv_weak.certified,
        "z3_total_variation_ce": list(tv_weak.counterexample_row) if tv_weak.counterexample_row else None,
        "z3_dirichlet_energy_weak": dir_weak.certified,
        "z3_dirichlet_energy_ce": list(dir_weak.counterexample_row) if dir_weak.counterexample_row else None,
        "lp_pairwise_open_weak": {
            "feasible": pw_open_weak.feasible,
            "z3_verified": pw_open_weak.z3_verified,
            "diagnostics": pw_open_weak.diagnostics,
        },
        "lp_pairwise_open_strict": {
            "feasible": pw_open_strict.feasible,
            "diagnostics": pw_open_strict.diagnostics,
        },
        "lp_pairwise_mean_weak": {
            "feasible": pw_mean_weak.feasible,
            "z3_verified": pw_mean_weak.z3_verified,
            "diagnostics": pw_mean_weak.diagnostics,
        },
        "lp_pairwise_circular_weak": {
            "feasible": pw_circ_weak.feasible,
            "diagnostics": pw_circ_weak.diagnostics,
        },
        "shannon_entropy": {
            "weak_decay_holds": entropy_audit.weak_decay_holds,
            "strict_decay_holds": entropy_audit.strict_decay_holds,
            "worst_row": list(entropy_audit.worst_row),
            "worst_next_row": list(entropy_audit.worst_next_row),
            "value_before": round(entropy_audit.value_before, 6),
            "value_after": round(entropy_audit.value_after, 6),
        },
        "dft_high_freq_energy": {
            "weak_decay_holds": spectral_audit.weak_decay_holds,
            "strict_decay_holds": spectral_audit.strict_decay_holds,
            "worst_row": list(spectral_audit.worst_row),
            "worst_next_row": list(spectral_audit.worst_next_row),
            "value_before": round(spectral_audit.value_before, 6),
            "value_after": round(spectral_audit.value_after, 6),
        },
    }


# ---------------------------------------------------------------------------
# Multi-Step Amortized & 3-Window LP Lyapunov Search Modulo {0, d}-Blocks
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LPTripleResult:
    """Result of LP search for a 3-window potential Phi_W(r) = sum_i W(r_i, r_{i+1}, r_{i+2})."""

    feasible: bool
    z3_verified: bool | None
    mode: DecayMode
    boundary: BoundaryMode
    mean_normalized: bool
    symmetric: bool
    zero_two_anchor: bool
    exclude_zero_d_blocks: bool
    max_half_val: int
    row_length: int
    steps: int
    triple_weights: dict[tuple[int, int, int], float] | None
    exact_triple_weights: dict[tuple[int, int, int], Fraction] | None
    obstruction_row: tuple[int, ...] | None
    obstruction_next_row: tuple[int, ...] | None
    diagnostics: str


def synthesize_3window_lyapunov_lp(
    max_half_val: int = 2,
    row_length: int = 5,
    steps: int = 1,
    mode: DecayMode = "weak",
    boundary: BoundaryMode = "open",
    mean_normalized: bool = False,
    symmetric: bool = False,
    zero_two_anchor: bool = True,
    exclude_zero_d_blocks: bool = False,
    strict_margin: float = 1e-3,
    verify_with_z3: bool = True,
) -> LPTripleResult:
    """Search via Linear Programming for a non-trivial 3-window potential
    Phi_W(r) = sum_i W(r_i, r_{i+1}, r_{i+2}) (or mean-normalized) on {0, 2, ..., 2M}^L,
    optionally conditioned on excluding Chase-Hunter-Tao {0, d}-invariant rows (d >= 4)
    and supporting multi-step amortized decay (steps >= 1).
    """
    if max_half_val < 2:
        raise ValueError("max_half_val must be >= 2 (alphabet must contain >= 4).")
    if boundary == "open" and row_length < steps + 3:
        raise ValueError("For open-boundary 3-window potential, row_length must be >= steps + 3.")
    if boundary == "circular" and row_length < 3:
        raise ValueError("For circular boundary, row_length must be >= 3.")

    alphabet = [2 * k for k in range(max_half_val + 1)]
    num_states = len(alphabet)
    if num_states**row_length > 200_000:
        raise ValueError(
            f"State space ({num_states}^{row_length}) too large for explicit LP enumeration."
        )

    triples = [(a, b, c) for a in alphabet for b in alphabet for c in alphabet]
    triple_idx = {t: i for i, t in enumerate(triples)}
    num_vars = len(triples)

    in_triple_count = row_length - 2 if boundary == "open" else row_length
    out_row_len = row_length - steps if boundary == "open" else row_length
    out_triple_count = out_row_len - 2 if boundary == "open" else out_row_len
    in_scale = 1.0 / in_triple_count if mean_normalized else 1.0
    out_scale = 1.0 / out_triple_count if mean_normalized else 1.0

    rows_a: list[list[float]] = []
    rows_b: list[float] = []

    for r in itertools.product(alphabet, repeat=row_length):
        if exclude_zero_d_blocks and is_zero_d_invariant_row(r):
            continue
        tr = apply_difference_map(r, steps=steps, boundary=boundary)
        coeff = [0.0] * num_vars
        for tri in _row_triples(tr, boundary):
            coeff[triple_idx[tri]] += out_scale
        for tri in _row_triples(r, boundary):
            coeff[triple_idx[tri]] -= in_scale

        if all(abs(c) < 1e-15 for c in coeff):
            if mode == "strict" and max(r) > 2:
                return LPTripleResult(
                    feasible=False,
                    z3_verified=None,
                    mode=mode,
                    boundary=boundary,
                    mean_normalized=mean_normalized,
                    symmetric=symmetric,
                    zero_two_anchor=zero_two_anchor,
                    exclude_zero_d_blocks=exclude_zero_d_blocks,
                    max_half_val=max_half_val,
                    row_length=row_length,
                    steps=steps,
                    triple_weights=None,
                    exact_triple_weights=None,
                    obstruction_row=r,
                    obstruction_next_row=tr,
                    diagnostics=(
                        f"INFEASIBLE (identical 3-window histogram): r={list(r)} -> "
                        f"T^{steps}(r)={list(tr)}."
                    ),
                )
            continue

        rows_a.append(coeff)
        rhs = -strict_margin if (mode == "strict" and max(r) > 2) else 0.0
        rows_b.append(rhs)

    a_eq: list[list[float]] = []
    b_eq: list[float] = []

    # Non-triviality normalization: sum_{max(a,b,c) > 2} W(a, b, c) == 1
    norm_eq = [1.0 if max(a, b, c) > 2 else 0.0 for (a, b, c) in triples]
    a_eq.append(norm_eq)
    b_eq.append(1.0)

    if zero_two_anchor:
        for (a, b, c), idx in triple_idx.items():
            if max(a, b, c) <= 2:
                eq = [0.0] * num_vars
                eq[idx] = 1.0
                a_eq.append(eq)
                b_eq.append(0.0)

    if symmetric:
        for a, b, c in triples:
            if a < c:
                eq = [0.0] * num_vars
                eq[triple_idx[(a, b, c)]] = 1.0
                eq[triple_idx[(c, b, a)]] = -1.0
                a_eq.append(eq)
                b_eq.append(0.0)

    res = linprog(
        c=[1.0] * num_vars,
        A_ub=np.array(rows_a, dtype=float) if rows_a else None,
        b_ub=np.array(rows_b, dtype=float) if rows_b else None,
        A_eq=np.array(a_eq, dtype=float),
        b_eq=np.array(b_eq, dtype=float),
        bounds=[(0.0, None) for _ in range(num_vars)],
        method="highs",
    )

    if res.success and res.x is not None:
        exact_w = {
            triples[i]: Fraction(float(res.x[i])).limit_denominator(10_000)
            for i in range(num_vars)
            if abs(float(res.x[i])) > 1e-12
        }
        float_w = {k: float(v) for k, v in exact_w.items()}
        z3_ok: bool | None = None
        if verify_with_z3:
            spec = three_window_potential(
                exact_w, name="lp_synthesized_3window", mean_normalized=mean_normalized
            )
            z3_res = certify_potential_z3(
                spec,
                max_half_val=max_half_val,
                row_length=row_length,
                steps=steps,
                mode=mode,
                boundary=boundary,
                exclude_zero_d_blocks=exclude_zero_d_blocks,
            )
            z3_ok = z3_res.certified
        return LPTripleResult(
            feasible=True,
            z3_verified=z3_ok,
            mode=mode,
            boundary=boundary,
            mean_normalized=mean_normalized,
            symmetric=symmetric,
            zero_two_anchor=zero_two_anchor,
            exclude_zero_d_blocks=exclude_zero_d_blocks,
            max_half_val=max_half_val,
            row_length=row_length,
            steps=steps,
            triple_weights=float_w,
            exact_triple_weights=exact_w,
            obstruction_row=None,
            obstruction_next_row=None,
            diagnostics=(
                f"FEASIBLE 3-window potential found ({len(exact_w)} nonzero weights; "
                f"steps={steps}, exclude_zero_d={exclude_zero_d_blocks}, z3_verified={z3_ok})."
            ),
        )

    top_val = 2 * max_half_val
    ob_row = tuple(top_val if i % 2 == 1 else 0 for i in range(row_length))
    ob_next = apply_difference_map(ob_row, steps=steps, boundary=boundary)
    return LPTripleResult(
        feasible=False,
        z3_verified=None,
        mode=mode,
        boundary=boundary,
        mean_normalized=mean_normalized,
        symmetric=symmetric,
        zero_two_anchor=zero_two_anchor,
        exclude_zero_d_blocks=exclude_zero_d_blocks,
        max_half_val=max_half_val,
        row_length=row_length,
        steps=steps,
        triple_weights=None,
        exact_triple_weights=None,
        obstruction_row=ob_row,
        obstruction_next_row=ob_next,
        diagnostics=(
            f"INFEASIBLE ({res.message}): no non-trivial 3-window Lyapunov functional "
            f"exists on {{0, ..., {top_val}}}^{row_length} ({boundary}, steps={steps}, "
            f"mode={mode}, exclude_zero_d={exclude_zero_d_blocks})."
        ),
    )


def run_multistep_and_3window_suite(
    max_half_val: int = 2,
    row_length: int = 5,
) -> dict[str, Any]:
    """Run multi-step amortized (steps=1,2,3) and 3-window LP Lyapunov searches,
    both unrestricted and conditioned modulo Chase-Hunter-Tao {0, d}-invariant rows.
    """
    pw_s2_open = synthesize_pairwise_lyapunov_lp(
        max_half_val=max_half_val,
        row_length=row_length,
        steps=2,
        mode="weak",
        boundary="open",
        exclude_zero_d_blocks=False,
    )
    pw_s2_open_mod = synthesize_pairwise_lyapunov_lp(
        max_half_val=max_half_val,
        row_length=row_length,
        steps=2,
        mode="weak",
        boundary="open",
        exclude_zero_d_blocks=True,
    )
    pw_s2_circ_mod = synthesize_pairwise_lyapunov_lp(
        max_half_val=max_half_val,
        row_length=row_length,
        steps=2,
        mode="weak",
        boundary="circular",
        exclude_zero_d_blocks=True,
    )
    pw_s3_open_mod = synthesize_pairwise_lyapunov_lp(
        max_half_val=max_half_val,
        row_length=max(row_length, 6),
        steps=3,
        mode="weak",
        boundary="open",
        exclude_zero_d_blocks=True,
    )
    tri_s1_open = synthesize_3window_lyapunov_lp(
        max_half_val=max_half_val,
        row_length=row_length,
        steps=1,
        mode="weak",
        boundary="open",
        exclude_zero_d_blocks=False,
    )
    tri_s1_open_mod = synthesize_3window_lyapunov_lp(
        max_half_val=max_half_val,
        row_length=row_length,
        steps=1,
        mode="weak",
        boundary="open",
        exclude_zero_d_blocks=True,
    )
    tri_s1_circ_mod = synthesize_3window_lyapunov_lp(
        max_half_val=max_half_val,
        row_length=row_length,
        steps=1,
        mode="weak",
        boundary="circular",
        exclude_zero_d_blocks=True,
    )
    tri_s2_open_mod = synthesize_3window_lyapunov_lp(
        max_half_val=max_half_val,
        row_length=max(row_length, 5),
        steps=2,
        mode="weak",
        boundary="open",
        exclude_zero_d_blocks=True,
    )

    def _pack(r: LPPairwiseResult | LPTripleResult) -> dict[str, Any]:
        return {
            "feasible": r.feasible,
            "z3_verified": r.z3_verified,
            "steps": r.steps,
            "row_length": r.row_length,
            "boundary": r.boundary,
            "exclude_zero_d_blocks": getattr(r, "exclude_zero_d_blocks", False),
            "diagnostics": r.diagnostics,
        }

    return {
        "max_half_val": max_half_val,
        "row_length": row_length,
        "pairwise_step2_open_unrestricted": _pack(pw_s2_open),
        "pairwise_step2_open_mod_0d": _pack(pw_s2_open_mod),
        "pairwise_step2_circular_mod_0d": _pack(pw_s2_circ_mod),
        "pairwise_step3_open_mod_0d": _pack(pw_s3_open_mod),
        "three_window_step1_open_unrestricted": _pack(tri_s1_open),
        "three_window_step1_open_mod_0d": _pack(tri_s1_open_mod),
        "three_window_step1_circular_mod_0d": _pack(tri_s1_circ_mod),
        "three_window_step2_open_mod_0d": _pack(tri_s2_open_mod),
    }
