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
from typing import Literal, Mapping, Sequence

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
    ]
    weights: dict[int, float | Fraction] = field(default_factory=dict)

    def _weight_frac(self, x: int) -> Fraction:
        raw = self.weights.get(x, 0)
        if isinstance(raw, Fraction):
            return raw
        return Fraction(str(raw))

    def evaluate_exact(self, row: Sequence[int]) -> Fraction:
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


def _encode_potential_z3(
    row: Sequence[z3.ArithRef],
    spec: PotentialSpec,
    alphabet: Sequence[int],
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
    raise ValueError(f"Unsupported potential kind: {spec.kind}")


def certify_potential_z3(
    spec: PotentialSpec,
    max_half_val: int = 3,
    row_length: int = 5,
    steps: int = 1,
    mode: DecayMode = "weak",
    boundary: BoundaryMode = "open",
    require_above_two: bool = True,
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

    phi_0 = _encode_potential_z3(r0, spec, alphabet)
    phi_s = _encode_potential_z3(cur, spec, alphabet)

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
        p0 = spec.evaluate_exact(ce_row)
        ps = spec.evaluate_exact(tx_row)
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
