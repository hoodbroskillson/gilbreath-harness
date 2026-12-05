"""Certified outward-rounded interval arithmetic engine for continuous Gilbreath models.

Uses ``mpmath.iv`` (rigorous arbitrary-precision outward-rounded interval arithmetic)
with explicit floor/ceiling endpoint extraction (``libmp.round_floor`` /
``libmp.round_ceiling``) so that IEEE-754 float and decimal string serializations
never round inward.

Mathematical scope:
1. Exact certified Gilbreath expectation sequence e_k = E[X_k(1)] for k = 0, 1, 2:
   - Exp(lambda):     e_0 = 1/lambda, e_1 = 1/lambda, e_2 = 7/(9*lambda)
                      (proving strict correlation-driven decay e_2 / e_1 = 7/9 < 1).
   - Uniform(a, b):   e_0 = (b-a)/2, e_1 = (b-a)/3, e_2 = (b-a)/4
                      (certified decay ratios 2/3 and 3/4).
   - Geom(p) scaled:  X_0 = p * G (G in {1, 2, ...}, E[X_0] = 1):
                      e_0 = 1, e_1 = 2(1-p)/(2-p) < 1, converging to Exp(1) as p -> 0+.
2. Exact rational + interval polynomial recurrence for the i.i.d. mean-field operator
   T_iid(F) = Law(|U - V|) on Uniform(0, 1), certifying strict monotonic decay
   mu_{k+1} < mu_k and decay constants rho_k = mu_{k+1} / mu_k < 1.
3. Rigorous bin-discretization interval operator for continuous distributions on [0, B]
   with explicit outward-rounded tail-mass and tail-moment error enclosures on [B, inf).
4. Certified Hoeffding finite-sample confidence intervals for the true correlated
   Gilbreath expectation sequence on Uniform(0, 1) at arbitrary depth k.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Context, Decimal, ROUND_CEILING, ROUND_FLOOR
from fractions import Fraction
import itertools
import math
from typing import Any, Sequence

from mpmath import iv, libmp
import numpy as np

DEFAULT_DPS = 30


def _set_iv_dps(dps: int) -> None:
    if dps < 15:
        raise ValueError("Precision dps must be at least 15.")
    iv.dps = dps


def _mpf_to_decimal_outward(mpf_tuple: tuple[Any, ...], dps: int, *, rounding: str) -> str:
    """Convert an exact binary mpmath mpf tuple (sign, man, exp, bc) to a decimal string
    with guaranteed outward rounding (ROUND_FLOOR or ROUND_CEILING).
    """
    sign, man, exp, _bc = mpf_tuple
    if man == 0:
        if exp == 0:
            return "0"
        if mpf_tuple == libmp.finf:
            return "inf"
        if mpf_tuple == libmp.fninf:
            return "-inf"
        return "nan"

    # Exact rational value is (-1)^sign * man * 2^exp.
    signed_man = -man if sign else man
    ctx = Context(prec=dps, rounding=rounding)
    if exp >= 0:
        exact_int = signed_man << exp
        return str(ctx.create_decimal(exact_int))
    # Exact division signed_man / 2^(-exp) in Decimal with directed rounding.
    denom = 1 << (-exp)
    # Use enough intermediate precision? No: ctx.divide(Decimal(num), Decimal(denom))
    # computes the EXACT mathematical quotient rounded once according to ctx.rounding!
    return str(ctx.divide(Decimal(signed_man), Decimal(denom)))


def _parse_mpi_strings(raw_mpi: tuple[Any, Any], dps: int) -> tuple[str, str]:
    """Extract rigorously outward-rounded decimal strings [lo_str, hi_str] from an iv._mpi_."""
    a, b = raw_mpi
    lo_s = _mpf_to_decimal_outward(a, dps, rounding=ROUND_FLOOR)
    hi_s = _mpf_to_decimal_outward(b, dps, rounding=ROUND_CEILING)
    return lo_s, hi_s


@dataclass(frozen=True)
class CertifiedInterval:
    """Outward-rounded interval enclosure backed by ``mpmath.iv.mpf``."""

    raw: Any  # mpmath.iv.mpf
    dps: int = DEFAULT_DPS

    @classmethod
    def from_iv(cls, val: Any, dps: int = DEFAULT_DPS) -> "CertifiedInterval":
        _set_iv_dps(dps)
        iv_val = iv.mpf(val)
        return cls(raw=iv_val, dps=dps)

    @classmethod
    def from_int(cls, n: int, dps: int = DEFAULT_DPS) -> "CertifiedInterval":
        _set_iv_dps(dps)
        return cls(raw=iv.mpf(int(n)), dps=dps)

    @classmethod
    def from_fraction(cls, q: Fraction, dps: int = DEFAULT_DPS) -> "CertifiedInterval":
        """Exact outward-rounded enclosure of a rational number p/q."""
        _set_iv_dps(dps)
        return cls(raw=iv.mpf(q.numerator) / iv.mpf(q.denominator), dps=dps)

    @classmethod
    def from_bounds(
        cls,
        lo: int | float | str | Fraction,
        hi: int | float | str | Fraction,
        dps: int = DEFAULT_DPS,
    ) -> "CertifiedInterval":
        """Construct an outward-rounded interval containing [lo, hi]."""
        _set_iv_dps(dps)
        lo_iv = cls.from_fraction(lo, dps).raw if isinstance(lo, Fraction) else iv.mpf(lo)
        hi_iv = cls.from_fraction(hi, dps).raw if isinstance(hi, Fraction) else iv.mpf(hi)
        if lo_iv.a > hi_iv.b:
            raise ValueError(f"Invalid interval bounds: lo={lo} > hi={hi}")
        return cls(raw=iv.mpf([lo_iv.a, hi_iv.b]), dps=dps)

    @property
    def lo_float(self) -> float:
        """Outward-rounded (floor) IEEE-754 lower endpoint: lo_float <= exact_lo."""
        a, _ = self.raw._mpi_
        return libmp.to_float(a, rnd=libmp.round_floor)

    @property
    def hi_float(self) -> float:
        """Outward-rounded (ceiling) IEEE-754 upper endpoint: exact_hi <= hi_float."""
        _, b = self.raw._mpi_
        return libmp.to_float(b, rnd=libmp.round_ceiling)

    @property
    def lo_str(self) -> str:
        lo_s, _ = _parse_mpi_strings(self.raw._mpi_, self.dps)
        return lo_s

    @property
    def hi_str(self) -> str:
        _, hi_s = _parse_mpi_strings(self.raw._mpi_, self.dps)
        return hi_s

    @property
    def width(self) -> float:
        """Outward-rounded upper bound on the interval width (hi - lo)."""
        _set_iv_dps(self.dps)
        delta_iv = self.raw.delta
        _, b = delta_iv._mpi_
        return libmp.to_float(b, rnd=libmp.round_ceiling)

    @property
    def midpoint(self) -> float:
        return 0.5 * (self.lo_float + self.hi_float)

    def contains_fraction(self, q: Fraction) -> bool:
        """Rigorous containment test: q in [lo, hi] using exact mpmath.iv comparison."""
        _set_iv_dps(self.dps)
        q_iv = iv.mpf(q.numerator) / iv.mpf(q.denominator)
        return bool(self.raw.a <= q_iv.a and q_iv.b <= self.raw.b)

    def contains_float(self, x: float) -> bool:
        """Check whether IEEE-754 float x lies inside [lo, hi]."""
        _set_iv_dps(self.dps)
        x_iv = iv.mpf(x)
        return bool(self.raw.a <= x_iv.a and x_iv.b <= self.raw.b)

    def is_strictly_less_than(self, other: "CertifiedInterval") -> bool:
        """Certified strict inequality: every x in self is < every y in other."""
        return bool(self.raw.b < other.raw.a)

    def is_strictly_positive(self) -> bool:
        return bool(self.raw.a > 0)

    def is_nonnegative(self) -> bool:
        return bool(self.raw.a >= 0)

    def __add__(self, other: "CertifiedInterval | int | float") -> "CertifiedInterval":
        _set_iv_dps(self.dps)
        rhs = other.raw if isinstance(other, CertifiedInterval) else iv.mpf(other)
        return CertifiedInterval(self.raw + rhs, self.dps)

    def __radd__(self, other: int | float) -> "CertifiedInterval":
        return self.__add__(other)

    def __sub__(self, other: "CertifiedInterval | int | float") -> "CertifiedInterval":
        _set_iv_dps(self.dps)
        rhs = other.raw if isinstance(other, CertifiedInterval) else iv.mpf(other)
        return CertifiedInterval(self.raw - rhs, self.dps)

    def __rsub__(self, other: int | float) -> "CertifiedInterval":
        _set_iv_dps(self.dps)
        return CertifiedInterval(iv.mpf(other) - self.raw, self.dps)

    def __mul__(self, other: "CertifiedInterval | int | float") -> "CertifiedInterval":
        _set_iv_dps(self.dps)
        rhs = other.raw if isinstance(other, CertifiedInterval) else iv.mpf(other)
        return CertifiedInterval(self.raw * rhs, self.dps)

    def __rmul__(self, other: int | float) -> "CertifiedInterval":
        return self.__mul__(other)

    def __truediv__(self, other: "CertifiedInterval | int | float") -> "CertifiedInterval":
        _set_iv_dps(self.dps)
        rhs = other.raw if isinstance(other, CertifiedInterval) else iv.mpf(other)
        return CertifiedInterval(self.raw / rhs, self.dps)

    def __pow__(self, exponent: int) -> "CertifiedInterval":
        _set_iv_dps(self.dps)
        return CertifiedInterval(self.raw ** exponent, self.dps)

    def to_dict(self) -> dict[str, Any]:
        lo_s, hi_s = _parse_mpi_strings(self.raw._mpi_, self.dps)
        return {
            "lo": self.lo_float,
            "hi": self.hi_float,
            "lo_str": lo_s,
            "hi_str": hi_s,
            "width": self.width,
            "precision_dps": self.dps,
            "certified": True,
        }


def iv_exp(x: CertifiedInterval) -> CertifiedInterval:
    _set_iv_dps(x.dps)
    return CertifiedInterval(iv.exp(x.raw), x.dps)


def iv_log(x: CertifiedInterval) -> CertifiedInterval:
    _set_iv_dps(x.dps)
    return CertifiedInterval(iv.log(x.raw), x.dps)


def iv_sqrt(x: CertifiedInterval) -> CertifiedInterval:
    _set_iv_dps(x.dps)
    return CertifiedInterval(iv.sqrt(x.raw), x.dps)


@dataclass(frozen=True)
class ExactExpectationResult:
    """Certified exact Gilbreath expectation sequence e_k = E[X_k(1)] and decay ratios."""

    distribution: str
    parameters: dict[str, Any]
    expectations: list[CertifiedInterval]
    exact_rationals: list[Fraction | None]
    decay_ratios: list[CertifiedInterval]
    strict_decay_from_k: int | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "distribution": self.distribution,
            "parameters": self.parameters,
            "expectations": [
                {
                    "k": k,
                    "interval": e.to_dict(),
                    "exact_rational": str(q) if q is not None else None,
                }
                for k, (e, q) in enumerate(zip(self.expectations, self.exact_rationals))
            ],
            "decay_ratios": [
                {
                    "transition": f"e_{k+1}/e_{k}",
                    "interval": r.to_dict(),
                    "certified_strictly_less_than_one": bool(r.raw.b < 1),
                }
                for k, r in enumerate(self.decay_ratios)
            ],
            "strict_decay_from_k": self.strict_decay_from_k,
        }


# ---------------------------------------------------------------------------
# Exact simplicial-cone rational integrator for correlated e_k (k <= 4)
# ---------------------------------------------------------------------------


def _det_fraction_cols(cols: Sequence[tuple[Fraction, ...]]) -> Fraction:
    """Exact |det(cols)| in rational arithmetic via Gaussian elimination."""
    k = len(cols)
    mat = [[cols[c][r] for c in range(k)] for r in range(k)]
    det = Fraction(1)
    for i in range(k):
        piv = next((r for r in range(i, k) if mat[r][i] != 0), None)
        if piv is None:
            return Fraction(0)
        if piv != i:
            mat[i], mat[piv] = mat[piv], mat[i]
            det = -det
        det *= mat[i][i]
        inv = Fraction(1) / mat[i][i]
        for r in range(i + 1, k):
            fac = mat[r][i] * inv
            if fac != 0:
                for c in range(i, k):
                    mat[r][c] -= fac * mat[i][c]
    return abs(det)


def _dot_frac(a: tuple[Fraction, ...], b: tuple[Fraction, ...]) -> Fraction:
    return sum((x * y for x, y in zip(a, b)), Fraction(0))


def _edge_intersection_ray(
    rp: tuple[Fraction, ...],
    sp: Fraction,
    rn: tuple[Fraction, ...],
    sn: Fraction,
) -> tuple[Fraction, ...]:
    """Positive combination (-sn)*rp + sp*rn lying on the hyperplane (sp > 0, sn < 0)."""
    return tuple((-sn) * x + sp * y for x, y in zip(rp, rn))


def _triangulate_prism_half(
    same_rays: Sequence[tuple[Fraction, ...]],
    opp_rays: Sequence[tuple[Fraction, ...]],
    same_vals: Sequence[Fraction],
    opp_vals: Sequence[Fraction],
    z_rays: Sequence[tuple[Fraction, ...]],
    *,
    same_is_pos: bool,
) -> list[tuple[tuple[Fraction, ...], ...]]:
    """Exact staircase triangulation of the positive (or negative) half of a (p, q)-split.

    The half-cone is combinatorially Delta_{p-1} x Delta_q, with grid vertices:
      G[i][0]     = same_rays[i]                               (0 <= i < p)
      G[i][j + 1] = edge_intersection(same_rays[i], opp_rays[j]) (0 <= j < q)
    Every monotone lattice path from (0, 0) to (p - 1, q) visits p + q vertices,
    producing C(p + q - 1, p - 1) disjoint simplicial cones whose union is exact.
    """
    p = len(same_rays)
    q = len(opp_rays)
    grid: list[list[tuple[Fraction, ...]]] = []
    for i in range(p):
        row_v: list[tuple[Fraction, ...]] = [same_rays[i]]
        for j in range(q):
            if same_is_pos:
                u = _edge_intersection_ray(same_rays[i], same_vals[i], opp_rays[j], opp_vals[j])
            else:
                u = _edge_intersection_ray(opp_rays[j], opp_vals[j], same_rays[i], same_vals[i])
            row_v.append(u)
        grid.append(row_v)

    cones: list[tuple[tuple[Fraction, ...], ...]] = []
    # Choose which (p - 1) of the (p - 1) + q steps go downward (i -> i + 1).
    total_steps = (p - 1) + q
    for down_steps in itertools.combinations(range(total_steps), p - 1):
        down_set = set(down_steps)
        ci, cj = 0, 0
        verts: list[tuple[Fraction, ...]] = list(z_rays) + [grid[0][0]]
        for step in range(total_steps):
            if step in down_set:
                ci += 1
            else:
                cj += 1
            verts.append(grid[ci][cj])
        cones.append(tuple(verts))
    return cones


def _split_simplicial_cone(
    rays: tuple[tuple[Fraction, ...], ...],
    hyperplane: tuple[Fraction, ...],
) -> tuple[list[tuple[tuple[Fraction, ...], ...]], list[tuple[tuple[Fraction, ...], ...]]]:
    """Partition a k-dimensional simplicial cone by `hyperplane . S >= 0` vs `<= 0`.

    Supports arbitrary (|pos|, |neg|) splits via the exact staircase triangulation
    of Delta_{p-1} x Delta_q (covers k <= 5 and beyond).
    """
    vals = [_dot_frac(hyperplane, r) for r in rays]
    pos = [i for i, v in enumerate(vals) if v > 0]
    neg = [i for i, v in enumerate(vals) if v < 0]
    zer = [i for i, v in enumerate(vals) if v == 0]

    if not neg:
        return [rays], []
    if not pos:
        return [], [rays]

    z_rays = [rays[i] for i in zer]
    pos_rays = [rays[i] for i in pos]
    neg_rays = [rays[i] for i in neg]
    pos_vals = [vals[i] for i in pos]
    neg_vals = [vals[i] for i in neg]

    pos_cones = _triangulate_prism_half(
        pos_rays, neg_rays, pos_vals, neg_vals, z_rays, same_is_pos=True
    )
    neg_cones = _triangulate_prism_half(
        neg_rays, pos_rays, neg_vals, pos_vals, z_rays, same_is_pos=False
    )
    return pos_cones, neg_cones


def _det_int_cols(cols: Sequence[tuple[int, ...]]) -> int:
    """Exact |det(cols)| for integer matrices via fraction-free Bareiss elimination."""
    k = len(cols)
    mat = [[cols[c][r] for c in range(k)] for r in range(k)]
    prev_piv = 1
    for i in range(k):
        piv = next((r for r in range(i, k) if mat[r][i] != 0), None)
        if piv is None:
            return 0
        if piv != i:
            mat[i], mat[piv] = mat[piv], mat[i]
        piv_val = mat[i][i]
        for r in range(i + 1, k):
            for c in range(i + 1, k):
                mat[r][c] = (mat[r][c] * piv_val - mat[r][i] * mat[i][c]) // prev_piv
            mat[r][i] = 0
        prev_piv = piv_val
    return abs(mat[k - 1][k - 1])


def _dot_int(a: tuple[int, ...], b: tuple[int, ...]) -> int:
    return sum(x * y for x, y in zip(a, b))


def _edge_intersection_ray_int(
    rp: tuple[int, ...],
    sp: int,
    rn: tuple[int, ...],
    sn: int,
) -> tuple[int, ...]:
    """Primitive integer ray (-sn)*rp + sp*rn lying on the hyperplane (sp > 0, sn < 0)."""
    v = tuple((-sn) * x + sp * y for x, y in zip(rp, rn))
    g = math.gcd(*v)
    return tuple(x // g for x in v) if g > 1 else v


def _triangulate_prism_half_int(
    same_rays: Sequence[tuple[int, ...]],
    opp_rays: Sequence[tuple[int, ...]],
    same_vals: Sequence[int],
    opp_vals: Sequence[int],
    z_rays: Sequence[tuple[int, ...]],
    *,
    same_is_pos: bool,
) -> list[tuple[tuple[int, ...], ...]]:
    p = len(same_rays)
    q = len(opp_rays)
    grid: list[list[tuple[int, ...]]] = []
    for i in range(p):
        row_v: list[tuple[int, ...]] = [same_rays[i]]
        for j in range(q):
            if same_is_pos:
                u = _edge_intersection_ray_int(same_rays[i], same_vals[i], opp_rays[j], opp_vals[j])
            else:
                u = _edge_intersection_ray_int(opp_rays[j], opp_vals[j], same_rays[i], same_vals[i])
            row_v.append(u)
        grid.append(row_v)

    cones: list[tuple[tuple[int, ...], ...]] = []
    total_steps = (p - 1) + q
    for down_steps in itertools.combinations(range(total_steps), p - 1):
        down_set = set(down_steps)
        ci, cj = 0, 0
        verts: list[tuple[int, ...]] = list(z_rays) + [grid[0][0]]
        for step in range(total_steps):
            if step in down_set:
                ci += 1
            else:
                cj += 1
            verts.append(grid[ci][cj])
        cones.append(tuple(verts))
    return cones


def _split_simplicial_cone_int(
    rays: tuple[tuple[int, ...], ...],
    hyperplane: tuple[int, ...],
) -> tuple[list[tuple[tuple[int, ...], ...]], list[tuple[tuple[int, ...], ...]]]:
    vals = [_dot_int(hyperplane, r) for r in rays]
    pos = [i for i, v in enumerate(vals) if v > 0]
    neg = [i for i, v in enumerate(vals) if v < 0]
    if not neg:
        return [rays], []
    if not pos:
        return [], [rays]
    z_rays = [rays[i] for i, v in enumerate(vals) if v == 0]
    pos_rays = [rays[i] for i in pos]
    neg_rays = [rays[i] for i in neg]
    pos_vals = [vals[i] for i in pos]
    neg_vals = [vals[i] for i in neg]
    return (
        _triangulate_prism_half_int(pos_rays, neg_rays, pos_vals, neg_vals, z_rays, same_is_pos=True),
        _triangulate_prism_half_int(neg_rays, pos_rays, neg_vals, pos_vals, z_rays, same_is_pos=False),
    )


def _exact_correlated_ek_simplicial(k: int, rates: tuple[Fraction, ...]) -> tuple[Fraction, Fraction]:
    """Compute exact rational E[X_k(1)] and total probability mass over order-statistic cones.

    For i.i.d. Exp(1), order-statistic spacings S_m = Y_(m+1) - Y_(m) (m=1..k) are
    independent Exp(k + 1 - m). For i.i.d. Uniform(0, 1), by Dirichlet/Exponential
    scale invariance, E_Unif[X_k(1)] = E_{i.i.d. Exp(1) spacings}[X_k(1)] / (k + 2).

    Uses primitive integer-ray staircase triangulation, fraction-free Bareiss determinants,
    and exact left-right reversal symmetry (perm[0] < perm[-1]) to halve permutations.
    Exactness of the triangulation is self-certified by `total_probability_mass == Fraction(1, 1)`.
    """
    if k < 1 or k > 5:
        raise ValueError("Simplicial cone exact integrator supports 1 <= k <= 5.")
    if len(rates) != k:
        raise ValueError("rates must have length k.")

    # Convert rates to integer multiples over common denominator for fast inner loops.
    rate_lcm = math.lcm(*(r.denominator for r in rates))
    int_rates = tuple(int(r * rate_lcm) for r in rates)
    prod_lam_int = 1
    for lam in int_rates:
        prod_lam_int *= lam

    e_basis = tuple(tuple(1 if i == j else 0 for j in range(k)) for i in range(k))
    total_exp = Fraction(0)
    total_prob = Fraction(0)
    n_perms = 0

    for perm in itertools.permutations(range(k + 1)):
        if perm[0] > perm[-1]:
            continue
        n_perms += 1
        row0 = [tuple(1 if r < perm[j] else 0 for r in range(k)) for j in range(k + 1)]
        row1: list[tuple[int, ...]] = []
        for j in range(k):
            if perm[j + 1] > perm[j]:
                row1.append(tuple(a - b for a, b in zip(row0[j + 1], row0[j])))
            else:
                row1.append(tuple(b - a for a, b in zip(row0[j + 1], row0[j])))

        states: list[tuple[tuple[tuple[int, ...], ...], list[tuple[int, ...]]]] = [(e_basis, row1)]
        for _depth in range(2, k + 1):
            next_states: list[tuple[tuple[tuple[int, ...], ...], list[tuple[int, ...]]]] = []
            for cone, cur_row in states:
                partial: list[tuple[tuple[tuple[int, ...], ...], list[tuple[int, ...]]]] = [
                    (cone, [])
                ]
                for j in range(len(cur_row) - 1):
                    diff_vec = tuple(a - b for a, b in zip(cur_row[j + 1], cur_row[j]))
                    neg_diff = tuple(-x for x in diff_vec)
                    new_partial: list[
                        tuple[tuple[tuple[int, ...], ...], list[tuple[int, ...]]]
                    ] = []
                    for c, acc in partial:
                        pos_c, neg_c = _split_simplicial_cone_int(c, diff_vec)
                        for sub in pos_c:
                            new_partial.append((sub, acc + [diff_vec]))
                        for sub in neg_c:
                            new_partial.append((sub, acc + [neg_diff]))
                    partial = new_partial
                next_states.extend(partial)
            states = next_states

        for cone, final_row in states:
            v = final_row[0]
            det = _det_int_cols(cone)
            if det == 0:
                continue
            alphas = [_dot_int(int_rates, r) for r in cone]
            denom = 1
            for a in alphas:
                denom *= a
            prob_num = prod_lam_int * det
            total_prob += Fraction(prob_num, denom)
            # mean_val = rate_lcm * sum_i (v . r_i / alpha_i)
            # Accumulate over common denominator `denom`:
            mean_num = 0
            for r, a in zip(cone, alphas):
                vr = _dot_int(v, r)
                if vr:
                    mean_num += vr * (denom // a)
            total_exp += Fraction(prob_num * rate_lcm * mean_num, denom * denom)

    return total_exp / Fraction(n_perms), total_prob / Fraction(n_perms)


def exact_gilbreath_expectations(
    distribution: str,
    *,
    rate: Fraction | int = 1,
    p: Fraction | None = None,
    max_k: int = 2,
    dps: int = DEFAULT_DPS,
) -> ExactExpectationResult:
    """Compute rigorous outward-rounded enclosures of exact e_k = E[X_k(1)].

    Supported distributions:
    - ``"exponential"``: X_0 ~ Exp(rate), exact for 0 <= k <= max_k (max_k <= 4):
        e_0 = 1/rate, e_1 = 1/rate, e_2 = 7/(9*rate),
        e_3 = 227/(288*rate) (notably e_3 > e_2 by +1/(96*rate)!),
        e_4 = 778959731701/(1447295850000*rate).
    - ``"uniform"``: X_0 ~ Uniform(0, 1), exact for 0 <= k <= max_k (max_k <= 4):
        e_0 = 1/2, e_1 = 1/3, e_2 = 1/4, e_3 = 53/270, e_4 = 2977/19200.
    - ``"geometric_scaled"``: X_0 = p * G where G ~ Geom(p) on {1, 2, ...} (E[X_0] = 1):
        e_0 = 1, e_1 = 2(1-p)/(2-p).
    """
    _set_iv_dps(dps)
    dist = distribution.lower()

    if dist == "exponential":
        if max_k < 1 or max_k > 5:
            raise ValueError("max_k for exponential must be in 1..5.")
        lam = Fraction(rate)
        if lam <= 0:
            raise ValueError("Exponential rate must be positive.")
        rationals: list[Fraction | None] = [Fraction(1, 1) / lam]
        for k in range(1, max_k + 1):
            exp_rates = tuple(Fraction(k - i) for i in range(k))
            val, prob = _exact_correlated_ek_simplicial(k, exp_rates)
            if prob != Fraction(1, 1):
                raise RuntimeError(f"Simplicial partition-of-unity failed at k={k}: prob={prob}")
            rationals.append(val / lam)
        intervals = [CertifiedInterval.from_fraction(q, dps) for q in rationals if q is not None]
        ratios = [intervals[k + 1] / intervals[k] for k in range(len(intervals) - 1)]
        strict_k = next((k + 1 for k, r in enumerate(ratios) if r.raw.b < 1), None)
        return ExactExpectationResult(
            distribution="exponential",
            parameters={"rate": str(lam), "max_k": max_k},
            expectations=intervals,
            exact_rationals=rationals,
            decay_ratios=ratios,
            strict_decay_from_k=strict_k,
        )

    if dist == "uniform":
        if max_k < 1 or max_k > 5:
            raise ValueError("max_k for uniform must be in 1..5.")
        rationals = [Fraction(1, 2)]
        for k in range(1, max_k + 1):
            u_rates = tuple(Fraction(1) for _ in range(k))
            val_raw, prob = _exact_correlated_ek_simplicial(k, u_rates)
            if prob != Fraction(1, 1):
                raise RuntimeError(f"Simplicial partition-of-unity failed at k={k}: prob={prob}")
            rationals.append(val_raw / Fraction(k + 2))
        intervals = [CertifiedInterval.from_fraction(q, dps) for q in rationals if q is not None]
        ratios = [intervals[k + 1] / intervals[k] for k in range(len(intervals) - 1)]
        strict_k = next((k + 1 for k, r in enumerate(ratios) if r.raw.b < 1), None)
        return ExactExpectationResult(
            distribution="uniform",
            parameters={"support": [0, 1], "max_k": max_k},
            expectations=intervals,
            exact_rationals=rationals,
            decay_ratios=ratios,
            strict_decay_from_k=strict_k,
        )

    if dist == "geometric_scaled":
        if p is None:
            p = Fraction(1, 10)
        p_frac = Fraction(p)
        if not (Fraction(0) < p_frac < Fraction(1)):
            raise ValueError("Geometric parameter p must lie in (0, 1).")
        q = Fraction(1) - p_frac
        # E[p * G] = 1 for G in {1, 2, ...} with P(G = m) = p * q^(m-1).
        e0 = Fraction(1, 1)
        # E[p * |G_2 - G_1|] = 2 * q / (2 - p) = 2 * q / (1 + q).
        e1 = Fraction(2) * q / (Fraction(2) - p_frac)
        rationals = [e0, e1]
        intervals = [CertifiedInterval.from_fraction(val, dps) for val in rationals]
        ratios = [intervals[1] / intervals[0]]
        strict_k = 1 if ratios[0].raw.b < 1 else None
        return ExactExpectationResult(
            distribution="geometric_scaled",
            parameters={"p": str(p_frac)},
            expectations=intervals,
            exact_rationals=rationals,
            decay_ratios=ratios,
            strict_decay_from_k=strict_k,
        )

    raise ValueError(f"Unsupported distribution: {distribution!r}")


def _poly_iid_abs_diff_step(coeffs: list[Fraction]) -> list[Fraction]:
    """Exact polynomial density step on [0, 1]: f_{k+1}(x) = 2 * int_0^{1-x} f_k(t) f_k(t+x) dt.

    Represents f(x) = sum_{r=0}^d coeffs[r] * x^r on [0, 1].
    """
    d = len(coeffs) - 1
    out_deg = 2 * d + 1
    out = [Fraction(0) for _ in range(out_deg + 1)]

    # Precompute binomial coefficients up to d + 1 and out_deg + 1.
    max_n = out_deg + 1
    binom = [[0] * (max_n + 1) for _ in range(max_n + 1)]
    for n in range(max_n + 1):
        binom[n][0] = 1
        for k in range(1, n + 1):
            binom[n][k] = binom[n - 1][k - 1] + binom[n - 1][k]

    for r, a_r in enumerate(coeffs):
        if a_r == 0:
            continue
        for s, a_s in enumerate(coeffs):
            if a_s == 0:
                continue
            prod = Fraction(2) * a_r * a_s
            for j in range(s + 1):
                # Term: prod * C(s, j) * x^(s-j) * (1 - x)^(r + j + 1) / (r + j + 1)
                m = r + j + 1
                base_coeff = prod * Fraction(binom[s][j], m)
                x_shift = s - j
                for u in range(m + 1):
                    sign = -1 if (u % 2 == 1) else 1
                    out[x_shift + u] += base_coeff * (sign * binom[m][u])
    return out


def uniform_mean_field_exact(
    steps: int = 4,
    *,
    dps: int = DEFAULT_DPS,
) -> dict[str, Any]:
    """Exact rational + CertifiedInterval mean-field recurrence on Uniform(0, 1).

    Iterates the i.i.d. operator T_iid(F) = Law(|U - V|) starting from f_0(x) = 1.
    Certifies unit integral (mass conservation), exact expectations mu_k, and
    strict monotonic decay ratios rho_k = mu_{k+1} / mu_k < 1.
    """
    if steps < 1 or steps > 5:
        raise ValueError("steps must be between 1 and 5 (polynomial degree doubles each step).")
    _set_iv_dps(dps)

    coeffs = [Fraction(1)]  # f_0(x) = 1 on [0, 1]
    expectations_q: list[Fraction] = []
    expectations_iv: list[CertifiedInterval] = []
    mass_checks: list[bool] = []

    for _ in range(steps + 1):
        mass = sum(c / Fraction(r + 1) for r, c in enumerate(coeffs))
        mass_checks.append(mass == Fraction(1))
        mu = sum(c / Fraction(r + 2) for r, c in enumerate(coeffs))
        expectations_q.append(mu)
        expectations_iv.append(CertifiedInterval.from_fraction(mu, dps))
        if len(expectations_q) <= steps:
            coeffs = _poly_iid_abs_diff_step(coeffs)

    ratios = [expectations_iv[k + 1] / expectations_iv[k] for k in range(steps)]
    monotone_certified = all(r.raw.b < 1 for r in ratios)

    return {
        "model": "uniform_0_1_iid_mean_field_exact",
        "steps": steps,
        "mass_conserved": all(mass_checks),
        "monotone_decay_certified": monotone_certified,
        "expectations": [
            {
                "k": k,
                "exact_rational": str(q),
                "interval": iv_val.to_dict(),
            }
            for k, (q, iv_val) in enumerate(zip(expectations_q, expectations_iv))
        ],
        "decay_ratios": [
            {
                "transition": f"mu_{k+1}/mu_{k}",
                "interval": r.to_dict(),
                "certified_strictly_less_than_one": bool(r.raw.b < 1),
            }
            for k, r in enumerate(ratios)
        ],
    }


def certify_exp_tail_bounds(
    thresholds: Sequence[int | float | Fraction],
    *,
    rate: Fraction | int = 1,
    dps: int = DEFAULT_DPS,
) -> list[dict[str, Any]]:
    """Certify exact tail probability P(X > t) = exp(-rate * t) and tail moment
    E[X * 1_{X > t}] = (t + 1/rate) * exp(-rate * t) for X ~ Exp(rate).
    """
    _set_iv_dps(dps)
    lam = CertifiedInterval.from_fraction(Fraction(rate), dps)
    inv_lam = CertifiedInterval.from_int(1, dps) / lam
    results: list[dict[str, Any]] = []
    for t in thresholds:
        t_iv = (
            CertifiedInterval.from_fraction(t, dps)
            if isinstance(t, Fraction)
            else CertifiedInterval.from_bounds(t, t, dps)
        )
        neg_lt = CertifiedInterval.from_int(0, dps) - (lam * t_iv)
        tail_prob = iv_exp(neg_lt)
        tail_moment = (t_iv + inv_lam) * tail_prob
        results.append(
            {
                "threshold": float(t),
                "tail_probability": tail_prob.to_dict(),
                "tail_first_moment": tail_moment.to_dict(),
            }
        )
    return results


def certify_geom_tail_bounds(
    p: Fraction,
    thresholds: Sequence[int],
    *,
    dps: int = DEFAULT_DPS,
) -> list[dict[str, Any]]:
    """Certify exact tail probability P(G > m) = (1 - p)^m and tail moment
    E[p * G * 1_{G > m}] = (1 - p)^m * (p*m + 1) for 1-based G ~ Geom(p).
    """
    _set_iv_dps(dps)
    p_iv = CertifiedInterval.from_fraction(Fraction(p), dps)
    q_iv = CertifiedInterval.from_int(1, dps) - p_iv
    results: list[dict[str, Any]] = []
    for m in thresholds:
        if m < 0:
            raise ValueError("Threshold m must be non-negative.")
        tail_prob = q_iv ** m
        # For 1-based G: E[G * 1_{G > m}] = (1-p)^m * (m + 1/p), so scaled by p:
        # E[p*G * 1_{G > m}] = (1-p)^m * (p*m + 1).
        tail_moment = tail_prob * (p_iv * m + 1)
        results.append(
            {
                "threshold_m": int(m),
                "tail_probability": tail_prob.to_dict(),
                "scaled_tail_first_moment": tail_moment.to_dict(),
            }
        )
    return results


@dataclass(frozen=True)
class BinEnclosureResult:
    """Rigorous outward-rounded bin-discretization enclosure for E[|U - V|]."""

    distribution: str
    num_bins: int
    cutoff: float
    bin_width: float
    tail_probability: CertifiedInterval
    tail_first_moment: CertifiedInterval
    expectation_enclosure: CertifiedInterval

    def to_dict(self) -> dict[str, Any]:
        return {
            "distribution": self.distribution,
            "num_bins": self.num_bins,
            "cutoff": self.cutoff,
            "bin_width": self.bin_width,
            "tail_probability": self.tail_probability.to_dict(),
            "tail_first_moment": self.tail_first_moment.to_dict(),
            "expectation_enclosure": self.expectation_enclosure.to_dict(),
        }


def certify_bin_operator_step(
    distribution: str,
    *,
    num_bins: int = 80,
    cutoff: float = 12.0,
    dps: int = DEFAULT_DPS,
) -> BinEnclosureResult:
    """Certify an outward-rounded interval enclosure for E[|U - V|] via bin discretization.

    Partitions [0, cutoff] into M = num_bins bins [i*h, (i+1)*h] with exact certified
    bin masses p_i = F((i+1)h) - F(ih) in ``mpmath.iv``, plus a certified tail bin
    [cutoff, inf) with mass p_tail and first moment tau_tail = E[X * 1_{X > cutoff}].

    Soundness proof:
    - For U in bin i and V in bin j, max(0, |i-j| - 1)*h <= |U - V| <= (|i-j| + 1)*h.
    - On the tail event {U > B or V > B}, 0 <= |U - V| <= U + V, so
      E[|U - V| * 1_{U>B or V>B}] <= 2 * tau_tail + 2 * mu * p_tail.
    """
    if num_bins < 4:
        raise ValueError("num_bins must be at least 4.")
    _set_iv_dps(dps)
    dist = distribution.lower()

    if dist == "uniform":
        cutoff_frac = Fraction(1, 1)
        h_frac = cutoff_frac / Fraction(num_bins)
        h_iv = CertifiedInterval.from_fraction(h_frac, dps)
        bin_probs = [CertifiedInterval.from_fraction(h_frac, dps) for _ in range(num_bins)]
        tail_prob = CertifiedInterval.from_int(0, dps)
        tail_moment = CertifiedInterval.from_int(0, dps)
        mu_iv = CertifiedInterval.from_fraction(Fraction(1, 2), dps)
        cutoff_val = 1.0
    elif dist == "exponential":
        if cutoff <= 0:
            raise ValueError("cutoff must be positive for exponential distribution.")
        cutoff_frac = Fraction(cutoff).limit_denominator(10**6)
        h_frac = cutoff_frac / Fraction(num_bins)
        h_iv = CertifiedInterval.from_fraction(h_frac, dps)
        # Exact CDF F(x) = 1 - exp(-x), so p_i = exp(-i*h) - exp(-(i+1)*h).
        exp_pts = [iv_exp(CertifiedInterval.from_int(0, dps) - (h_iv * i)) for i in range(num_bins + 1)]
        bin_probs = [exp_pts[i] - exp_pts[i + 1] for i in range(num_bins)]
        tail_prob = exp_pts[num_bins]
        cutoff_iv = CertifiedInterval.from_fraction(cutoff_frac, dps)
        tail_moment = (cutoff_iv + 1) * tail_prob
        mu_iv = CertifiedInterval.from_int(1, dps)
        cutoff_val = float(cutoff_frac)
    else:
        raise ValueError(f"Unsupported distribution for bin operator: {distribution!r}")

    # Accumulate lower and upper bounds on E[|U - V| * 1_{U<=B, V<=B}].
    # Group pairs by d = |i - j| for O(M^2) with minimal interval wrapping.
    lo_sum = iv.mpf(0)
    hi_sum = iv.mpf(0)
    raw_probs = [p.raw for p in bin_probs]
    h_raw = h_iv.raw

    for d in range(num_bins):
        pair_mass = iv.mpf(0)
        if d == 0:
            for i in range(num_bins):
                pair_mass += raw_probs[i] * raw_probs[i]
        else:
            for i in range(num_bins - d):
                pair_mass += raw_probs[i] * raw_probs[i + d]
            pair_mass *= 2

        d_lo = iv.mpf(max(0, d - 1)) * h_raw
        d_hi = iv.mpf(d + 1) * h_raw
        lo_sum += pair_mass * d_lo
        hi_sum += pair_mass * d_hi

    # Add rigorous tail upper error: 2 * tau_tail + 2 * mu * p_tail.
    tail_upper_err = (tail_moment * 2 + mu_iv * tail_prob * 2).raw
    final_lo = lo_sum.a
    final_hi = (hi_sum + tail_upper_err).b
    enclosure = CertifiedInterval(iv.mpf([final_lo, final_hi]), dps)

    return BinEnclosureResult(
        distribution=dist,
        num_bins=num_bins,
        cutoff=cutoff_val,
        bin_width=h_iv.hi_float,
        tail_probability=tail_prob,
        tail_first_moment=tail_moment,
        expectation_enclosure=enclosure,
    )


def certify_hoeffding_interval(
    sample_mean: float,
    num_samples: int,
    *,
    delta: float = 1e-4,
    lower_bound: float = 0.0,
    upper_bound: float = 1.0,
    dps: int = DEFAULT_DPS,
) -> CertifiedInterval:
    """Rigorous outward-rounded Hoeffding (1 - delta) confidence interval for bounded RVs.

    For i.i.d. Z_1, ..., Z_n in [a, b]:
        P(|mean(Z) - E[Z]| >= r) <= delta,   r = (b - a) * sqrt(ln(2 / delta) / (2 * n)).
    """
    if num_samples <= 0:
        raise ValueError("num_samples must be positive.")
    if not (0.0 < delta < 1.0):
        raise ValueError("delta must lie in (0, 1).")
    if lower_bound > upper_bound:
        raise ValueError("lower_bound must be <= upper_bound.")
    _set_iv_dps(dps)

    span = CertifiedInterval.from_bounds(upper_bound - lower_bound, upper_bound - lower_bound, dps)
    two_over_delta = CertifiedInterval.from_int(2, dps) / CertifiedInterval.from_bounds(delta, delta, dps)
    radius = span * iv_sqrt(iv_log(two_over_delta) / CertifiedInterval.from_int(2 * num_samples, dps))

    mean_iv = CertifiedInterval.from_bounds(sample_mean, sample_mean, dps)
    lo_raw = max(iv.mpf(lower_bound).a, (mean_iv - radius).raw.a)
    hi_raw = min(iv.mpf(upper_bound).b, (mean_iv + radius).raw.b)
    return CertifiedInterval(iv.mpf([lo_raw, hi_raw]), dps)


@dataclass(frozen=True)
class HoeffdingSequenceResult:
    """Certified finite-sample Hoeffding enclosures for the correlated Gilbreath sequence."""

    distribution: str
    max_depth: int
    num_samples: int
    delta_per_depth: float
    union_delta: float
    seed: int
    empirical_means: list[float]
    certified_intervals: list[CertifiedInterval]
    certified_strict_decay_steps: list[int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "distribution": self.distribution,
            "max_depth": self.max_depth,
            "num_samples": self.num_samples,
            "delta_per_depth": self.delta_per_depth,
            "union_delta": self.union_delta,
            "seed": self.seed,
            "rows": [
                {
                    "k": k,
                    "empirical_mean": m,
                    "hoeffding_interval": ci.to_dict(),
                }
                for k, (m, ci) in enumerate(zip(self.empirical_means, self.certified_intervals))
            ],
            "certified_strict_decay_steps": self.certified_strict_decay_steps,
        }


def certify_uniform_gilbreath_hoeffding(
    max_depth: int = 8,
    *,
    num_samples: int = 4000,
    delta: float = 1e-4,
    seed: int = 202607,
    dps: int = DEFAULT_DPS,
) -> HoeffdingSequenceResult:
    """Simulate true correlated Gilbreath triangles on Uniform(0, 1) and certify
    finite-sample Hoeffding confidence intervals for e_k = E[X_k(1)], k = 0..max_depth.

    Uses independent triangles for each sample so Hoeffding's inequality applies
    with zero dependence approximation across samples, and applies a union bound
    delta_per_depth = delta / (max_depth + 1) so all intervals hold simultaneously
    with probability >= 1 - delta.
    """
    if max_depth < 1:
        raise ValueError("max_depth must be >= 1.")
    if num_samples < 10:
        raise ValueError("num_samples must be >= 10.")

    rng = np.random.default_rng(seed)
    # Each triangle of depth max_depth needs max_depth + 1 initial i.i.d. Uniform(0, 1) values.
    row = rng.random((num_samples, max_depth + 1), dtype=np.float64)
    means: list[float] = [float(np.mean(row[:, 0]))]

    for _ in range(max_depth):
        row = np.abs(np.diff(row, axis=1))
        means.append(float(np.mean(row[:, 0])))

    delta_each = delta / (max_depth + 1)
    intervals = [
        certify_hoeffding_interval(
            m,
            num_samples,
            delta=delta_each,
            lower_bound=0.0,
            upper_bound=1.0,
            dps=dps,
        )
        for m in means
    ]

    strict_decay_steps = [
        k + 1
        for k in range(max_depth)
        if intervals[k + 1].is_strictly_less_than(intervals[k])
    ]

    return HoeffdingSequenceResult(
        distribution="uniform_0_1_correlated",
        max_depth=max_depth,
        num_samples=num_samples,
        delta_per_depth=delta_each,
        union_delta=delta,
        seed=seed,
        empirical_means=means,
        certified_intervals=intervals,
        certified_strict_decay_steps=strict_decay_steps,
    )


def certify_exp_gilbreath_hoeffding(
    max_depth: int = 8,
    *,
    cutoff: float = 16.0,
    num_samples: int = 8000,
    delta: float = 1e-4,
    seed: int = 202607,
    dps: int = DEFAULT_DPS,
) -> HoeffdingSequenceResult:
    """Certify rigorous outward-rounded (1 - delta) confidence intervals for e_k = E[X_k(1)]
    on the true correlated Exp(1) Gilbreath triangle for k = 0..max_depth.

    Soundness proof for unbounded Exp(1):
    - Truncate Z_k = min(X_k(1), B) in [0, B], so Hoeffding applies with zero approximation.
    - Since 0 <= X_k(1) <= max_{1 <= j <= k+1} X_0(j), the truncation bias satisfies:
        0 <= E[X_k(1)] - E[Z_k] <= E[X_k(1) * 1_{X_k(1) > B}]
                                 <= (k + 1) * E[X_0 * 1_{X_0 > B}]
                                  = (k + 1) * (B + 1) * exp(-B).
    - Adding [0, (k + 1) * (B + 1) * exp(-B)] in outward-rounded `mpmath.iv` to the
      Hoeffding interval for E[Z_k] yields a rigorous (1 - delta) enclosure for E[X_k(1)].
    """
    if max_depth < 1:
        raise ValueError("max_depth must be >= 1.")
    if cutoff <= 0.0:
        raise ValueError("cutoff must be positive.")
    if num_samples < 10:
        raise ValueError("num_samples must be >= 10.")

    _set_iv_dps(dps)
    rng = np.random.default_rng(seed)
    row = rng.exponential(1.0, size=(num_samples, max_depth + 1))

    trunc_means: list[float] = [float(np.mean(np.minimum(row[:, 0], cutoff)))]
    for _ in range(max_depth):
        row = np.abs(np.diff(row, axis=1))
        trunc_means.append(float(np.mean(np.minimum(row[:, 0], cutoff))))

    delta_each = delta / (max_depth + 1)
    b_iv = CertifiedInterval.from_bounds(cutoff, cutoff, dps)
    exp_neg_b = iv_exp(CertifiedInterval.from_int(0, dps) - b_iv)
    single_tail_moment = (b_iv + 1) * exp_neg_b

    intervals: list[CertifiedInterval] = []
    for k, m in enumerate(trunc_means):
        base_ci = certify_hoeffding_interval(
            m,
            num_samples,
            delta=delta_each,
            lower_bound=0.0,
            upper_bound=cutoff,
            dps=dps,
        )
        tail_err = CertifiedInterval.from_int(k + 1, dps) * single_tail_moment
        lo_raw = base_ci.raw.a
        hi_raw = (base_ci + tail_err).raw.b
        intervals.append(CertifiedInterval(iv.mpf([lo_raw, hi_raw]), dps))

    strict_decay_steps = [
        k + 1
        for k in range(max_depth)
        if intervals[k + 1].is_strictly_less_than(intervals[k])
    ]

    return HoeffdingSequenceResult(
        distribution=f"exponential_1_correlated_trunc_B{cutoff:g}",
        max_depth=max_depth,
        num_samples=num_samples,
        delta_per_depth=delta_each,
        union_delta=delta,
        seed=seed,
        empirical_means=trunc_means,
        certified_intervals=intervals,
        certified_strict_decay_steps=strict_decay_steps,
    )


def certify_empirical_bernstein_interval(
    sample_mean: float,
    sample_var: float,
    num_samples: int,
    *,
    delta: float = 1e-4,
    lower_bound: float = 0.0,
    upper_bound: float = 1.0,
    dps: int = DEFAULT_DPS,
) -> CertifiedInterval:
    """Rigorous outward-rounded Maurer-Pontil (2009, Thm 4) Empirical-Bernstein (1 - delta) CI.

    For i.i.d. Z_1, ..., Z_n in [a, b] with unbiased sample variance V_n (ddof=1):
        P(|mean(Z) - E[Z]| >= r) <= delta,
        r = sqrt(2 * V_n * ln(4 / delta) / n) + 7 * (b - a) * ln(4 / delta) / (3 * (n - 1)).

    Tighter than Hoeffding by O(1 / std(Z)) when std(Z) << (b - a).
    """
    if num_samples < 2:
        raise ValueError("num_samples must be >= 2 for Empirical-Bernstein.")
    if sample_var < 0.0:
        raise ValueError("sample_var must be nonnegative.")
    if not (0.0 < delta < 1.0):
        raise ValueError("delta must lie in (0, 1).")
    if lower_bound > upper_bound:
        raise ValueError("lower_bound must be <= upper_bound.")
    _set_iv_dps(dps)

    span = CertifiedInterval.from_bounds(upper_bound - lower_bound, upper_bound - lower_bound, dps)
    var_iv = CertifiedInterval.from_bounds(sample_var, sample_var, dps)
    log_term = iv_log(
        CertifiedInterval.from_int(4, dps) / CertifiedInterval.from_bounds(delta, delta, dps)
    )
    term1 = iv_sqrt(
        CertifiedInterval.from_int(2, dps)
        * var_iv
        * log_term
        / CertifiedInterval.from_int(num_samples, dps)
    )
    term2 = (
        CertifiedInterval.from_int(7, dps)
        * span
        * log_term
        / CertifiedInterval.from_int(3 * (num_samples - 1), dps)
    )
    radius = term1 + term2

    mean_iv = CertifiedInterval.from_bounds(sample_mean, sample_mean, dps)
    lo_raw = max(iv.mpf(lower_bound).a, (mean_iv - radius).raw.a)
    hi_raw = min(iv.mpf(upper_bound).b, (mean_iv + radius).raw.b)
    return CertifiedInterval(iv.mpf([lo_raw, hi_raw]), dps)


@dataclass(frozen=True)
class BernsteinSequenceResult:
    """Certified Empirical-Bernstein enclosures for correlated e_k (k = 0..max_depth)."""

    distribution: str
    max_depth: int
    num_samples: int
    delta_per_depth: float
    union_delta: float
    seed: int
    empirical_means: list[float]
    empirical_stds: list[float]
    certified_intervals: list[CertifiedInterval]
    certified_strict_decay_steps: list[int]
    certified_rebound_steps: list[int]
    effective_decay_factor_interval: CertifiedInterval | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "distribution": self.distribution,
            "max_depth": self.max_depth,
            "num_samples": self.num_samples,
            "delta_per_depth": self.delta_per_depth,
            "union_delta": self.union_delta,
            "seed": self.seed,
            "rows": [
                {
                    "k": k,
                    "empirical_mean": m,
                    "empirical_std": s,
                    "bernstein_interval": ci.to_dict(),
                }
                for k, (m, s, ci) in enumerate(
                    zip(self.empirical_means, self.empirical_stds, self.certified_intervals)
                )
            ],
            "certified_strict_decay_steps": self.certified_strict_decay_steps,
            "certified_rebound_steps": self.certified_rebound_steps,
            "effective_decay_factor_interval": (
                self.effective_decay_factor_interval.to_dict()
                if self.effective_decay_factor_interval is not None
                else None
            ),
        }


def certify_gilbreath_bernstein_sequence(
    distribution: str = "exponential",
    *,
    max_depth: int = 25,
    num_samples: int = 30_000,
    cutoff: float = 16.0,
    delta: float = 1e-4,
    seed: int = 202607,
    dps: int = DEFAULT_DPS,
) -> BernsteinSequenceResult:
    """Certify tight outward-rounded Maurer-Pontil Empirical-Bernstein enclosures for
    correlated e_k = E[X_k(1)] at k = 0..max_depth (e.g. k = 0..25), detecting both
    certified strict decay steps (e_{k+1} < e_k) and certified oscillation rebounds
    (e_{k+1} > e_k), plus an outward-rounded enclosure for (e_{max_depth} / e_0)^(1/max_depth).
    """
    if max_depth < 1:
        raise ValueError("max_depth must be >= 1.")
    if num_samples < 10:
        raise ValueError("num_samples must be >= 10.")

    _set_iv_dps(dps)
    dist = distribution.lower()
    rng = np.random.default_rng(seed)

    if dist == "uniform":
        row = rng.random((num_samples, max_depth + 1), dtype=np.float64)
        upper = 1.0
        dist_label = "uniform_0_1_correlated_bernstein"
    elif dist == "exponential":
        if cutoff <= 0.0:
            raise ValueError("cutoff must be positive.")
        row = rng.exponential(1.0, size=(num_samples, max_depth + 1))
        upper = cutoff
        dist_label = f"exponential_1_correlated_bernstein_B{cutoff:g}"
    else:
        raise ValueError(f"Unsupported distribution for Bernstein sequence: {distribution!r}")

    means: list[float] = []
    stds: list[float] = []
    variances: list[float] = []

    def _record(col: np.ndarray) -> None:
        z = np.minimum(col, upper) if dist == "exponential" else col
        means.append(float(np.mean(z)))
        v = float(np.var(z, ddof=1))
        variances.append(v)
        stds.append(math.sqrt(max(0.0, v)))

    _record(row[:, 0])
    for _ in range(max_depth):
        row = np.abs(np.diff(row, axis=1))
        _record(row[:, 0])

    delta_each = delta / (max_depth + 1)
    single_tail_moment: CertifiedInterval | None = None
    if dist == "exponential":
        b_iv = CertifiedInterval.from_bounds(cutoff, cutoff, dps)
        single_tail_moment = (b_iv + 1) * iv_exp(CertifiedInterval.from_int(0, dps) - b_iv)

    intervals: list[CertifiedInterval] = []
    for k, (m, v) in enumerate(zip(means, variances)):
        base_ci = certify_empirical_bernstein_interval(
            m,
            v,
            num_samples,
            delta=delta_each,
            lower_bound=0.0,
            upper_bound=upper,
            dps=dps,
        )
        if single_tail_moment is not None:
            tail_err = CertifiedInterval.from_int(k + 1, dps) * single_tail_moment
            intervals.append(CertifiedInterval(iv.mpf([base_ci.raw.a, (base_ci + tail_err).raw.b]), dps))
        else:
            intervals.append(base_ci)

    strict_decay_steps = [
        k + 1 for k in range(max_depth) if intervals[k + 1].is_strictly_less_than(intervals[k])
    ]
    rebound_steps = [
        k + 1 for k in range(max_depth) if intervals[k].is_strictly_less_than(intervals[k + 1])
    ]

    eff_decay: CertifiedInterval | None = None
    if intervals[0].is_strictly_positive() and intervals[-1].is_strictly_positive():
        ratio_total = intervals[-1] / intervals[0]
        eff_decay = iv_exp(iv_log(ratio_total) / CertifiedInterval.from_int(max_depth, dps))

    return BernsteinSequenceResult(
        distribution=dist_label,
        max_depth=max_depth,
        num_samples=num_samples,
        delta_per_depth=delta_each,
        union_delta=delta,
        seed=seed,
        empirical_means=means,
        empirical_stds=stds,
        certified_intervals=intervals,
        certified_strict_decay_steps=strict_decay_steps,
        certified_rebound_steps=rebound_steps,
        effective_decay_factor_interval=eff_decay,
    )
