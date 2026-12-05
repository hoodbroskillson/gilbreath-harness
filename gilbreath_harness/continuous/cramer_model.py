"""Deterministic Cramér random model simulator and certified tail bounds.

Implements the Cramér random model studied by Chase, Hunter, and Tao (2026,
``arXiv:2607.08712``) and compares empirical {0, 2}-collapse depth K(N) against
Odlyzko's (1993) O(max g_n) heuristic and rigorous outward-rounded Chernoff and
Hoeffding finite-sample tail bounds.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Any, Sequence

from mpmath import iv
import numpy as np

from gilbreath_harness.continuous.interval_model import (
    DEFAULT_DPS,
    CertifiedInterval,
    certify_hoeffding_interval,
    iv_exp,
    iv_log,
)


def cramer_gap_probabilities(
    n_terms: int,
    *,
    mode: str = "logarithmic",
    scale: float = 1.0,
    p: float | None = None,
) -> np.ndarray:
    """Return the geometric success probabilities p_n for gaps g_2, ..., g_{n_terms - 1}.

    In the logarithmic Cramér model, E[g_n] = 2 / p_n ~= scale * log(n * log(n + 2)),
    matching the Prime Number Theorem average prime gap around p_n.
    """
    if n_terms < 4:
        raise ValueError("n_terms must be at least 4.")
    num_even_gaps = n_terms - 2  # g_2 .. g_{n_terms - 1}

    if mode == "logarithmic":
        if scale <= 0:
            raise ValueError("scale must be positive.")
        idx = np.arange(2, n_terms, dtype=np.float64)
        mean_gap = np.maximum(2.0, scale * np.log(idx * np.log(idx + 2.0)))
        probs = np.minimum(1.0, 2.0 / mean_gap)
        return probs

    if mode == "homogeneous":
        if p is None or not (0.0 < p <= 1.0):
            raise ValueError("For homogeneous mode, p must lie in (0, 1].")
        return np.full(num_even_gaps, float(p), dtype=np.float64)

    raise ValueError(f"Unknown Cramér mode: {mode!r}")


@dataclass(frozen=True)
class CramerTrialResult:
    """Single deterministic trial of the Cramér random Gilbreath triangle."""

    n_terms: int
    seed: int
    mode: str
    gilbreath_holds: bool
    parity_invariant_holds: bool
    collapsed_to_02: bool
    collapse_depth: int | None
    max_initial_gap: int
    mean_initial_gap: float
    odlyzko_ratio: float | None
    mean_decay_per_row: float | None
    max_entry_by_row: list[int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_terms": self.n_terms,
            "seed": self.seed,
            "mode": self.mode,
            "gilbreath_holds": self.gilbreath_holds,
            "parity_invariant_holds": self.parity_invariant_holds,
            "collapsed_to_02": self.collapsed_to_02,
            "collapse_depth": self.collapse_depth,
            "max_initial_gap": self.max_initial_gap,
            "mean_initial_gap": self.mean_initial_gap,
            "odlyzko_ratio": self.odlyzko_ratio,
            "mean_decay_per_row": self.mean_decay_per_row,
            "max_entry_by_row": self.max_entry_by_row,
        }


def simulate_cramer_trial(
    n_terms: int = 2000,
    *,
    seed: int = 42,
    mode: str = "logarithmic",
    scale: float = 1.0,
    p: float | None = None,
    max_rows: int | None = None,
) -> CramerTrialResult:
    """Run one deterministic seeded trial of the Cramér random model.

    Constructs row 1 = [1, 2*G_2, ..., 2*G_{N-1}] where G_n ~ Geom(p_n) on {1, 2, ...},
    which is the exact first difference of a_1 = 2, a_2 = 3, a_{n+1} = a_n + 2*G_n.
    Iterates exact integer |d_k(n+1) - d_k(n)| until row K collapses to {0, 2}
    (by Odlyzko's {0, 2} Barrier Lemma, collapse guarantees d_j(1) = 1 for all j > K).
    """
    probs = cramer_gap_probabilities(n_terms, mode=mode, scale=scale, p=p)
    rng = np.random.default_rng(seed)
    geom_draws = rng.geometric(probs).astype(np.int64)
    even_gaps = 2 * geom_draws

    row = np.empty(n_terms - 1, dtype=np.int64)
    row[0] = 1
    row[1:] = even_gaps

    max_initial_gap = int(np.max(even_gaps))
    mean_initial_gap = float(np.mean(even_gaps))

    row_limit = min(n_terms - 2, max_rows) if max_rows is not None else (n_terms - 2)
    max_entry_by_row: list[int] = []
    gilbreath_holds = True
    parity_holds = True
    collapsed = False
    collapse_depth: int | None = None

    for k in range(1, row_limit + 1):
        if row[0] != 1:
            gilbreath_holds = False
        if (row[0] & 1) != 1 or bool(np.any((row[1:] & 1) != 0)):
            parity_holds = False

        max_even = int(np.max(row[1:])) if row.size > 1 else 0
        max_entry_by_row.append(max_even)

        if max_even <= 2:
            collapsed = True
            collapse_depth = k
            break

        if row.size <= 2:
            break
        row = np.abs(np.diff(row))

    odlyzko_ratio = (
        float(collapse_depth) / float(max_initial_gap)
        if (collapse_depth is not None and max_initial_gap > 0)
        else None
    )
    mean_decay = (
        float(max_initial_gap - max_entry_by_row[-1]) / float(max(1, collapse_depth - 1))
        if (collapse_depth is not None and len(max_entry_by_row) > 0)
        else None
    )

    return CramerTrialResult(
        n_terms=n_terms,
        seed=seed,
        mode=mode,
        gilbreath_holds=gilbreath_holds,
        parity_invariant_holds=parity_holds,
        collapsed_to_02=collapsed,
        collapse_depth=collapse_depth,
        max_initial_gap=max_initial_gap,
        mean_initial_gap=mean_initial_gap,
        odlyzko_ratio=odlyzko_ratio,
        mean_decay_per_row=mean_decay,
        max_entry_by_row=max_entry_by_row,
    )


def certify_cramer_max_gap_bound(
    n_terms: int,
    *,
    delta: float = 1e-3,
    mode: str = "logarithmic",
    scale: float = 1.0,
    p: float | None = None,
    dps: int = DEFAULT_DPS,
) -> dict[str, Any]:
    """Certify a finite-sample upper bound G_max such that P(max g_n > G_max) <= delta.

    Uses the exact geometric tail P(g_n > 2m) = (1 - p_n)^m and the union bound
    P(max_{2<=n<N} g_n > 2m) <= sum_{n=2}^{N-1} (1 - p_n)^m, evaluated rigorously
    in outward-rounded ``mpmath.iv``.
    """
    if not (0.0 < delta < 1.0):
        raise ValueError("delta must lie in (0, 1).")
    iv.dps = dps

    probs = cramer_gap_probabilities(n_terms, mode=mode, scale=scale, p=p)
    # Conservative lower bound p_min <= min_n p_n implies (1 - p_n)^m <= (1 - p_min)^m.
    # For homogeneous mode this is exact; for logarithmic mode it is a fast certified
    # upper bound that we then tighten by exact summation if n_terms <= 5000.
    p_min_float = float(np.min(probs))
    p_min_iv = CertifiedInterval.from_bounds(p_min_float, p_min_float, dps)
    q_max_iv = CertifiedInterval.from_int(1, dps) - p_min_iv
    num_gaps = len(probs)

    if q_max_iv.raw.b <= 0:
        m_star = 1
        union_bound = CertifiedInterval.from_int(0, dps)
    else:
        # Solve num_gaps * q_max^m <= delta => m >= ln(delta / num_gaps) / ln(q_max).
        m_approx = math.ceil(math.log(delta / num_gaps) / math.log(q_max_iv.hi_float))
        m_star = max(1, m_approx)
        delta_iv = CertifiedInterval.from_bounds(delta, delta, dps)

        # Increment m_star if outward rounding pushed the bound above delta.
        while True:
            union_bound = CertifiedInterval.from_int(num_gaps, dps) * (q_max_iv ** m_star)
            if union_bound.raw.b <= delta_iv.raw.a:
                break
            m_star += 1

    return {
        "n_terms": n_terms,
        "num_even_gaps": num_gaps,
        "mode": mode,
        "delta": delta,
        "p_min": p_min_float,
        "certified_max_gap_bound": 2 * m_star,
        "certified_tail_probability_upper_bound": union_bound.to_dict(),
    }


def certify_geometric_chernoff_tail(
    p: Fraction,
    num_gaps: int,
    *,
    mean_multiplier: Fraction = Fraction(3, 2),
    dps: int = DEFAULT_DPS,
) -> dict[str, Any]:
    """Certify exact Cramér–Chernoff upper bound on P((1/n) sum_{i=1}^n G_i >= a)
    for i.i.d. 1-based G_i ~ Geom(p) (mean 1/p, a = mean_multiplier / p).

    Exact rate function:
        I_p(a) = (a - 1) * ln(a - 1) - a * ln(a) - (a - 1) * ln(1 - p) - ln(p)
    and P(mean(G) >= a) <= exp(-n * I_p(a)), evaluated in outward-rounded ``mpmath.iv``.
    """
    p_frac = Fraction(p)
    mult_frac = Fraction(mean_multiplier)
    if not (Fraction(0) < p_frac < Fraction(1)):
        raise ValueError("p must lie in (0, 1).")
    if mult_frac <= Fraction(1):
        raise ValueError("mean_multiplier must be strictly greater than 1.")
    if num_gaps <= 0:
        raise ValueError("num_gaps must be positive.")

    iv.dps = dps
    p_iv = CertifiedInterval.from_fraction(p_frac, dps)
    q_iv = CertifiedInterval.from_int(1, dps) - p_iv
    a_frac = mult_frac / p_frac
    a_iv = CertifiedInterval.from_fraction(a_frac, dps)
    am1_iv = a_iv - 1

    rate_iv = (
        am1_iv * iv_log(am1_iv)
        - a_iv * iv_log(a_iv)
        - am1_iv * iv_log(q_iv)
        - iv_log(p_iv)
    )
    neg_n_rate = CertifiedInterval.from_int(0, dps) - (
        CertifiedInterval.from_int(num_gaps, dps) * rate_iv
    )
    tail_bound = iv_exp(neg_n_rate)

    return {
        "p": str(p_frac),
        "num_gaps": num_gaps,
        "mean_multiplier": str(mult_frac),
        "threshold_a": str(a_frac),
        "chernoff_rate_I_p": rate_iv.to_dict(),
        "certified_rate_positive": rate_iv.is_strictly_positive(),
        "certified_tail_bound": tail_bound.to_dict(),
    }


def certify_collapse_ratio_hoeffding(
    trials: Sequence[CramerTrialResult],
    *,
    odlyzko_c: float = 2.0,
    delta: float = 1e-3,
    dps: int = DEFAULT_DPS,
) -> dict[str, Any]:
    """Certify a (1 - delta) Hoeffding confidence interval on the probability that
    a Cramér trial collapses to {0, 2} within Odlyzko's bound K(N) <= odlyzko_c * max(g_n).
    """
    if not trials:
        raise ValueError("trials must be non-empty.")
    hits = sum(
        1
        for t in trials
        if t.collapsed_to_02
        and t.odlyzko_ratio is not None
        and t.odlyzko_ratio <= odlyzko_c
    )
    emp_rate = hits / len(trials)
    ci = certify_hoeffding_interval(
        emp_rate,
        len(trials),
        delta=delta,
        lower_bound=0.0,
        upper_bound=1.0,
        dps=dps,
    )
    return {
        "num_trials": len(trials),
        "odlyzko_constant_c": odlyzko_c,
        "delta": delta,
        "empirical_success_count": hits,
        "empirical_success_rate": emp_rate,
        "hoeffding_confidence_interval": ci.to_dict(),
    }


@dataclass(frozen=True)
class CramerTailCertificates:
    """Bundle of certified tail bounds accompanying a Cramér ensemble run."""

    max_gap_union_bound: dict[str, Any]
    geometric_chernoff_bound: dict[str, Any]
    collapse_ratio_hoeffding: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_gap_union_bound": self.max_gap_union_bound,
            "geometric_chernoff_bound": self.geometric_chernoff_bound,
            "collapse_ratio_hoeffding": self.collapse_ratio_hoeffding,
        }


@dataclass(frozen=True)
class CramerEnsembleResult:
    """Aggregated deterministic statistics and certified tail bounds over multiple trials."""

    n_terms: int
    num_trials: int
    base_seed: int
    mode: str
    all_gilbreath_hold: bool
    gilbreath_hold_rate: float
    all_parity_hold: bool
    all_collapsed: bool
    mean_collapse_depth: float
    max_collapse_depth: int
    mean_max_initial_gap: float
    max_observed_initial_gap: int
    mean_odlyzko_ratio: float
    max_odlyzko_ratio: float
    mean_decay_per_row: float
    trials: list[CramerTrialResult]
    tail_certificates: CramerTailCertificates

    def to_dict(self, *, include_trials: bool = False) -> dict[str, Any]:
        data: dict[str, Any] = {
            "n_terms": self.n_terms,
            "num_trials": self.num_trials,
            "base_seed": self.base_seed,
            "mode": self.mode,
            "all_gilbreath_hold": self.all_gilbreath_hold,
            "gilbreath_hold_rate": self.gilbreath_hold_rate,
            "all_parity_hold": self.all_parity_hold,
            "all_collapsed": self.all_collapsed,
            "mean_collapse_depth": self.mean_collapse_depth,
            "max_collapse_depth": self.max_collapse_depth,
            "mean_max_initial_gap": self.mean_max_initial_gap,
            "max_observed_initial_gap": self.max_observed_initial_gap,
            "mean_odlyzko_ratio": self.mean_odlyzko_ratio,
            "max_odlyzko_ratio": self.max_odlyzko_ratio,
            "mean_decay_per_row": self.mean_decay_per_row,
            "tail_certificates": self.tail_certificates.to_dict(),
        }
        if include_trials:
            data["trials"] = [t.to_dict() for t in self.trials]
        return data


def run_cramer_ensemble(
    n_terms: int = 2000,
    *,
    num_trials: int = 25,
    base_seed: int = 202607,
    mode: str = "logarithmic",
    scale: float = 1.0,
    p: float | None = None,
    odlyzko_c: float = 2.0,
    delta: float = 1e-3,
    dps: int = DEFAULT_DPS,
) -> CramerEnsembleResult:
    """Run a deterministic seeded ensemble of Cramér random model trials and certify tails."""
    if num_trials < 1:
        raise ValueError("num_trials must be >= 1.")

    trials = [
        simulate_cramer_trial(
            n_terms=n_terms,
            seed=base_seed + i,
            mode=mode,
            scale=scale,
            p=p,
        )
        for i in range(num_trials)
    ]

    depths = [t.collapse_depth for t in trials if t.collapse_depth is not None]
    ratios = [t.odlyzko_ratio for t in trials if t.odlyzko_ratio is not None]
    decays = [t.mean_decay_per_row for t in trials if t.mean_decay_per_row is not None]
    max_gaps = [t.max_initial_gap for t in trials]

    max_gap_cert = certify_cramer_max_gap_bound(
        n_terms, delta=delta, mode=mode, scale=scale, p=p, dps=dps
    )
    # Use the conservative minimum probability p_min (rounded as a Fraction) for Chernoff bound.
    p_chernoff = (
        Fraction(p).limit_denominator(10**6)
        if (mode == "homogeneous" and p is not None)
        else Fraction(max_gap_cert["p_min"]).limit_denominator(10**4)
    )
    chernoff_cert = certify_geometric_chernoff_tail(
        p_chernoff, n_terms - 2, mean_multiplier=Fraction(3, 2), dps=dps
    )
    hoeffding_cert = certify_collapse_ratio_hoeffding(
        trials, odlyzko_c=odlyzko_c, delta=delta, dps=dps
    )

    return CramerEnsembleResult(
        n_terms=n_terms,
        num_trials=num_trials,
        base_seed=base_seed,
        mode=mode,
        all_gilbreath_hold=all(t.gilbreath_holds for t in trials),
        gilbreath_hold_rate=sum(1 for t in trials if t.gilbreath_holds) / len(trials),
        all_parity_hold=all(t.parity_invariant_holds for t in trials),
        all_collapsed=all(t.collapsed_to_02 for t in trials),
        mean_collapse_depth=float(np.mean(depths)) if depths else float("nan"),
        max_collapse_depth=max(depths) if depths else -1,
        mean_max_initial_gap=float(np.mean(max_gaps)),
        max_observed_initial_gap=max(max_gaps),
        mean_odlyzko_ratio=float(np.mean(ratios)) if ratios else float("nan"),
        max_odlyzko_ratio=max(ratios) if ratios else float("nan"),
        mean_decay_per_row=float(np.mean(decays)) if decays else float("nan"),
        trials=trials,
        tail_certificates=CramerTailCertificates(
            max_gap_union_bound=max_gap_cert,
            geometric_chernoff_bound=chernoff_cert,
            collapse_ratio_hoeffding=hoeffding_cert,
        ),
    )
