"""Certified JSON and Markdown report exporter for Track 2 (continuous & Cramér models)."""

from __future__ import annotations

from fractions import Fraction
import json
from pathlib import Path
from typing import Any

import mpmath

from gilbreath_harness.continuous.cramer_model import run_cramer_ensemble
from gilbreath_harness.continuous.interval_model import (
    DEFAULT_DPS,
    certify_bin_operator_step,
    certify_exp_gilbreath_hoeffding,
    certify_exp_tail_bounds,
    certify_geom_tail_bounds,
    certify_gilbreath_bernstein_sequence,
    certify_uniform_gilbreath_hoeffding,
    exact_gilbreath_expectations,
    uniform_mean_field_exact,
)

DEFAULT_REPORT_PATH = Path("gilbreath_harness/results/continuous_certified.json")


def build_certified_report(
    *,
    dps: int = DEFAULT_DPS,
    seed: int = 202607,
    exact_max_k: int = 4,
    cramer_n_terms: int = 2000,
    cramer_trials: int = 25,
    hoeffding_samples: int = 4000,
    hoeffding_max_depth: int = 8,
    bernstein_samples: int = 30_000,
    bernstein_max_depth: int = 25,
    bin_count: int = 64,
    exp_cutoff: float = 12.0,
) -> dict[str, Any]:
    """Run all certified interval models and Cramér ensemble analyses into one dict."""
    exp_exact = exact_gilbreath_expectations("exponential", rate=1, max_k=exact_max_k, dps=dps)
    unif_exact = exact_gilbreath_expectations("uniform", max_k=exact_max_k, dps=dps)
    geom_p10 = exact_gilbreath_expectations("geometric_scaled", p=Fraction(1, 10), dps=dps)
    geom_p100 = exact_gilbreath_expectations("geometric_scaled", p=Fraction(1, 100), dps=dps)

    unif_mf = uniform_mean_field_exact(steps=4, dps=dps)
    unif_bins = certify_bin_operator_step("uniform", num_bins=bin_count, dps=dps)
    exp_bins = certify_bin_operator_step(
        "exponential", num_bins=bin_count, cutoff=exp_cutoff, dps=dps
    )

    exp_tails = certify_exp_tail_bounds([5, 10, 15, 20], rate=1, dps=dps)
    geom_tails = certify_geom_tail_bounds(Fraction(1, 10), [10, 25, 50, 100], dps=dps)

    hoeffding_seq = certify_uniform_gilbreath_hoeffding(
        max_depth=hoeffding_max_depth,
        num_samples=hoeffding_samples,
        delta=1e-4,
        seed=seed,
        dps=dps,
    )
    exp_hoeffding_seq = certify_exp_gilbreath_hoeffding(
        max_depth=hoeffding_max_depth,
        cutoff=16.0,
        num_samples=hoeffding_samples,
        delta=1e-4,
        seed=seed,
        dps=dps,
    )
    unif_bernstein_seq = certify_gilbreath_bernstein_sequence(
        "uniform",
        max_depth=bernstein_max_depth,
        num_samples=bernstein_samples,
        delta=1e-4,
        seed=seed,
        dps=dps,
    )
    exp_bernstein_seq = certify_gilbreath_bernstein_sequence(
        "exponential",
        max_depth=bernstein_max_depth,
        num_samples=bernstein_samples,
        cutoff=16.0,
        delta=1e-4,
        seed=seed,
        dps=dps,
    )

    cramer_ens = run_cramer_ensemble(
        n_terms=cramer_n_terms,
        num_trials=cramer_trials,
        base_seed=seed,
        mode="logarithmic",
        odlyzko_c=2.0,
        delta=1e-3,
        dps=dps,
    )

    return {
        "schema_version": "1.0",
        "track": "track2_continuous_and_cramer",
        "interval_backend": f"mpmath.iv (mpmath {mpmath.__version__})",
        "precision_dps": dps,
        "seed": seed,
        "references": [
            "Odlyzko (1993), Math. Comp. 61, 373-380",
            "Chase (2023), Math. Ann. 388, 2611-2625 (arXiv:2005.00530)",
            "Chase, Hunter, Tao (2026), arXiv:2607.08712",
        ],
        "exact_gilbreath_expectations": {
            "exponential_1": exp_exact.to_dict(),
            "uniform_0_1": unif_exact.to_dict(),
            "geometric_scaled_p_1_10": geom_p10.to_dict(),
            "geometric_scaled_p_1_100": geom_p100.to_dict(),
        },
        "uniform_mean_field_exact": unif_mf,
        "bin_operator_enclosures": {
            "uniform_0_1": unif_bins.to_dict(),
            "exponential_1": exp_bins.to_dict(),
        },
        "certified_tail_bounds": {
            "exponential_1": exp_tails,
            "geometric_p_1_10": geom_tails,
        },
        "correlated_uniform_hoeffding_sequence": hoeffding_seq.to_dict(),
        "correlated_exp_hoeffding_sequence": exp_hoeffding_seq.to_dict(),
        "correlated_uniform_bernstein_sequence": unif_bernstein_seq.to_dict(),
        "correlated_exp_bernstein_sequence": exp_bernstein_seq.to_dict(),
        "cramer_random_model": cramer_ens.to_dict(include_trials=False),
    }


def render_markdown_summary(report: dict[str, Any]) -> str:
    """Render a concise Markdown summary of a certified Track 2 report."""
    lines: list[str] = [
        "# Gilbreath Continuous & Cramér Model Certified Report",
        "",
        f"- **Interval Backend**: `{report['interval_backend']}` (`dps={report['precision_dps']}`)",
        f"- **Seed**: `{report['seed']}`",
        "",
        "## 1. Exact Certified Gilbreath Expectations $e_k = \\mathbb{E}[X_k(1)]$",
        "",
        "| Distribution | $k$ | Exact Rational | Certified Interval `[lo, hi]` |",
        "| :--- | :---: | :---: | :--- |",
    ]

    for key, block in report["exact_gilbreath_expectations"].items():
        for row in block["expectations"]:
            iv_d = row["interval"]
            lines.append(
                f"| `{key}` | {row['k']} | `{row['exact_rational']}` | "
                f"`[{iv_d['lo']:.16g}, {iv_d['hi']:.16g}]` |"
            )

    lines.extend(
        [
            "",
            "## 2. Uniform(0,1) Mean-Field Exact Monotonic Decay",
            "",
            f"- Mass conserved: `{report['uniform_mean_field_exact']['mass_conserved']}`",
            f"- Strict monotonic decay certified: `{report['uniform_mean_field_exact']['monotone_decay_certified']}`",
            "",
            "| Transition | Certified Ratio `[lo, hi]` | `< 1` Certified |",
            "| :--- | :--- | :---: |",
        ]
    )
    for r in report["uniform_mean_field_exact"]["decay_ratios"]:
        iv_d = r["interval"]
        lines.append(
            f"| `{r['transition']}` | `[{iv_d['lo']:.12g}, {iv_d['hi']:.12g}]` | "
            f"`{r['certified_strictly_less_than_one']}` |"
        )

    cm = report["cramer_random_model"]
    mg = cm["tail_certificates"]["max_gap_union_bound"]
    hf = cm["tail_certificates"]["collapse_ratio_hoeffding"]
    lines.extend(
        [
            "",
            "## 3. Cramér Random Model Ensemble & Tail Certificates",
            "",
            f"- Terms per trial: `{cm['n_terms']}`, Trials: `{cm['num_trials']}`, Mode: `{cm['mode']}`",
            f"- All trials collapse to $\\{{0, 2\\}}$: `{cm['all_collapsed']}` (strict $d_k(1)=1$ from $k=1$ rate: `{cm['gilbreath_hold_rate']:.1%}`)",
            f"- Mean collapse depth $K(N)$: `{cm['mean_collapse_depth']:.2f}` (max `{cm['max_collapse_depth']}`)",
            f"- Mean max initial gap: `{cm['mean_max_initial_gap']:.2f}` (max observed `{cm['max_observed_initial_gap']}`)",
            f"- Mean Odlyzko ratio $K(N)/\\max g_n$: `{cm['mean_odlyzko_ratio']:.3f}` (max `{cm['max_odlyzko_ratio']:.3f}`)",
            f"- Certified union bound ($\\delta={mg['delta']}$): $\\max g_n \\le {mg['certified_max_gap_bound']}$",
            f"- Hoeffding CI for $P(K(N) \\le {hf['odlyzko_constant_c']} \\max g_n)$: "
            f"`[{hf['hoeffding_confidence_interval']['lo']:.4f}, "
            f"{hf['hoeffding_confidence_interval']['hi']:.4f}]`",
            "",
        ]
    )
    return "\n".join(lines)


def export_certified_report(
    output_path: Path | str = DEFAULT_REPORT_PATH,
    *,
    markdown_path: Path | str | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Generate and write the certified JSON report (and optional Markdown summary)."""
    report = build_certified_report(**kwargs)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if markdown_path is not None:
        md_out = Path(markdown_path)
        md_out.parent.mkdir(parents=True, exist_ok=True)
        md_out.write_text(render_markdown_summary(report), encoding="utf-8")

    return report


def main() -> None:
    report = export_certified_report()
    print(f"Exported certified report to {DEFAULT_REPORT_PATH}")
    print(render_markdown_summary(report))


if __name__ == "__main__":
    main()
