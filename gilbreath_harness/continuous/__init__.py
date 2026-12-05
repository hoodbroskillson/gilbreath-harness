"""Track 2: Certified continuous limiting models and Cramér random model for Gilbreath's conjecture.

Provides:
- Rigorous outward-rounded interval arithmetic (via ``mpmath.iv``) for the continuous
  limiting model of iterated absolute differences and the Gilbreath expectation sequence.
- Deterministic Cramér random model simulator (Chase–Hunter–Tao 2026) with Odlyzko
  {0, 2}-collapse depth tracking and certified Chernoff/Hoeffding finite-sample tail bounds.
- Structured JSON and Markdown certified report exporter.
"""

from gilbreath_harness.continuous.interval_model import (
    CertifiedInterval,
    ExactExpectationResult,
    BinEnclosureResult,
    HoeffdingSequenceResult,
    exact_gilbreath_expectations,
    uniform_mean_field_exact,
    certify_exp_tail_bounds,
    certify_geom_tail_bounds,
    certify_bin_operator_step,
    certify_uniform_gilbreath_hoeffding,
    certify_exp_gilbreath_hoeffding,
    certify_hoeffding_interval,
)
from gilbreath_harness.continuous.cramer_model import (
    CramerTrialResult,
    CramerEnsembleResult,
    CramerTailCertificates,
    simulate_cramer_trial,
    run_cramer_ensemble,
    certify_cramer_max_gap_bound,
    certify_geometric_chernoff_tail,
    certify_collapse_ratio_hoeffding,
)
from gilbreath_harness.continuous.report import (
    DEFAULT_REPORT_PATH,
    build_certified_report,
    export_certified_report,
    render_markdown_summary,
)

__all__ = [
    "CertifiedInterval",
    "ExactExpectationResult",
    "BinEnclosureResult",
    "HoeffdingSequenceResult",
    "exact_gilbreath_expectations",
    "uniform_mean_field_exact",
    "certify_exp_tail_bounds",
    "certify_geom_tail_bounds",
    "certify_bin_operator_step",
    "certify_uniform_gilbreath_hoeffding",
    "certify_exp_gilbreath_hoeffding",
    "certify_hoeffding_interval",
    "CramerTrialResult",
    "CramerEnsembleResult",
    "CramerTailCertificates",
    "simulate_cramer_trial",
    "run_cramer_ensemble",
    "certify_cramer_max_gap_bound",
    "certify_geometric_chernoff_tail",
    "certify_collapse_ratio_hoeffding",
    "DEFAULT_REPORT_PATH",
    "build_certified_report",
    "export_certified_report",
    "render_markdown_summary",
]
