"""Evaluation metrics, statistical significance tests, and report exporters."""

from src.evaluation.metrics import (
    PairedCVResult,
    apply_holm_bonferroni,
    compare_models_statistically,
    compute_classification_metrics,
    decompose_hierarchical_errors,
    run_paired_cv_experiment,
    summarize_per_genus_specialists,
)
from src.evaluation.reporting import (
    dataframe_to_latex,
    dataframe_to_markdown,
    export_report_table,
    save_report_figure,
)

__all__ = [
    "PairedCVResult",
    "apply_holm_bonferroni",
    "compare_models_statistically",
    "compute_classification_metrics",
    "decompose_hierarchical_errors",
    "run_paired_cv_experiment",
    "summarize_per_genus_specialists",
    "dataframe_to_latex",
    "dataframe_to_markdown",
    "export_report_table",
    "save_report_figure",
]
