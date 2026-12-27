"""Evaluation metrics, statistical significance tests, error analysis, and report exporters."""

from src.evaluation.error_analysis import (
    build_per_species_test_table,
    compute_expected_calibration_error,
    compute_specimen_level_metrics,
    extract_top_confused_pairs,
    summarize_error_slices,
)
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
    "build_per_species_test_table",
    "compare_models_statistically",
    "compute_classification_metrics",
    "compute_expected_calibration_error",
    "compute_specimen_level_metrics",
    "decompose_hierarchical_errors",
    "extract_top_confused_pairs",
    "run_paired_cv_experiment",
    "summarize_error_slices",
    "summarize_per_genus_specialists",
    "dataframe_to_latex",
    "dataframe_to_markdown",
    "export_report_table",
    "save_report_figure",
]
