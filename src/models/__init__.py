"""Classical flat baseline, two-stage hierarchical models, and verified artifact I/O."""

from src.models.artifact_io import (
    MAX_MODEL_ARTIFACT_BYTES,
    MODEL_CARD_SCHEMA_VERSION,
    collect_library_versions,
    compute_bytes_sha256,
    compute_train_oof_confidence_threshold,
    load_model_card,
    load_verified_model,
    save_verified_model_bundle,
    validate_model_card,
)
from src.models.estimators import (
    CORE_MODEL_FAMILIES,
    MODEL_FAMILIES,
    TUNED_MODEL_FAMILIES,
    EncodedXGBClassifier,
    FeatureSubsetSelector,
    GroupAwareSoftVotingClassifier,
    GroupCalibratedSVC,
    NestedGroupTunedClassifier,
    align_proba_columns,
    build_classical_estimator,
    fit_with_optional_groups,
)
from src.models.hierarchical import (
    HierarchicalLeafClassifier,
    HierarchicalPrediction,
    RoutingMode,
    infer_genus_from_species,
)

__all__ = [
    "CORE_MODEL_FAMILIES",
    "MODEL_FAMILIES",
    "TUNED_MODEL_FAMILIES",
    "MAX_MODEL_ARTIFACT_BYTES",
    "MODEL_CARD_SCHEMA_VERSION",
    "EncodedXGBClassifier",
    "FeatureSubsetSelector",
    "GroupAwareSoftVotingClassifier",
    "GroupCalibratedSVC",
    "NestedGroupTunedClassifier",
    "HierarchicalLeafClassifier",
    "HierarchicalPrediction",
    "RoutingMode",
    "align_proba_columns",
    "build_classical_estimator",
    "collect_library_versions",
    "compute_bytes_sha256",
    "compute_train_oof_confidence_threshold",
    "fit_with_optional_groups",
    "infer_genus_from_species",
    "load_model_card",
    "load_verified_model",
    "save_verified_model_bundle",
    "validate_model_card",
]
