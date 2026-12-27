"""Classical flat baseline and two-stage hierarchical leaf classification models."""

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
    "fit_with_optional_groups",
    "infer_genus_from_species",
]
