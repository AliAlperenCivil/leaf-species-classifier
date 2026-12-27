"""Classical machine learning estimators and leak-free pipelines (ADR-04, ADR-08).

Strictly classical ML (scikit-learn, XGBoost, LightGBM — zero deep learning):
  - FeatureSubsetSelector: column-preset selector operating on the canonical 112-dim vector.
  - GroupCalibratedSVC: leaf_id-grouped Platt calibration around RBF-SVC (sklearn 1.10 compliant).
  - EncodedXGBClassifier: string-label + balanced-weight wrapper around XGBClassifier.
  - GroupAwareSoftVotingClassifier: multi-paradigm classical soft-voting ensemble.
  - NestedGroupTunedClassifier: strictly inner-fold leaf_id-grouped hyperparameter search.
"""

from __future__ import annotations

import inspect
from typing import Any, Iterable

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from src.config import RANDOM_STATE
from src.features.extractors import N_FEATURES, select_feature_indices

CORE_MODEL_FAMILIES: tuple[str, ...] = (
    "logreg",
    "lda",
    "svm_rbf",
    "random_forest",
    "extra_trees",
    "lightgbm",
    "xgboost",
    "soft_vote_classical",
)

TUNED_MODEL_FAMILIES: tuple[str, ...] = (
    "logreg_tuned",
    "svm_rbf_tuned",
)

MODEL_FAMILIES: tuple[str, ...] = CORE_MODEL_FAMILIES + TUNED_MODEL_FAMILIES


def fit_with_optional_groups(
    estimator: BaseEstimator,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray | None = None,
) -> BaseEstimator:
    """Fit an estimator or Pipeline while forwarding ``groups`` only when supported."""
    if groups is None:
        return estimator.fit(X, y)

    if isinstance(estimator, Pipeline):
        last_name, last_step = estimator.steps[-1]
        sig = inspect.signature(last_step.fit)
        if "groups" in sig.parameters:
            return estimator.fit(X, y, **{f"{last_name}__groups": groups})
        return estimator.fit(X, y)

    sig = inspect.signature(estimator.fit)
    if "groups" in sig.parameters:
        return estimator.fit(X, y, groups=groups)
    return estimator.fit(X, y)


def align_proba_columns(
    proba: np.ndarray,
    est_classes: np.ndarray,
    target_classes: np.ndarray,
) -> np.ndarray:
    """Align probability matrix columns from ``est_classes`` to ``target_classes``."""
    proba_f64 = np.asarray(proba, dtype=np.float64)
    if len(est_classes) == len(target_classes) and np.array_equal(est_classes, target_classes):
        return proba_f64
    aligned = np.zeros((proba_f64.shape[0], len(target_classes)), dtype=np.float64)
    class_to_idx = {c: i for i, c in enumerate(target_classes)}
    for src_j, c in enumerate(est_classes):
        if c in class_to_idx:
            aligned[:, class_to_idx[c]] = proba_f64[:, src_j]
    return aligned


def _normalize_proba_rows(proba: np.ndarray) -> np.ndarray:
    """Ensure finite non-negative probability rows summing strictly to 1.0."""
    out = np.clip(np.asarray(proba, dtype=np.float64), 0.0, 1.0)
    row_sums = out.sum(axis=1, keepdims=True)
    zero_rows = row_sums[:, 0] <= 0.0
    if np.any(zero_rows):
        out[zero_rows] = 1.0 / float(out.shape[1])
        row_sums = out.sum(axis=1, keepdims=True)
    return out / row_sums


def _build_safe_inner_splits(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray | None,
    n_splits: int,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create stratified group-disjoint inner splits with guaranteed full class coverage."""
    classes, counts = np.unique(y, return_counts=True)
    min_class_count = int(counts.min())

    if groups is not None:
        g_arr = np.asarray(groups)
        min_groups_per_class = min(
            int(len(np.unique(g_arr[y == c]))) for c in classes
        )
        eff_splits = min(int(n_splits), min_groups_per_class)
        if eff_splits >= 2:
            splitter = StratifiedGroupKFold(
                n_splits=eff_splits, shuffle=True, random_state=seed
            )
            splits = list(splitter.split(X, y, g_arr))
            if all(len(np.unique(y[tr])) == len(classes) for tr, _ in splits):
                return splits

    eff_strat = min(int(n_splits), min_class_count)
    if eff_strat < 2:
        raise ValueError(
            f"Cannot form >=2 stratified inner splits: minimum class count is {min_class_count}."
        )
    fallback = StratifiedKFold(n_splits=eff_strat, shuffle=True, random_state=seed)
    return list(fallback.split(X, y))


class FeatureSubsetSelector(BaseEstimator, TransformerMixin):
    """Select an ablation preset or explicit group tuple from the 112-dim feature vector."""

    def __init__(self, preset_or_groups: str | tuple[str, ...] = "all_features") -> None:
        self.preset_or_groups = preset_or_groups

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "FeatureSubsetSelector":
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim != 2:
            raise ValueError(f"Expected 2D feature matrix, got shape {X_arr.shape}")
        if X_arr.shape[1] != N_FEATURES:
            raise ValueError(
                f"Expected {N_FEATURES} input features, got {X_arr.shape[1]}."
            )
        if not np.all(np.isfinite(X_arr)):
            raise ValueError("Feature matrix contains NaN or Inf values.")

        self.indices_ = select_feature_indices(self.preset_or_groups)
        self.n_features_in_ = int(X_arr.shape[1])
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim != 2 or X_arr.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected shape (N, {self.n_features_in_}), got {X_arr.shape}."
            )
        if not np.all(np.isfinite(X_arr)):
            raise ValueError("Feature matrix contains NaN or Inf values.")
        return np.ascontiguousarray(X_arr[:, self.indices_], dtype=np.float64)


class GroupCalibratedSVC(BaseEstimator, ClassifierMixin):
    """SVC with leaf_id/group-disjoint Platt sigmoid probability calibration.

    Avoids deprecated ``SVC(probability=True)`` in scikit-learn 1.10 and prevents
    multi-shot physical leaf leakage between SVC fitting and sigmoid calibration.
    """

    def __init__(
        self,
        C: float = 4.0,
        kernel: str = "rbf",
        gamma: str | float = "scale",
        class_weight: str | dict[Any, float] | None = "balanced",
        method: str = "sigmoid",
        n_splits: int = 3,
        random_state: int = RANDOM_STATE,
    ) -> None:
        self.C = C
        self.kernel = kernel
        self.gamma = gamma
        self.class_weight = class_weight
        self.method = method
        self.n_splits = n_splits
        self.random_state = random_state

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        groups: np.ndarray | None = None,
    ) -> "GroupCalibratedSVC":
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y)
        splits = _build_safe_inner_splits(
            X_arr, y_arr, groups, n_splits=self.n_splits, seed=self.random_state
        )
        base_svc = SVC(
            C=self.C,
            kernel=self.kernel,
            gamma=self.gamma,
            class_weight=self.class_weight,
            random_state=self.random_state,
        )
        self.calibrator_ = CalibratedClassifierCV(
            estimator=base_svc,
            method=self.method,
            cv=splits,
        )
        self.calibrator_.fit(X_arr, y_arr)
        self.classes_ = np.asarray(self.calibrator_.classes_)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        return _normalize_proba_rows(self.calibrator_.predict_proba(X_arr))

    def predict(self, X: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]


class EncodedXGBClassifier(BaseEstimator, ClassifierMixin):
    """Scikit-learn compatible XGBClassifier handling string labels and balanced weights."""

    def __init__(
        self,
        n_estimators: int = 250,
        max_depth: int = 4,
        learning_rate: float = 0.05,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        reg_alpha: float = 0.0,
        reg_lambda: float = 1.0,
        min_child_weight: float = 1.0,
        class_weight: str | None = "balanced",
        n_jobs: int = -1,
        random_state: int = RANDOM_STATE,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.min_child_weight = min_child_weight
        self.class_weight = class_weight
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray) -> "EncodedXGBClassifier":
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y)
        self.label_encoder_ = LabelEncoder()
        y_enc = self.label_encoder_.fit_transform(y_arr)
        self.classes_ = np.asarray(self.label_encoder_.classes_)
        n_classes = int(len(self.classes_))

        if n_classes < 2:
            raise ValueError("EncodedXGBClassifier requires at least 2 distinct classes.")

        xgb_params: dict[str, Any] = {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "learning_rate": self.learning_rate,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "reg_alpha": self.reg_alpha,
            "reg_lambda": self.reg_lambda,
            "min_child_weight": self.min_child_weight,
            "tree_method": "hist",
            "n_jobs": self.n_jobs,
            "random_state": self.random_state,
            "verbosity": 0,
        }
        if n_classes == 2:
            xgb_params["objective"] = "binary:logistic"
            xgb_params["eval_metric"] = "logloss"
        else:
            xgb_params["objective"] = "multi:softprob"
            xgb_params["eval_metric"] = "mlogloss"
            xgb_params["num_class"] = n_classes

        self.model_ = XGBClassifier(**xgb_params)
        if self.class_weight == "balanced":
            sw = compute_sample_weight("balanced", y_enc)
            self.model_.fit(X_arr, y_enc, sample_weight=sw)
        else:
            self.model_.fit(X_arr, y_enc)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        proba = np.asarray(self.model_.predict_proba(X_arr), dtype=np.float64)
        if proba.ndim == 1:
            proba = np.column_stack([1.0 - proba, proba])
        return _normalize_proba_rows(proba)

    def predict(self, X: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]


class GroupAwareSoftVotingClassifier(BaseEstimator, ClassifierMixin):
    """Probability-averaging ensemble forwarding ``groups`` to group-aware members."""

    def __init__(
        self,
        estimators: list[tuple[str, BaseEstimator]],
        weights: tuple[float, ...] | None = None,
    ) -> None:
        self.estimators = estimators
        self.weights = weights

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        groups: np.ndarray | None = None,
    ) -> "GroupAwareSoftVotingClassifier":
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y)
        self.classes_ = np.sort(np.unique(y_arr))
        self.fitted_estimators_: list[tuple[str, BaseEstimator]] = []

        for name, est in self.estimators:
            est_clone = clone(est)
            fit_with_optional_groups(est_clone, X_arr, y_arr, groups=groups)
            self.fitted_estimators_.append((name, est_clone))

        if self.weights is None:
            w = np.ones(len(self.fitted_estimators_), dtype=np.float64)
        else:
            w = np.asarray(self.weights, dtype=np.float64)
            if len(w) != len(self.fitted_estimators_) or np.any(w < 0.0) or float(w.sum()) <= 0.0:
                raise ValueError(f"Invalid ensemble weights: {self.weights!r}")
        self.norm_weights_ = w / float(w.sum())
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        accum = np.zeros((X_arr.shape[0], len(self.classes_)), dtype=np.float64)
        for weight, (_, est) in zip(self.norm_weights_, self.fitted_estimators_):
            sub_proba = align_proba_columns(
                est.predict_proba(X_arr), np.asarray(est.classes_), self.classes_
            )
            accum += float(weight) * sub_proba
        return _normalize_proba_rows(accum)

    def predict(self, X: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]


class NestedGroupTunedClassifier(BaseEstimator, ClassifierMixin):
    """Leak-free inner leaf_id-grouped CV hyperparameter tuner for linear/kernel models.

    Runs strictly inside the outer training fold (never touching outer validation
    or locked test partitions) and selects hyperparameters by inner Macro-F1.
    """

    def __init__(
        self,
        base_family: str = "svm_rbf",
        n_inner_splits: int = 3,
        random_state: int = RANDOM_STATE,
    ) -> None:
        self.base_family = base_family
        self.n_inner_splits = n_inner_splits
        self.random_state = random_state

    def _candidate_grid(self) -> list[dict[str, Any]]:
        if self.base_family == "logreg":
            return [
                {"alpha": a}
                for a in (0.05, 0.15, 0.35, 0.75, 1.5, 3.0)
            ]
        if self.base_family == "svm_rbf":
            return [
                {"C": c, "gamma": g}
                for c in (1.5, 3.0, 6.0, 12.0)
                for g in ("scale", 0.008, 0.015)
            ]
        raise ValueError(f"Unsupported base_family for inner tuning: {self.base_family!r}")

    def _fit_fast_inner_candidate(
        self,
        params: dict[str, Any],
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        X_va: np.ndarray,
    ) -> np.ndarray:
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_va_s = scaler.transform(X_va)
        if self.base_family == "logreg":
            clf = LogisticRegression(
                alpha=float(params["alpha"]),
                max_iter=2000,
                class_weight="balanced",
                random_state=self.random_state,
            )
        else:
            # Score uncalibrated SVC during inner grid selection; Platt-calibrate winner once.
            clf = SVC(
                C=float(params["C"]),
                kernel="rbf",
                gamma=params["gamma"],
                class_weight="balanced",
                random_state=self.random_state,
            )
        clf.fit(X_tr_s, y_tr)
        return clf.predict(X_va_s)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        groups: np.ndarray | None = None,
    ) -> "NestedGroupTunedClassifier":
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y)
        splits = _build_safe_inner_splits(
            X_arr, y_arr, groups, n_splits=self.n_inner_splits, seed=self.random_state
        )

        best_score = -1.0
        best_params: dict[str, Any] = {}
        for params in self._candidate_grid():
            fold_f1s: list[float] = []
            for tr_i, va_i in splits:
                y_pred = self._fit_fast_inner_candidate(
                    params, X_arr[tr_i], y_arr[tr_i], X_arr[va_i]
                )
                fold_f1s.append(
                    float(f1_score(y_arr[va_i], y_pred, average="macro", zero_division=0))
                )
            mean_f1 = float(np.mean(fold_f1s))
            if mean_f1 > best_score:
                best_score = mean_f1
                best_params = dict(params)

        self.best_params_ = best_params
        self.best_inner_score_ = best_score

        if self.base_family == "logreg":
            winner: BaseEstimator = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        LogisticRegression(
                            alpha=float(best_params["alpha"]),
                            max_iter=2000,
                            class_weight="balanced",
                            random_state=self.random_state,
                        ),
                    ),
                ]
            )
        else:
            winner = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        GroupCalibratedSVC(
                            C=float(best_params["C"]),
                            kernel="rbf",
                            gamma=best_params["gamma"],
                            class_weight="balanced",
                            n_splits=self.n_inner_splits,
                            random_state=self.random_state,
                        ),
                    ),
                ]
            )

        self.best_estimator_ = fit_with_optional_groups(winner, X_arr, y_arr, groups=groups)
        self.classes_ = np.asarray(self.best_estimator_.classes_)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return _normalize_proba_rows(self.best_estimator_.predict_proba(X))

    def predict(self, X: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]


def build_classical_estimator(
    family: str,
    feature_preset: str | tuple[str, ...] = "all_features",
    seed: int = RANDOM_STATE,
    n_jobs: int = -1,
) -> Pipeline:
    """Build a leak-free fold-scoped Pipeline for a registered classical ML family."""
    if family not in MODEL_FAMILIES:
        raise ValueError(
            f"Unknown classical model family: {family!r}. Expected one of {MODEL_FAMILIES}."
        )

    selector = ("select", FeatureSubsetSelector(feature_preset))

    if family == "logreg":
        return Pipeline(
            [
                selector,
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        alpha=0.5,
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=seed,
                    ),
                ),
            ]
        )

    if family == "lda":
        return Pipeline(
            [
                selector,
                ("scaler", StandardScaler()),
                ("clf", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
            ]
        )

    if family == "svm_rbf":
        return Pipeline(
            [
                selector,
                ("scaler", StandardScaler()),
                (
                    "clf",
                    GroupCalibratedSVC(
                        C=4.0,
                        kernel="rbf",
                        gamma="scale",
                        class_weight="balanced",
                        method="sigmoid",
                        n_splits=3,
                        random_state=seed,
                    ),
                ),
            ]
        )

    if family == "random_forest":
        return Pipeline(
            [
                selector,
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_features="sqrt",
                        class_weight="balanced_subsample",
                        n_jobs=n_jobs,
                        random_state=seed,
                    ),
                ),
            ]
        )

    if family == "extra_trees":
        return Pipeline(
            [
                selector,
                (
                    "clf",
                    ExtraTreesClassifier(
                        n_estimators=300,
                        max_features="sqrt",
                        class_weight="balanced",
                        n_jobs=n_jobs,
                        random_state=seed,
                    ),
                ),
            ]
        )

    if family == "lightgbm":
        return Pipeline(
            [
                selector,
                (
                    "clf",
                    LGBMClassifier(
                        n_estimators=250,
                        num_leaves=15,
                        learning_rate=0.05,
                        min_child_samples=10,
                        subsample=0.8,
                        subsample_freq=1,
                        colsample_bytree=0.8,
                        reg_lambda=1.0,
                        class_weight="balanced",
                        n_jobs=n_jobs,
                        random_state=seed,
                        verbosity=-1,
                    ),
                ),
            ]
        )

    if family == "xgboost":
        return Pipeline(
            [
                selector,
                (
                    "clf",
                    EncodedXGBClassifier(
                        n_estimators=250,
                        max_depth=4,
                        learning_rate=0.05,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        reg_lambda=1.0,
                        class_weight="balanced",
                        n_jobs=n_jobs,
                        random_state=seed,
                    ),
                ),
            ]
        )

    if family == "soft_vote_classical":
        members: list[tuple[str, BaseEstimator]] = [
            (
                "logreg",
                Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        (
                            "clf",
                            LogisticRegression(
                                alpha=0.5,
                                max_iter=2000,
                                class_weight="balanced",
                                random_state=seed,
                            ),
                        ),
                    ]
                ),
            ),
            (
                "lda",
                Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        ("clf", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
                    ]
                ),
            ),
            (
                "svm_rbf",
                Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        (
                            "clf",
                            GroupCalibratedSVC(
                                C=4.0,
                                kernel="rbf",
                                gamma="scale",
                                class_weight="balanced",
                                method="sigmoid",
                                n_splits=3,
                                random_state=seed,
                            ),
                        ),
                    ]
                ),
            ),
            (
                "lightgbm",
                LGBMClassifier(
                    n_estimators=250,
                    num_leaves=15,
                    learning_rate=0.05,
                    min_child_samples=10,
                    subsample=0.8,
                    subsample_freq=1,
                    colsample_bytree=0.8,
                    reg_lambda=1.0,
                    class_weight="balanced",
                    n_jobs=n_jobs,
                    random_state=seed,
                    verbosity=-1,
                ),
            ),
        ]
        return Pipeline(
            [
                selector,
                ("clf", GroupAwareSoftVotingClassifier(estimators=members)),
            ]
        )

    if family == "logreg_tuned":
        return Pipeline(
            [
                selector,
                (
                    "clf",
                    NestedGroupTunedClassifier(
                        base_family="logreg", n_inner_splits=3, random_state=seed
                    ),
                ),
            ]
        )

    if family == "svm_rbf_tuned":
        return Pipeline(
            [
                selector,
                (
                    "clf",
                    NestedGroupTunedClassifier(
                        base_family="svm_rbf", n_inner_splits=3, random_state=seed
                    ),
                ),
            ]
        )

    raise AssertionError(f"Unhandled family: {family!r}")
