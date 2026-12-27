"""Two-stage hierarchical leaf classifier (Stage-1 Genus -> Stage-2 Genus Specialists).

Implements ADR-04:
  - Stage 1 predicts P(genus | x) over the active plant genera (5 genera).
  - Stage 2 dispatches to independent genus-specific specialist pipelines fitted
    strictly on each genus's local training leaves, predicting P(species | genus, x).
  - Supports BOTH exact probabilistic soft routing:
        P_soft(s | x) = P(g(s) | x) * P(s | g(s), x)
    and hard argmax routing:
        g_hat = argmax_g P(g | x),  P_hard(s | x) = P(s | g_hat, x) if s in S_{g_hat} else 0
    plus Stage-2 Oracle evaluation (given true genus g*).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone

from src.models.estimators import (
    _normalize_proba_rows,
    align_proba_columns,
    fit_with_optional_groups,
)

RoutingMode = Literal["soft", "hard"]


def infer_genus_from_species(y_species: np.ndarray) -> np.ndarray:
    """Deterministically extract genus prefix from binomial species names."""
    genera = []
    for sp in y_species:
        parts = str(sp).strip().split()
        if not parts:
            raise ValueError(f"Invalid empty species name: {sp!r}")
        genera.append(parts[0])
    return np.asarray(genera, dtype=object)


@dataclass(frozen=True)
class HierarchicalPrediction:
    """Structured Stage-1 + Stage-2 inference output shared by CV, CLI, and Streamlit."""

    species_proba: np.ndarray
    species_pred: np.ndarray
    genus_proba: np.ndarray
    genus_pred: np.ndarray
    stage2_predicted_genus_proba: list[dict[str, float]]
    classes: np.ndarray
    genera: np.ndarray
    routing: RoutingMode


class HierarchicalLeafClassifier(BaseEstimator, ClassifierMixin):
    """Two-stage hierarchical classical classifier with soft/hard routing & oracle API."""

    def __init__(
        self,
        stage1_estimator: BaseEstimator,
        stage2_estimator: BaseEstimator | dict[str, BaseEstimator],
        routing: RoutingMode = "soft",
    ) -> None:
        self.stage1_estimator = stage1_estimator
        self.stage2_estimator = stage2_estimator
        self.routing = routing

    def _validate_routing(self, routing: RoutingMode | None) -> RoutingMode:
        mode = self.routing if routing is None else routing
        if mode not in ("soft", "hard"):
            raise ValueError(f"Unsupported routing mode: {mode!r}. Expected 'soft' or 'hard'.")
        return mode

    def _clone_stage2_for_genus(self, genus: str) -> BaseEstimator:
        if isinstance(self.stage2_estimator, dict):
            if genus not in self.stage2_estimator:
                raise KeyError(
                    f"Heterogeneous stage2_estimator dict missing specialist for genus {genus!r}."
                )
            return clone(self.stage2_estimator[genus])
        return clone(self.stage2_estimator)

    def fit(
        self,
        X: np.ndarray,
        y_species: np.ndarray,
        y_genus: np.ndarray | None = None,
        groups: np.ndarray | None = None,
    ) -> "HierarchicalLeafClassifier":
        self._validate_routing(self.routing)
        X_arr = np.asarray(X, dtype=np.float64)
        y_sp = np.asarray(y_species, dtype=object)
        if X_arr.ndim != 2 or len(y_sp) != X_arr.shape[0]:
            raise ValueError(
                f"X and y_species shape mismatch: X={X_arr.shape}, len(y_species)={len(y_sp)}"
            )

        y_gen = infer_genus_from_species(y_sp) if y_genus is None else np.asarray(y_genus, dtype=object)
        if len(y_gen) != len(y_sp):
            raise ValueError("y_genus length must match y_species length.")

        # Validate strict tree taxonomy: every species belongs to exactly one genus.
        species_to_genus: dict[str, str] = {}
        for sp, gen in zip(y_sp.tolist(), y_gen.tolist()):
            sp_s, gen_s = str(sp), str(gen)
            if sp_s in species_to_genus and species_to_genus[sp_s] != gen_s:
                raise ValueError(
                    f"Taxonomy violation: species {sp_s!r} mapped to both "
                    f"{species_to_genus[sp_s]!r} and {gen_s!r}."
                )
            species_to_genus[sp_s] = gen_s

        self.species_to_genus_ = species_to_genus
        self.classes_ = np.sort(np.unique(y_sp))
        self.genera_ = np.sort(np.unique(y_gen))
        self.genus_to_species_indices_: dict[str, np.ndarray] = {}
        self.genus_to_species_: dict[str, np.ndarray] = {}

        for gen in self.genera_.tolist():
            gen_s = str(gen)
            idx = np.asarray(
                [i for i, sp in enumerate(self.classes_.tolist()) if species_to_genus[str(sp)] == gen_s],
                dtype=np.int64,
            )
            self.genus_to_species_indices_[gen_s] = idx
            self.genus_to_species_[gen_s] = self.classes_[idx]

        # Stage 1: fit 5-class genus classifier on all training samples.
        self.genus_estimator_ = clone(self.stage1_estimator)
        fit_with_optional_groups(self.genus_estimator_, X_arr, y_gen, groups=groups)

        # Stage 2: fit independent per-genus specialist pipelines strictly on each genus's rows.
        self.species_estimators_: dict[str, BaseEstimator | None] = {}
        for gen in self.genera_.tolist():
            gen_s = str(gen)
            mask_g = y_gen == gen_s
            sp_in_g = np.unique(y_sp[mask_g])
            if len(sp_in_g) == 1:
                # Single-species genus degenerate guard (not triggered in 5-genus/33-species dataset).
                self.species_estimators_[gen_s] = None
                continue
            est_g = self._clone_stage2_for_genus(gen_s)
            g_groups = None if groups is None else np.asarray(groups)[mask_g]
            fit_with_optional_groups(est_g, X_arr[mask_g], y_sp[mask_g], groups=g_groups)
            self.species_estimators_[gen_s] = est_g

        return self

    def predict_genus_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict aligned Stage-1 genus probabilities of shape (N, n_genera)."""
        X_arr = np.asarray(X, dtype=np.float64)
        raw = self.genus_estimator_.predict_proba(X_arr)
        aligned = align_proba_columns(
            raw, np.asarray(self.genus_estimator_.classes_, dtype=object), self.genera_
        )
        return _normalize_proba_rows(aligned)

    def predict_genus(self, X: np.ndarray) -> np.ndarray:
        """Predict top-1 Stage-1 genus labels."""
        p_gen = self.predict_genus_proba(X)
        return self.genera_[np.argmax(p_gen, axis=1)]

    def _predict_specialist_proba(self, genus: str, X_sub: np.ndarray) -> np.ndarray:
        """Predict P(species | genus, x) aligned strictly to ``self.genus_to_species_[genus]``."""
        est_g = self.species_estimators_[genus]
        target_sp = self.genus_to_species_[genus]
        if est_g is None:
            return np.ones((X_sub.shape[0], 1), dtype=np.float64)
        raw = est_g.predict_proba(X_sub)
        aligned = align_proba_columns(
            raw, np.asarray(est_g.classes_, dtype=object), target_sp
        )
        return _normalize_proba_rows(aligned)

    def predict_oracle_species_proba(
        self,
        X: np.ndarray,
        y_genus_true: np.ndarray,
    ) -> np.ndarray:
        """Evaluate Stage-2 specialists when the ground-truth genus is provided (ADR-04 Metric #2)."""
        X_arr = np.asarray(X, dtype=np.float64)
        y_gen = np.asarray(y_genus_true, dtype=object)
        if len(y_gen) != X_arr.shape[0]:
            raise ValueError("y_genus_true length must match X rows.")

        out = np.zeros((X_arr.shape[0], len(self.classes_)), dtype=np.float64)
        for gen in self.genera_.tolist():
            gen_s = str(gen)
            rows = np.flatnonzero(y_gen == gen_s)
            if rows.size == 0:
                continue
            sp_idx = self.genus_to_species_indices_[gen_s]
            out[np.ix_(rows, sp_idx)] = self._predict_specialist_proba(gen_s, X_arr[rows])
        return _normalize_proba_rows(out)

    def predict_proba(
        self,
        X: np.ndarray,
        routing: RoutingMode | None = None,
    ) -> np.ndarray:
        """Predict full species probability matrix under soft or hard hierarchical routing."""
        mode = self._validate_routing(routing)
        X_arr = np.asarray(X, dtype=np.float64)
        p_genus = self.predict_genus_proba(X_arr)
        out = np.zeros((X_arr.shape[0], len(self.classes_)), dtype=np.float64)

        if mode == "soft":
            for g_idx, gen in enumerate(self.genera_.tolist()):
                gen_s = str(gen)
                sp_idx = self.genus_to_species_indices_[gen_s]
                p_cond = self._predict_specialist_proba(gen_s, X_arr)
                out[:, sp_idx] = p_genus[:, g_idx : g_idx + 1] * p_cond
            return _normalize_proba_rows(out)

        # mode == "hard": commit strictly to argmax Stage-1 genus; zero outside predicted genus.
        pred_g_indices = np.argmax(p_genus, axis=1)
        for g_idx, gen in enumerate(self.genera_.tolist()):
            gen_s = str(gen)
            rows = np.flatnonzero(pred_g_indices == g_idx)
            if rows.size == 0:
                continue
            sp_idx = self.genus_to_species_indices_[gen_s]
            out[np.ix_(rows, sp_idx)] = self._predict_specialist_proba(gen_s, X_arr[rows])
        return _normalize_proba_rows(out)

    def predict(
        self,
        X: np.ndarray,
        routing: RoutingMode | None = None,
    ) -> np.ndarray:
        """Predict top-1 end-to-end species labels."""
        proba = self.predict_proba(X, routing=routing)
        return self.classes_[np.argmax(proba, axis=1)]

    def predict_hierarchy(
        self,
        X: np.ndarray,
        routing: RoutingMode | None = None,
    ) -> HierarchicalPrediction:
        """Return full Stage-1 genus + Stage-2 specialist + end-to-end predictions."""
        mode = self._validate_routing(routing)
        X_arr = np.asarray(X, dtype=np.float64)
        genus_proba = self.predict_genus_proba(X_arr)
        pred_g_indices = np.argmax(genus_proba, axis=1)
        genus_pred = self.genera_[pred_g_indices]
        species_proba = self.predict_proba(X_arr, routing=mode)
        species_pred = self.classes_[np.argmax(species_proba, axis=1)]

        # Collect Stage-2 conditional species probabilities inside each sample's predicted genus.
        stage2_cond: list[dict[str, float]] = [{} for _ in range(X_arr.shape[0])]
        for g_idx, gen in enumerate(self.genera_.tolist()):
            gen_s = str(gen)
            rows = np.flatnonzero(pred_g_indices == g_idx)
            if rows.size == 0:
                continue
            sp_names = [str(s) for s in self.genus_to_species_[gen_s].tolist()]
            p_cond = self._predict_specialist_proba(gen_s, X_arr[rows])
            for local_i, row_i in enumerate(rows.tolist()):
                stage2_cond[row_i] = {
                    sp_names[j]: float(p_cond[local_i, j]) for j in range(len(sp_names))
                }

        return HierarchicalPrediction(
            species_proba=species_proba,
            species_pred=species_pred,
            genus_proba=genus_proba,
            genus_pred=genus_pred,
            stage2_predicted_genus_proba=stage2_cond,
            classes=self.classes_.copy(),
            genera=self.genera_.copy(),
            routing=mode,
        )
