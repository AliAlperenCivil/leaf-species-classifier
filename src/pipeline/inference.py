"""Unified inference engine shared identically by CLI (scripts/predict.py) and Streamlit (app/demo_app.py).

Enforces ADR-03 & ADR-05 zero training-serving skew:
  - Uses the exact ``decode_bgr_image`` -> ``segment_leaf`` -> ``extract_features_from_segmentation``
    pipeline used during training feature cache creation.
  - Loads local ``.joblib`` artifacts exclusively through ``load_verified_model`` (zero-TOCTOU
    pre-load SHA-256 verification and ``models/`` path confinement).
  - Applies the train-OOF-derived low-confidence warning threshold ``tau_warn`` from
    ``models/model_card.json`` and guards against blank/non-leaf inputs.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.config import MODEL_CARD_PATH, MODELS_DIR
from src.features.extractors import (
    FEATURE_NAMES,
    FeatureConfig,
    decode_bgr_image,
    extract_features_from_segmentation,
)
from src.features.segmentation import SegmentationConfig, SegmentationResult, segment_leaf
from src.models import (
    HierarchicalLeafClassifier,
    RoutingMode,
    align_proba_columns,
    load_verified_model,
)

MIN_VALID_BLADE_RATIO: float = 0.005
_FEAT_IDX: dict[str, int] = {name: idx for idx, name in enumerate(FEATURE_NAMES)}


@dataclass(frozen=True)
class RankedPrediction:
    """Single ranked genus or species probability entry."""

    rank: int
    label: str
    probability: float
    genus: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "rank": int(self.rank),
            "label": str(self.label),
            "probability": float(self.probability),
        }
        if self.genus is not None:
            out["genus"] = str(self.genus)
        return out


@dataclass(frozen=True)
class SingleLeafPrediction:
    """Complete structured output from LeafInferenceEngine.predict_image()."""

    artifact_key: str
    architecture: str
    model_family: str
    feature_preset: str
    n_features: int
    routing: str | None
    artifact_sha256: str
    image_height: int
    image_width: int
    is_backlit: bool
    blade_ratio: float
    foreground_ratio: float
    chart_suppressed_ratio: float
    is_valid_leaf_mask: bool
    top1_species: str
    top1_probability: float
    top1_genus: str
    top1_genus_probability: float
    tau_warn: float
    low_confidence_warning: bool
    warning_reasons: tuple[str, ...]
    top_k_species: tuple[RankedPrediction, ...]
    genus_ranking: tuple[RankedPrediction, ...]
    specialist_ranking: tuple[RankedPrediction, ...]
    morphological_summary: dict[str, float]
    timings_ms: dict[str, float]
    feature_vector: np.ndarray
    species_proba: np.ndarray
    visuals_rgb: dict[str, np.ndarray] | None = None

    def to_dict(self, *, include_features: bool = False) -> dict[str, Any]:
        """Serialize prediction to a clean JSON-safe dictionary (no host paths or raw images)."""
        payload: dict[str, Any] = {
            "model": {
                "artifact_key": self.artifact_key,
                "architecture": self.architecture,
                "model_family": self.model_family,
                "feature_preset": self.feature_preset,
                "n_features": int(self.n_features),
                "routing": self.routing,
                "artifact_sha256_prefix": self.artifact_sha256[:16],
            },
            "segmentation": {
                "image_height": int(self.image_height),
                "image_width": int(self.image_width),
                "lighting_mode": "backlit" if self.is_backlit else "frontlit",
                "blade_ratio": round(float(self.blade_ratio), 6),
                "foreground_ratio": round(float(self.foreground_ratio), 6),
                "chart_suppressed_ratio": round(float(self.chart_suppressed_ratio), 6),
                "is_valid_leaf_mask": bool(self.is_valid_leaf_mask),
            },
            "prediction": {
                "top1_species": self.top1_species,
                "top1_probability": round(float(self.top1_probability), 6),
                "top1_genus": self.top1_genus,
                "top1_genus_probability": round(float(self.top1_genus_probability), 6),
                "tau_warn": round(float(self.tau_warn), 4),
                "low_confidence_warning": bool(self.low_confidence_warning),
                "warning_reasons": list(self.warning_reasons),
                "top_k_species": [item.to_dict() for item in self.top_k_species],
                "stage1_genus_ranking": [item.to_dict() for item in self.genus_ranking],
                "stage2_specialist_ranking": [item.to_dict() for item in self.specialist_ranking],
            },
            "morphological_summary": {
                k: round(float(v), 6) for k, v in self.morphological_summary.items()
            },
            "timings_ms": {k: round(float(v), 3) for k, v in self.timings_ms.items()},
        }
        if include_features:
            payload["feature_vector"] = [float(x) for x in self.feature_vector.tolist()]
        return payload


def render_segmentation_visuals(
    image_bgr: np.ndarray,
    seg: SegmentationResult,
) -> dict[str, np.ndarray]:
    """Render RGB visual explainability panels showing OpenCV masks and chart suppression."""
    original_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    overlay_rgb = original_rgb.copy()

    # 1. Translucent red tint over suppressed right/bottom KODAK calibration chart.
    chart_fg = seg.chart_mask > 0
    if np.any(chart_fg):
        red = np.array([230.0, 57.0, 70.0], dtype=np.float32)
        overlay_rgb[chart_fg] = np.clip(
            0.52 * overlay_rgb[chart_fg].astype(np.float32) + 0.48 * red, 0.0, 255.0
        ).astype(np.uint8)

    # 2. Translucent cyan tint over detached petiole (full_leaf_mask \ blade_mask).
    petiole_fg = (seg.full_leaf_mask > 0) & (seg.blade_mask == 0)
    if np.any(petiole_fg):
        cyan = np.array([0.0, 180.0, 216.0], dtype=np.float32)
        overlay_rgb[petiole_fg] = np.clip(
            0.40 * overlay_rgb[petiole_fg].astype(np.float32) + 0.60 * cyan, 0.0, 255.0
        ).astype(np.uint8)

    # 3. Crisp emerald contour outlining blade_mask.
    blade_u8 = ((seg.blade_mask > 0).astype(np.uint8)) * 255
    contours, _ = cv2.findContours(blade_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if contours:
        thickness = max(2, int(round(min(original_rgb.shape[:2]) / 260.0)))
        cv2.drawContours(overlay_rgb, contours, -1, (22, 163, 74), thickness=thickness)

    # 4. Mask-isolated interior (exact pixel domain seen by the feature extractors).
    isolated_blade_rgb = original_rgb.copy()
    isolated_blade_rgb[seg.blade_mask == 0] = 0

    return {
        "original_rgb": original_rgb,
        "overlay_rgb": overlay_rgb,
        "isolated_blade_rgb": isolated_blade_rgb,
    }


def save_diagnostic_overlay_png(
    pred: SingleLeafPrediction,
    output_path: Path,
) -> Path:
    """Save a 3-panel PNG diagnostic figure (Original | OpenCV Mask & Chart | Isolated Blade)."""
    if pred.visuals_rgb is None:
        raise ValueError("SingleLeafPrediction was created with include_visuals=False.")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6))
    panels = [
        (pred.visuals_rgb["original_rgb"], "1. Input Image"),
        (
            pred.visuals_rgb["overlay_rgb"],
            f"2. OpenCV Mask (Green=Blade, Red=Chart {pred.chart_suppressed_ratio * 100:.1f}%)",
        ),
        (
            pred.visuals_rgb["isolated_blade_rgb"],
            f"3. Mask-Isolated Blade ({pred.blade_ratio * 100:.1f}% area, 0 bg px)",
        ),
    ]
    for ax, (img, title) in zip(axes, panels):
        ax.imshow(img)
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.axis("off")

    status = "LOW-CONF WARNING" if pred.low_confidence_warning else "HIGH CONFIDENCE"
    fig.suptitle(
        f"Top-1: {pred.top1_species} ({pred.top1_probability * 100:.1f}%) | "
        f"Stage-1 Genus: {pred.top1_genus} ({pred.top1_genus_probability * 100:.1f}%) | "
        f"{status} (τ*={pred.tau_warn:.3f})",
        fontsize=11.0,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


class LeafInferenceEngine:
    """SHA-256 verified classical leaf species inference engine."""

    def __init__(
        self,
        model: Any,
        artifact_key: str,
        artifact_entry: dict[str, Any],
        model_card: dict[str, Any],
        *,
        seg_config: SegmentationConfig | None = None,
        feat_config: FeatureConfig | None = None,
    ) -> None:
        self.model = model
        self.artifact_key = str(artifact_key)
        self.artifact_entry = dict(artifact_entry)
        self.model_card = dict(model_card)
        self.seg_config = seg_config
        self.feat_config = feat_config

        self.classes = np.asarray(model_card["classes"], dtype=object)
        self.genera = np.asarray(model_card["genera"], dtype=object)
        self.species_to_genus: dict[str, str] = {
            str(k): str(v) for k, v in model_card["species_to_genus"].items()
        }

        thresholds = model_card.get("confidence_thresholds", {})
        t_entry = thresholds.get(
            self.artifact_key,
            thresholds.get("primary_hierarchical", {}),
        )
        self.tau_warn: float = float(t_entry.get("tau_warn", 0.62))

    @classmethod
    def from_model_card(
        cls,
        artifact_key: str | None = None,
        *,
        model_card_path: Path = MODEL_CARD_PATH,
        models_dir: Path | None = None,
        seg_config: SegmentationConfig | None = None,
        feat_config: FeatureConfig | None = None,
    ) -> "LeafInferenceEngine":
        """Load a SHA-256-verified local model artifact referenced by models/model_card.json."""
        model, entry, card = load_verified_model(
            artifact_key=artifact_key,
            model_card_path=model_card_path,
            models_dir=models_dir,
        )
        resolved_key = card["default_artifact_key"] if artifact_key is None else str(artifact_key)
        return cls(
            model=model,
            artifact_key=resolved_key,
            artifact_entry=entry,
            model_card=card,
            seg_config=seg_config,
            feat_config=feat_config,
        )

    @property
    def is_hierarchical(self) -> bool:
        return isinstance(self.model, HierarchicalLeafClassifier)

    def predict_image(
        self,
        source: Path | str | bytes | bytearray | np.ndarray,
        *,
        top_k: int = 5,
        routing: RoutingMode | None = None,
        include_visuals: bool = False,
    ) -> SingleLeafPrediction:
        """Run end-to-end segmentation, 112-feature extraction, and classification."""
        k = int(top_k)
        if k < 1 or k > len(self.classes):
            raise ValueError(f"top_k must be in [1, {len(self.classes)}], got {k}.")

        t_total_0 = time.perf_counter()

        # 1. Identical decode + OpenCV segmentation.
        t0 = time.perf_counter()
        bgr = decode_bgr_image(source)
        seg = segment_leaf(bgr, config=self.seg_config)
        t_seg_ms = (time.perf_counter() - t0) * 1000.0

        # 2. Identical 112 mask-isolated classical feature extraction.
        t1 = time.perf_counter()
        vec = extract_features_from_segmentation(bgr, seg, config=self.feat_config)
        t_feat_ms = (time.perf_counter() - t1) * 1000.0

        # 3. Model inference (Hierarchical 2-Stage or Matched Flat 33-Class).
        t2 = time.perf_counter()
        X_one = vec[None, :]
        if isinstance(self.model, HierarchicalLeafClassifier):
            eff_routing: str | None = self.model.routing if routing is None else routing
            hp = self.model.predict_hierarchy(X_one, routing=eff_routing)
            sp_proba = align_proba_columns(hp.species_proba, hp.classes, self.classes)[0]
            gen_proba = align_proba_columns(hp.genus_proba, hp.genera, self.genera)[0]
            s2_dict = hp.stage2_predicted_genus_proba[0]
            s2_sorted = sorted(s2_dict.items(), key=lambda kv: (-kv[1], kv[0]))
            specialist_ranking = tuple(
                RankedPrediction(
                    rank=i + 1,
                    label=str(sp_name),
                    probability=float(prob),
                    genus=self.species_to_genus[str(sp_name)],
                )
                for i, (sp_name, prob) in enumerate(s2_sorted)
            )
        else:
            eff_routing = None
            raw_sp = self.model.predict_proba(X_one)
            sp_proba = align_proba_columns(
                raw_sp, np.asarray(self.model.classes_, dtype=object), self.classes
            )[0]
            # Derive marginalized genus distribution for unified UI/CLI display.
            gen_proba = np.zeros(len(self.genera), dtype=np.float64)
            gen_to_i = {str(g): idx for idx, g in enumerate(self.genera.tolist())}
            for s_idx, sp_name in enumerate(self.classes.tolist()):
                gen_proba[gen_to_i[self.species_to_genus[str(sp_name)]]] += float(sp_proba[s_idx])
            top_g_name = str(self.genera[int(np.argmax(gen_proba))])
            g_sp_pairs = [
                (str(sp_name), float(sp_proba[s_idx]))
                for s_idx, sp_name in enumerate(self.classes.tolist())
                if self.species_to_genus[str(sp_name)] == top_g_name
            ]
            g_sum = sum(p for _, p in g_sp_pairs)
            g_sp_norm = sorted(
                [(sp, (p / g_sum) if g_sum > 0.0 else 0.0) for sp, p in g_sp_pairs],
                key=lambda kv: (-kv[1], kv[0]),
            )
            specialist_ranking = tuple(
                RankedPrediction(
                    rank=i + 1, label=sp_name, probability=prob, genus=top_g_name
                )
                for i, (sp_name, prob) in enumerate(g_sp_norm)
            )
        t_inf_ms = (time.perf_counter() - t2) * 1000.0
        t_total_ms = (time.perf_counter() - t_total_0) * 1000.0

        # Rank genera and Top-K species deterministically.
        gen_order = np.argsort(-gen_proba, kind="mergesort")
        genus_ranking = tuple(
            RankedPrediction(
                rank=i + 1,
                label=str(self.genera[int(g_i)]),
                probability=float(gen_proba[int(g_i)]),
            )
            for i, g_i in enumerate(gen_order.tolist())
        )

        sp_order = np.argsort(-sp_proba, kind="mergesort")
        top_k_species = tuple(
            RankedPrediction(
                rank=i + 1,
                label=str(self.classes[int(s_i)]),
                probability=float(sp_proba[int(s_i)]),
                genus=self.species_to_genus[str(self.classes[int(s_i)])],
            )
            for i, s_i in enumerate(sp_order[:k].tolist())
        )

        top1_sp = top_k_species[0].label
        top1_prob = top_k_species[0].probability
        top1_gen = genus_ranking[0].label
        top1_gen_prob = genus_ranking[0].probability

        is_valid_mask = bool(seg.blade_ratio >= MIN_VALID_BLADE_RATIO)
        warnings_list: list[str] = []
        if not is_valid_mask:
            warnings_list.append("tiny_or_empty_leaf_mask")
        if top1_prob < self.tau_warn:
            warnings_list.append("below_train_confidence_threshold")

        morph_summary = {
            "n_blade_components": float(vec[_FEAT_IDX["shape_n_blade_components"]]),
            "solidity": float(vec[_FEAT_IDX["shape_solidity"]]),
            "circularity": float(vec[_FEAT_IDX["shape_circularity"]]),
            "rot_rect_aspect": float(vec[_FEAT_IDX["shape_rot_rect_aspect"]]),
            "bilateral_asymmetry": float(vec[_FEAT_IDX["shape_bilateral_asymmetry"]]),
            "petiole_to_blade_ratio": float(vec[_FEAT_IDX["shape_petiole_to_blade_area_ratio"]]),
            "margin_defect_max_depth": float(vec[_FEAT_IDX["margin_defect_max_depth"]]),
            "venation_coarse_mean": float(vec[_FEAT_IDX["texture_venation_coarse_mean"]]),
            "color_grvi_mean": float(vec[_FEAT_IDX["color_grvi_mean"]]),
        }

        visuals = render_segmentation_visuals(bgr, seg) if include_visuals else None

        return SingleLeafPrediction(
            artifact_key=self.artifact_key,
            architecture=str(self.artifact_entry["architecture"]),
            model_family=str(self.artifact_entry["model_family"]),
            feature_preset=str(self.artifact_entry["feature_preset"]),
            n_features=int(self.artifact_entry["n_features"]),
            routing=eff_routing,
            artifact_sha256=str(self.artifact_entry["sha256"]),
            image_height=int(bgr.shape[0]),
            image_width=int(bgr.shape[1]),
            is_backlit=bool(seg.is_backlit),
            blade_ratio=float(seg.blade_ratio),
            foreground_ratio=float(seg.foreground_ratio),
            chart_suppressed_ratio=float(seg.chart_suppressed_ratio),
            is_valid_leaf_mask=is_valid_mask,
            top1_species=top1_sp,
            top1_probability=top1_prob,
            top1_genus=top1_gen,
            top1_genus_probability=top1_gen_prob,
            tau_warn=float(self.tau_warn),
            low_confidence_warning=bool(len(warnings_list) > 0),
            warning_reasons=tuple(warnings_list),
            top_k_species=top_k_species,
            genus_ranking=genus_ranking,
            specialist_ranking=specialist_ranking,
            morphological_summary=morph_summary,
            timings_ms={
                "decode_and_segment_ms": t_seg_ms,
                "feature_extraction_ms": t_feat_ms,
                "model_inference_ms": t_inf_ms,
                "total_ms": t_total_ms,
            },
            feature_vector=vec,
            species_proba=sp_proba,
            visuals_rgb=visuals,
        )
