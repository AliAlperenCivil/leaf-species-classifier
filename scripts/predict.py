"""CLI leaf species predictor powered by the shared SHA-256-verified inference engine.

Usage examples:
  python scripts/predict.py path/to/leaf.jpg
  python scripts/predict.py leaf1.jpg leaf2.jpg --top-k 5 --json
  python scripts/predict.py leaf.jpg --artifact-key colorfree_hierarchical --save-overlay-dir out/
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import MODEL_CARD_PATH, MODELS_DIR  # noqa: E402
from src.pipeline import LeafInferenceEngine, save_diagnostic_overlay_png  # noqa: E402

ALLOWED_IMAGE_SUFFIXES: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
)


def _sanitize_stem(stem: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._")
    return cleaned or "leaf_image"


def _format_human_summary(image_name: str, pred: object) -> str:
    lines = [
        f"=== {image_name} ===",
        f"  Model      : {pred.artifact_key} ({pred.architecture}, {pred.n_features} feat, routing={pred.routing}, sha256={pred.artifact_sha256[:12]}...)",
        f"  Image      : {pred.image_width}x{pred.image_height} | lighting={'backlit' if pred.is_backlit else 'frontlit'} | blade={pred.blade_ratio * 100:.1f}% | chart_cleaned={pred.chart_suppressed_ratio * 100:.1f}%",
        f"  Stage-1    : {pred.top1_genus} ({pred.top1_genus_probability * 100:.2f}%)",
        f"  Top-1      : {pred.top1_species} ({pred.top1_probability * 100:.2f}%)",
    ]
    if pred.low_confidence_warning:
        reasons = ", ".join(pred.warning_reasons)
        lines.append(
            f"  [WARNING]  : Low confidence / mask check triggered ({reasons}; tau*={pred.tau_warn:.3f}) -> inspect Top-3 candidates."
        )
    else:
        lines.append(
            f"  [STATUS]   : High confidence (p >= {pred.tau_warn:.3f})."
        )

    lines.append("  Top-K Species:")
    for item in pred.top_k_species:
        lines.append(f"    {item.rank}. {item.label:<26s} {item.probability * 100:6.2f}%  [{item.genus}]")

    lines.append("  Stage-1 Genus Probabilities:")
    gen_str = " | ".join(f"{g.label}: {g.probability * 100:.1f}%" for g in pred.genus_ranking)
    lines.append(f"    {gen_str}")

    lines.append(
        f"  Latency    : {pred.timings_ms['total_ms']:.1f} ms "
        f"(seg={pred.timings_ms['decode_and_segment_ms']:.1f}, "
        f"feat={pred.timings_ms['feature_extraction_ms']:.1f}, "
        f"model={pred.timings_ms['model_inference_ms']:.1f})"
    )
    return "\n".join(lines)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict fine-grained leaf species using the verified 2-stage classical ML pipeline."
    )
    parser.add_argument(
        "images",
        nargs="+",
        type=Path,
        help="One or more input leaf image file paths.",
    )
    parser.add_argument(
        "--artifact-key",
        choices=("primary_hierarchical", "colorfree_hierarchical", "matched_flat_baseline"),
        default="primary_hierarchical",
        help="Verified model artifact key in models/model_card.json (default: primary_hierarchical).",
    )
    parser.add_argument(
        "--routing",
        choices=("soft", "hard"),
        default="soft",
        help="Hierarchical routing mode for 2-stage models (default: soft).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of top ranked species to return (default: 3).",
    )
    parser.add_argument(
        "--model-card",
        type=Path,
        default=MODEL_CARD_PATH,
        help="Path to models/model_card.json.",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=MODELS_DIR,
        help="Directory containing local .joblib model binaries.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="emit_json",
        help="Print machine-readable JSON output to stdout.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to write JSON prediction results.",
    )
    parser.add_argument(
        "--save-overlay-dir",
        type=Path,
        default=None,
        help="Optional directory to save 3-panel OpenCV segmentation diagnostic PNG overlays.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)

    # Validate input paths before loading model weights.
    for img_path in args.images:
        if not img_path.is_file():
            print(f"Error: Input image file not found: {img_path}", file=sys.stderr)
            return 1
        if img_path.suffix.lower() not in ALLOWED_IMAGE_SUFFIXES:
            print(
                f"Error: Unsupported image extension {img_path.suffix!r} for {img_path.name}. "
                f"Allowed: {sorted(ALLOWED_IMAGE_SUFFIXES)}",
                file=sys.stderr,
            )
            return 1

    try:
        engine = LeafInferenceEngine.from_model_card(
            artifact_key=args.artifact_key,
            model_card_path=args.model_card,
            models_dir=args.models_dir,
        )
    except Exception as exc:
        print(f"Error: Failed to load verified model artifact: {exc}", file=sys.stderr)
        return 1

    records: list[dict[str, object]] = []
    need_visuals = args.save_overlay_dir is not None
    if args.save_overlay_dir is not None:
        args.save_overlay_dir.mkdir(parents=True, exist_ok=True)

    for idx, img_path in enumerate(args.images):
        try:
            pred = engine.predict_image(
                img_path,
                top_k=args.top_k,
                routing=args.routing if engine.is_hierarchical else None,
                include_visuals=need_visuals,
            )
        except Exception as exc:
            print(f"Error: Failed to process {img_path.name}: {exc}", file=sys.stderr)
            return 1

        rec = pred.to_dict(include_features=False)
        rec["input_filename"] = img_path.name
        if args.save_overlay_dir is not None:
            safe_name = f"{idx + 1:02d}_{_sanitize_stem(img_path.stem)}_diagnostic.png"
            saved_overlay = save_diagnostic_overlay_png(pred, args.save_overlay_dir / safe_name)
            rec["overlay_filename"] = saved_overlay.name
        records.append(rec)

        if not args.emit_json:
            print(_format_human_summary(img_path.name, pred))
            if args.save_overlay_dir is not None:
                print(f"  Overlay    : {args.save_overlay_dir / safe_name}")

    payload = records[0] if len(records) == 1 else records
    json_text = json.dumps(payload, indent=2, ensure_ascii=False)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json_text + "\n", encoding="utf-8")
    if args.emit_json:
        print(json_text)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
