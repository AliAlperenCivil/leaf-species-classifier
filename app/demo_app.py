"""Local interactive Streamlit demo for the 2-Stage Classical Leaf Species Classifier.

Shares the exact ``src/pipeline/inference.py`` engine with CLI inference and training
(zero training-serving skew, pre-load SHA-256 verification, 32 MB / 25 MP safety caps,
zero unsafe HTML injection with untrusted user content).

Run locally:
  ../.venv/Scripts/streamlit.exe run app/demo_app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import (  # noqa: E402
    DEFAULT_LEAFSNAP_ROOT,
    MODEL_CARD_PATH,
    MODELS_DIR,
    SPLIT_MANIFEST_PATH,
)
from src.data.splits import load_split_manifest  # noqa: E402
from src.features.extractors import MAX_IMAGE_BYTES  # noqa: E402
from src.pipeline import LeafInferenceEngine, SingleLeafPrediction  # noqa: E402

ARTIFACT_LABELS: dict[str, str] = {
    "primary_hierarchical": "Birincil 2 Aşamalı Hiyerarşik Şampiyon (112 Öznitelik)",
    "colorfree_hierarchical": "Renksiz Morfoloji+Doku Hiyerarşik Modeli (96 Öznitelik)",
    "matched_flat_baseline": "Eşleşen Düz 33-Sınıflı Baseline (112 Öznitelik)",
}

MORPH_LABELS_TR: dict[str, tuple[str, str]] = {
    "n_blade_components": ("Aya Bileşen Sayısı (Yaprakçık)", "Bileşik yapraklarda >1 (ör. Acer negundo / griseum)"),
    "solidity": ("Katılık (Alan / Konveks Zarf)", "Derin loblu yapraklarda düşük, tam kenarlılarda ~1"),
    "circularity": ("Dairesellik (4πA / P²)", "Geniş yüreksi yapraklarda yüksek, ince dişli/loblularda düşük"),
    "rot_rect_aspect": ("Dönme-Değişmez En-Boy Oranı", "Uzun dar yapraklarda yüksek (ör. Prunus / Ulmus)"),
    "bilateral_asymmetry": ("İki-Yanlı Asimetri", "Eğik yaprak tabanında yüksek (Ulmus ayırt edici)"),
    "petiole_to_blade_ratio": ("Sap / Aya Alan Oranı", "OpenCV morfolojik açma ile ayrılan yaprak sapı oranı"),
    "margin_defect_max_depth": ("Maksimum Sinüs Derinliği", "Ana lob girinti derinliği (Acer türlerinde baskın)"),
    "venation_coarse_mean": ("Kaba Damar Sırtı Enerjisi", "Yaprak içi z-normalize damar belirginliği"),
    "color_grvi_mean": ("Normalize Yeşil-Kırmızı İndeksi (GRVI)", "Maske içi aydınlatma-normalize kromatisite"),
}


@st.cache_resource(show_spinner="SHA-256 doğrulamalı klasik model yükleniyor...")
def _load_cached_engine(artifact_key: str) -> LeafInferenceEngine:
    return LeafInferenceEngine.from_model_card(
        artifact_key=artifact_key,
        model_card_path=MODEL_CARD_PATH,
        models_dir=MODELS_DIR,
    )


@st.cache_data(show_spinner=False)
def _load_local_locked_test_gallery() -> pd.DataFrame | None:
    """Load read-only gallery of unseen test leaves if local Leafsnap images exist."""
    if not (
        SPLIT_MANIFEST_PATH.is_file()
        and (DEFAULT_LEAFSNAP_ROOT / "leafsnap-dataset-images.txt").is_file()
    ):
        return None
    manifest = load_split_manifest(
        SPLIT_MANIFEST_PATH, leafsnap_root=DEFAULT_LEAFSNAP_ROOT, verify_files=False
    )
    gallery = (
        manifest.loc[manifest["split"] == "test", ["file_id", "genus", "species", "leaf_id", "lighting_hint", "image_abs_path"]]
        .sort_values(["genus", "species", "leaf_id", "file_id"])
        .reset_index(drop=True)
    )
    return gallery


def _render_prediction_view(
    pred: SingleLeafPrediction,
    display_name: str,
    ground_truth_species: str | None = None,
) -> None:
    """Render top KPI strip and 3 explainability tabs using safe Streamlit widgets only."""
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Tahmin Edilen Tür (Top-1)",
        pred.top1_species,
        f"%{pred.top1_probability * 100:.2f} güven",
    )
    c2.metric(
        "Aşama-1 Cins",
        pred.top1_genus,
        f"%{pred.top1_genus_probability * 100:.2f} olasılık",
    )
    c3.metric(
        "Kalibrasyon Durumu",
        "Düşük Güven" if pred.low_confidence_warning else "Yüksek Güven",
        f"Eşik τ* = {pred.tau_warn:.3f}",
    )
    c4.metric(
        "Toplam Süre",
        f"{pred.timings_ms['total_ms']:.1f} ms",
        f"Seg {pred.timings_ms['decode_and_segment_ms']:.0f} + ML {pred.timings_ms['model_inference_ms']:.0f} ms",
    )

    if ground_truth_species is not None:
        if pred.top1_species == ground_truth_species:
            st.success(f"Gerçek Kilitli Test Etiketi: {ground_truth_species} — Top-1 Doğru Eşleşme")
        elif any(item.label == ground_truth_species for item in pred.top_k_species[:3]):
            st.info(f"Gerçek Kilitli Test Etiketi: {ground_truth_species} — Top-3 İçinde Kurtarıldı")
        else:
            st.error(f"Gerçek Kilitli Test Etiketi: {ground_truth_species} — Tahmin Hatalı")

    if not pred.is_valid_leaf_mask:
        st.error(
            f"Geçerli yaprak maskesi algılanamadı (aya oranı: %{pred.blade_ratio * 100:.2f} < %0,50). "
            "Lütfen düz, yüksek kontrastlı arka plan üzerinde net bir yaprak fotoğrafı yükleyin."
        )
    elif pred.low_confidence_warning:
        st.warning(
            f"Düşük Güven Uyarısı: En yüksek olasılık (%{pred.top1_probability * 100:.1f}) "
            f"eğitim OOF kalibrasyon eşiğinin (τ* = {pred.tau_warn:.3f}) altında. "
            "Lütfen aşağıdaki Top-3 tür adaylarını birlikte inceleyin."
        )

    tab1, tab2, tab3 = st.tabs(
        [
            "1. İki Aşamalı Hiyerarşik Tahmin",
            "2. OpenCV Segmentasyon & Cetvel İzolasyonu",
            "3. Morfoloji Özeti & Model Kartı",
        ]
    )

    with tab1:
        col_g, col_s = st.columns(2)
        with col_g:
            st.subheader("Aşama-1: Cins Olasılıkları P(cins | x)")
            gen_df = pd.DataFrame(
                [
                    {"Cins": g.label, "Olasılık (%)": round(g.probability * 100.0, 2)}
                    for g in pred.genus_ranking
                ]
            ).set_index("Cins")
            st.bar_chart(gen_df, horizontal=True)

        with col_s:
            st.subheader(f"Aşama-2: '{pred.top1_genus}' Uzmanı P(tür | cins, x)")
            spec_df = pd.DataFrame(
                [
                    {"Tür": s.label, "Koşullu Olasılık (%)": round(s.probability * 100.0, 2)}
                    for s in pred.specialist_ranking
                ]
            ).set_index("Tür")
            st.bar_chart(spec_df, horizontal=True)

        st.subheader(f"Uçtan Uca Top-{len(pred.top_k_species)} Tür Sıralaması")
        topk_df = pd.DataFrame(
            [
                {
                    "Sıra": item.rank,
                    "Tür": item.label,
                    "Cins": item.genus,
                    "Olasılık (%)": round(item.probability * 100.0, 2),
                }
                for item in pred.top_k_species
            ]
        )
        st.dataframe(topk_df, width="stretch", hide_index=True)

        json_payload = json.dumps(
            {"input_label": display_name, **pred.to_dict(include_features=False)},
            indent=2,
            ensure_ascii=False,
        )
        st.download_button(
            label="Tahmin Çıktısını JSON Olarak İndir",
            data=json_payload.encode("utf-8"),
            file_name="leaf_prediction.json",
            mime="application/json",
        )

    with tab2:
        if pred.visuals_rgb is not None:
            v1, v2, v3 = st.columns(3)
            with v1:
                st.image(pred.visuals_rgb["original_rgb"], caption="1. Ham Girdi Görseli", width="stretch")
            with v2:
                st.image(
                    pred.visuals_rgb["overlay_rgb"],
                    caption="2. OpenCV Maskesi (Yeşil=Aya, Turkuaz=Sap, Kırmızı=Bastırılan Cetvel)",
                    width="stretch",
                )
            with v3:
                st.image(
                    pred.visuals_rgb["isolated_blade_rgb"],
                    caption="3. Modele Giren Maske-İzole Yaprak İçi (0 Arka Plan Pikseli)",
                    width="stretch",
                )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Görüntü Boyutu", f"{pred.image_width} × {pred.image_height}")
        m2.metric("Aydınlatma Kipi", "Arkadan (Backlit)" if pred.is_backlit else "Üstten (Frontlit)")
        m3.metric("Yaprak Ayası Oranı", f"%{pred.blade_ratio * 100:.2f}")
        m4.metric("Bastırılan Cetvel/Kart", f"%{pred.chart_suppressed_ratio * 100:.2f}")

    with tab3:
        st.subheader("Yaprak İçi Boyutsuz Morfolojik Betimleyiciler")
        morph_rows = []
        for key, (label_tr, desc_tr) in MORPH_LABELS_TR.items():
            morph_rows.append(
                {
                    "Öznitelik": label_tr,
                    "Ölçülen Değer": round(float(pred.morphological_summary[key]), 4),
                    "Botanik Anlam": desc_tr,
                }
            )
        st.dataframe(pd.DataFrame(morph_rows), width="stretch", hide_index=True)

        st.subheader("SHA-256 Doğrulamalı Model Kartı Özeti")
        st.code(
            f"Artifact Key   : {pred.artifact_key}\n"
            f"Architecture   : {pred.architecture} ({pred.model_family})\n"
            f"Feature Preset : {pred.feature_preset} ({pred.n_features} mask-isolated float64 features)\n"
            f"Routing Mode   : {pred.routing}\n"
            f"SHA-256 Digest : {pred.artifact_sha256}\n"
            f"Train-OOF tau* : {pred.tau_warn:.3f}",
            language="text",
        )


def main() -> None:
    st.set_page_config(
        page_title="Klasik ML 2 Aşamalı Yaprak Türü Sınıflandırıcı",
        layout="wide",
    )
    st.title("Klasik Makine Öğrenmesi — 2 Aşamalı Hiyerarşik Yaprak Türü Sınıflandırıcı")
    st.caption(
        "Saf Klasik Görüntü İşleme (OpenCV / scikit-image) + Klasik ML (scikit-learn / LightGBM) | "
        "5 Cins, 33 Tür, 112 Maske-İzole Öznitelik, Derin Öğrenme Yok"
    )

    with st.sidebar:
        st.header("Model ve Yönlendirme Ayarları")
        artifact_key = st.selectbox(
            "Doğrulanmış Model Seçimi",
            options=list(ARTIFACT_LABELS.keys()),
            format_func=lambda k: ARTIFACT_LABELS[k],
            index=0,
        )
        routing_mode: str | None = None
        if artifact_key != "matched_flat_baseline":
            routing_choice = st.radio(
                "Hiyerarşik Yönlendirme",
                options=("soft", "hard"),
                format_func=lambda r: "Soft Olasılıksal (Önerilen)" if r == "soft" else "Hard Argmax",
                index=0,
            )
            routing_mode = routing_choice
        top_k = st.slider("Gösterilecek Top-K Tür", min_value=3, max_value=10, value=5)

        st.divider()
        st.header("Girdi Görseli")
        gallery_df = _load_local_locked_test_gallery()
        source_options = (
            ["Kilitli Test Kümesinden Örnek Seç", "Kendi Fotoğrafını Yükle"]
            if gallery_df is not None and not gallery_df.empty
            else ["Kendi Fotoğrafını Yükle"]
        )
        source_mode = st.radio("Kaynak", options=source_options, index=0)

        selected_bytes: bytes | None = None
        selected_name: str = ""
        gt_species: str | None = None

        if source_mode == "Kendi Fotoğrafını Yükle":
            uploaded = st.file_uploader(
                "Yaprak fotoğrafı yükleyin (JPG / PNG / WEBP, maks. 32 MB)",
                type=["jpg", "jpeg", "png", "bmp", "webp"],
            )
            if uploaded is not None:
                raw = uploaded.getvalue()
                if len(raw) > MAX_IMAGE_BYTES:
                    st.error("Dosya boyutu 32 MB güvenlik sınırını aşıyor.")
                else:
                    selected_bytes = raw
                    selected_name = uploaded.name
        else:
            assert gallery_df is not None
            genera_opts = sorted(gallery_df["genus"].unique().tolist())
            sel_genus = st.selectbox("Cins Filtresi", options=genera_opts, index=0)
            sp_opts = sorted(gallery_df.loc[gallery_df["genus"] == sel_genus, "species"].unique().tolist())
            sel_species = st.selectbox("Tür Filtresi", options=sp_opts, index=0)
            cand_df = gallery_df[gallery_df["species"] == sel_species].reset_index(drop=True)
            cand_labels = [
                f"{r['leaf_id']} (ID:{r['file_id']}, {r['lighting_hint']})"
                for _, r in cand_df.iterrows()
            ]
            sel_idx = st.selectbox(
                "Kilitli Test Örneği (Eğitimde Hiç Görülmemiş Yaprak)",
                options=list(range(len(cand_labels))),
                format_func=lambda i: cand_labels[i],
                index=0,
            )
            chosen_row = cand_df.iloc[int(sel_idx)]
            img_path = Path(str(chosen_row["image_abs_path"]))
            if img_path.is_file():
                selected_bytes = img_path.read_bytes()
                selected_name = img_path.name
                gt_species = str(chosen_row["species"])

    try:
        engine = _load_cached_engine(artifact_key)
    except Exception as exc:
        st.error(f"Model yüklenemedi (SHA-256 veya dosya doğrulaması başarısız): {exc}")
        return

    if selected_bytes is None:
        st.info("Sınıflandırmayı başlatmak için sol panelden bir yaprak fotoğrafı yükleyin veya örnek seçin.")
        return

    try:
        prediction = engine.predict_image(
            selected_bytes,
            top_k=top_k,
            routing=routing_mode if engine.is_hierarchical else None,
            include_visuals=True,
        )
    except Exception as exc:
        st.error(f"Görsel işlenirken hata oluştu: {exc}")
        return

    _render_prediction_view(prediction, display_name=selected_name, ground_truth_species=gt_species)


if __name__ == "__main__":
    main()
