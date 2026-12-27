"""Streamlit web application for C-NMC 2019 Gated-Fusion Leukemia Classification."""

from __future__ import annotations

import json
import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from inference_engine import (
    ART_DIR,
    FusionInferenceEngine,
    ModelLoadError,
    render_batch_summary_figure,
    render_gradcam_overlay_figure,
)

st.set_page_config(
    page_title="C-NMC 2019 Leukemia Classifier (Gated Fusion)",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .pred-card {
        border-radius: 12px;
        padding: 1.1rem 1.3rem;
        color: white;
        margin-bottom: 0.75rem;
    }
    .pred-all { background: linear-gradient(135deg, #B91C1C, #D95F38); }
    .pred-hem { background: linear-gradient(135deg, #0E7C7B, #1B365D); }
    .pred-label { font-size: 1.75rem; font-weight: 700; margin: 0; }
    .pred-sub { font-size: 0.95rem; opacity: 0.92; margin: 0.25rem 0 0 0; }
    .meta-note {
        background: #F8FAFC;
        border-left: 4px solid #1B365D;
        padding: 0.65rem 0.9rem;
        border-radius: 6px;
        font-size: 0.85rem;
        color: #334155;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading trained Gated-Fusion model...")
def load_engine() -> FusionInferenceEngine:
    return FusionInferenceEngine()


def load_unseen_samples(max_samples: int = 12) -> pd.DataFrame:
    csv_path = ART_DIR / "e2e_fusion_ext_predictions.csv"
    if not csv_path.exists():
        return pd.DataFrame()
    df = pd.read_csv(csv_path)
    df = df[df["path"].apply(lambda p: pathlib.Path(str(p)).exists())]
    if len(df) == 0:
        return pd.DataFrame()
    # Balanced sample across ALL and HEM from distinct unseen patients
    picks = []
    for lbl in (1, 0):
        sub = df[df["label"] == lbl].drop_duplicates(subset=["patient_id"]).head(max_samples // 2)
        picks.append(sub)
    return pd.concat(picks, ignore_index=True)


def main() -> None:
    st.title("C-NMC 2019 Leukemia Classification — Gated-Fusion Inference")
    st.caption(
        "EfficientNet-B0 + High-Frequency Haar Wavelet (`LH/HL/HH`) Residual Gated Fusion · "
        "Exact Training Preprocessing Parity · FP32 4× D4 TTA · Temperature-Calibrated Grad-CAM"
    )

    try:
        engine = load_engine()
    except ModelLoadError as exc:
        st.error(f"**Model loading error:** {exc}")
        st.stop()
        return

    # Sidebar — model metadata & inference settings
    with st.sidebar:
        st.header("Inference Settings")
        use_tta = st.toggle("4× Dihedral TTA (orig, flips, rot90)", value=True)
        threshold = st.slider(
            "Decision Threshold P(ALL) ≥ t",
            min_value=0.05,
            max_value=0.95,
            value=round(engine.default_threshold, 3),
            step=0.005,
            help="Default is the validation-tuned optimal macro-F1 threshold from Fold 0.",
        )
        cam_alpha = st.slider("Grad-CAM Overlay Opacity", min_value=0.15, max_value=0.80, value=0.48, step=0.02)

        st.divider()
        st.subheader("Model Provenance")
        st.markdown(
            f"- **Device:** `{engine.device}` (FP32)\n"
            f"- **Params:** `{engine.params_M:.3f}M` (best epoch `{engine.best_epoch}`)\n"
            f"- **Temp Scaling:** `T = {engine.temperature:.4f}`\n"
            f"- **Default Threshold:** `{engine.default_threshold:.3f}`\n"
            f"- **Preprocessing:** `320×320` centroid crop → `160×160` → FG-contrast norm"
        )
        st.subheader("Locked 27-Patient Test")
        c_roc = engine.ext_ci["roc_auc"]
        c_wf1 = engine.ext_ci["weighted_f1"]
        st.markdown(
            f"- **ROC-AUC:** `{engine.ext_metrics['roc_auc']:.4f}` `[{c_roc['ci_low']:.3f}, {c_roc['ci_high']:.3f}]`\n"
            f"- **PR-AUC:** `{engine.ext_metrics['pr_auc']:.4f}`\n"
            f"- **Weighted F1:** `{engine.ext_metrics['weighted_f1']:.4f}` `[{c_wf1['ci_low']:.3f}, {c_wf1['ci_high']:.3f}]`\n"
            f"- **Macro F1:** `{engine.ext_metrics['macro_f1']:.4f}`\n"
            f"- **ECE (raw / cal):** `0.0603 / {engine.ext_metrics['ece_15bins']:.4f}`"
        )
        st.markdown(
            '<div class="meta-note"><b>Research Use Only.</b> Trained exclusively on single-center '
            'pre-segmented C-NMC 2019 (AIIMS) cell crops. Not validated for clinical diagnosis or '
            'unsegmented brightfield smears without domain adaptation.</div>',
            unsafe_allow_html=True,
        )

    tab_single, tab_batch = st.tabs(["Single Image Analysis", "Batch Processing"])

    # ================= TAB 1: SINGLE IMAGE =================
    with tab_single:
        col_up, col_sample = st.columns([1.3, 1.0])
        with col_up:
            uploaded = st.file_uploader(
                "Upload a single-cell microscopy image",
                type=["bmp", "png", "jpg", "jpeg", "tif", "tiff"],
                key="single_uploader",
            )
        sample_df = load_unseen_samples(12)
        chosen_sample = None
        with col_sample:
            if len(sample_df) > 0:
                options = ["— None (use upload above) —"] + [
                    f"{r['patient_id']} | {'ALL' if int(r['label'])==1 else 'HEM'} | {r['filename']}"
                    for _, r in sample_df.iterrows()
                ]
                pick = st.selectbox("Or test on an unseen C-NMC external-test cell:", options, key="sample_pick")
                if pick != options[0]:
                    chosen_sample = sample_df.iloc[options.index(pick) - 1]
            else:
                st.caption("Upload any BMP/PNG/JPG/TIFF single-cell image on the left.")

        src, fname, true_lbl_txt = None, None, None
        if uploaded is not None:
            src, fname = uploaded.getvalue(), uploaded.name
        elif chosen_sample is not None:
            src = str(chosen_sample["path"])
            fname = str(chosen_sample["filename"])
            true_lbl_txt = "ALL (Malignant Blast)" if int(chosen_sample["label"]) == 1 else "HEM (Healthy Cell)"

        if src is not None:
            with st.spinner("Running preprocessing, inference, and Grad-CAM..."):
                res = engine.predict_single(
                    src, filename=fname, threshold=threshold, use_tta=use_tta, include_gradcam=True
                )

            if res["status"] != "ok":
                st.error(f"**Could not analyze `{fname}`:** {res['error']}")
            else:
                if res["warning"]:
                    st.warning(res["warning"])

                card_cls = "pred-all" if res["pred_name"] == "ALL" else "pred-hem"
                full_label = "ALL — Leukemic Blast" if res["pred_name"] == "ALL" else "HEM — Healthy Cell"
                truth_html = f" &nbsp;·&nbsp; True label: <b>{true_lbl_txt}</b>" if true_lbl_txt else ""
                st.markdown(
                    f'<div class="pred-card {card_cls}">'
                    f'<p class="pred-label">{full_label}</p>'
                    f'<p class="pred-sub">Confidence: <b>{100*res["confidence"]:.1f}%</b> &nbsp;·&nbsp; '
                    f'File: <code>{fname}</code>{truth_html}</p></div>',
                    unsafe_allow_html=True,
                )

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("P(ALL) Calibrated", f"{res['prob_all']:.4f}")
                m2.metric("P(HEM) Calibrated", f"{res['prob_hem']:.4f}")
                m3.metric("P(ALL) Raw (T=1)", f"{res['prob_raw']:.4f}")
                m4.metric("Foreground Fraction", f"{100*res['fg_fraction']:.1f}%")

                st.progress(float(res["prob_all"]), text=f"Calibrated P(ALL) = {res['prob_all']:.3f}  |  Threshold = {threshold:.3f}")

                fig, png_bytes = render_gradcam_overlay_figure(res, alpha=cam_alpha)
                st.pyplot(fig, width="stretch")
                plt.close(fig)

                dl1, dl2 = st.columns(2)
                dl1.download_button(
                    "Download Grad-CAM Panel (PNG)",
                    data=png_bytes,
                    file_name=f"{pathlib.Path(fname).stem}_gradcam.png",
                    mime="image/png",
                )
                json_payload = {
                    k: v for k, v in res.items()
                    if k not in ("crop_raw_160", "crop_norm_160", "gradcam_160")
                }
                dl2.download_button(
                    "Download Prediction Result (JSON)",
                    data=json.dumps(json_payload, indent=2),
                    file_name=f"{pathlib.Path(fname).stem}_prediction.json",
                    mime="application/json",
                )
        else:
            st.info("Upload a microscopy cell image or pick an unseen C-NMC sample above to run inference and Grad-CAM.")

    # ================= TAB 2: BATCH PROCESSING =================
    with tab_batch:
        files = st.file_uploader(
            "Upload multiple microscopy images for batch inference",
            type=["bmp", "png", "jpg", "jpeg", "tif", "tiff"],
            accept_multiple_files=True,
            key="batch_uploader",
        )
        if files:
            run_btn = st.button("Run Batch Inference", type="primary")
            if run_btn or "batch_results_df" not in st.session_state or st.session_state.get("batch_sig") != (
                tuple(f.name for f in files), round(threshold, 4), use_tta
            ):
                prog = st.progress(0.0, text="Processing batch...")
                items = [(f.name, f.getvalue()) for f in files]

                def _cb(frac: float, name: str) -> None:
                    prog.progress(frac, text=f"Processed {name} ({int(round(frac*len(items)))}/{len(items)})")

                batch_df, batch_objs = engine.predict_batch(
                    items, threshold=threshold, use_tta=use_tta, include_gradcam=False, progress_callback=_cb
                )
                prog.empty()
                st.session_state["batch_results_df"] = batch_df
                st.session_state["batch_items_map"] = {name: src for name, src in items}
                st.session_state["batch_sig"] = (tuple(f.name for f in files), round(threshold, 4), use_tta)

            batch_df = st.session_state["batch_results_df"]
            ok_df = batch_df[batch_df["status"] == "ok"]
            n_err = int((batch_df["status"] != "ok").sum())
            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Total Uploaded", len(batch_df))
            k2.metric("Predicted ALL", int((ok_df["pred_name"] == "ALL").sum()))
            k3.metric("Predicted HEM", int((ok_df["pred_name"] == "HEM").sum()))
            k4.metric("Errors / Invalid", n_err)
            k5.metric("Mean P(ALL)", f"{ok_df['prob_all'].mean():.3f}" if len(ok_df) else "—")

            fig_b = render_batch_summary_figure(batch_df, threshold)
            st.pyplot(fig_b, width="stretch")
            plt.close(fig_b)

            st.dataframe(batch_df, width="stretch", hide_index=True)

            bd1, bd2 = st.columns(2)
            bd1.download_button(
                "Download Batch Results (CSV)",
                data=batch_df.to_csv(index=False).encode("utf-8"),
                file_name="cnmc_fusion_batch_predictions.csv",
                mime="text/csv",
            )
            bd2.download_button(
                "Download Batch Results (JSON)",
                data=batch_df.to_json(orient="records", indent=2).encode("utf-8"),
                file_name="cnmc_fusion_batch_predictions.json",
                mime="application/json",
            )

            # Optional per-image Grad-CAM inspector inside batch view
            valid_names = ok_df["filename"].tolist()
            if valid_names:
                st.divider()
                st.subheader("Inspect Grad-CAM for a Batch Image")
                sel_name = st.selectbox("Choose processed image:", valid_names, key="batch_cam_pick")
                if sel_name and sel_name in st.session_state["batch_items_map"]:
                    res_cam = engine.predict_single(
                        st.session_state["batch_items_map"][sel_name],
                        filename=sel_name,
                        threshold=threshold,
                        use_tta=use_tta,
                        include_gradcam=True,
                    )
                    if res_cam["status"] == "ok":
                        if res_cam["warning"]:
                            st.warning(res_cam["warning"])
                        fig_c, png_c = render_gradcam_overlay_figure(res_cam, alpha=cam_alpha)
                        st.pyplot(fig_c, width="stretch")
                        plt.close(fig_c)
                        st.download_button(
                            f"Download Grad-CAM ({sel_name})",
                            data=png_c,
                            file_name=f"{pathlib.Path(sel_name).stem}_gradcam.png",
                            mime="image/png",
                            key="batch_cam_dl",
                        )
        else:
            st.info("Upload two or more microscopy images above to run batch inference and export CSV/JSON results.")


if __name__ == "__main__":
    main()
