"""Generate 7 clean, cohesive, publication-grade 300 DPI figures for C-NMC 2019 + Taleqani validation.

Removes stale legacy figures first so artifacts/figures/ holds strictly the clean final set:
  fig1_dataset_audit_and_shift.png
  fig2_e2e_training_dynamics.png
  fig3_cv_ablation_forest.png
  fig4_roc_pr_confusion_best.png
  fig5_calibration_and_patients.png
  fig6_gradcam_clinical_grid.png
  fig7_external_taleqani_validation.png
"""

from __future__ import annotations

import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from metrics_utils import expected_calibration_error, per_patient_summary

ROOT = pathlib.Path(r"d:\mine\personal project\img")
ART = ROOT / "cnmc_corrected" / "artifacts"
FIG = ART / "figures"
CACHE = ROOT / "cnmc_corrected" / "cache"

# Unified Okabe-Ito-inspired Biomedical Publication Palette
NAVY = "#1B365D"
TEAL = "#0E7C7B"
CORAL = "#D95F38"
AMBER = "#D99B26"
SLATE = "#64748B"
LIGHT_BG = "#F8FAFC"
GRID_COL = "#E2E8F0"
SPINE_COL = "#475569"

PRETTY_EXP = {
    "rgb_plus_haar_fusion_xgb": "RGB + Haar Fusion (XGB)",
    "rgb_haar_morph_logreg": "RGB + Haar + Morph (LogReg)",
    "rgb_plus_haar_fusion_logreg": "RGB + Haar Fusion (LogReg)",
    "rgb_raw_plus_fgnorm_logreg": "RGB Raw + FG-Norm (LogReg)",
    "haar_wavelet_only_xgb": "Haar Wavelet Only (XGB)",
    "haar_wavelet_only_logreg": "Haar Wavelet Only (LogReg)",
    "rgb_effnet_raw_patbal": "RGB EffNet-B0 (Pat-Bal)",
    "rgb_effnet_fgnorm_patbal": "RGB EffNet-B0 FG-Norm (Pat-Bal)",
    "rgb_effnet_raw_uniform": "RGB EffNet-B0 (Uniform)",
    "morphology_only_logreg": "Morphology & Stain Only (LogReg)",
}

PRETTY_MODE = {
    "wavelet_only": "Wavelet-Only\n(HF Haar)",
    "rgb_only": "RGB-Only\n(EffNet-B0)",
    "fusion": "Gated Fusion\n(RGB + HF Haar)",
}


def apply_pub_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": SPINE_COL,
        "axes.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID_COL,
        "grid.linewidth": 0.7,
        "grid.alpha": 0.9,
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.labelcolor": "#1E293B",
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#CBD5E1",
        "legend.framealpha": 0.95,
        "legend.fontsize": 8.8,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    })


def panel_label(ax, text: str, x: float = -0.10, y: float = 1.07) -> None:
    ax.text(x, y, text, transform=ax.transAxes, fontsize=13, fontweight="bold",
            color="#0F172A", va="bottom", ha="left")


def fig1_dataset_audit_and_shift(audit: dict) -> None:
    shift_df = pd.read_csv(ART / "covariate_shift_summary.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), gridspec_kw={"width_ratios": [1.05, 1.15]})
    fig.subplots_adjust(wspace=0.34)

    # Panel A: Clean audit waterfall / horizontal cohort bars
    stages = [
        "Raw Release (All Splits)",
        "Unlabeled Final Test\n(600×600, excluded)",
        "Exact & Shifted Dups\nRemoved (Train)",
        "Leaked Prelim Patient 55\nExcluded (matches Pt 51)",
        f"Clean Training CV\n({audit['training_patient_clusters']} Patient Clusters)",
        f"Locked External Test\n({audit['n_external_prelim_patients']} Unseen Patients)",
    ]
    vals = [
        audit["n_raw_total_images"],
        audit["n_unlabeled_final_test"],
        audit["n_dropped_training_exact_dups"] + audit["n_dropped_training_shifted_exact_dups"],
        audit["n_excluded_leaked_prelim"],
        audit["n_clean_training"],
        audit["n_external_prelim_test"],
    ]
    colors = [SLATE, "#94A3B8", CORAL, "#B91C1C", NAVY, TEAL]
    y = np.arange(len(stages))[::-1]
    bars = ax1.barh(y, vals, color=colors, height=0.62, edgecolor="none", zorder=3)
    ax1.grid(axis="y", visible=False)
    ax1.set_yticks(y)
    ax1.set_yticklabels(stages, fontsize=9)
    ax1.set_xlabel("Number of Cell Images")
    ax1.set_title("C-NMC 2019 Integrity Audit & Clean Partitions", pad=12)
    ax1.set_xlim(0, max(vals) * 1.22)
    for bar, v in zip(bars, vals):
        ax1.text(v + 220, bar.get_y() + bar.get_height() / 2, f"{v:,}",
                 va="center", ha="left", fontsize=9.2, fontweight="bold", color="#0F172A")
    panel_label(ax1, "A")

    # Panel B: Covariate shift SMD lollipop plot (HEM vs ALL across top features)
    top_feats = ["g_mean", "rb_ratio", "q25", "r_mean", "eq_diam", "area_frac", "q50", "q90"]
    feat_names = {
        "g_mean": "Green Intensity", "rb_ratio": "Red / Blue Ratio",
        "q25": "Luminance p25", "r_mean": "Red Intensity",
        "eq_diam": "Equiv. Diameter", "area_frac": "Cell Area Fraction",
        "q50": "Luminance Median", "q90": "Luminance p90",
    }
    hem_smd = [float(shift_df[(shift_df["feature"] == f) & (shift_df["class"] == "HEM")]["smd"].iloc[0]) for f in top_feats]
    all_smd = [float(shift_df[(shift_df["feature"] == f) & (shift_df["class"] == "ALL")]["smd"].iloc[0]) for f in top_feats]
    yf = np.arange(len(top_feats))[::-1]
    ax2.axvline(0, color="#334155", linewidth=1.0, zorder=2)
    ax2.axvspan(-0.2, 0.2, color="#E2E8F0", alpha=0.45, zorder=1, label="Negligible shift (|SMD|<0.2)")
    ax2.axvline(0.5, color="#94A3B8", linestyle=":", linewidth=1.0, zorder=1)
    ax2.axvline(-0.5, color="#94A3B8", linestyle=":", linewidth=1.0, zorder=1)
    for yi, hs, as_ in zip(yf, hem_smd, all_smd):
        ax2.plot([0, hs], [yi + 0.14, yi + 0.14], color=CORAL, lw=2.0, alpha=0.85, zorder=3)
        ax2.plot([0, as_], [yi - 0.14, yi - 0.14], color=TEAL, lw=2.0, alpha=0.85, zorder=3)
    ax2.scatter(hem_smd, yf + 0.14, color=CORAL, s=62, zorder=4, label="Healthy (HEM) Shift")
    ax2.scatter(all_smd, yf - 0.14, color=TEAL, s=62, zorder=4, label="Malignant (ALL) Shift")
    ax2.set_yticks(yf)
    ax2.set_yticklabels([feat_names[f] for f in top_feats], fontsize=9.2)
    ax2.set_xlabel("Standardized Mean Difference (Prelim Test − Train)")
    ax2.set_title("Domain Shift: Train vs Unseen Prelim Test", pad=12)
    ax2.set_xlim(-0.50, 1.10)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.15), ncol=3, fontsize=8.0)
    ax2.grid(axis="y", visible=False)
    panel_label(ax2, "B")

    fig.suptitle("Dataset Integrity Audit & Patient-Level Covariate Shift (C-NMC 2019)",
                 fontsize=13.5, fontweight="bold", y=1.02, color="#0F172A")
    fig.savefig(FIG / "fig1_dataset_audit_and_shift.png")
    plt.close(fig)


def fig2_e2e_training_dynamics(audit: dict) -> None:
    e2e = json.loads((ART / "e2e_ablation_results.json").read_text(encoding="utf-8"))
    exps = e2e["experiments"]
    mode_colors = {"wavelet_only": AMBER, "rgb_only": TEAL, "fusion": NAVY}
    mode_labels = {"wavelet_only": "Wavelet-Only (HF Haar)", "rgb_only": "RGB-Only (EffNet-B0)", "fusion": "Gated Fusion (RGB + HF Haar)"}

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.6))
    fig.subplots_adjust(hspace=0.36, wspace=0.25)

    # Dynamically locate warmup -> finetune boundary
    ft_boundary = 3.5
    for r in exps:
        h_tmp = pd.DataFrame(r["history"])
        if "stage" in h_tmp.columns and (h_tmp["stage"] == "warmup").any():
            ft_boundary = float(h_tmp.loc[h_tmp["stage"] == "warmup", "epoch"].max()) + 0.5
            break

    # Panel A: Train vs Val Loss (all 3 models)
    ax = axes[0, 0]
    for r in exps:
        h = pd.DataFrame(r["history"])
        c = mode_colors[r["mode"]]
        lbl = mode_labels[r["mode"]]
        ax.plot(h["epoch"], h["train_loss"], color=c, lw=2.0, linestyle="-", label=f"{lbl} (Train)")
        ax.plot(h["epoch"], h["val_loss"], color=c, lw=2.0, linestyle="--", marker="o", markersize=4, label=f"{lbl} (Val)")
    ax.axvline(ft_boundary, color="#64748B", linestyle=":", lw=1.2, zorder=1)
    ax.text(ft_boundary + 0.15, ax.get_ylim()[1] * 0.99, "Fine-tune\nstart", fontsize=7.8, color="#475569", va="top")
    ax.set_xlabel("Epoch (EMA Weights Evaluated)")
    ax.set_ylabel("BCE Loss (label smoothing = 0.03)")
    ax.set_title("Training vs Validation Loss", pad=8)
    ax.legend(fontsize=7.1, ncol=1, loc="upper right")
    panel_label(ax, "A")

    # Panel B: Validation ROC-AUC
    ax = axes[0, 1]
    for r in exps:
        h = pd.DataFrame(r["history"])
        c = mode_colors[r["mode"]]
        ax.plot(h["epoch"], h["val_roc_auc"], color=c, lw=2.3, marker="o", markersize=5, label=mode_labels[r["mode"]])
        best_row = h[h["epoch"] == r["best_epoch"]]
        if len(best_row):
            ax.scatter(best_row["epoch"], best_row["val_roc_auc"], color=c, marker="*", s=200, edgecolor="white", linewidth=0.8, zorder=6)
    ax.axvline(ft_boundary, color="#64748B", linestyle=":", lw=1.2, zorder=1)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation ROC-AUC (Fold 0)")
    ax.set_title("Unseen-Patient Validation ROC-AUC (★ Best)", pad=8)
    ax.set_ylim(0.765, 0.965)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=7.6)
    panel_label(ax, "B")

    # Panel C: Validation PR-AUC
    ax = axes[1, 0]
    for r in exps:
        h = pd.DataFrame(r["history"])
        c = mode_colors[r["mode"]]
        ax.plot(h["epoch"], h["val_pr_auc"], color=c, lw=2.3, marker="s", markersize=4.5, label=mode_labels[r["mode"]])
        best_row = h[h["epoch"] == r["best_epoch"]]
        if len(best_row):
            ax.scatter(best_row["epoch"], best_row["val_pr_auc"], color=c, marker="*", s=200, edgecolor="white", linewidth=0.8, zorder=6)
    ax.axvline(ft_boundary, color="#64748B", linestyle=":", lw=1.2, zorder=1)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation PR-AUC (Fold 0)")
    ax.set_title("Unseen-Patient Validation PR-AUC (★ Best)", pad=8)
    ax.set_ylim(0.835, 0.975)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=7.6)
    panel_label(ax, "C")

    # Panel D: Locked External Test ROC-AUC & Weighted F1 with Patient-Clustered 95% CIs
    ax = axes[1, 1]
    modes = [r["mode"] for r in exps]
    x = np.arange(len(modes))
    w = 0.34
    roc_v = [r["ext_cal_thr_macro"]["roc_auc"] for r in exps]
    roc_lo = [v - r["ext_patient_bootstrap_ci"]["roc_auc"]["ci_low"] for v, r in zip(roc_v, exps)]
    roc_hi = [r["ext_patient_bootstrap_ci"]["roc_auc"]["ci_high"] - v for v, r in zip(roc_v, exps)]
    wf1_v = [r["ext_cal_thr_macro"]["weighted_f1"] for r in exps]
    wf1_lo = [v - r["ext_patient_bootstrap_ci"]["weighted_f1"]["ci_low"] for v, r in zip(wf1_v, exps)]
    wf1_hi = [r["ext_patient_bootstrap_ci"]["weighted_f1"]["ci_high"] - v for v, r in zip(wf1_v, exps)]

    b1 = ax.bar(x - w / 2, roc_v, w, yerr=[roc_lo, roc_hi], capsize=4, color=NAVY, error_kw={"ecolor": "#1E293B", "lw": 1.2}, label="ROC-AUC (95% CI)", zorder=3)
    b2 = ax.bar(x + w / 2, wf1_v, w, yerr=[wf1_lo, wf1_hi], capsize=4, color=CORAL, error_kw={"ecolor": "#1E293B", "lw": 1.2}, label="Weighted F1 (95% CI)", zorder=3)
    for bars, vals, his in [(b1, roc_v, roc_hi), (b2, wf1_v, wf1_hi)]:
        for bar, v, hi in zip(bars, vals, his):
            ax.text(bar.get_x() + bar.get_width() / 2, v + hi + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#0F172A")
    ax.set_xticks(x)
    ax.set_xticklabels([PRETTY_MODE[m] for m in modes], fontsize=9)
    ax.set_ylim(0.35, 1.15)
    ax.set_ylabel("Score")
    ax.set_title(f"Locked External Test ({audit['n_external_prelim_patients']} Unseen Patients, 4× TTA)", pad=8)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", ncol=2, fontsize=8.2)
    panel_label(ax, "D")

    fig.subplots_adjust(hspace=0.46, wspace=0.25)

    fig.suptitle("End-to-End PyTorch Training Dynamics & Ablation (Foreground-Normalized + EMA + HF-Haar)",
                 fontsize=13.2, fontweight="bold", y=1.01, color="#0F172A")
    fig.savefig(FIG / "fig2_e2e_training_dynamics.png")
    plt.close(fig)


def fig3_cv_ablation_forest(audit: dict) -> None:
    cv_res = json.loads((ART / "cv_ablation_results.json").read_text(encoding="utf-8"))
    exps = sorted(cv_res["experiments"], key=lambda r: r["ext_cal_thr_macro"]["roc_auc"])
    labels = [PRETTY_EXP.get(r["name"], r["name"]) for r in exps]
    y = np.arange(len(exps))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 6.2), sharey=True)
    fig.subplots_adjust(wspace=0.14)

    for ax, key, title, xlabel in [
        (ax1, "roc_auc", "ROC-AUC (95% Patient-Clustered CI)", "ROC-AUC"),
        (ax2, "weighted_f1", "Weighted F1 — Official Metric (95% CI)", "Weighted F1"),
    ]:
        oof_v = [r["oof_cal_thr_macro"][key] for r in exps]
        ext_v = [r["ext_cal_thr_macro"][key] for r in exps]
        lo = [v - r["ext_patient_bootstrap_ci"][key]["ci_low"] for v, r in zip(ext_v, exps)]
        hi = [r["ext_patient_bootstrap_ci"][key]["ci_high"] - v for v, r in zip(ext_v, exps)]

        for yi, ov, ev in zip(y, oof_v, ext_v):
            ax.plot([ov, ev], [yi, yi], color="#CBD5E1", lw=2.2, zorder=2)
        ax.errorbar(ext_v, y, xerr=[lo, hi], fmt="o", color=CORAL, ecolor=CORAL, elinewidth=1.6,
                    capsize=3.5, markersize=7.5, zorder=4, label=f"External Test ({audit['n_external_prelim_patients']} unseen pts)")
        ax.scatter(oof_v, y, color=NAVY, marker="D", s=48, zorder=5,
                   label=f"5-Fold OOF ({audit['training_patient_clusters']} clusters)")
        for yi, ov, ev, h in zip(y, oof_v, ext_v, hi):
            tx = max(ev + h, ov) + 0.014
            ax.text(tx, yi, f"{ev:.3f}", va="center", ha="left", fontsize=8.1, color="#0F172A", fontweight="bold")
        ax.set_xlabel(xlabel)
        ax.set_title(title, pad=10)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0.40 if key == "roc_auc" else 0.42, 1.03)

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9.3)
    handles, leg_labels = ax1.get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", bbox_to_anchor=(0.56, 0.01), ncol=2, fontsize=9.2)
    panel_label(ax1, "A", x=-0.05)
    panel_label(ax2, "B", x=-0.05)

    fig.suptitle("5-Fold Patient-Cluster CV vs Locked External Test Ablation Forest Plot",
                 fontsize=13.5, fontweight="bold", y=1.01, color="#0F172A")
    fig.savefig(FIG / "fig3_cv_ablation_forest.png")
    plt.close(fig)


def fig4_roc_pr_confusion_best(audit: dict) -> None:
    cv_res = json.loads((ART / "cv_ablation_results.json").read_text(encoding="utf-8"))
    best_name = cv_res["best_selected_by_oof_pr_auc"]
    best_meta = [r for r in cv_res["experiments"] if r["name"] == best_name][0]
    df_p = pd.read_csv(ART / "cv_best_ext_predictions.csv")
    y_t = df_p["label"].values.astype(int)
    p = df_p["prob_cal"].values.astype(float)
    thr = float(best_meta["thr_macro_f1_oof"])

    # Patient-clustered ROC band
    rng = np.random.default_rng(42)
    pts = df_p["patient_id"].unique()
    gmap = {g: np.where(df_p["patient_id"].values == g)[0] for g in pts}
    fpr_grid = np.linspace(0, 1, 150)
    tprs = []
    for _ in range(400):
        idx = np.concatenate([gmap[pts[k]] for k in rng.integers(0, len(pts), len(pts))])
        if len(np.unique(y_t[idx])) < 2:
            continue
        f_i, t_i, _ = roc_curve(y_t[idx], p[idx])
        tprs.append(np.interp(fpr_grid, f_i, t_i))
    tprs = np.asarray(tprs)
    tpr_lo, tpr_hi = np.quantile(tprs, 0.025, axis=0), np.quantile(tprs, 0.975, axis=0)

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.4))
    fig.subplots_adjust(wspace=0.30)

    # Panel A: ROC
    fpr, tpr, _ = roc_curve(y_t, p)
    auc = roc_auc_score(y_t, p)
    ci = best_meta["ext_patient_bootstrap_ci"]["roc_auc"]
    axes[0].fill_between(fpr_grid, tpr_lo, tpr_hi, color=NAVY, alpha=0.14, label="95% Patient-Cluster CI")
    axes[0].plot(fpr, tpr, color=NAVY, lw=2.4, label=f"AUC = {auc:.3f} [{ci['ci_low']:.3f}, {ci['ci_high']:.3f}]")
    axes[0].plot([0, 1], [0, 1], "--", color="#94A3B8", lw=1.2, label="Chance (0.500)")
    axes[0].set_xlabel("False Positive Rate (1 − Specificity)")
    axes[0].set_ylabel("True Positive Rate (Sensitivity)")
    axes[0].set_title("ROC Curve", pad=8)
    axes[0].legend(loc="lower right", fontsize=8.3)
    panel_label(axes[0], "A")

    # Panel B: PR
    prec, rec, _ = precision_recall_curve(y_t, p)
    ap = average_precision_score(y_t, p)
    prev = float(y_t.mean())
    axes[1].plot(rec, prec, color=TEAL, lw=2.4, label=f"PR-AUC = {ap:.3f}")
    axes[1].axhline(prev, linestyle="--", color="#94A3B8", lw=1.2, label=f"Prevalence baseline ({prev:.2f})")
    axes[1].set_xlabel("Recall (ALL Sensitivity)")
    axes[1].set_ylabel("Precision (ALL PPV)")
    axes[1].set_title("Precision-Recall Curve", pad=8)
    axes[1].set_ylim(0.55, 1.03)
    axes[1].legend(loc="lower left", fontsize=8.3)
    panel_label(axes[1], "B")

    # Panel C: Confusion Matrix with counts + row-normalized %
    cm = confusion_matrix(y_t, (p >= thr).astype(int), labels=[0, 1])
    cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100.0
    im = axes[2].imshow(cm_pct, cmap="Blues", vmin=0, vmax=100)
    axes[2].set_xticks([0, 1])
    axes[2].set_xticklabels(["Pred HEM", "Pred ALL"], fontweight="bold")
    axes[2].set_yticks([0, 1])
    axes[2].set_yticklabels(["True HEM\n(n=648)", "True ALL\n(n=1,172)"], fontweight="bold")
    axes[2].set_title(f"Confusion Matrix (t = {thr:.2f})", pad=8)
    axes[2].grid(False)
    for i in range(2):
        for j in range(2):
            col = "white" if cm_pct[i, j] > 55 else "#0F172A"
            axes[2].text(j, i, f"{cm[i, j]:,}\n({cm_pct[i, j]:.1f}%)",
                         ha="center", va="center", fontsize=11, fontweight="bold", color=col)
    cb = fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
    cb.set_label("Row %", fontsize=8.8)
    panel_label(axes[2], "C")

    fig.suptitle(f"External Test Performance ({audit['n_external_prelim_patients']} Unseen Patients) — {PRETTY_EXP.get(best_name, best_name)}",
                 fontsize=13.0, fontweight="bold", y=1.04, color="#0F172A")
    fig.savefig(FIG / "fig4_roc_pr_confusion_best.png")
    plt.close(fig)


def fig5_calibration_and_patients(audit: dict) -> None:
    cv_res = json.loads((ART / "cv_ablation_results.json").read_text(encoding="utf-8"))
    best_name = cv_res["best_selected_by_oof_pr_auc"]
    best_meta = [r for r in cv_res["experiments"] if r["name"] == best_name][0]
    df_p = pd.read_csv(ART / "cv_best_ext_predictions.csv")
    y_t = df_p["label"].values.astype(int)
    p_raw = df_p["prob_raw"].values.astype(float)
    p_cal = df_p["prob_cal"].values.astype(float)
    thr = float(best_meta["thr_macro_f1_oof"])

    fig = plt.figure(figsize=(13.6, 5.6))
    gs = gridspec.GridSpec(2, 2, height_ratios=[3.2, 1.0], width_ratios=[1.0, 1.3], hspace=0.14, wspace=0.28)
    ax_rel = fig.add_subplot(gs[0, 0])
    ax_hist = fig.add_subplot(gs[1, 0], sharex=ax_rel)
    ax_pat = fig.add_subplot(gs[:, 1])

    # Panel A: Reliability Diagram + Density Histogram
    ax_rel.plot([0, 1], [0, 1], "--", color="#94A3B8", lw=1.3, label="Perfect calibration")
    bins = np.linspace(0, 1, 11)
    for lbl, pr, col, mk in [
        (f"Raw (ECE={expected_calibration_error(y_t, p_raw, 15):.3f})", p_raw, SLATE, "o"),
        (f"Temp-scaled (ECE={expected_calibration_error(y_t, p_cal, 15):.3f})", p_cal, NAVY, "s"),
    ]:
        xs, ys = [], []
        for i in range(10):
            m = (pr >= bins[i]) & (pr <= bins[i + 1] if i == 9 else pr < bins[i + 1])
            if m.sum() >= 10:
                xs.append(pr[m].mean())
                ys.append(y_t[m].mean())
        ax_rel.plot(xs, ys, color=col, marker=mk, lw=2.2, markersize=6, label=lbl)
    ax_rel.set_ylabel("Empirical Fraction ALL")
    ax_rel.set_title("Probability Calibration (External Test)", pad=10)
    ax_rel.legend(loc="upper left")
    plt.setp(ax_rel.get_xticklabels(), visible=False)
    panel_label(ax_rel, "A")

    ax_hist.hist(p_cal[y_t == 0], bins=20, range=(0, 1), color=TEAL, alpha=0.55, label="HEM")
    ax_hist.hist(p_cal[y_t == 1], bins=20, range=(0, 1), color=CORAL, alpha=0.55, label="ALL")
    ax_hist.axvline(thr, color="#0F172A", linestyle="--", lw=1.2, label=f"t={thr:.2f}")
    ax_hist.set_xlabel("Predicted P(ALL)")
    ax_hist.set_ylabel("Cells")
    ax_hist.legend(loc="upper left", fontsize=7.6, ncol=3)

    # Panel B: Per-patient accuracy lollipop across all 27 unseen patients
    pat_df = per_patient_summary(df_p.rename(columns={"prob_cal": "prob"}), threshold=thr)
    pat_df = pat_df.sort_values(["label", "cell_accuracy"], ascending=[True, True]).reset_index(drop=True)
    y_p = np.arange(len(pat_df))
    for i, r in pat_df.iterrows():
        col = CORAL if r["label"] == 1 else TEAL
        ax_pat.plot([0, r["cell_accuracy"]], [i, i], color=col, lw=1.8, alpha=0.75, zorder=2)
    sizes = 25 + 1.4 * np.sqrt(pat_df["n_cells"].values) * 8
    cols = [CORAL if l == 1 else TEAL for l in pat_df["label"].values]
    ax_pat.scatter(pat_df["cell_accuracy"], y_p, c=cols, s=sizes, zorder=4, edgecolor="white", linewidth=0.7)
    ax_pat.axvline(0.5, color="#94A3B8", linestyle="--", lw=1.1, zorder=1, label="50% chance")
    # Visual separator between HEM and ALL patients
    n_hem = int((pat_df["label"] == 0).sum())
    ax_pat.axhline(n_hem - 0.5, color="#475569", linestyle=":", lw=1.1)
    ax_pat.set_yticks(y_p)
    ax_pat.set_yticklabels([f"{r['patient_id']} (n={r['n_cells']})" for _, r in pat_df.iterrows()], fontsize=7.6)
    ax_pat.set_xlim(0, 1.08)
    ax_pat.set_xlabel("Per-Patient Cell Classification Accuracy")
    ax_pat.set_title(f"Per-Patient Performance ({audit['n_external_prelim_patients']} Unseen Patients)", pad=10)
    ax_pat.grid(axis="y", visible=False)
    from matplotlib.lines import Line2D
    legend_elems = [
        Line2D([0], [0], marker="o", color="w", label="Healthy (HEM, n=15 pts)", markerfacecolor=TEAL, markersize=8),
        Line2D([0], [0], marker="o", color="w", label="Malignant (ALL, n=12 pts)", markerfacecolor=CORAL, markersize=8),
    ]
    ax_pat.legend(handles=legend_elems, loc="lower right", fontsize=8.3)
    panel_label(ax_pat, "B", x=-0.07, y=1.02)

    fig.suptitle(f"Calibration & Inter-Patient Heterogeneity — {PRETTY_EXP.get(best_name, best_name)}",
                 fontsize=13.2, fontweight="bold", y=1.01, color="#0F172A")
    fig.savefig(FIG / "fig5_calibration_and_patients.png")
    plt.close(fig)


def fig6_gradcam_clinical_grid() -> None:
    gc = np.load(CACHE / "gradcam_samples.npz", allow_pickle=True)
    imgs = gc["imgs_disp"]
    cams = gc["cams"]
    tags = gc["tags"]
    pids = gc["pids"]
    probs = gc["probs"]
    n = min(8, len(imgs))

    # 2 rows x 4 columns: Row 0 = TP, TP, TN, TN | Row 1 = FP, FP, FN, FN
    fig, axes = plt.subplots(2, 4, figsize=(13.2, 7.0))
    fig.subplots_adjust(wspace=0.08, hspace=0.28, right=0.91)
    tag_colors = {"TP": "#0E7C7B", "TN": "#1B365D", "FP": "#D95F38", "FN": "#B91C1C"}
    tag_full = {
        "TP": "True Positive (ALL→ALL)",
        "TN": "True Negative (HEM→HEM)",
        "FP": "False Positive (HEM→ALL)",
        "FN": "False Negative (ALL→HEM)",
    }

    last_im = None
    for i in range(n):
        ax = axes[i // 4, i % 4]
        img_vis = np.clip(imgs[i] * 1.75, 0, 1)  # gentle display boost only
        ax.imshow(img_vis)
        last_im = ax.imshow(cams[i], cmap="magma", alpha=0.48, vmin=0, vmax=1)
        t = str(tags[i])
        ax.set_title(f"{tag_full[t]}\nPt {pids[i]} · P(ALL)={probs[i]:.2f}",
                     fontsize=9.0, fontweight="bold", color=tag_colors[t], pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor(tag_colors[t])
            sp.set_linewidth(1.8)

    cbar_ax = fig.add_axes([0.925, 0.16, 0.015, 0.68])
    cbar = fig.colorbar(last_im, cax=cbar_ax)
    cbar.set_label("Normalized Grad-CAM Attention", fontsize=9.5)

    fig.suptitle("Grad-CAM Spatial Explainability on Unseen External-Test Cells (C-NMC 2019)",
                 fontsize=13.5, fontweight="bold", y=0.98, color="#0F172A")
    fig.savefig(FIG / "fig6_gradcam_clinical_grid.png")
    plt.close(fig)


def fig7_external_taleqani_validation() -> None:
    tq = json.loads((ART / "taleqani_audit_and_zeroshot.json").read_text(encoding="utf-8"))
    viz = np.load(CACHE / "taleqani_sample_viz.npz", allow_pickle=True)
    fov_df = pd.read_csv(ART / "taleqani_fov_predictions.csv")

    fig = plt.figure(figsize=(14.0, 8.2))
    gs = gridspec.GridSpec(2, 4, height_ratios=[1.0, 1.25], hspace=0.40, wspace=0.28)

    # Top Row (A): Visual Audit — Original FOV vs Broken Official Segmented vs Clean Extracted WBC
    origs, segs, crops, subs = viz["orig"], viz["seg_off"], viz["crop"], viz["subtypes"]
    # Show 2 representative examples (Benign & Pro) across 4 columns? Or show Benign Orig / Benign Crop / Pro Orig / Pro Broken Seg
    # Better: show 4 panels: (0) Benign Original, (1) Benign Clean Crop, (2) Pro Original, (3) Pro Broken Official Seg
    idx_b = int(np.where(subs == "Benign")[0][0]) if "Benign" in subs else 0
    idx_p = int(np.where(subs == "Pro")[0][0]) if "Pro" in subs else len(subs) - 1
    pro_blank_pct = 100.0 * tq["official_segmented_audit"]["Pro"]["blank_rate"]

    top_specs = [
        (origs[idx_b], "Taleqani Original FOV\n(Benign Hematogones)", TEAL),
        (crops[idx_b], "Extracted WBC Crop\n(White Halo Domain Gap)", NAVY),
        (origs[idx_p], "Taleqani Original FOV\n(Pro-B ALL Blast)", CORAL),
        (segs[idx_p], f"Official Segmented/Pro\n({pro_blank_pct:.0f}% Blank Black — Rejected!)", "#B91C1C"),
    ]
    for ci, (im_arr, title, col) in enumerate(top_specs):
        ax = fig.add_subplot(gs[0, ci])
        ax.imshow(im_arr)
        ax.set_title(title, fontsize=9.2, fontweight="bold", color=col, pad=6)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_edgecolor(col); sp.set_linewidth(1.6)
        if ci == 0:
            panel_label(ax, "A", x=-0.16, y=1.08)

    # Bottom Left (B): Zero-Shot ROC Curve (FOV-level)
    ax_roc = fig.add_subplot(gs[1, :2])
    y_t = fov_df["label"].values.astype(int)
    model_specs = [
        ("prob_fusion_zeroshot", "E2E Gated Fusion (Zero-Shot)", NAVY, "-"),
        ("prob_fgnorm_lr", "EffNet-B0 FG-Norm LogReg (Zero-Shot)", TEAL, "--"),
        ("prob_fgnorm_haar_xgb", "FG-Norm EffNet + Haar XGB (Zero-Shot)", CORAL, "-."),
    ]
    for col_name, lbl, col, ls in model_specs:
        if col_name not in fov_df.columns:
            continue
        pr = fov_df[col_name].values.astype(float)
        fpr, tpr, _ = roc_curve(y_t, pr)
        auc = roc_auc_score(y_t, pr)
        ax_roc.plot(fpr, tpr, color=col, lw=2.3, linestyle=ls, label=f"{lbl} (AUC={auc:.3f})")
    ax_roc.plot([0, 1], [0, 1], ":", color="#94A3B8", lw=1.2, label="Chance (0.500)")
    ax_roc.set_xlabel("False Positive Rate (1 − Benign Specificity)")
    ax_roc.set_ylabel("True Positive Rate (ALL Sensitivity)")
    ax_roc.set_title(f"Zero-Shot Cross-Hospital ROC (n={tq['n_evaluated_fovs']:,} Unique FOVs)", pad=8)
    ax_roc.legend(loc="lower right", fontsize=8.4)
    panel_label(ax_roc, "B", x=-0.08, y=1.06)

    # Bottom Right (C): Per-Subtype Detection Rate (Specificity for Benign, Sensitivity for Early/Pre/Pro)
    ax_sub = fig.add_subplot(gs[1, 2:])
    sub_order = ["Benign", "Early", "Pre", "Pro"]
    sub_labels = ["Benign\n(Specificity)", "Early Pre-B\n(Sensitivity)", "Pre-B\n(Sensitivity)", "Pro-B\n(Sensitivity)"]
    x = np.arange(len(sub_order))
    w = 0.26
    zs_keys = [
        ("e2e_fusion", "E2E Gated Fusion", NAVY),
        ("cv_effnet_fgnorm_logreg", "EffNet FG-Norm LR", TEAL),
        ("cv_fgnorm_haar_xgb", "FG-Norm + Haar XGB", CORAL),
    ]
    for idx_m, (zk, lbl, col) in enumerate(zs_keys):
        if zk not in tq["zeroshot_results"]:
            continue
        vals = [tq["zeroshot_results"][zk]["fov_subtype_accuracy"][s] for s in sub_order]
        bars = ax_sub.bar(x + (idx_m - 1) * w, vals, w, color=col, label=lbl, zorder=3)
        for bar, v in zip(bars, vals):
            ax_sub.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v*100:.0f}%",
                        ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#0F172A")
    ax_sub.set_xticks(x)
    ax_sub.set_xticklabels(sub_labels, fontsize=8.8)
    ax_sub.set_ylim(0, 1.16)
    ax_sub.set_ylabel("Zero-Shot Detection Rate")
    ax_sub.set_title("Per-Subtype Zero-Shot Accuracy (No Taleqani Training)", pad=8)
    ax_sub.grid(axis="x", visible=False)
    ax_sub.legend(loc="upper right", fontsize=7.8)
    panel_label(ax_sub, "C", x=-0.10, y=1.06)

    fig.suptitle("Cross-Institutional Zero-Shot External Validation — Taleqani Hospital ALL Dataset",
                 fontsize=13.5, fontweight="bold", y=0.99, color="#0F172A")
    fig.savefig(FIG / "fig7_external_taleqani_validation.png")
    plt.close(fig)


def main() -> None:
    apply_pub_style()
    FIG.mkdir(parents=True, exist_ok=True)
    # Remove stale legacy figures cleanly
    for old_png in FIG.glob("*.png"):
        if not old_png.name.startswith("fig"):
            old_png.unlink()

    audit = json.loads((ART / "audit_report.json").read_text(encoding="utf-8"))
    fig1_dataset_audit_and_shift(audit)
    fig2_e2e_training_dynamics(audit)
    fig3_cv_ablation_forest(audit)
    fig4_roc_pr_confusion_best(audit)
    fig5_calibration_and_patients(audit)
    fig6_gradcam_clinical_grid()
    fig7_external_taleqani_validation()

    outs = sorted(FIG.glob("fig*.png"))
    print(f"Generated {len(outs)} publication-grade 300 DPI figures:")
    for p in outs:
        print(f"  {p.name:42s} ({p.stat().st_size/1024:.0f} KB)")


if __name__ == "__main__":
    main()
