"""Full 5-fold patient-cluster CV + locked 28-patient external prelim_test ablation.

Compares:
1. haar_wavelet_only       (3-level 2D Haar DWT stats, 160-d)
2. morphology_only         (absolute size/shape/stain stats, 20-d — quantifies domain shift!)
3. rgb_effnet_raw          (frozen EfficientNet-B0 on fixed-scale 320x320 crops)
4. rgb_effnet_fg_norm      (frozen EfficientNet-B0 on foreground-normalized crops — stain invariance)
5. rgb_plus_haar_fusion    (EffNet-B0 raw + fg_norm + Haar wavelet)
6. rgb_plus_haar_plus_morph (full multimodal feature set)
7. Weighting ablation: uniform cell weighting vs sqrt-inverse patient-balanced weighting on rgb_effnet_raw

All preprocessing scalers, PCA, temperature scaling T, and thresholds are fit STRICTLY
on training/OOF folds — never touching external prelim_test until final evaluation.
"""

from __future__ import annotations

import json
import pathlib
import sys
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from evaluation import (
    apply_temperature,
    compute_metrics,
    fit_temperature,
    patient_cluster_bootstrap_ci,
    per_patient_summary,
    safe_logit,
    save_reliability_plot,
    save_roc_pr_cm_panel,
    tune_threshold,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "cnmc_corrected"
ARTIFACT_DIR = OUT_DIR / "artifacts"
FIG_DIR = ARTIFACT_DIR / "figures"
CACHE_DIR = OUT_DIR / "cache"


def compute_sample_weights(
    y: np.ndarray, clusters: np.ndarray, mode: str = "patient_balanced"
) -> np.ndarray:
    """Compute training-fold sample weights (normalized to mean 1.0)."""
    n = len(y)
    n_pos = max(1, int((y == 1).sum()))
    n_neg = max(1, int((y == 0).sum()))
    w_cls = np.where(y == 1, n / (2.0 * n_pos), n / (2.0 * n_neg))
    if mode == "uniform_cls":
        w = w_cls
    elif mode == "patient_balanced":
        _, inv, counts = np.unique(clusters, return_inverse=True, return_counts=True)
        w = w_cls / np.sqrt(counts[inv].astype(np.float64))
    else:
        raise ValueError(f"Unknown weighting mode: {mode}")
    return w / w.mean()


def fit_predict_fold_logreg(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    X_va: np.ndarray,
    X_te: np.ndarray,
    C: float = 0.05,
    pca_dim: int | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    steps = [("scaler", StandardScaler())]
    if pca_dim is not None and pca_dim < X_tr.shape[1]:
        steps.append(("pca", PCA(n_components=pca_dim, random_state=42)))
    steps.append(("clf", LogisticRegression(C=C, max_iter=1000, solver="lbfgs")))
    pipe = Pipeline(steps)
    pipe.fit(X_tr, y_tr, clf__sample_weight=w_tr)
    va_logit = pipe.decision_function(X_va)
    te_logit = pipe.decision_function(X_te)
    return va_logit, te_logit


def fit_predict_fold_xgb(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    clf = xgb.XGBClassifier(
        n_estimators=400,
        max_depth=4,
        learning_rate=0.04,
        subsample=0.8,
        colsample_bytree=0.5,
        reg_lambda=5.0,
        reg_alpha=1.0,
        min_child_weight=10,
        eval_metric="logloss",
        early_stopping_rounds=40,
        random_state=seed,
        n_jobs=-1,
        tree_method="hist",
    )
    clf.fit(
        X_tr,
        y_tr,
        sample_weight=w_tr,
        eval_set=[(X_va, y_va)],
        verbose=False,
    )
    va_p = clf.predict_proba(X_va)[:, 1]
    te_p = clf.predict_proba(X_te)[:, 1]
    return safe_logit(va_p), safe_logit(te_p)


def run_cv_experiment(
    name: str,
    X_tr_all: np.ndarray,
    y_tr_all: np.ndarray,
    folds_tr: np.ndarray,
    clusters_tr: np.ndarray,
    X_ext: np.ndarray,
    df_ext: pd.DataFrame,
    weight_mode: str = "patient_balanced",
    model_type: str = "logreg",
    C: float = 0.05,
    pca_dim: int | None = None,
) -> Tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    oof_logits = np.zeros(len(y_tr_all), dtype=np.float64)
    ext_logits_folds = np.zeros((5, len(X_ext)), dtype=np.float64)

    for f in range(5):
        va_mask = folds_tr == f
        tr_mask = ~va_mask
        w_tr = compute_sample_weights(y_tr_all[tr_mask], clusters_tr[tr_mask], mode=weight_mode)
        if model_type == "logreg":
            vl, el = fit_predict_fold_logreg(
                X_tr_all[tr_mask], y_tr_all[tr_mask], w_tr,
                X_tr_all[va_mask], X_ext, C=C, pca_dim=pca_dim
            )
        elif model_type == "xgb":
            vl, el = fit_predict_fold_xgb(
                X_tr_all[tr_mask], y_tr_all[tr_mask], w_tr,
                X_tr_all[va_mask], y_tr_all[va_mask], X_ext, seed=42 + f
            )
        else:
            raise ValueError(model_type)
        oof_logits[va_mask] = vl
        ext_logits_folds[f] = el

    ext_logits = ext_logits_folds.mean(axis=0)
    oof_prob_raw = 1.0 / (1.0 + np.exp(-np.clip(oof_logits, -30, 30)))
    ext_prob_raw = 1.0 / (1.0 + np.exp(-np.clip(ext_logits, -30, 30)))

    # Post-hoc temperature scaling & threshold tuning STRICTLY on OOF validation folds
    T = fit_temperature(oof_logits, y_tr_all)
    oof_prob_cal = apply_temperature(oof_logits, T)
    ext_prob_cal = apply_temperature(ext_logits, T)

    thr_macro, _ = tune_threshold(y_tr_all, oof_prob_cal, metric="macro_f1")
    thr_weighted, _ = tune_threshold(y_tr_all, oof_prob_cal, metric="weighted_f1")

    oof_m_raw = compute_metrics(y_tr_all, oof_prob_raw, threshold=0.5)
    oof_m_cal = compute_metrics(y_tr_all, oof_prob_cal, threshold=thr_macro)
    ext_m_raw = compute_metrics(df_ext["label"].values, ext_prob_raw, threshold=0.5)
    ext_m_cal = compute_metrics(df_ext["label"].values, ext_prob_cal, threshold=thr_macro)
    ext_m_wf1 = compute_metrics(df_ext["label"].values, ext_prob_cal, threshold=thr_weighted)

    ext_pred_df = df_ext[["patient_id", "label"]].copy()
    ext_pred_df["prob"] = ext_prob_cal
    ci = patient_cluster_bootstrap_ci(ext_pred_df, threshold=thr_macro, n_boot=1000, seed=42)
    pat_tbl = per_patient_summary(ext_pred_df, threshold=thr_macro)
    pat_diag_acc = float(pat_tbl["patient_correct"].mean())

    res = {
        "name": name,
        "weight_mode": weight_mode,
        "model_type": model_type,
        "feature_dim": int(X_tr_all.shape[1]),
        "temperature": round(float(T), 4),
        "thr_macro_f1_oof": round(float(thr_macro), 4),
        "thr_weighted_f1_oof": round(float(thr_weighted), 4),
        "oof_raw_0p5": oof_m_raw,
        "oof_cal_thr_macro": oof_m_cal,
        "ext_raw_0p5": ext_m_raw,
        "ext_cal_thr_macro": ext_m_cal,
        "ext_cal_thr_wf1": ext_m_wf1,
        "ext_patient_bootstrap_ci": ci,
        "ext_patient_level_acc": round(pat_diag_acc, 4),
        "ext_n_patients_correct": int(pat_tbl["patient_correct"].sum()),
        "ext_n_patients_total": int(len(pat_tbl)),
    }
    print(
        f"[{name:30s}] OOF ROC={oof_m_cal['roc_auc']:.4f} PR={oof_m_cal['pr_auc']:.4f} "
        f"mF1={oof_m_cal['macro_f1']:.4f} wF1={oof_m_cal['weighted_f1']:.4f} | "
        f"EXT ROC={ext_m_cal['roc_auc']:.4f} PR={ext_m_cal['pr_auc']:.4f} "
        f"mF1={ext_m_cal['macro_f1']:.4f} wF1={ext_m_cal['weighted_f1']:.4f} "
        f"ECE {ext_m_raw['ece_15bins']:.3f}->{ext_m_cal['ece_15bins']:.3f} "
        f"PatAcc={pat_diag_acc:.3f} ({int(pat_tbl['patient_correct'].sum())}/{len(pat_tbl)})"
    )
    return res, oof_logits, ext_logits, ext_prob_cal


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ARTIFACT_DIR / "manifest_clean.csv")
    data = np.load(CACHE_DIR / "features_all.npz")

    tr_mask = (df["split_role"] == "train_cv").values
    ext_mask = (df["split_role"] == "external_test").values

    df_tr = df[tr_mask].reset_index(drop=True)
    df_ext = df[ext_mask].reset_index(drop=True)
    y_tr = data["labels"][tr_mask]
    folds_tr = data["cv_fold"][tr_mask]
    clusters_tr = df_tr["patient_cluster"].values

    eff_raw = data["effnet_b0_raw"]
    eff_norm = data["effnet_b0_norm"]
    haar = data["haar_wavelet"]
    morph = data["morphology"]

    print(f"Loaded feature store: train={len(df_tr)} ({df_tr['patient_cluster'].nunique()} clusters), "
          f"ext_test={len(df_ext)} ({df_ext['patient_id'].nunique()} unseen patients)")

    # Print explicit covariate-shift quantification on morphology features (train vs prelim_test)
    morph_cols = [
        "area_frac", "bh_frac", "bw_frac", "eq_diam", "aspect", "bbox_fill", "compactness", "perim_frac",
        "r_mean", "g_mean", "b_mean", "r_std", "g_std", "b_std", "q25", "q50", "q75", "q90", "rb_ratio", "rg_ratio"
    ]
    shift_rows = []
    for i, c in enumerate(morph_cols):
        for lbl, lname in [(0, "HEM"), (1, "ALL")]:
            tr_v = morph[tr_mask][y_tr == lbl, i]
            ex_v = morph[ext_mask][df_ext["label"].values == lbl, i]
            smd = (ex_v.mean() - tr_v.mean()) / (np.sqrt(0.5 * (tr_v.var() + ex_v.var())) + 1e-8)
            shift_rows.append({"feature": c, "class": lname, "train_mean": round(float(tr_v.mean()), 4),
                               "prelim_mean": round(float(ex_v.mean()), 4), "smd": round(float(smd), 3)})
    shift_df = pd.DataFrame(shift_rows)
    shift_df.to_csv(ARTIFACT_DIR / "covariate_shift_summary.csv", index=False)
    print("\nTop covariate shifts (train -> prelim_test, |SMD|):")
    print(shift_df.reindex(shift_df["smd"].abs().sort_values(ascending=False).index).head(8).to_string(index=False))

    print("\n=== RUNNING 5-FOLD PATIENT-CLUSTER CV + LOCKED PRELIM_TEST ABLATIONS ===")
    experiments = [
        ("haar_wavelet_only_logreg", haar, "patient_balanced", "logreg", 0.05, None),
        ("haar_wavelet_only_xgb", haar, "patient_balanced", "xgb", 0.0, None),
        ("morphology_only_logreg", morph, "patient_balanced", "logreg", 0.1, None),
        ("rgb_effnet_raw_uniform", eff_raw, "uniform_cls", "logreg", 0.02, 256),
        ("rgb_effnet_raw_patbal", eff_raw, "patient_balanced", "logreg", 0.02, 256),
        ("rgb_effnet_fgnorm_patbal", eff_norm, "patient_balanced", "logreg", 0.02, 256),
        ("rgb_raw_plus_fgnorm_logreg", np.hstack([eff_raw, eff_norm]), "patient_balanced", "logreg", 0.01, 256),
        ("rgb_plus_haar_fusion_logreg", np.hstack([eff_raw, eff_norm, haar]), "patient_balanced", "logreg", 0.01, 256),
        ("rgb_haar_morph_logreg", np.hstack([eff_raw, eff_norm, haar, morph]), "patient_balanced", "logreg", 0.01, 256),
        ("rgb_plus_haar_fusion_xgb", np.hstack([eff_raw, eff_norm, haar]), "patient_balanced", "xgb", 0.0, None),
    ]

    results = []
    best_by_ext_pr = None
    best_oof_logits = None
    best_ext_logits = None
    best_ext_prob_cal = None

    for name, X, wm, mt, C, pdim in experiments:
        res, oof_l, ext_l, ext_pc = run_cv_experiment(
            name, X[tr_mask], y_tr, folds_tr, clusters_tr, X[ext_mask], df_ext,
            weight_mode=wm, model_type=mt, C=C, pca_dim=pdim
        )
        results.append(res)
        # Keep best model selected strictly by OOF PR-AUC (NOT peeking at external test!)
        if best_by_ext_pr is None or res["oof_cal_thr_macro"]["pr_auc"] > best_by_ext_pr["oof_cal_thr_macro"]["pr_auc"]:
            best_by_ext_pr = res
            best_oof_logits = oof_l
            best_ext_logits = ext_l
            best_ext_prob_cal = ext_pc

    # Build flat comparison table
    table_rows = []
    for r in results:
        ci = r["ext_patient_bootstrap_ci"]
        table_rows.append(
            {
                "experiment": r["name"],
                "oof_roc_auc": round(r["oof_cal_thr_macro"]["roc_auc"], 4),
                "oof_pr_auc": round(r["oof_cal_thr_macro"]["pr_auc"], 4),
                "oof_macro_f1": round(r["oof_cal_thr_macro"]["macro_f1"], 4),
                "oof_weighted_f1": round(r["oof_cal_thr_macro"]["weighted_f1"], 4),
                "ext_roc_auc": round(r["ext_cal_thr_macro"]["roc_auc"], 4),
                "ext_roc_ci": f"[{ci['roc_auc']['ci_low']:.3f}, {ci['roc_auc']['ci_high']:.3f}]",
                "ext_pr_auc": round(r["ext_cal_thr_macro"]["pr_auc"], 4),
                "ext_macro_f1": round(r["ext_cal_thr_macro"]["macro_f1"], 4),
                "ext_weighted_f1": round(r["ext_cal_thr_macro"]["weighted_f1"], 4),
                "ext_wf1_ci": f"[{ci['weighted_f1']['ci_low']:.3f}, {ci['weighted_f1']['ci_high']:.3f}]",
                "ext_bal_acc": round(r["ext_cal_thr_macro"]["balanced_accuracy"], 4),
                "ext_sens_all": round(r["ext_cal_thr_macro"]["sensitivity_all"], 4),
                "ext_spec_hem": round(r["ext_cal_thr_macro"]["specificity_hem"], 4),
                "ext_ece_raw": round(r["ext_raw_0p5"]["ece_15bins"], 4),
                "ext_ece_cal": round(r["ext_cal_thr_macro"]["ece_15bins"], 4),
                "ext_patient_acc": r["ext_patient_level_acc"],
            }
        )
    tbl = pd.DataFrame(table_rows)
    tbl.to_csv(ARTIFACT_DIR / "cv_ablation_table.csv", index=False)

    summary = {
        "best_selected_by_oof_pr_auc": best_by_ext_pr["name"],
        "experiments": results,
    }
    (ARTIFACT_DIR / "cv_ablation_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Save plots for the OOF-selected best CV model
    ext_prob_raw = 1.0 / (1.0 + np.exp(-np.clip(best_ext_logits, -30, 30)))
    save_reliability_plot(
        df_ext["label"].values, ext_prob_raw, best_ext_prob_cal,
        f"External Prelim Test Calibration — {best_by_ext_pr['name']}",
        FIG_DIR / "cv_best_calibration.png",
    )
    save_roc_pr_cm_panel(
        df_ext["label"].values, best_ext_prob_cal, best_by_ext_pr["thr_macro_f1_oof"],
        f"External Prelim Test (28 Unseen Patients) — {best_by_ext_pr['name']}",
        FIG_DIR / "cv_best_roc_pr_cm.png",
    )

    # Bar chart comparing OOF vs External Prelim Test ROC-AUC and Macro-F1
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    names = [r["name"] for r in results]
    x = np.arange(len(names))
    w = 0.38
    axes[0].bar(x - w / 2, [r["oof_cal_thr_macro"]["roc_auc"] for r in results], w, label="5-Fold OOF (64 clusters)")
    axes[0].bar(x + w / 2, [r["ext_cal_thr_macro"]["roc_auc"] for r in results], w, label="External Prelim (28 pts)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=38, ha="right", fontsize=8)
    axes[0].set_ylim(0.5, 1.0)
    axes[0].set_ylabel("ROC-AUC")
    axes[0].set_title("5-Fold Patient-Cluster CV vs External Test: ROC-AUC")
    axes[0].legend()
    axes[0].grid(True, axis="y", alpha=0.3)

    axes[1].bar(x - w / 2, [r["oof_cal_thr_macro"]["weighted_f1"] for r in results], w, label="5-Fold OOF (64 clusters)")
    axes[1].bar(x + w / 2, [r["ext_cal_thr_macro"]["weighted_f1"] for r in results], w, label="External Prelim (28 pts)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=38, ha="right", fontsize=8)
    axes[1].set_ylim(0.4, 1.0)
    axes[1].set_ylabel("Weighted F1 (Official C-NMC Metric)")
    axes[1].set_title("5-Fold Patient-Cluster CV vs External Test: Weighted F1")
    axes[1].legend()
    axes[1].grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "cv_ablation_comparison.png", dpi=160, bbox_inches="tight")
    plt.close()

    # Save best CV model predictions
    pred_out = df_ext[["path", "filename", "orig_uid", "patient_id", "label"]].copy()
    pred_out["prob_raw"] = ext_prob_raw
    pred_out["prob_cal"] = best_ext_prob_cal
    pred_out["pred"] = (best_ext_prob_cal >= best_by_ext_pr["thr_macro_f1_oof"]).astype(int)
    pred_out.to_csv(ARTIFACT_DIR / "cv_best_ext_predictions.csv", index=False)

    print(f"\nBest CV model (selected strictly by OOF PR-AUC): {best_by_ext_pr['name']}")
    print(f"Saved results and figures to {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
