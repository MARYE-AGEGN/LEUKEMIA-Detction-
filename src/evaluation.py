"""Evaluation, calibration, patient-clustered bootstrap CI, and plotting utilities."""

from __future__ import annotations

import pathlib
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def safe_logit(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    return logit(p)


def fit_temperature(val_logits: np.ndarray, val_y: np.ndarray) -> float:
    """Fit post-hoc temperature scaling scalar T > 0 minimizing binary NLL on validation set only."""
    z = np.asarray(val_logits, dtype=np.float64)
    y = np.asarray(val_y, dtype=np.float64)

    def nll(log_t: float) -> float:
        t = np.exp(log_t)
        p = np.clip(expit(z / t), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    res = minimize_scalar(nll, bounds=(np.log(0.1), np.log(10.0)), method="bounded")
    return float(np.exp(res.x))


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    return expit(np.asarray(logits, dtype=np.float64) / float(temperature))


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi) if i == n_bins - 1 else (y_prob >= lo) & (y_prob < hi)
        if mask.sum() == 0:
            continue
        ece += (mask.mean()) * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(ece)


def tune_threshold(
    y_true: np.ndarray, y_prob: np.ndarray, metric: str = "macro_f1"
) -> Tuple[float, pd.DataFrame]:
    """Tune binary decision threshold strictly on validation predictions."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    rows = []
    for t in np.linspace(0.05, 0.95, 181):
        yp = (y_prob >= t).astype(int)
        rows.append(
            {
                "threshold": float(t),
                "accuracy": accuracy_score(y_true, yp),
                "balanced_accuracy": balanced_accuracy_score(y_true, yp),
                "macro_f1": f1_score(y_true, yp, average="macro", zero_division=0),
                "weighted_f1": f1_score(y_true, yp, average="weighted", zero_division=0),
            }
        )
    df = pd.DataFrame(rows)
    best = df.sort_values(metric, ascending=False).iloc[0]
    return float(best["threshold"]), df


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_prob >= threshold).astype(int)
    has_both = len(np.unique(y_true)) == 2
    return {
        "n": int(len(y_true)),
        "threshold": float(threshold),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_all": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_hem": float(f1_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "sensitivity_all": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "specificity_hem": float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "precision_all": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "precision_hem": float(precision_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if has_both else float("nan"),
        "pr_auc": float(average_precision_score(y_true, y_prob)) if has_both else float("nan"),
        "brier": float(brier_score_loss(y_true, np.clip(y_prob, 0.0, 1.0))),
        "ece_15bins": expected_calibration_error(y_true, y_prob, n_bins=15),
    }


def patient_cluster_bootstrap_ci(
    df_pred: pd.DataFrame,
    threshold: float,
    prob_col: str = "prob",
    group_col: str = "patient_id",
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """Cluster-bootstrap 95% CIs resampling PATIENTS (not i.i.d. cells) with replacement."""
    rng = np.random.default_rng(seed)
    groups = df_pred[group_col].unique()
    g_to_idx = {g: np.where(df_pred[group_col].values == g)[0] for g in groups}
    y_all = df_pred["label"].values.astype(int)
    p_all = df_pred[prob_col].values.astype(np.float64)

    metrics = {k: [] for k in ["weighted_f1", "macro_f1", "balanced_accuracy", "roc_auc", "pr_auc"]}
    n_g = len(groups)
    for _ in range(n_boot):
        sampled = rng.integers(0, n_g, size=n_g)
        idx = np.concatenate([g_to_idx[groups[k]] for k in sampled])
        yt = y_all[idx]
        yp_p = p_all[idx]
        if len(np.unique(yt)) < 2:
            continue
        yp = (yp_p >= threshold).astype(int)
        metrics["weighted_f1"].append(f1_score(yt, yp, average="weighted", zero_division=0))
        metrics["macro_f1"].append(f1_score(yt, yp, average="macro", zero_division=0))
        metrics["balanced_accuracy"].append(balanced_accuracy_score(yt, yp))
        metrics["roc_auc"].append(roc_auc_score(yt, yp_p))
        metrics["pr_auc"].append(average_precision_score(yt, yp_p))

    out: Dict[str, Dict[str, float]] = {}
    for k, vals in metrics.items():
        arr = np.asarray(vals, dtype=np.float64)
        out[k] = {
            "mean": float(arr.mean()),
            "ci_low": float(np.quantile(arr, 0.025)),
            "ci_high": float(np.quantile(arr, 0.975)),
        }
    return out


def per_patient_summary(
    df_pred: pd.DataFrame, threshold: float, prob_col: str = "prob"
) -> pd.DataFrame:
    df = df_pred.copy()
    df["pred"] = (df[prob_col] >= threshold).astype(int)
    df["correct"] = (df["pred"] == df["label"]).astype(int)
    grp = (
        df.groupby(["patient_id", "label"], as_index=False)
        .agg(
            n_cells=("label", "size"),
            mean_prob=(prob_col, "mean"),
            cell_accuracy=("correct", "mean"),
            frac_pred_all=("pred", "mean"),
        )
        .sort_values(["label", "cell_accuracy"])
        .reset_index(drop=True)
    )
    grp["patient_pred"] = (grp["mean_prob"] >= threshold).astype(int)
    grp["patient_correct"] = (grp["patient_pred"] == grp["label"]).astype(int)
    return grp


def save_reliability_plot(
    y_true: np.ndarray,
    prob_raw: np.ndarray,
    prob_cal: np.ndarray,
    title: str,
    out_path: pathlib.Path,
    n_bins: int = 10,
) -> None:
    plt.figure(figsize=(6, 5))
    plt.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    for label, prob, marker in [
        (f"Raw (ECE={expected_calibration_error(y_true, prob_raw, 15):.3f})", prob_raw, "o"),
        (f"Temp-scaled (ECE={expected_calibration_error(y_true, prob_cal, 15):.3f})", prob_cal, "s"),
    ]:
        bins = np.linspace(0, 1, n_bins + 1)
        xs, ys = [], []
        for i in range(n_bins):
            m = (prob >= bins[i]) & (prob <= bins[i + 1] if i == n_bins - 1 else prob < bins[i + 1])
            if m.sum() >= 5:
                xs.append(prob[m].mean())
                ys.append(y_true[m].mean())
        plt.plot(xs, ys, marker=marker, linewidth=2, label=label)
    plt.xlabel("Mean predicted P(ALL)")
    plt.ylabel("Empirical fraction ALL")
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close()


def save_roc_pr_cm_panel(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    title: str,
    out_path: pathlib.Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = roc_auc_score(y_true, y_prob)
    axes[0].plot(fpr, tpr, lw=2, label=f"ROC-AUC = {roc_auc:.4f}")
    axes[0].plot([0, 1], [0, 1], "--", color="gray")
    axes[0].set_title("ROC Curve")
    axes[0].set_xlabel("FPR")
    axes[0].set_ylabel("TPR")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    axes[1].plot(rec, prec, lw=2, color="darkorange", label=f"PR-AUC = {pr_auc:.4f}")
    axes[1].set_title("Precision-Recall Curve")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    cm = confusion_matrix(y_true, (y_prob >= threshold).astype(int), labels=[0, 1])
    im = axes[2].imshow(cm, cmap="Blues")
    axes[2].set_xticks([0, 1])
    axes[2].set_xticklabels(["Pred HEM", "Pred ALL"])
    axes[2].set_yticks([0, 1])
    axes[2].set_yticklabels(["True HEM", "True ALL"])
    axes[2].set_title(f"Confusion Matrix (t={threshold:.2f})")
    for i in range(2):
        for j in range(2):
            axes[2].text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=12,
                         color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=axes[2], fraction=0.046)
    fig.suptitle(title, y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close()
