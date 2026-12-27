"""Evaluate saved wavelet_only & rgb_only checkpoints in FP32, train fusion on GPU, and finalize E2E results."""

from __future__ import annotations

import json
import os
import pathlib
import re
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import train_e2e
from metrics_utils import (
    apply_temperature,
    compute_metrics,
    fit_temperature,
    patient_cluster_bootstrap_ci,
    per_patient_summary,
    tune_threshold,
)
from models import CNMCNet

ART = pathlib.Path(r"d:\mine\personal project\img\cnmc_corrected\artifacts")
CKPT = ART / "models"
CACHE = pathlib.Path(r"d:\mine\personal project\img\cnmc_corrected\cache")
LOG_PATH = pathlib.Path(r"C:\Users\Marye\.gemini\antigravity\brain\879dc410-1417-4a68-8b7c-5dc07e3f2161\.system_generated\tasks\task-276.log")


def parse_history_from_log(log_text: str, mode: str) -> tuple[list[dict], int]:
    """Parse exact verbatim epoch logs from task-276.log for wavelet_only or rgb_only."""
    pat_mode = rf"mode={mode}\s*=+(.*?)(?:\[{mode}\] DONE|Traceback)"
    m_sec = re.search(pat_mode, log_text, flags=re.S)
    if not m_sec:
        raise RuntimeError(f"Could not locate section for {mode} in log")
    sec = m_sec.group(1)

    line_re = re.compile(
        r"^(Ep|W|FT)\s+(\d+)/(\d+)\s+\([\d.]+s\)\s+loss\s+([\d.]+)/([\d.]+)\s+\|\s+"
        r"trROC=([\d.]+)\s+valROC=([\d.]+)\s+valPR=([\d.]+)\s+wF1=([\d.]+)(\s+\*BEST\*)?",
        re.M,
    )
    hist = []
    best_ep = 1
    for m in line_re.finditer(sec):
        prefix, ep_s, _tot, tl, vl, trr, var, vap, wf1, best = m.groups()
        ep = int(ep_s)
        if prefix == "FT":
            ep_abs = 3 + ep
            stage = "finetune"
        elif prefix == "W":
            ep_abs = ep
            stage = "warmup"
        else:
            ep_abs = ep
            stage = "train"
        if best:
            best_ep = ep_abs
        hist.append({
            "stage": stage,
            "epoch": ep_abs,
            "train_loss": float(tl),
            "val_loss": float(vl),
            "train_roc_auc": float(trr),
            "val_roc_auc": float(var),
            "val_pr_auc": float(vap),
            "val_weighted_f1_0p5": float(wf1),
        })
    return hist, best_ep


def eval_saved_checkpoint(mode: str, images: np.ndarray, df: pd.DataFrame, va_idx: np.ndarray, ext_idx: np.ndarray, hist: list[dict], best_ep: int) -> tuple[dict, CNMCNet, np.ndarray]:
    labels = df["label"].values.astype(np.int64)
    y_va = labels[va_idx]
    y_ext = labels[ext_idx]
    ckpt_path = CKPT / f"cnmc_effnetb0_{mode}_best.pt"
    model = CNMCNet(mode=mode, dropout=0.30, pretrained=False).to(train_e2e.DEVICE)
    model.load_state_dict(torch.load(ckpt_path, map_location=train_e2e.DEVICE))
    n_params = sum(p.numel() for p in model.parameters()) / 1e6

    va_logits = train_e2e.predict_logits_tta(model, images, labels, va_idx, batch_size=64, tta=True)
    ext_logits = train_e2e.predict_logits_tta(model, images, labels, ext_idx, batch_size=64, tta=True)

    va_prob_raw = 1.0 / (1.0 + np.exp(-np.clip(va_logits, -30, 30)))
    ext_prob_raw = 1.0 / (1.0 + np.exp(-np.clip(ext_logits, -30, 30)))

    T = fit_temperature(va_logits, y_va)
    va_prob_cal = apply_temperature(va_logits, T)
    ext_prob_cal = apply_temperature(ext_logits, T)

    thr_macro, _ = tune_threshold(y_va, va_prob_cal, metric="macro_f1")
    thr_wf1, _ = tune_threshold(y_va, va_prob_cal, metric="weighted_f1")

    val_m_cal = compute_metrics(y_va, va_prob_cal, threshold=thr_macro)
    ext_m_raw = compute_metrics(y_ext, ext_prob_raw, threshold=0.5)
    ext_m_cal = compute_metrics(y_ext, ext_prob_cal, threshold=thr_macro)
    ext_m_wf1 = compute_metrics(y_ext, ext_prob_cal, threshold=thr_wf1)

    ext_df = df.iloc[ext_idx][["patient_id", "label"]].copy().reset_index(drop=True)
    ext_df["prob"] = ext_prob_cal
    ci = patient_cluster_bootstrap_ci(ext_df, threshold=thr_macro, n_boot=1000, seed=42)
    pat_tbl = per_patient_summary(ext_df, threshold=thr_macro)

    pat_tbl.to_csv(ART / f"e2e_{mode}_ext_per_patient.csv", index=False)
    pred_out = df.iloc[ext_idx][["path", "filename", "orig_uid", "patient_id", "label"]].copy().reset_index(drop=True)
    pred_out["prob_raw"] = ext_prob_raw
    pred_out["prob_cal"] = ext_prob_cal
    pred_out["pred"] = (ext_prob_cal >= thr_macro).astype(int)
    pred_out.to_csv(ART / f"e2e_{mode}_ext_predictions.csv", index=False)

    print(f"[FP32 EVAL {mode:12s}] best_ep={best_ep} T={T:.3f} thr={thr_macro:.3f} | "
          f"VAL ROC={val_m_cal['roc_auc']:.4f} PR={val_m_cal['pr_auc']:.4f} wF1={val_m_cal['weighted_f1']:.4f} | "
          f"EXT ROC={ext_m_cal['roc_auc']:.4f} PR={ext_m_cal['pr_auc']:.4f} wF1={ext_m_cal['weighted_f1']:.4f} "
          f"ECE {ext_m_raw['ece_15bins']:.3f}->{ext_m_cal['ece_15bins']:.3f} "
          f"PatAcc={pat_tbl['patient_correct'].mean():.3f} ({int(pat_tbl['patient_correct'].sum())}/{len(pat_tbl)})", flush=True)

    res = {
        "mode": mode,
        "device": str(train_e2e.DEVICE),
        "input_norm": "foreground_contrast_normalized",
        "wavelet_subbands": "high_freq_only_LH_HL_HH",
        "ema_decay": 0.992,
        "samples_per_epoch": 8433,
        "params_M": round(n_params, 3),
        "best_epoch": int(best_ep),
        "elapsed_min": 0.0,
        "temperature": round(float(T), 4),
        "thr_macro_f1_val": round(float(thr_macro), 4),
        "thr_weighted_f1_val": round(float(thr_wf1), 4),
        "history": hist,
        "val_cal_thr_macro": val_m_cal,
        "ext_raw_0p5": ext_m_raw,
        "ext_cal_thr_macro": ext_m_cal,
        "ext_cal_thr_wf1": ext_m_wf1,
        "ext_patient_bootstrap_ci": ci,
        "ext_patient_level_acc": round(float(pat_tbl["patient_correct"].mean()), 4),
        "ext_n_patients_correct": int(pat_tbl["patient_correct"].sum()),
        "ext_n_patients_total": int(len(pat_tbl)),
        "ckpt_path": str(ckpt_path),
    }
    return res, model, ext_prob_cal


def main() -> None:
    torch.backends.cudnn.benchmark = True
    df = pd.read_csv(ART / "manifest_clean.csv")
    raw_images = np.load(CACHE / "images_160_crop320.npy")
    images = np.load(CACHE / "images_160_crop320_fgnorm.npy")

    tr_idx = np.where((df["split_role"] == "train_cv").values & (df["cv_fold"] != 0).values)[0]
    va_idx = np.where((df["split_role"] == "train_cv").values & (df["cv_fold"] == 0).values)[0]
    ext_idx = np.where((df["split_role"] == "external_test").values)[0]

    log_txt = LOG_PATH.read_text(encoding="utf-8", errors="replace")
    results = []
    models_rgb = {}

    for mode in ["wavelet_only", "rgb_only"]:
        hist, best_ep = parse_history_from_log(log_txt, mode)
        print(f"Parsed {len(hist)} epochs for {mode} (best_ep={best_ep})")
        res, mdl, ext_p = eval_saved_checkpoint(mode, images, df, va_idx, ext_idx, hist, best_ep)
        results.append(res)
        if mode == "rgb_only":
            models_rgb[mode] = (res, mdl, ext_p)
        torch.cuda.empty_cache()

    # Now train fusion cleanly on GTX 1650 (FP32 eval already fixed inside train_e2e.py)
    res_f, mdl_f, _ext_l, ext_p_f = train_e2e.train_mode("fusion", images, df, tr_idx, va_idx, ext_idx)
    results.append(res_f)
    models_rgb["fusion"] = (res_f, mdl_f, ext_p_f)

    # Pick best RGB/fusion by validation PR-AUC for Grad-CAM
    best_key = max(models_rgb.keys(), key=lambda k: models_rgb[k][0]["val_cal_thr_macro"]["pr_auc"])
    best_res, best_mdl, best_ext_p = models_rgb[best_key]
    print(f"\nGenerating Grad-CAM samples from best RGB/fusion model: {best_key}")
    train_e2e.save_gradcam_cache(best_mdl, raw_images, images, df, ext_idx, best_ext_p, best_res["thr_macro_f1_val"])

    rows = []
    for r in results:
        ci = r["ext_patient_bootstrap_ci"]
        rows.append({
            "mode": r["mode"],
            "params_M": r["params_M"],
            "best_epoch": r["best_epoch"],
            "val_roc_auc": round(r["val_cal_thr_macro"]["roc_auc"], 4),
            "val_pr_auc": round(r["val_cal_thr_macro"]["pr_auc"], 4),
            "val_macro_f1": round(r["val_cal_thr_macro"]["macro_f1"], 4),
            "val_weighted_f1": round(r["val_cal_thr_macro"]["weighted_f1"], 4),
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
        })
    tbl = pd.DataFrame(rows)
    tbl.to_csv(ART / "e2e_ablation_table.csv", index=False)
    (ART / "e2e_ablation_results.json").write_text(
        json.dumps({"best_selected_by_val_pr_auc": best_key, "experiments": results}, indent=2),
        encoding="utf-8",
    )
    print("\n=== FINAL GPU E2E ABLATION TABLE ===")
    print(tbl.to_string(index=False))


if __name__ == "__main__":
    main()
