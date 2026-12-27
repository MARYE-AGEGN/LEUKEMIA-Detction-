"""Zero-shot cross-institutional external validation on Taleqani ALL Image Dataset.

Audit findings:
- Official Segmented/ folder is severely corrupted (Segmented/Pro is almost entirely blank black;
  Segmented/Pre retains pink RBC rings instead of WBC nuclei). It is NEVER used for evaluation.
- Original/ contains 3,256 crisp brightfield PBS FOVs (224x224) across Benign (504), Early (985),
  Pre (963), Pro (804) with 80 exact MD5 duplicate groups and NO per-image patient IDs.
- We deduplicate Original/ by exact MD5, mask out the bottom-right scale bar, extract single
  violet-stained WBC nuclei (+ cytoplasm rim) via morphological segmentation, foreground-normalize
  each crop onto a black background matching C-NMC 2019, and run STRICTLY ZERO-SHOT inference using:
    1) Trained C-NMC E2E PyTorch models (wavelet_only, rgb_only, fusion) with frozen T & threshold
    2) C-NMC 5-fold CV feature model (rgb_plus_haar_fusion_xgb & rgb_effnet_fgnorm_patbal)
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torchvision
from PIL import Image
from scipy import ndimage
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torchvision.models import EfficientNet_B0_Weights
from tqdm import tqdm
import xgboost as xgb

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from evaluation import apply_temperature, compute_metrics, safe_logit
from architectures import CNMCNet
from preprocessing import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    extract_haar_wavelet_features,
    foreground_normalize_rgb,
)

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
TALEQANI_ROOT = PROJECT_ROOT / "Acute Lymphoblastic Leukemia (ALL) Image Dataset"
OUT_DIR = PROJECT_ROOT / "cnmc_corrected"
ARTIFACT_DIR = OUT_DIR / "artifacts"
CKPT_DIR = ARTIFACT_DIR / "models"
CACHE_DIR = OUT_DIR / "cache"


def md5_file(p: pathlib.Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_wbc_crops_from_fov(
    arr_rgb: np.ndarray, out_size: int = 160
) -> Tuple[List[np.ndarray], List[np.ndarray], str]:
    """Segment violet/magenta-stained WBC nuclei + cytoplasm rim from a 224x224 brightfield PBS FOV.

    Returns (list_of_raw_blackbg_crops, list_of_fgnorm_blackbg_crops, status).
    """
    h, w = arr_rgb.shape[:2]
    arr_f = arr_rgb.astype(np.float32)

    # Violet/purple WBC response: strong R+B relative to G (especially blue-violet staining)
    violet = 0.5 * (arr_f[:, :, 0] + arr_f[:, :, 2]) - arr_f[:, :, 1]
    blue_excess = arr_f[:, :, 2] - arr_f[:, :, 1]
    stain = 0.6 * violet + 0.4 * blue_excess

    # Mask out bottom-right scale bar ("200 pix" white box)
    valid = np.ones((h, w), dtype=bool)
    valid[190:, 176:] = False
    stain_valid = stain[valid]
    thr = max(18.0, float(stain_valid.mean() + 1.8 * stain_valid.std()))
    # Adaptive cap so very pale Pro-B blasts aren't missed
    p97 = float(np.percentile(stain_valid, 97))
    thr = min(thr, max(12.0, 0.55 * p97))

    mask = (stain > thr) & valid
    # Morphological cleanup
    struct = np.ones((3, 3), dtype=bool)
    mask = ndimage.binary_opening(mask, structure=struct, iterations=1)
    mask = ndimage.binary_closing(mask, structure=struct, iterations=2)
    mask = ndimage.binary_fill_holes(mask)

    lbl, n_comp = ndimage.label(mask)
    raw_crops: List[np.ndarray] = []
    norm_crops: List[np.ndarray] = []
    status = "segmented"

    comps = []
    for cid in range(1, n_comp + 1):
        cmask = lbl == cid
        area = int(cmask.sum())
        if area < 140 or area > 6500:
            continue
        ys, xs = np.where(cmask)
        bh = ys.max() - ys.min() + 1
        bw = xs.max() - xs.min() + 1
        aspect = max(bh, bw) / max(1, min(bh, bw))
        fill = area / float(bh * bw)
        if aspect > 2.4 or fill < 0.30:
            continue
        # Mild border penalty (prefer interior complete cells)
        touches_border = int(ys.min() == 0 or xs.min() == 0 or ys.max() == h - 1 or xs.max() == w - 1)
        comps.append((touches_border, -area, cmask, ys, xs))

    if not comps and n_comp > 0:
        # Fallback: take largest valid component (>=60 px)
        sizes = ndimage.sum(mask, lbl, index=np.arange(1, n_comp + 1))
        best_id = int(np.argmax(sizes)) + 1
        if sizes[best_id - 1] >= 60:
            cmask = lbl == best_id
            ys, xs = np.where(cmask)
            comps = [(0, -int(sizes[best_id - 1]), cmask, ys, xs)]
            status = "fallback_largest"
        else:
            status = "failed"
    elif not comps:
        status = "failed"

    # Keep up to 4 cleanest WBCs per FOV
    comps.sort(key=lambda x: (x[0], x[1]))
    for _, _, cmask, ys, xs in comps[:4]:
        # Dilate mask by 3 px to include cytoplasm rim cleanly
        cm_dil = ndimage.binary_dilation(cmask, structure=struct, iterations=3)
        cy = float(ys.mean())
        cx = float(xs.mean())
        # Dynamic padded square crop around cell mapped to out_size, maintaining cell occupancy ~45-50% like C-NMC
        span = int(max(ys.max() - ys.min() + 1, xs.max() - xs.min() + 1) * 1.9)
        span = max(64, min(140, span))
        half = span // 2
        y0, x0 = int(round(cy)) - half, int(round(cx)) - half
        canvas = np.zeros((span, span, 3), dtype=np.uint8)
        sy0, sx0 = max(0, y0), max(0, x0)
        sy1, sx1 = min(h, y0 + span), min(w, x0 + span)
        sub_img = arr_rgb[sy0:sy1, sx0:sx1]
        sub_m = cm_dil[sy0:sy1, sx0:sx1]
        sub_masked = np.where(sub_m[:, :, None], sub_img, 0)
        canvas[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = sub_masked
        crop_raw = np.asarray(Image.fromarray(canvas).resize((out_size, out_size), Image.Resampling.BILINEAR), dtype=np.uint8)
        crop_norm = foreground_normalize_rgb(crop_raw)
        raw_crops.append(crop_raw)
        norm_crops.append(crop_norm)

    return raw_crops, norm_crops, status


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_CUDA = DEVICE.type == "cuda"


@torch.no_grad()
def predict_e2e_zeroshot(
    model: CNMCNet, crops_norm: np.ndarray, batch_size: int = 64
) -> np.ndarray:
    model = model.to(DEVICE).eval()
    n = len(crops_norm)
    logits_all = []
    for i0 in range(0, n, batch_size):
        i1 = min(n, i0 + batch_size)
        xb = torch.from_numpy(crops_norm[i0:i1].astype(np.float32) / 255.0).permute(0, 3, 1, 2).contiguous().to(DEVICE)
        # Always evaluate in FP32 to avoid GTX 1650 FP16 overflow
        l0 = model(xb)
        l1 = model(torch.flip(xb, dims=[3]))
        l2 = model(torch.flip(xb, dims=[2]))
        l3 = model(torch.rot90(xb, k=1, dims=[2, 3]))
        out = 0.25 * (l0 + l1 + l2 + l3)
        logits_all.append(out.float().cpu().numpy())
    arr = np.concatenate(logits_all, axis=0)
    assert np.isfinite(arr).all(), "Non-finite logits in predict_e2e_zeroshot!"
    return arr


def main() -> None:
    torch.set_num_threads(os.cpu_count() or 12)
    t0 = time.time()

    subtypes = [("Benign", 0), ("Early", 1), ("Pre", 1), ("Pro", 1)]

    # 1. Audit broken official Segmented/ folder
    seg_audit = {}
    for st, _ in subtypes:
        d = TALEQANI_ROOT / "Segmented" / st
        files = sorted(d.glob("*.jpg"))
        n_blank = 0
        nonblack_fracs = []
        for f in files:
            arr = np.asarray(Image.open(f).convert("RGB"))
            nb = float((arr.max(axis=-1) > 15).mean())
            nonblack_fracs.append(nb)
            if nb < 0.01:
                n_blank += 1
        seg_audit[st] = {
            "n_images": len(files),
            "n_blank_lt1pct": n_blank,
            "blank_rate": round(n_blank / max(1, len(files)), 4),
            "mean_nonblack_frac": round(float(np.mean(nonblack_fracs)), 4),
        }
    print("=== OFFICIAL TALEQANI SEGMENTED/ QUALITY AUDIT ===")
    for k, v in seg_audit.items():
        print(f"  Segmented/{k:7s}: blank(<1% fg)={v['n_blank_lt1pct']:3d}/{v['n_images']} ({100*v['blank_rate']:.1f}%) | mean_fg={v['mean_nonblack_frac']:.3f}")

    # 2. Deduplicate Original/ by exact MD5
    rows = []
    seen_md5 = {}
    n_dup_dropped = 0
    for st, lbl in subtypes:
        d = TALEQANI_ROOT / "Original" / st
        for f in sorted(d.glob("*.jpg")):
            h = md5_file(f)
            if h in seen_md5:
                n_dup_dropped += 1
                continue
            seen_md5[h] = st
            rows.append({"path": str(f), "filename": f.name, "subtype": st, "label": lbl, "md5": h})
    fov_df = pd.DataFrame(rows)
    print(f"\nOriginal/ deduplication: {len(fov_df)+n_dup_dropped} -> {len(fov_df)} unique FOVs (dropped {n_dup_dropped} exact MD5 dups)")
    print(fov_df["subtype"].value_counts().to_dict())

    # 3. Extract clean single-cell crops directly from Original/
    cell_raw_list: List[np.ndarray] = []
    cell_norm_list: List[np.ndarray] = []
    cell_fov_idx: List[int] = []
    cell_label: List[int] = []
    cell_subtype: List[str] = []
    status_counts: Dict[str, Dict[str, int]] = {st: {"segmented": 0, "fallback_largest": 0, "failed": 0} for st, _ in subtypes}

    viz_orig, viz_seg_off, viz_crop = [], [], []
    viz_subtypes_picked = set()

    for fov_i, r in tqdm(fov_df.iterrows(), total=len(fov_df), desc="Segmenting Taleqani Original FOVs"):
        arr = np.asarray(Image.open(r["path"]).convert("RGB"), dtype=np.uint8)
        rc, nc, st_flag = extract_wbc_crops_from_fov(arr, out_size=160)
        status_counts[r["subtype"]][st_flag] += 1
        for raw_c, norm_c in zip(rc, nc):
            cell_raw_list.append(raw_c)
            cell_norm_list.append(norm_c)
            cell_fov_idx.append(int(fov_i))
            cell_label.append(int(r["label"]))
            cell_subtype.append(r["subtype"])
        if r["subtype"] not in viz_subtypes_picked and len(rc) > 0:
            viz_subtypes_picked.add(r["subtype"])
            seg_path = TALEQANI_ROOT / "Segmented" / r["subtype"] / r["filename"]
            seg_arr = np.asarray(Image.open(seg_path).convert("RGB"), dtype=np.uint8) if seg_path.exists() else np.zeros_like(arr)
            viz_orig.append(arr)
            viz_seg_off.append(seg_arr)
            viz_crop.append(rc[0])

    print("\n=== WBC EXTRACTION STATUS BY SUBTYPE ===")
    fail_rates = {}
    for st, _ in subtypes:
        sc = status_counts[st]
        tot = sum(sc.values())
        fr = sc["failed"] / max(1, tot)
        fail_rates[st] = fr
        print(f"  {st:7s}: segmented={sc['segmented']:4d}, fallback={sc['fallback_largest']:3d}, failed={sc['failed']:2d} ({100*fr:.1f}%)")

    crops_raw = np.stack(cell_raw_list, axis=0)
    crops_norm = np.stack(cell_norm_list, axis=0)
    cell_fov_idx_arr = np.array(cell_fov_idx, dtype=np.int64)
    cell_label_arr = np.array(cell_label, dtype=np.int64)
    cell_subtype_arr = np.array(cell_subtype)
    print(f"Extracted {len(crops_norm)} clean single-cell crops from {len(np.unique(cell_fov_idx_arr))} FOVs")

    # Save visual samples for Fig 7
    np.savez_compressed(
        CACHE_DIR / "taleqani_sample_viz.npz",
        orig=np.stack(viz_orig, axis=0),
        seg_off=np.stack(viz_seg_off, axis=0),
        crop=np.stack(viz_crop, axis=0),
        subtypes=np.array(["Benign", "Early", "Pre", "Pro"][:len(viz_orig)]),
    )

    # 4. Zero-shot evaluation using trained C-NMC E2E PyTorch models (frozen T & thresholds!)
    e2e_res = json.loads((ARTIFACT_DIR / "e2e_ablation_results.json").read_text(encoding="utf-8"))
    e2e_lookup = {e["mode"]: e for e in e2e_res["experiments"]}
    zeroshot_results = {}

    for mode in ["wavelet_only", "rgb_only", "fusion"]:
        ckpt = CKPT_DIR / f"cnmc_effnetb0_{mode}_best.pt"
        mdl = CNMCNet(mode=mode, dropout=0.30, pretrained=False)
        mdl.load_state_dict(torch.load(ckpt, map_location="cpu"))
        logits = predict_e2e_zeroshot(mdl, crops_norm, batch_size=64)
        T = e2e_lookup[mode]["temperature"]
        thr = e2e_lookup[mode]["thr_macro_f1_val"]
        probs = apply_temperature(logits, T)

        m_cell = compute_metrics(cell_label_arr, probs, threshold=thr)
        # Aggregate per FOV (mean probability across extracted cells in each FOV)
        fov_df_tmp = pd.DataFrame({
            "fov_idx": cell_fov_idx_arr, "label": cell_label_arr, "subtype": cell_subtype_arr, "prob": probs
        })
        fov_agg = fov_df_tmp.groupby(["fov_idx", "label", "subtype"], as_index=False)["prob"].mean()
        m_fov = compute_metrics(fov_agg["label"].values, fov_agg["prob"].values, threshold=thr)

        subtype_acc = {}
        for st, lbl in subtypes:
            sub = fov_agg[fov_agg["subtype"] == st]
            pred_cls = (sub["prob"].values >= thr).astype(int)
            subtype_acc[st] = round(float((pred_cls == lbl).mean()), 4)

        zeroshot_results[f"e2e_{mode}"] = {
            "temperature_frozen": T,
            "threshold_frozen": thr,
            "cell_metrics": m_cell,
            "fov_metrics": m_fov,
            "fov_subtype_accuracy": subtype_acc,
            "n_cells": int(len(probs)),
            "n_fovs": int(len(fov_agg)),
        }
        print(f"[ZeroShot e2e_{mode:12s}] CELL ROC={m_cell['roc_auc']:.4f} PR={m_cell['pr_auc']:.4f} wF1={m_cell['weighted_f1']:.4f} | "
              f"FOV ROC={m_fov['roc_auc']:.4f} PR={m_fov['pr_auc']:.4f} wF1={m_fov['weighted_f1']:.4f} | sub={subtype_acc}")

        if mode == "fusion":
            fov_out = fov_df.iloc[fov_agg["fov_idx"].values].copy().reset_index(drop=True)
            fov_out["prob_fusion_zeroshot"] = fov_agg["prob"].values
            fov_out["pred_fusion_zeroshot"] = (fov_agg["prob"].values >= thr).astype(int)
            fov_out.to_csv(ARTIFACT_DIR / "taleqani_fov_predictions.csv", index=False)

    # 5. Also evaluate C-NMC foreground-normalized EfficientNet-B0 feature model + Haar (LogReg & XGB) zero-shot
    print("\nExtracting EfficientNet-B0 (fg-norm) + Haar features for Taleqani cells...")
    bb = torchvision.models.efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
    bb.eval()
    fext = torch.nn.Sequential(bb.features, bb.avgpool, torch.nn.Flatten()).to(DEVICE).eval()
    t_eff = np.zeros((len(crops_norm), 1280), dtype=np.float32)
    t_haar = np.zeros((len(crops_norm), 160), dtype=np.float32)
    with torch.no_grad():
        for i0 in range(0, len(crops_norm), 64):
            i1 = min(len(crops_norm), i0 + 64)
            batch_x = np.zeros((i1 - i0, 3, 224, 224), dtype=np.float32)
            for k, idx in enumerate(range(i0, i1)):
                t_haar[idx] = extract_haar_wavelet_features(crops_raw[idx], crops_norm[idx])
                im224 = np.asarray(Image.fromarray(crops_norm[idx]).resize((224, 224), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
                batch_x[k] = ((im224 - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)
            bx_t = torch.from_numpy(batch_x).to(DEVICE)
            feats_b = fext(bx_t)
            t_eff[i0:i1] = feats_b.float().cpu().numpy()

    cnmc_data = np.load(CACHE_DIR / "features_all.npz")
    cnmc_df = pd.read_csv(ARTIFACT_DIR / "manifest_clean.csv")
    tr_m = (cnmc_df["split_role"] == "train_cv").values
    y_tr = cnmc_data["labels"][tr_m]
    cl_tr = cnmc_df.loc[tr_m, "patient_cluster"].values
    n_pos, n_neg = max(1, (y_tr == 1).sum()), max(1, (y_tr == 0).sum())
    w_cls = np.where(y_tr == 1, len(y_tr) / (2.0 * n_pos), len(y_tr) / (2.0 * n_neg))
    _, inv, cnt = np.unique(cl_tr, return_inverse=True, return_counts=True)
    w_tr = (w_cls / np.sqrt(cnt[inv]))
    w_tr = w_tr / w_tr.mean()

    # Model A: LogReg on fg-norm EffNet-B0
    lr_pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(C=0.02, max_iter=1000))])
    lr_pipe.fit(cnmc_data["effnet_b0_norm"][tr_m], y_tr, clf__sample_weight=w_tr)
    p_lr = lr_pipe.predict_proba(t_eff)[:, 1]
    fov_df_tmp = pd.DataFrame({"fov_idx": cell_fov_idx_arr, "label": cell_label_arr, "subtype": cell_subtype_arr, "prob": p_lr})
    fov_agg_lr = fov_df_tmp.groupby(["fov_idx", "label", "subtype"], as_index=False)["prob"].mean()
    m_cell_lr = compute_metrics(cell_label_arr, p_lr, 0.5)
    m_fov_lr = compute_metrics(fov_agg_lr["label"].values, fov_agg_lr["prob"].values, 0.5)
    sub_lr = {st: round(float(((fov_agg_lr[fov_agg_lr["subtype"] == st]["prob"].values >= 0.5).astype(int) == lbl).mean()), 4) for st, lbl in subtypes}
    zeroshot_results["cv_effnet_fgnorm_logreg"] = {
        "cell_metrics": m_cell_lr, "fov_metrics": m_fov_lr, "fov_subtype_accuracy": sub_lr,
        "n_cells": int(len(p_lr)), "n_fovs": int(len(fov_agg_lr)),
    }
    print(f"[ZeroShot effnet_fgnorm_lr ] CELL ROC={m_cell_lr['roc_auc']:.4f} PR={m_cell_lr['pr_auc']:.4f} wF1={m_cell_lr['weighted_f1']:.4f} | "
          f"FOV ROC={m_fov_lr['roc_auc']:.4f} PR={m_fov_lr['pr_auc']:.4f} wF1={m_fov_lr['weighted_f1']:.4f} | sub={sub_lr}")

    # Model B: XGBoost on fg-norm EffNet-B0 + Haar wavelet
    X_tr_fx = np.hstack([cnmc_data["effnet_b0_norm"][tr_m], cnmc_data["haar_wavelet"][tr_m]])
    X_tq_fx = np.hstack([t_eff, t_haar])
    clf_xgb = xgb.XGBClassifier(
        n_estimators=220, max_depth=4, learning_rate=0.04, subsample=0.8, colsample_bytree=0.5,
        reg_lambda=5.0, reg_alpha=1.0, min_child_weight=10, random_state=42, n_jobs=-1, tree_method="hist",
    )
    clf_xgb.fit(X_tr_fx, y_tr, sample_weight=w_tr, verbose=False)
    p_xgb = clf_xgb.predict_proba(X_tq_fx)[:, 1]
    fov_df_tmp["prob"] = p_xgb
    fov_agg_xgb = fov_df_tmp.groupby(["fov_idx", "label", "subtype"], as_index=False)["prob"].mean()
    m_cell_xgb = compute_metrics(cell_label_arr, p_xgb, 0.5)
    m_fov_xgb = compute_metrics(fov_agg_xgb["label"].values, fov_agg_xgb["prob"].values, 0.5)
    sub_xgb = {st: round(float(((fov_agg_xgb[fov_agg_xgb["subtype"] == st]["prob"].values >= 0.5).astype(int) == lbl).mean()), 4) for st, lbl in subtypes}
    zeroshot_results["cv_fgnorm_haar_xgb"] = {
        "cell_metrics": m_cell_xgb, "fov_metrics": m_fov_xgb, "fov_subtype_accuracy": sub_xgb,
        "n_cells": int(len(p_xgb)), "n_fovs": int(len(fov_agg_xgb)),
    }
    print(f"[ZeroShot fgnorm_haar_xgb ] CELL ROC={m_cell_xgb['roc_auc']:.4f} PR={m_cell_xgb['pr_auc']:.4f} wF1={m_cell_xgb['weighted_f1']:.4f} | "
          f"FOV ROC={m_fov_xgb['roc_auc']:.4f} PR={m_fov_xgb['pr_auc']:.4f} wF1={m_fov_xgb['weighted_f1']:.4f} | sub={sub_xgb}")

    # Save FOV predictions for all models for publication figure
    if (ARTIFACT_DIR / "taleqani_fov_predictions.csv").exists():
        fov_out = pd.read_csv(ARTIFACT_DIR / "taleqani_fov_predictions.csv")
        fov_out["prob_fgnorm_lr"] = fov_agg_lr["prob"].values
        fov_out["prob_fgnorm_haar_xgb"] = fov_agg_xgb["prob"].values
        fov_out.to_csv(ARTIFACT_DIR / "taleqani_fov_predictions.csv", index=False)

    out_json = {
        "dataset_name": "Acute Lymphoblastic Leukemia (ALL) Image Dataset (Taleqani Hospital)",
        "official_segmented_audit": seg_audit,
        "original_raw_fovs": int(len(fov_df) + n_dup_dropped),
        "exact_md5_dups_dropped": int(n_dup_dropped),
        "unique_fovs": int(len(fov_df)),
        "subtype_counts_unique_fovs": fov_df["subtype"].value_counts().to_dict(),
        "extraction_status_by_subtype": status_counts,
        "extraction_fail_rates": {k: round(v, 4) for k, v in fail_rates.items()},
        "n_extracted_cells": int(len(crops_norm)),
        "n_evaluated_fovs": int(len(np.unique(cell_fov_idx_arr))),
        "patient_ids_available": False,
        "zeroshot_results": zeroshot_results,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }
    (ARTIFACT_DIR / "taleqani_audit_and_zeroshot.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    print(f"\nSaved Taleqani zero-shot validation results in {out_json['elapsed_min']:.2f} min.")


if __name__ == "__main__":
    main()
