"""Independent zero-shot external validation runner for ALL-IDB2.

Licensing & access notice:
- Official ALL-IDB2 (Labati, Piuri & Scotti, University of Milan, https://homes.di.unimi.it/scotti/all/)
  is NOT openly downloadable; obtaining it requires submitting a signed academic application form
  by email to Prof. Fabio Scotti (fabio.scotti@unimi.it).
- This script does NOT download from unauthorized mirrors, does NOT retrain or alter any C-NMC
  model/data, and does NOT fabricate patient IDs or claim patient-level independence.

Usage once officially downloaded and extracted locally:
    python cnmc_corrected/external_allidb2_eval.py --data-dir "d:\\mine\\personal project\\img\\ALL_IDB2"

Self-test (verifies parsing, segmentation, normalization & FP32 inference across all 3 checkpoints
without writing fake evaluation artifacts):
    python cnmc_corrected/external_allidb2_eval.py --self-test
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import sys
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy import ndimage
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from metrics_utils import apply_temperature, compute_metrics
from models import CNMCNet
from preprocessing import foreground_normalize_rgb

OUT_DIR = pathlib.Path(r"d:\mine\personal project\img\cnmc_corrected")
ART_DIR = OUT_DIR / "artifacts"
FIG_DIR = ART_DIR / "figures"
CKPT_DIR = ART_DIR / "models"

IMG_EXTS = {".tif", ".tiff", ".jpg", ".jpeg", ".png", ".bmp"}
ALLIDB2_NAME_RE = re.compile(r"^Im(\d+)_([01])\.(tif|tiff|jpg|jpeg|png|bmp)$", re.IGNORECASE)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def md5_file(p: pathlib.Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_allidb2_label(path: pathlib.Path) -> int | None:
    """Parse official ALL-IDB2 label (_1 = ALL blast, _0 = normal WBC) or ALL/HEM subfolder."""
    m = ALLIDB2_NAME_RE.match(path.name)
    if m:
        return int(m.group(2))
    parent = path.parent.name.lower()
    if parent in ("all", "blast", "malignant", "positive", "1"):
        return 1
    if parent in ("hem", "normal", "healthy", "benign", "negative", "0"):
        return 0
    return None


def segment_centered_wbc(arr_rgb: np.ndarray, out_size: int = 160) -> Tuple[np.ndarray, np.ndarray, bool]:
    """Isolate the target centered WBC from an ALL-IDB2 natural brightfield smear crop (~257x257).

    Returns (crop_raw_blackbg_160, crop_fgnorm_blackbg_160, segmented_ok).
    """
    h, w = arr_rgb.shape[:2]
    arr_f = arr_rgb.astype(np.float32)
    cy0, cx0 = h / 2.0, w / 2.0

    # Violet/magenta WBC nuclear stain excess over green channel
    violet = 0.5 * (arr_f[:, :, 0] + arr_f[:, :, 2]) - arr_f[:, :, 1]
    blue_excess = arr_f[:, :, 2] - arr_f[:, :, 1]
    stain = 0.6 * violet + 0.4 * blue_excess

    thr = max(14.0, float(stain.mean() + 1.2 * stain.std()))
    p95 = float(np.percentile(stain, 95))
    thr = min(thr, max(10.0, 0.55 * p95))

    mask = stain > thr
    struct = np.ones((3, 3), dtype=bool)
    mask = ndimage.binary_opening(mask, structure=struct, iterations=1)
    mask = ndimage.binary_closing(mask, structure=struct, iterations=2)
    mask = ndimage.binary_fill_holes(mask)

    lbl, n_comp = ndimage.label(mask)
    best_mask = None
    best_score = float("inf")
    ok = False

    for cid in range(1, n_comp + 1):
        cm = lbl == cid
        area = int(cm.sum())
        if area < 200 or area > int(0.85 * h * w):
            continue
        ys, xs = np.where(cm)
        dist = float(np.hypot(ys.mean() - cy0, xs.mean() - cx0))
        # Prefer large component close to crop center (target cell in ALL-IDB2)
        score = dist - 0.015 * np.sqrt(area)
        if score < best_score:
            best_score = score
            best_mask = cm
            ok = True

    if best_mask is None:
        # Fallback: soft elliptical central mask covering typical WBC ROI
        yy, xx = np.ogrid[:h, :w]
        r = 0.36 * min(h, w)
        best_mask = ((yy - cy0) ** 2 + (xx - cx0) ** 2) <= (r * r)
        ok = False

    cm_dil = ndimage.binary_dilation(best_mask, structure=struct, iterations=4)
    ys, xs = np.where(cm_dil)
    cy = float(ys.mean())
    cx = float(xs.mean())
    span = int(max(ys.max() - ys.min() + 1, xs.max() - xs.min() + 1) * 1.65)
    span = max(80, min(max(h, w), span))
    half = span // 2
    y0, x0 = int(round(cy)) - half, int(round(cx)) - half
    canvas = np.zeros((span, span, 3), dtype=np.uint8)
    sy0, sx0 = max(0, y0), max(0, x0)
    sy1, sx1 = min(h, y0 + span), min(w, x0 + span)
    sub_img = arr_rgb[sy0:sy1, sx0:sx1]
    sub_m = cm_dil[sy0:sy1, sx0:sx1]
    canvas[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = np.where(sub_m[:, :, None], sub_img, 0)

    crop_raw = np.asarray(Image.fromarray(canvas).resize((out_size, out_size), Image.Resampling.BILINEAR), dtype=np.uint8)
    crop_norm = foreground_normalize_rgb(crop_raw)
    return crop_raw, crop_norm, ok


@torch.no_grad()
def predict_e2e_fp32_tta(model: CNMCNet, crops_norm: np.ndarray, batch_size: int = 32) -> np.ndarray:
    model = model.to(DEVICE).eval()
    logits_all = []
    for i0 in range(0, len(crops_norm), batch_size):
        i1 = min(len(crops_norm), i0 + batch_size)
        xb = torch.from_numpy(crops_norm[i0:i1].astype(np.float32) / 255.0).permute(0, 3, 1, 2).contiguous().to(DEVICE)
        l0 = model(xb)
        l1 = model(torch.flip(xb, dims=[3]))
        l2 = model(torch.flip(xb, dims=[2]))
        l3 = model(torch.rot90(xb, k=1, dims=[2, 3]))
        logits_all.append((0.25 * (l0 + l1 + l2 + l3)).float().cpu().numpy())
    arr = np.concatenate(logits_all, axis=0)
    assert np.isfinite(arr).all(), "Non-finite logits detected!"
    return arr


def save_allidb2_figure(
    results: dict,
    y_true: np.ndarray,
    probs_map: dict,
    thr_map: dict,
    viz_items: List[Tuple[np.ndarray, np.ndarray, int]],
    out_path: pathlib.Path,
) -> None:
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#E2E8F0", "savefig.dpi": 300, "savefig.bbox": "tight",
    })
    colors = {"wavelet_only": "#D99B26", "rgb_only": "#0E7C7B", "fusion": "#1B365D"}
    labels_pretty = {"wavelet_only": "Wavelet-Only (HF Haar)", "rgb_only": "RGB-Only (EffNet-B0)", "fusion": "Gated Fusion"}

    fig = plt.figure(figsize=(14.0, 8.2))
    gs = fig.add_gridspec(2, 5, height_ratios=[1.0, 1.25], hspace=0.42, wspace=0.35)

    # Top row: 2 sample segmentation pairs (Orig -> Segmented FG-Norm) + spacer text
    for k in range(min(2, len(viz_items))):
        orig_im, crop_im, lbl = viz_items[k]
        lname = "ALL Blast" if lbl == 1 else "Normal WBC"
        ax_o = fig.add_subplot(gs[0, k * 2])
        ax_c = fig.add_subplot(gs[0, k * 2 + 1])
        ax_o.imshow(orig_im); ax_o.set_title(f"ALL-IDB2 Original\n({lname})", fontsize=9, fontweight="bold")
        ax_c.imshow(crop_im); ax_c.set_title("Isolated & FG-Norm\n(C-NMC Input)", fontsize=9, fontweight="bold")
        ax_o.set_xticks([]); ax_o.set_yticks([])
        ax_c.set_xticks([]); ax_c.set_yticks([])

    # Bottom: ROC, PR, and 3 Confusion Matrices
    ax_roc = fig.add_subplot(gs[1, :2])
    ax_pr = fig.add_subplot(gs[1, 2:4])
    for m in ["wavelet_only", "rgb_only", "fusion"]:
        p = probs_map[m]
        fpr, tpr, _ = roc_curve(y_true, p)
        ax_roc.plot(fpr, tpr, color=colors[m], lw=2.2, label=f"{labels_pretty[m]} (AUC={roc_auc_score(y_true, p):.3f})")
        prec, rec, _ = precision_recall_curve(y_true, p)
        ax_pr.plot(rec, prec, color=colors[m], lw=2.2, label=f"{labels_pretty[m]} (AP={average_precision_score(y_true, p):.3f})")
    ax_roc.plot([0, 1], [0, 1], "--", color="#94A3B8", lw=1.1)
    ax_roc.set_xlabel("False Positive Rate"); ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_title("Zero-Shot ROC Curves (ALL-IDB2)"); ax_roc.legend(fontsize=8)
    ax_pr.axhline(float(y_true.mean()), linestyle="--", color="#94A3B8", lw=1.1)
    ax_pr.set_xlabel("Recall"); ax_pr.set_ylabel("Precision")
    ax_pr.set_title("Zero-Shot PR Curves (ALL-IDB2)"); ax_pr.legend(fontsize=8)

    ax_cm = fig.add_subplot(gs[1, 4])
    cm = confusion_matrix(y_true, (probs_map["fusion"] >= thr_map["fusion"]).astype(int), labels=[0, 1])
    ax_cm.imshow(cm, cmap="Blues")
    ax_cm.set_xticks([0, 1]); ax_cm.set_xticklabels(["Normal", "ALL"])
    ax_cm.set_yticks([0, 1]); ax_cm.set_yticklabels(["Normal", "ALL"])
    ax_cm.set_title(f"Fusion CM\n(t={thr_map['fusion']:.2f})")
    ax_cm.grid(False)
    for i in range(2):
        for j in range(2):
            ax_cm.text(j, i, str(cm[i, j]), ha="center", va="center",
                       color="white" if cm[i, j] > cm.max() / 2 else "#0F172A", fontsize=11, fontweight="bold")

    fig.suptitle("Independent Zero-Shot External Validation — ALL-IDB2 (No Retraining; No Patient IDs)",
                 fontsize=13, fontweight="bold", y=0.99)
    fig.savefig(out_path)
    plt.close(fig)


def run_self_test() -> None:
    """Verify filename parsing, centered WBC segmentation, and FP32 inference across all 3 saved checkpoints."""
    assert parse_allidb2_label(pathlib.Path("Im001_1.tif")) == 1
    assert parse_allidb2_label(pathlib.Path("Im130_0.jpg")) == 0
    assert parse_allidb2_label(pathlib.Path("ALL/sample.png")) == 1
    assert parse_allidb2_label(pathlib.Path("HEM/sample.bmp")) == 0

    # Synthetic 257x257 brightfield smear image with a centered violet WBC
    rng = np.random.default_rng(42)
    synth = np.full((257, 257, 3), [235, 232, 238], dtype=np.uint8)
    yy, xx = np.ogrid[:257, :257]
    cell = (yy - 128) ** 2 + (xx - 128) ** 2 <= 38 ** 2
    synth[cell] = [145, 70, 185]
    raw_c, norm_c, ok = segment_centered_wbc(synth, out_size=160)
    assert ok and raw_c.shape == (160, 160, 3) and norm_c.shape == (160, 160, 3)

    batch = np.stack([norm_c, norm_c], axis=0)
    for mode in ["wavelet_only", "rgb_only", "fusion"]:
        ckpt = CKPT_DIR / f"cnmc_effnetb0_{mode}_best.pt"
        assert ckpt.exists(), f"Missing checkpoint: {ckpt}"
        mdl = CNMCNet(mode=mode, dropout=0.30, pretrained=False)
        mdl.load_state_dict(torch.load(ckpt, map_location="cpu"))
        logits = predict_e2e_fp32_tta(mdl, batch, batch_size=2)
        assert logits.shape == (2,) and np.isfinite(logits).all()
    print(f"SELF-TEST PASSED: parsing, centered WBC segmentation, and FP32 4x TTA inference verified on {DEVICE} (no clinical artifacts written).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-shot external validation on official ALL-IDB2.")
    parser.add_argument("--data-dir", type=pathlib.Path, default=pathlib.Path(r"d:\mine\personal project\img\ALL_IDB2"))
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    if not args.data_dir.exists():
        print(
            f"ALL-IDB2 directory not found: {args.data_dir}\n"
            "Official ALL-IDB2 requires a signed academic request form emailed to Prof. Fabio Scotti "
            "(fabio.scotti@unimi.it) via https://homes.di.unimi.it/scotti/all/.\n"
            "Once extracted, rerun: python cnmc_corrected/external_allidb2_eval.py --data-dir <path>"
        )
        sys.exit(2)

    rows = []
    seen_md5 = set()
    n_dups = 0
    for p in sorted(args.data_dir.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in IMG_EXTS:
            continue
        lbl = parse_allidb2_label(p)
        if lbl is None:
            continue
        h = md5_file(p)
        if h in seen_md5:
            n_dups += 1
            continue
        seen_md5.add(h)
        rows.append({"path": str(p), "filename": p.name, "label": lbl, "md5": h})

    df = pd.DataFrame(rows)
    if len(df) == 0 or df["label"].nunique() < 2:
        raise RuntimeError(f"Found {len(df)} labeled ALL-IDB2 images in {args.data_dir}; expected both classes (0 and 1).")

    crops_norm, seg_ok = [], []
    viz_items = []
    picked_lbls = set()
    for _, r in df.iterrows():
        arr = np.asarray(Image.open(r["path"]).convert("RGB"), dtype=np.uint8)
        raw_c, norm_c, ok = segment_centered_wbc(arr, out_size=160)
        crops_norm.append(norm_c)
        seg_ok.append(ok)
        if int(r["label"]) not in picked_lbls:
            picked_lbls.add(int(r["label"]))
            viz_items.append((arr, norm_c, int(r["label"])))

    crops_arr = np.stack(crops_norm, axis=0)
    y_true = df["label"].values.astype(int)

    e2e_meta = json.loads((ART_DIR / "e2e_ablation_results.json").read_text(encoding="utf-8"))
    lookup = {e["mode"]: e for e in e2e_meta["experiments"]}

    results = {}
    probs_map, thr_map = {}, {}
    for mode in ["wavelet_only", "rgb_only", "fusion"]:
        ckpt = CKPT_DIR / f"cnmc_effnetb0_{mode}_best.pt"
        mdl = CNMCNet(mode=mode, dropout=0.30, pretrained=False)
        mdl.load_state_dict(torch.load(ckpt, map_location="cpu"))
        logits = predict_e2e_fp32_tta(mdl, crops_arr, batch_size=32)
        T = float(lookup[mode]["temperature"])
        thr = float(lookup[mode]["thr_macro_f1_val"])
        probs = apply_temperature(logits, T)
        m = compute_metrics(y_true, probs, threshold=thr)
        cm = confusion_matrix(y_true, (probs >= thr).astype(int), labels=[0, 1]).tolist()
        results[mode] = {"temperature_frozen": T, "threshold_frozen": thr, "metrics": m, "confusion_matrix": cm}
        probs_map[mode] = probs
        thr_map[mode] = thr
        df[f"prob_{mode}"] = probs
        df[f"pred_{mode}"] = (probs >= thr).astype(int)
        print(f"[ALL-IDB2 {mode:12s}] ROC={m['roc_auc']:.4f} PR={m['pr_auc']:.4f} "
              f"Sens={m['sensitivity_all']:.4f} Spec={m['specificity_hem']:.4f} "
              f"mF1={m['macro_f1']:.4f} wF1={m['weighted_f1']:.4f}")

    df.to_csv(ART_DIR / "allidb2_zeroshot_predictions.csv", index=False)
    out = {
        "dataset": "ALL-IDB2 (University of Milan)",
        "source": "https://homes.di.unimi.it/scotti/all/",
        "n_unique_images": int(len(df)),
        "exact_md5_dups_dropped": int(n_dups),
        "n_all": int((y_true == 1).sum()),
        "n_normal": int((y_true == 0).sum()),
        "seg_success_rate": round(float(np.mean(seg_ok)), 4),
        "patient_ids_available": False,
        "patient_level_independence_claimed": False,
        "results": results,
    }
    (ART_DIR / "allidb2_zeroshot_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    save_allidb2_figure(results, y_true, probs_map, thr_map, viz_items, FIG_DIR / "fig8_external_allidb2_validation.png")
    print(f"Saved ALL-IDB2 results and figure to {ART_DIR}")


if __name__ == "__main__":
    main()
