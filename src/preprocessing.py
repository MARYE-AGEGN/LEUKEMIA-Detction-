"""Fixed-scale cell-centered preprocessing and multi-modal feature extraction for C-NMC 2019.

Builds preprocessing caches and multi-modal feature arrays:
1. images_160_crop320.npy  - (12424, 160, 160, 3) uint8 cell-centroid 320x320 crops resized to 160x160
   (removes ~50% wasted black background while 100% preserving absolute physical cell scale).
2. features_all.npz containing aligned arrays for all 12,424 labeled images:
   - effnet_b0_raw  (1280-d): Frozen ImageNet EfficientNet-B0 GAP features on raw 320->224 crops
   - effnet_b0_norm (1280-d): Frozen ImageNet EfficientNet-B0 GAP features on foreground-normalized crops
   - haar_wavelet   (128-d):  3-level 2D Haar DWT summary stats (log-energy, std, mean-abs, entropy)
                              on RGB + luminance for both raw and foreground-normalized cells
   - morphology     (20-d):   Absolute cell area, bbox size, aspect ratio, compactness, fg RGB quantiles
"""

from __future__ import annotations

import os
import pathlib
import time
from typing import Tuple

import numpy as np
import pandas as pd
import pywt
import torch
import torchvision
from PIL import Image
from torchvision.models import EfficientNet_B0_Weights
from tqdm import tqdm

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "cnmc_corrected"
ARTIFACT_DIR = OUT_DIR / "artifacts"
CACHE_DIR = OUT_DIR / "cache"

CROP_SIZE = 320
E2E_SIZE = 160
FEAT_SIZE = 224
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def crop_cell_fixed_scale(arr: np.ndarray, crop_size: int = CROP_SIZE) -> Tuple[np.ndarray, np.ndarray]:
    """Crop a fixed-size square centered on the foreground cell centroid.

    Preserves exact physical pixel scale while removing wasted black borders.
    Returns (cropped_rgb_uint8, original_fg_mask_bool).
    """
    h, w = arr.shape[:2]
    mask = arr.max(axis=-1) > 0
    ys, xs = np.where(mask)
    if len(ys) > 0:
        cy = int(round(float(ys.mean())))
        cx = int(round(float(xs.mean())))
    else:
        cy, cx = h // 2, w // 2
    half = crop_size // 2
    y0, x0 = cy - half, cx - half
    canvas = np.zeros((crop_size, crop_size, 3), dtype=arr.dtype)
    sy0, sx0 = max(0, y0), max(0, x0)
    sy1, sx1 = min(h, y0 + crop_size), min(w, x0 + crop_size)
    dy0, dx0 = sy0 - y0, sx0 - x0
    canvas[dy0 : dy0 + (sy1 - sy0), dx0 : dx0 + (sx1 - sx0)] = arr[sy0:sy1, sx0:sx1]
    return canvas, mask


def foreground_normalize_rgb(arr_uint8: np.ndarray) -> np.ndarray:
    """Per-image robust foreground contrast/stain normalization (keeps background black = 0).

    Standardizes each RGB channel strictly over foreground pixels (mean=0.5, std=0.18),
    removing global microscope exposure and stain-intensity drift across patients while
    preserving spatial/chromatin texture and morphology.
    """
    arr = arr_uint8.astype(np.float32) / 255.0
    mask = arr_uint8.max(axis=-1) > 0
    out = np.zeros_like(arr, dtype=np.float32)
    if mask.sum() < 10:
        return arr_uint8
    for c in range(3):
        vals = arr[:, :, c][mask]
        mu = float(vals.mean())
        sd = float(vals.std()) + 1e-5
        normed = (vals - mu) / sd * 0.18 + 0.50
        out[:, :, c][mask] = np.clip(normed, 0.02, 0.99)
    return np.clip(out * 255.0, 0, 255).astype(np.uint8)


def extract_morphology_features(orig_arr: np.ndarray, orig_mask: np.ndarray) -> np.ndarray:
    """Extract 20 absolute morphology & foreground stain statistics (for explicit shift ablation)."""
    h, w = orig_mask.shape
    total_px = float(h * w)
    fg_px = int(orig_mask.sum())
    if fg_px < 10:
        return np.zeros(20, dtype=np.float32)
    ys, xs = np.where(orig_mask)
    bh = float(ys.max() - ys.min() + 1)
    bw = float(xs.max() - xs.min() + 1)
    area_frac = fg_px / total_px
    eq_diam = np.sqrt(4.0 * fg_px / np.pi) / float(h)
    aspect = bw / (bh + 1e-6)
    bbox_fill = fg_px / (bh * bw + 1e-6)
    # Foreground pixel perimeter proxy (4-neighbor boundary)
    p_vert = (orig_mask[1:, :] != orig_mask[:-1, :]).sum()
    p_horz = (orig_mask[:, 1:] != orig_mask[:, :-1]).sum()
    perim = float(p_vert + p_horz) + 1e-6
    compactness = (4.0 * np.pi * fg_px) / (perim * perim)

    fg = orig_arr[orig_mask].astype(np.float32)  # (fg_px, 3)
    rgb_mean = fg.mean(axis=0)
    rgb_std = fg.std(axis=0)
    lum = 0.299 * fg[:, 0] + 0.587 * fg[:, 1] + 0.114 * fg[:, 2]
    q25, q50, q75, q90 = np.percentile(lum, [25, 50, 75, 90])
    # Ratio features (stain tint cues)
    rb_ratio = rgb_mean[0] / (rgb_mean[2] + 1e-5)
    rg_ratio = rgb_mean[0] / (rgb_mean[1] + 1e-5)
    feat = np.array(
        [
            area_frac,
            bh / h,
            bw / w,
            eq_diam,
            aspect,
            bbox_fill,
            compactness,
            perim / h,
            rgb_mean[0],
            rgb_mean[1],
            rgb_mean[2],
            rgb_std[0],
            rgb_std[1],
            rgb_std[2],
            q25,
            q50,
            q75,
            q90,
            rb_ratio,
            rg_ratio,
        ],
        dtype=np.float32,
    )
    return feat


def _subband_stats(arr: np.ndarray) -> list[float]:
    a = arr.reshape(-1).astype(np.float64)
    abs_a = np.abs(a)
    energy = float(np.mean(a * a))
    log_e = float(np.log1p(energy * 100.0))
    std = float(np.std(a))
    mad = float(np.mean(abs_a))
    # Energy-normalized entropy
    p = (a * a) / (np.sum(a * a) + 1e-12)
    ent = float(-np.sum(p * np.log(p + 1e-12)) / (np.log(len(p) + 1e-12) + 1e-12))
    return [log_e, std, mad, ent]


def extract_haar_wavelet_features(crop_160_raw: np.ndarray, crop_160_norm: np.ndarray) -> np.ndarray:
    """Extract 3-level 2D Haar DWT summary features on luminance + chrominance/RGB (160-d)."""
    feats: list[float] = []
    # Luminance of raw and norm (2 channels * 10 subbands * 4 stats = 80)
    # Plus R-G and B-G contrast channels on norm (2 channels * 10 subbands * 4 stats = 80) -> 160-d
    raw_f = crop_160_raw.astype(np.float32) / 255.0
    nrm_f = crop_160_norm.astype(np.float32) / 255.0
    ch_list = [
        0.299 * raw_f[:, :, 0] + 0.587 * raw_f[:, :, 1] + 0.114 * raw_f[:, :, 2],
        0.299 * nrm_f[:, :, 0] + 0.587 * nrm_f[:, :, 1] + 0.114 * nrm_f[:, :, 2],
        nrm_f[:, :, 0] - nrm_f[:, :, 1],
        nrm_f[:, :, 2] - nrm_f[:, :, 1],
    ]
    for ch in ch_list:
        coeffs = pywt.wavedec2(ch, "haar", level=3)
        # cA3 + (cH3,cV3,cD3) + (cH2,cV2,cD2) + (cH1,cV1,cD1) = 10 subbands
        feats.extend(_subband_stats(coeffs[0]))
        for detail in coeffs[1:]:
            for sb in detail:
                feats.extend(_subband_stats(sb))
    return np.array(feats, dtype=np.float32)


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = ARTIFACT_DIR / "manifest_clean.csv"
    df = pd.read_csv(manifest_path)
    n = len(df)
    print(f"Building preprocessing cache & feature store for {n} clean labeled images...")

    torch.set_num_threads(os.cpu_count() or 12)
    backbone = torchvision.models.efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
    backbone.eval()
    feat_extractor = torch.nn.Sequential(backbone.features, backbone.avgpool, torch.nn.Flatten())

    imgs_160 = np.zeros((n, E2E_SIZE, E2E_SIZE, 3), dtype=np.uint8)
    eff_raw = np.zeros((n, 1280), dtype=np.float32)
    eff_norm = np.zeros((n, 1280), dtype=np.float32)
    haar_feats = np.zeros((n, 160), dtype=np.float32)
    morph_feats = np.zeros((n, 20), dtype=np.float32)

    batch_size = 64
    t0 = time.time()

    with torch.no_grad():
        for i0 in tqdm(range(0, n, batch_size), desc="Preprocess + EffNet-B0 + Haar"):
            i1 = min(n, i0 + batch_size)
            b_len = i1 - i0
            b_raw_224 = np.zeros((b_len, 3, FEAT_SIZE, FEAT_SIZE), dtype=np.float32)
            b_norm_224 = np.zeros((b_len, 3, FEAT_SIZE, FEAT_SIZE), dtype=np.float32)

            for k, row_idx in enumerate(range(i0, i1)):
                arr = np.asarray(Image.open(df.iloc[row_idx]["path"]).convert("RGB"), dtype=np.uint8)
                crop320, orig_mask = crop_cell_fixed_scale(arr, CROP_SIZE)
                crop320_norm = foreground_normalize_rgb(crop320)

                pil_raw = Image.fromarray(crop320)
                pil_norm = Image.fromarray(crop320_norm)

                # Save 160x160 raw crop for E2E fine-tuning
                c160_raw = np.asarray(pil_raw.resize((E2E_SIZE, E2E_SIZE), Image.Resampling.BILINEAR), dtype=np.uint8)
                c160_norm = np.asarray(pil_norm.resize((E2E_SIZE, E2E_SIZE), Image.Resampling.BILINEAR), dtype=np.uint8)
                imgs_160[row_idx] = c160_raw

                # Morphology (from original full-res image) & Haar wavelet (from 160x160 crops)
                morph_feats[row_idx] = extract_morphology_features(arr, orig_mask)
                haar_feats[row_idx] = extract_haar_wavelet_features(c160_raw, c160_norm)

                # 224x224 ImageNet-normalized tensors for EfficientNet-B0
                r224 = np.asarray(pil_raw.resize((FEAT_SIZE, FEAT_SIZE), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
                n224 = np.asarray(pil_norm.resize((FEAT_SIZE, FEAT_SIZE), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
                r224 = (r224 - IMAGENET_MEAN) / IMAGENET_STD
                n224 = (n224 - IMAGENET_MEAN) / IMAGENET_STD
                b_raw_224[k] = r224.transpose(2, 0, 1)
                b_norm_224[k] = n224.transpose(2, 0, 1)

            eff_raw[i0:i1] = feat_extractor(torch.from_numpy(b_raw_224)).numpy()
            eff_norm[i0:i1] = feat_extractor(torch.from_numpy(b_norm_224)).numpy()

    np.save(CACHE_DIR / "images_160_crop320.npy", imgs_160)
    np.savez_compressed(
        CACHE_DIR / "features_all.npz",
        effnet_b0_raw=eff_raw,
        effnet_b0_norm=eff_norm,
        haar_wavelet=haar_feats,
        morphology=morph_feats,
        labels=df["label"].values.astype(np.int64),
        cv_fold=df["cv_fold"].values.astype(np.int64),
    )

    dt = time.time() - t0
    assert np.isfinite(eff_raw).all() and np.isfinite(eff_norm).all()
    assert np.isfinite(haar_feats).all() and np.isfinite(morph_feats).all()
    print(f"\nCache & feature store saved in {dt/60:.2f} min:")
    print(f"  images_160_crop320.npy: {imgs_160.shape} ({imgs_160.nbytes/1e6:.1f} MB)")
    print(f"  effnet_b0_raw:  {eff_raw.shape}")
    print(f"  effnet_b0_norm: {eff_norm.shape}")
    print(f"  haar_wavelet:   {haar_feats.shape}")
    print(f"  morphology:     {morph_feats.shape}")


if __name__ == "__main__":
    main()
