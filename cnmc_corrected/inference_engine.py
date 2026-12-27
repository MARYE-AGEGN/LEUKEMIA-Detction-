"""Production-grade inference engine for the best C-NMC 2019 Gated-Fusion model.

Guarantees 100% preprocessing, normalization, TTA, and calibration parity with
preprocessing.py + train_e2e.py:
  1. Decode RGB uint8
  2. crop_cell_fixed_scale(arr, crop_size=320)
  3. PIL resize -> (160, 160) BILINEAR
  4. foreground_normalize_rgb(c160_raw)
  5. FP32 4-view dihedral TTA (orig, hflip, vflip, rot90(k=1)) -> sigmoid(logit / T)
"""

from __future__ import annotations

import io
import json
import pathlib
import sys
from typing import Any, BinaryIO, Dict, List, Optional, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, UnidentifiedImageError

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from models import CNMCNet, compute_gradcam
from preprocessing import CROP_SIZE, E2E_SIZE, crop_cell_fixed_scale, foreground_normalize_rgb

ROOT = pathlib.Path(r"d:\mine\personal project\img")
ART_DIR = ROOT / "cnmc_corrected" / "artifacts"
DEFAULT_CKPT = ART_DIR / "models" / "cnmc_effnetb0_fusion_best.pt"
DEFAULT_RESULTS_JSON = ART_DIR / "e2e_ablation_results.json"

ImageSource = Union[str, pathlib.Path, bytes, BinaryIO, Image.Image]


class ModelLoadError(RuntimeError):
    """Raised when the fusion checkpoint or calibration metadata cannot be safely loaded."""


class ImageValidationError(ValueError):
    """Raised when an uploaded image is corrupt, unreadable, too small, or blank."""


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0))))


def _load_rgb_array(source: ImageSource) -> np.ndarray:
    try:
        if isinstance(source, Image.Image):
            im = source
        elif isinstance(source, (str, pathlib.Path)):
            p = pathlib.Path(source)
            if not p.exists() or p.stat().st_size == 0:
                raise ImageValidationError("Image file is missing or empty (0 bytes).")
            im = Image.open(p)
        elif isinstance(source, bytes):
            if len(source) == 0:
                raise ImageValidationError("Uploaded image is empty (0 bytes).")
            im = Image.open(io.BytesIO(source))
        else:
            pos = source.tell() if hasattr(source, "tell") else None
            raw = source.read()
            if pos is not None and hasattr(source, "seek"):
                source.seek(pos)
            if not raw:
                raise ImageValidationError("Uploaded image stream is empty (0 bytes).")
            im = Image.open(io.BytesIO(raw))

        im.load()
        arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ImageValidationError(f"Unreadable or corrupted image file: {exc}") from exc

    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ImageValidationError(f"Expected 3-channel RGB image, got shape {arr.shape}.")
    h, w = arr.shape[:2]
    if h < 16 or w < 16:
        raise ImageValidationError(f"Image is too small ({w}x{h}); minimum supported size is 16x16.")
    return arr


class FusionInferenceEngine:
    """Safe, reusable inference wrapper for the trained C-NMC 2019 Gated-Fusion model."""

    def __init__(
        self,
        ckpt_path: Union[str, pathlib.Path] = DEFAULT_CKPT,
        results_json_path: Union[str, pathlib.Path] = DEFAULT_RESULTS_JSON,
        device: Optional[str] = None,
    ) -> None:
        self.ckpt_path = pathlib.Path(ckpt_path)
        self.results_json_path = pathlib.Path(results_json_path)

        if not self.ckpt_path.exists():
            raise ModelLoadError(f"Model checkpoint not found: {self.ckpt_path}")
        if self.ckpt_path.stat().st_size == 0:
            raise ModelLoadError(f"Model checkpoint is empty (0 bytes): {self.ckpt_path}")
        if not self.results_json_path.exists():
            raise ModelLoadError(f"Calibration metadata JSON not found: {self.results_json_path}")

        try:
            meta_all = json.loads(self.results_json_path.read_text(encoding="utf-8"))
            fusion_meta = next(e for e in meta_all["experiments"] if e["mode"] == "fusion")
            self.temperature = float(fusion_meta["temperature"])
            self.default_threshold = float(fusion_meta["thr_macro_f1_val"])
            self.ext_metrics = dict(fusion_meta["ext_cal_thr_macro"])
            self.ext_ci = dict(fusion_meta["ext_patient_bootstrap_ci"])
            self.best_epoch = int(fusion_meta["best_epoch"])
            self.params_M = float(fusion_meta["params_M"])
        except Exception as exc:
            raise ModelLoadError(f"Failed to parse fusion metadata from {self.results_json_path}: {exc}") from exc

        if not np.isfinite(self.temperature) or self.temperature <= 0:
            raise ModelLoadError(f"Invalid temperature scalar: {self.temperature}")

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        try:
            state = torch.load(self.ckpt_path, map_location="cpu", weights_only=True)
            if not isinstance(state, dict) or len(state) == 0:
                raise ModelLoadError("Checkpoint does not contain a valid state dictionary.")
            for k, v in state.items():
                if isinstance(v, torch.Tensor) and not torch.isfinite(v).all():
                    raise ModelLoadError(f"Non-finite weights detected in tensor '{k}'.")
            self.model = CNMCNet(mode="fusion", dropout=0.30, pretrained=False)
            self.model.load_state_dict(state, strict=True)
            self.model.to(self.device).eval()
        except ModelLoadError:
            raise
        except Exception as exc:
            raise ModelLoadError(f"Failed to load model checkpoint {self.ckpt_path}: {exc}") from exc

    def preprocess_image(self, source: ImageSource) -> Tuple[np.ndarray, np.ndarray, float, Optional[str]]:
        """Apply exact C-NMC training/validation preprocessing.

        Returns (crop_raw_160, crop_norm_160, orig_fg_fraction, warning_or_None).
        """
        arr = _load_rgb_array(source)
        orig_mask = arr.max(axis=-1) > 0
        fg_px = int(orig_mask.sum())
        if fg_px < 20:
            raise ImageValidationError(
                f"Image appears blank or lacks foreground cell pixels (nonzero pixels={fg_px})."
            )
        fg_fraction = float(orig_mask.mean())

        crop320, _ = crop_cell_fixed_scale(arr, crop_size=CROP_SIZE)
        c160_raw = np.asarray(
            Image.fromarray(crop320).resize((E2E_SIZE, E2E_SIZE), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )
        c160_norm = foreground_normalize_rgb(c160_raw)

        warning = None
        if fg_fraction > 0.85:
            warning = (
                f"High foreground coverage ({100*fg_fraction:.1f}%): image looks unsegmented / "
                "brightfield rather than C-NMC black-background single-cell format. "
                "Predictions may be unreliable due to domain shift."
            )
        elif orig_mask.sum() < 400:
            warning = f"Very small foreground cell region ({fg_px} px); verify crop quality."

        return c160_raw, c160_norm, fg_fraction, warning

    def _compute_gradcam_160(self, c160_norm: np.ndarray) -> np.ndarray:
        """Compute normalized [0, 1] Grad-CAM heatmap matching E2E training resolution."""
        x_chw = torch.from_numpy(c160_norm.astype(np.float32) / 255.0).permute(2, 0, 1).contiguous().to(self.device)
        cam = compute_gradcam(self.model, x_chw)
        cam_up = F.interpolate(
            torch.from_numpy(cam)[None, None],
            size=(E2E_SIZE, E2E_SIZE),
            mode="bilinear",
            align_corners=False,
        )[0, 0].numpy()
        cam_up = np.clip(cam_up, 0.0, 1.0)
        return cam_up

    @torch.no_grad()
    def _forward_logit(self, c160_norm: np.ndarray, use_tta: bool = True) -> float:
        xb = torch.from_numpy(c160_norm.astype(np.float32) / 255.0).permute(0, 3, 1, 2) if c160_norm.ndim == 4 else (
            torch.from_numpy(c160_norm.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
        )
        xb = xb.contiguous().to(self.device)
        # Always FP32 for numerical parity & Turing stability
        if not use_tta:
            out = self.model(xb)
        else:
            l0 = self.model(xb)
            l1 = self.model(torch.flip(xb, dims=[3]))
            l2 = self.model(torch.flip(xb, dims=[2]))
            l3 = self.model(torch.rot90(xb, k=1, dims=[2, 3]))
            out = 0.25 * (l0 + l1 + l2 + l3)
        val = float(out.squeeze().float().cpu().item())
        if not np.isfinite(val):
            raise RuntimeError("Model produced a non-finite logit.")
        return val

    def predict_single(
        self,
        source: ImageSource,
        filename: str = "image",
        threshold: Optional[float] = None,
        use_tta: bool = True,
        include_gradcam: bool = True,
    ) -> Dict[str, Any]:
        thr = self.default_threshold if threshold is None else float(threshold)
        try:
            c160_raw, c160_norm, fg_frac, warning = self.preprocess_image(source)
            logit_val = self._forward_logit(c160_norm, use_tta=use_tta)
            prob_raw = _sigmoid(logit_val)
            prob_all = _sigmoid(logit_val / self.temperature)
            prob_hem = 1.0 - prob_all
            pred_label = int(prob_all >= thr)
            pred_name = "ALL" if pred_label == 1 else "HEM"
            confidence = prob_all if pred_label == 1 else prob_hem
            gradcam_160 = self._compute_gradcam_160(c160_norm) if include_gradcam else None

            return {
                "filename": filename,
                "status": "ok",
                "error": None,
                "warning": warning,
                "pred_label": pred_label,
                "pred_name": pred_name,
                "prob_all": prob_all,
                "prob_hem": prob_hem,
                "prob_raw": prob_raw,
                "confidence": confidence,
                "logit": logit_val,
                "threshold": thr,
                "temperature": self.temperature,
                "tta_enabled": bool(use_tta),
                "fg_fraction": fg_frac,
                "crop_raw_160": c160_raw,
                "crop_norm_160": c160_norm,
                "gradcam_160": gradcam_160,
            }
        except ImageValidationError as exc:
            return {
                "filename": filename,
                "status": "error",
                "error": str(exc),
                "warning": None,
                "pred_label": None,
                "pred_name": None,
                "prob_all": None,
                "prob_hem": None,
                "prob_raw": None,
                "confidence": None,
                "logit": None,
                "threshold": thr,
                "temperature": self.temperature,
                "tta_enabled": bool(use_tta),
                "fg_fraction": None,
                "crop_raw_160": None,
                "crop_norm_160": None,
                "gradcam_160": None,
            }
        except Exception as exc:
            return {
                "filename": filename,
                "status": "error",
                "error": f"Unexpected inference failure: {exc}",
                "warning": None,
                "pred_label": None,
                "pred_name": None,
                "prob_all": None,
                "prob_hem": None,
                "prob_raw": None,
                "confidence": None,
                "logit": None,
                "threshold": thr,
                "temperature": self.temperature,
                "tta_enabled": bool(use_tta),
                "fg_fraction": None,
                "crop_raw_160": None,
                "crop_norm_160": None,
                "gradcam_160": None,
            }

    def predict_batch(
        self,
        items: List[Tuple[str, ImageSource]],
        threshold: Optional[float] = None,
        use_tta: bool = True,
        include_gradcam: bool = False,
        progress_callback=None,
    ) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
        results: List[Dict[str, Any]] = []
        n = len(items)
        for i, (fname, src) in enumerate(items):
            r = self.predict_single(
                src, filename=fname, threshold=threshold, use_tta=use_tta, include_gradcam=include_gradcam
            )
            results.append(r)
            if progress_callback is not None:
                progress_callback((i + 1) / max(1, n), fname)

        rows = [
            {
                "filename": r["filename"],
                "status": r["status"],
                "pred_name": r["pred_name"],
                "pred_label": r["pred_label"],
                "prob_all": round(r["prob_all"], 6) if r["prob_all"] is not None else None,
                "prob_hem": round(r["prob_hem"], 6) if r["prob_hem"] is not None else None,
                "prob_raw": round(r["prob_raw"], 6) if r["prob_raw"] is not None else None,
                "confidence": round(r["confidence"], 6) if r["confidence"] is not None else None,
                "logit": round(r["logit"], 6) if r["logit"] is not None else None,
                "threshold": round(r["threshold"], 4),
                "fg_fraction": round(r["fg_fraction"], 4) if r["fg_fraction"] is not None else None,
                "warning": r["warning"] or "",
                "error": r["error"] or "",
            }
            for r in results
        ]
        return pd.DataFrame(rows), results


def render_gradcam_overlay_figure(res: Dict[str, Any], alpha: float = 0.48) -> Tuple[plt.Figure, bytes]:
    """Render a crisp 3-panel clinical Grad-CAM figure (Raw Crop | FG-Norm Input | Grad-CAM Overlay)."""
    raw = res["crop_raw_160"].astype(np.float32) / 255.0
    nrm = res["crop_norm_160"].astype(np.float32) / 255.0
    cam = res["gradcam_160"]
    pred_name = res["pred_name"]
    accent = "#D95F38" if pred_name == "ALL" else "#0E7C7B"

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.8))
    fig.subplots_adjust(wspace=0.10, right=0.90)
    # Slight display boost on raw C-NMC dark pixels (visual inspection only)
    axes[0].imshow(np.clip(raw * 1.75, 0, 1))
    axes[0].set_title("Centered 320px Crop\n(display brightened)", fontsize=9.8, fontweight="bold", color="#1E293B")

    axes[1].imshow(nrm)
    axes[1].set_title("FG-Normalized Input\n(model input)", fontsize=9.8, fontweight="bold", color="#1E293B")

    axes[2].imshow(np.clip(raw * 1.75, 0, 1))
    im_cam = axes[2].imshow(cam, cmap="magma", alpha=alpha, vmin=0.0, vmax=1.0)
    axes[2].set_title(
        f"Grad-CAM Overlay\nPred: {pred_name} · P(ALL)={res['prob_all']:.3f}",
        fontsize=9.8, fontweight="bold", color=accent,
    )

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#CBD5E1")
            sp.set_linewidth(1.1)

    cbar_ax = fig.add_axes([0.915, 0.16, 0.016, 0.68])
    cb = fig.colorbar(im_cam, cax=cbar_ax)
    cb.set_label("Attention", fontsize=9)
    cb.ax.tick_params(labelsize=8)

    fig.patch.set_facecolor("white")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight", facecolor="white")
    return fig, buf.getvalue()


def render_batch_summary_figure(summary_df: pd.DataFrame, threshold: float) -> plt.Figure:
    """Render clean 1x2 batch prediction summary (ALL vs HEM counts + calibrated P(ALL) histogram)."""
    ok_df = summary_df[summary_df["status"] == "ok"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.8))
    fig.subplots_adjust(wspace=0.28)

    n_all = int((ok_df["pred_name"] == "ALL").sum())
    n_hem = int((ok_df["pred_name"] == "HEM").sum())
    n_err = int((summary_df["status"] != "ok").sum())
    cats = ["ALL\n(Blast)", "HEM\n(Normal)", "Errors"]
    vals = [n_all, n_hem, n_err]
    cols = ["#D95F38", "#0E7C7B", "#94A3B8"]
    bars = ax1.bar(cats, vals, color=cols, width=0.56, zorder=3)
    ax1.grid(axis="y", color="#E2E8F0", lw=0.7)
    ax1.grid(axis="x", visible=False)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_ylim(0, max(1, max(vals)) * 1.24)
    ax1.set_ylabel("Number of Images")
    ax1.set_title("Batch Classification Counts", fontsize=11, fontweight="bold", color="#0F172A")
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + max(vals, default=1) * 0.03,
                 str(v), ha="center", va="bottom", fontsize=10, fontweight="bold", color="#0F172A")

    if len(ok_df) > 0:
        probs = ok_df["prob_all"].astype(float).values
        ax2.hist(probs, bins=16, range=(0, 1), color="#1B365D", alpha=0.80, edgecolor="white", zorder=3)
        ax2.axvline(threshold, color="#D95F38", linestyle="--", lw=1.8, label=f"Threshold = {threshold:.3f}")
        ax2.legend(fontsize=8.5)
    ax2.grid(axis="y", color="#E2E8F0", lw=0.7)
    ax2.grid(axis="x", visible=False)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_xlim(0, 1)
    ax2.set_xlabel("Calibrated P(ALL)")
    ax2.set_ylabel("Images")
    ax2.set_title("Predicted Probability Distribution", fontsize=11, fontweight="bold", color="#0F172A")

    fig.patch.set_facecolor("white")
    return fig
