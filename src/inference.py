"""CPU-optimized inference engine for the C-NMC 2019 residual gated-fusion model.

Uses only lightweight runtime dependencies (torch, torchvision, numpy, pandas, Pillow,
matplotlib) with no dependency on scikit-learn, scipy, PyWavelets, or XGBoost.

Preprocessing and test-time augmentation match the training pipeline:
  1. Decode RGB uint8 image.
  2. Fixed-scale foreground-centroid square crop (320 x 320).
  3. Bilinear resize to 160 x 160.
  4. Per-image foreground contrast/stain normalization (background preserved at 0).
  5. FP32 stacked 4-view dihedral TTA (orig, hflip, vflip, rot90) -> sigmoid(logit / T).
"""

from __future__ import annotations

import gc
import hashlib
import io
import json
import os
import pathlib
import sys
import tempfile
import time
import urllib.error
import urllib.request
from typing import Any, BinaryIO, Dict, List, Optional, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, UnidentifiedImageError

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from src.architectures import CNMCNet, compute_gradcam
except ImportError:
    from architectures import CNMCNet, compute_gradcam

RESULTS_DIR = REPO_ROOT / "results"
DEFAULT_MANIFEST_JSON = RESULTS_DIR / "model_manifest.json"
DEFAULT_RESULTS_JSON = RESULTS_DIR / "neural_ablation_details.json"
LOCAL_MODEL_CANDIDATES = (
    REPO_ROOT / "models",
    REPO_ROOT / "cnmc_corrected" / "artifacts" / "models",
)
SAMPLES_DIR = REPO_ROOT / "cnmc_corrected" / "deploy_samples"

CROP_SIZE = 320
E2E_SIZE = 160
MAX_BATCH_FILES = 100
DOWNLOAD_TIMEOUT_SEC = 120

ImageSource = Union[str, pathlib.Path, bytes, BinaryIO, Image.Image]


class ModelLoadError(RuntimeError):
    """Raised when the checkpoint or manifest cannot be securely resolved, verified, or loaded."""


class ImageValidationError(ValueError):
    """Raised when an uploaded image is corrupt, unreadable, too small, or blank."""


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0))))


def sha256_file(path: pathlib.Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def crop_cell_fixed_scale(arr: np.ndarray, crop_size: int = CROP_SIZE) -> np.ndarray:
    """Fixed-scale foreground-centroid square crop preserving physical cell scale."""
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
    return canvas


def foreground_normalize_rgb(arr_uint8: np.ndarray) -> np.ndarray:
    """Per-image foreground contrast/stain normalization keeping black background at 0."""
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


def _get_writable_cache_dir(preferred: Optional[pathlib.Path] = None) -> pathlib.Path:
    candidates = []
    if preferred is not None:
        candidates.append(pathlib.Path(preferred))
    env_cache = os.environ.get("CNMC_MODEL_CACHE_DIR")
    if env_cache:
        candidates.append(pathlib.Path(env_cache))
    candidates.append(pathlib.Path.home() / ".cache" / "cnmc_fusion")
    candidates.append(pathlib.Path(tempfile.gettempdir()) / "cnmc_fusion")
    for c in candidates:
        try:
            c.mkdir(parents=True, exist_ok=True)
            probe = c / ".write_probe"
            probe.write_bytes(b"ok")
            probe.unlink(missing_ok=True)
            return c
        except OSError:
            continue
    raise ModelLoadError("No writable cache directory available to store the model checkpoint.")


def _download_with_sha256(
    url: str,
    dest_path: pathlib.Path,
    expected_sha256: Optional[str] = None,
    auth_token: Optional[str] = None,
    asset_api_url: Optional[str] = None,
) -> pathlib.Path:
    target_url = asset_api_url if (auth_token and asset_api_url) else url
    if not target_url.lower().startswith(("https://", "http://")):
        raise ModelLoadError(f"Unsupported model download URL scheme: {target_url!r}")
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
    h = hashlib.sha256()
    headers = {"User-Agent": "cnmc-fusion-streamlit/1.0"}
    if auth_token:
        headers["Authorization"] = f"Bearer {auth_token}"
        if asset_api_url:
            headers["Accept"] = "application/octet-stream"
    try:
        req = urllib.request.Request(target_url, headers=headers)
        with urllib.request.urlopen(req, timeout=DOWNLOAD_TIMEOUT_SEC) as resp:
            if getattr(resp, "status", 200) >= 400:
                raise ModelLoadError(f"HTTP {resp.status} downloading model from {target_url}")
            with open(tmp_path, "wb") as out_f:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    out_f.write(chunk)
                    h.update(chunk)
        digest = h.hexdigest()
        if expected_sha256 and digest.lower() != expected_sha256.lower():
            tmp_path.unlink(missing_ok=True)
            raise ModelLoadError(
                f"Downloaded checkpoint failed SHA-256 verification "
                f"(expected {expected_sha256[:12]}..., got {digest[:12]}...)."
            )
        os.replace(tmp_path, dest_path)
        return dest_path
    except ModelLoadError:
        tmp_path.unlink(missing_ok=True)
        raise
    except (urllib.error.URLError, urllib.error.HTTPError, OSError, TimeoutError) as exc:
        tmp_path.unlink(missing_ok=True)
        hint = ""
        if "404" in str(exc) and not auth_token:
            hint = " (If the GitHub repository is private, set GITHUB_TOKEN or make the repo public.)"
        raise ModelLoadError(f"Failed to download checkpoint from {target_url}: {exc}{hint}") from exc


def resolve_and_verify_checkpoint(
    ckpt_path: Optional[Union[str, pathlib.Path]],
    model_url: Optional[str],
    expected_sha256: Optional[str],
    filename: str = "cnmc_effnetb0_fusion_best.pt",
    cache_dir: Optional[Union[str, pathlib.Path]] = None,
    verify_sha256: bool = True,
    auth_token: Optional[str] = None,
    asset_api_url: Optional[str] = None,
) -> Tuple[pathlib.Path, str]:
    """Resolve checkpoint securely: explicit path -> env -> local -> cache -> release download."""
    if ckpt_path is not None:
        p = pathlib.Path(ckpt_path)
        if not p.exists() or p.stat().st_size == 0:
            raise ModelLoadError(f"Model checkpoint not found or empty: {p}")
        if verify_sha256 and expected_sha256:
            got = sha256_file(p)
            if got.lower() != expected_sha256.lower():
                raise ModelLoadError(
                    f"SHA-256 mismatch on {p} (expected {expected_sha256[:12]}..., got {got[:12]}...)."
                )
        return p, "explicit_path"

    env_path = os.environ.get("CNMC_MODEL_PATH")
    if env_path:
        p = pathlib.Path(env_path)
        if not p.exists() or p.stat().st_size == 0:
            raise ModelLoadError(f"CNMC_MODEL_PATH does not exist or is empty: {p}")
        if verify_sha256 and expected_sha256:
            got = sha256_file(p)
            if got.lower() != expected_sha256.lower():
                raise ModelLoadError(f"SHA-256 mismatch on CNMC_MODEL_PATH ({p}).")
        return p, "env_path"

    if cache_dir is None:
        for base_dir in LOCAL_MODEL_CANDIDATES:
            candidate = base_dir / filename
            if candidate.exists() and candidate.stat().st_size > 0:
                if (
                    not (verify_sha256 and expected_sha256)
                    or sha256_file(candidate).lower() == expected_sha256.lower()
                ):
                    return candidate, "local_repo"

    cdir = _get_writable_cache_dir(pathlib.Path(cache_dir) if cache_dir else None)
    cached_ckpt = cdir / filename
    if cached_ckpt.exists() and cached_ckpt.stat().st_size > 0:
        if (
            not (verify_sha256 and expected_sha256)
            or sha256_file(cached_ckpt).lower() == expected_sha256.lower()
        ):
            return cached_ckpt, "cache"
        cached_ckpt.unlink(missing_ok=True)

    url = model_url or os.environ.get("CNMC_MODEL_URL")
    if not url:
        raise ModelLoadError(
            "No local checkpoint found and no download URL configured in manifest or CNMC_MODEL_URL."
        )
    token = auth_token or os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    _download_with_sha256(
        url,
        cached_ckpt,
        expected_sha256 if verify_sha256 else None,
        auth_token=token,
        asset_api_url=asset_api_url,
    )
    return cached_ckpt, "downloaded_release"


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


def _load_metadata(manifest_path: pathlib.Path, results_json_path: pathlib.Path) -> Dict[str, Any]:
    if manifest_path.exists():
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        return {
            "filename": str(data.get("filename", "cnmc_effnetb0_fusion_best.pt")),
            "download_url": data.get("download_url"),
            "asset_api_url": data.get("asset_api_url"),
            "sha256": data.get("sha256"),
            "temperature": float(data["temperature"]),
            "default_threshold": float(data["default_threshold"]),
            "best_epoch": int(data["best_epoch"]),
            "params_M": float(data["params_M"]),
            "ext_metrics": dict(data["ext_metrics"]),
            "ext_ci": dict(data["ext_ci"]),
            "ext_ece_raw": float(data.get("ext_ece_raw", 0.0603)),
        }
    if results_json_path.exists():
        meta_all = json.loads(results_json_path.read_text(encoding="utf-8"))
        fm = next(e for e in meta_all["experiments"] if e["mode"] == "fusion")
        return {
            "filename": "cnmc_effnetb0_fusion_best.pt",
            "download_url": None,
            "sha256": None,
            "temperature": float(fm["temperature"]),
            "default_threshold": float(fm["thr_macro_f1_val"]),
            "best_epoch": int(fm["best_epoch"]),
            "params_M": float(fm["params_M"]),
            "ext_metrics": dict(fm["ext_cal_thr_macro"]),
            "ext_ci": dict(fm["ext_patient_bootstrap_ci"]),
            "ext_ece_raw": float(fm["ext_raw_0p5"]["ece_15bins"]),
        }
    raise ModelLoadError("Neither results/model_manifest.json nor results/neural_ablation_details.json found.")


class FusionInferenceEngine:
    """Secure, CPU-optimized inference wrapper for the C-NMC 2019 gated-fusion model."""

    def __init__(
        self,
        ckpt_path: Optional[Union[str, pathlib.Path]] = None,
        manifest_path: Union[str, pathlib.Path] = DEFAULT_MANIFEST_JSON,
        results_json_path: Union[str, pathlib.Path] = DEFAULT_RESULTS_JSON,
        model_url: Optional[str] = None,
        cache_dir: Optional[Union[str, pathlib.Path]] = None,
        expected_sha256: Optional[str] = None,
        verify_sha256: bool = True,
        auth_token: Optional[str] = None,
        device: Optional[str] = None,
    ) -> None:
        try:
            meta = _load_metadata(pathlib.Path(manifest_path), pathlib.Path(results_json_path))
        except ModelLoadError:
            raise
        except Exception as exc:
            raise ModelLoadError(f"Failed to parse model metadata: {exc}") from exc

        self.temperature = meta["temperature"]
        self.default_threshold = meta["default_threshold"]
        self.ext_metrics = meta["ext_metrics"]
        self.ext_ci = meta["ext_ci"]
        self.ext_ece_raw = meta["ext_ece_raw"]
        self.best_epoch = meta["best_epoch"]
        self.params_M = meta["params_M"]
        self.expected_sha256 = expected_sha256 or meta.get("sha256")
        self.download_url = model_url or meta.get("download_url")

        if not np.isfinite(self.temperature) or self.temperature <= 0:
            raise ModelLoadError(f"Invalid temperature scalar: {self.temperature}")

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        if self.device.type == "cpu":
            torch.set_num_threads(max(1, min(4, os.cpu_count() or 2)))

        resolved_path, ckpt_source = resolve_and_verify_checkpoint(
            ckpt_path=ckpt_path,
            model_url=self.download_url,
            expected_sha256=self.expected_sha256,
            filename=meta["filename"],
            cache_dir=cache_dir,
            verify_sha256=verify_sha256,
            auth_token=auth_token,
            asset_api_url=meta.get("asset_api_url"),
        )
        self.ckpt_path = resolved_path
        self.ckpt_source = ckpt_source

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
            del state
            gc.collect()
        except ModelLoadError:
            raise
        except Exception as exc:
            raise ModelLoadError(f"Failed to load model checkpoint {self.ckpt_path}: {exc}") from exc

    def preprocess_image(self, source: ImageSource) -> Tuple[np.ndarray, np.ndarray, float, Optional[str]]:
        arr = _load_rgb_array(source)
        orig_mask = arr.max(axis=-1) > 0
        fg_px = int(orig_mask.sum())
        if fg_px < 20:
            raise ImageValidationError(
                f"Image appears blank or lacks foreground cell pixels (nonzero pixels={fg_px})."
            )
        fg_fraction = float(orig_mask.mean())

        crop320 = crop_cell_fixed_scale(arr, crop_size=CROP_SIZE)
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
        elif fg_px < 400:
            warning = f"Very small foreground cell region ({fg_px} px); verify crop quality."

        return c160_raw, c160_norm, fg_fraction, warning

    def _compute_gradcam_160(self, c160_norm: np.ndarray) -> np.ndarray:
        x_chw = torch.from_numpy(c160_norm.astype(np.float32) / 255.0).permute(2, 0, 1).contiguous().to(self.device)
        cam = compute_gradcam(self.model, x_chw)
        cam_up = F.interpolate(
            torch.from_numpy(cam)[None, None],
            size=(E2E_SIZE, E2E_SIZE),
            mode="bilinear",
            align_corners=False,
        )[0, 0].numpy()
        return np.clip(cam_up, 0.0, 1.0)

    def _forward_logit(self, c160_norm: np.ndarray, use_tta: bool = True) -> float:
        x0 = torch.from_numpy(c160_norm.astype(np.float32) / 255.0).permute(2, 0, 1).contiguous()
        with torch.inference_mode():
            if not use_tta:
                xb = x0.unsqueeze(0).to(self.device)
                val = float(self.model(xb).squeeze().float().cpu().item())
            else:
                xb4 = torch.stack(
                    [
                        x0,
                        torch.flip(x0, dims=[2]),
                        torch.flip(x0, dims=[1]),
                        torch.rot90(x0, k=1, dims=[1, 2]),
                    ],
                    dim=0,
                ).to(self.device)
                out4 = self.model(xb4)
                val = float(out4.mean().float().cpu().item())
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
        keep_crops: bool = True,
    ) -> Dict[str, Any]:
        thr = self.default_threshold if threshold is None else float(threshold)
        t0 = time.perf_counter()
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
            latency_ms = (time.perf_counter() - t0) * 1000.0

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
                "latency_ms": round(latency_ms, 1),
                "crop_raw_160": c160_raw if keep_crops else None,
                "crop_norm_160": c160_norm if keep_crops else None,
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
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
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
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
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
        if len(items) > MAX_BATCH_FILES:
            items = items[:MAX_BATCH_FILES]

        results: List[Dict[str, Any]] = []
        n = len(items)
        for i, (fname, src) in enumerate(items):
            r = self.predict_single(
                src,
                filename=fname,
                threshold=threshold,
                use_tta=use_tta,
                include_gradcam=include_gradcam,
                keep_crops=include_gradcam,
            )
            results.append(r)
            if progress_callback is not None:
                progress_callback((i + 1) / max(1, n), fname)
        gc.collect()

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
                "latency_ms": r["latency_ms"],
                "warning": r["warning"] or "",
                "error": r["error"] or "",
            }
            for r in results
        ]
        return pd.DataFrame(rows), results


def render_gradcam_overlay_figure(res: Dict[str, Any], alpha: float = 0.48) -> Tuple[plt.Figure, bytes]:
    raw = res["crop_raw_160"].astype(np.float32) / 255.0
    nrm = res["crop_norm_160"].astype(np.float32) / 255.0
    cam = res["gradcam_160"]
    pred_name = res["pred_name"]
    accent = "#D95F38" if pred_name == "ALL" else "#0E7C7B"

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.8))
    fig.subplots_adjust(wspace=0.10, right=0.90)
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
    fig.savefig(buf, format="png", dpi=180, bbox_inches="tight", facecolor="white")
    return fig, buf.getvalue()


def render_batch_summary_figure(summary_df: pd.DataFrame, threshold: float) -> plt.Figure:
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
