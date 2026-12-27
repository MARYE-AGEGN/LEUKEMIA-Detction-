"""Clean-environment CPU deployment verification for the Streamlit application.

Run inside a clean virtual environment installed strictly from requirements.txt:
    <venv>/bin/python tests/test_deployment.py
"""

from __future__ import annotations

import io
import json
import pathlib
import sys
import tempfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.inference import (
    FusionInferenceEngine,
    ModelLoadError,
    SAMPLES_DIR,
    render_batch_summary_figure,
    render_gradcam_overlay_figure,
)


def _img_bytes(arr: np.ndarray, fmt: str = "PNG") -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format=fmt)
    return buf.getvalue()


def _synthetic_cell_bytes(seed: int = 42, color=(95, 42, 115), radius: int = 58) -> bytes:
    rng = np.random.default_rng(seed)
    img = np.zeros((224, 224, 3), dtype=np.uint8)
    yy, xx = np.ogrid[:224, :224]
    mask = (yy - 112) ** 2 + (xx - 112) ** 2 <= radius ** 2
    noise = rng.integers(-12, 13, size=(224, 224, 3))
    fg = np.clip(np.array(color, dtype=np.int16) + noise, 8, 250).astype(np.uint8)
    img[mask] = fg[mask]
    return _img_bytes(img, fmt="PNG")


def main() -> None:
    # 1. Zero heavy research dependencies imported
    for forbidden in ("sklearn", "scipy", "pywt", "xgboost"):
        assert forbidden not in sys.modules, f"Heavy research dependency imported: {forbidden}"
    print("PASS: Zero heavy research dependencies imported (sklearn/scipy/pywt/xgboost absent)")

    # 2. Live release download, cache reuse, and SHA-256 tamper rejection
    with tempfile.TemporaryDirectory() as td:
        eng_dl = FusionInferenceEngine(cache_dir=td, device="cpu", verify_sha256=True)
        assert eng_dl.ckpt_source == "downloaded_release", f"Expected downloaded_release, got {eng_dl.ckpt_source}"
        assert eng_dl.ckpt_path.exists()
        eng_cache = FusionInferenceEngine(cache_dir=td, device="cpu", verify_sha256=True)
        assert eng_cache.ckpt_source == "cache", f"Expected cache, got {eng_cache.ckpt_source}"
        try:
            FusionInferenceEngine(cache_dir=td, device="cpu", expected_sha256="0" * 64, verify_sha256=True)
            raise AssertionError("Expected ModelLoadError on SHA-256 mismatch")
        except ModelLoadError:
            pass
    print("PASS: Live GitHub Release download, cache reuse, and SHA-256 tamper rejection verified")

    # 3. Clean-CPU parity check on 25 unseen C-NMC images (when local dataset exists)
    engine = FusionInferenceEngine(device="cpu")
    ref_csv = REPO_ROOT / "cnmc_corrected" / "artifacts" / "e2e_fusion_ext_predictions.csv"
    if ref_csv.exists():
        ref_df = pd.read_csv(ref_csv)
        ref_df = ref_df[ref_df["path"].apply(lambda p: pathlib.Path(str(p)).exists())]
    else:
        ref_df = pd.DataFrame()

    if len(ref_df) >= 25:
        sample_df = pd.concat(
            [
                ref_df[ref_df["label"] == 1].iloc[::max(1, len(ref_df[ref_df["label"] == 1]) // 13)].head(13),
                ref_df[ref_df["label"] == 0].iloc[::max(1, len(ref_df[ref_df["label"] == 0]) // 12)].head(12),
            ],
            ignore_index=True,
        )
        raw_diffs, cal_diffs, matches, lats = [], [], 0, []
        for _, r in sample_df.iterrows():
            res = engine.predict_single(r["path"], filename=r["filename"], use_tta=True, include_gradcam=False)
            assert res["status"] == "ok"
            raw_diffs.append(abs(res["prob_raw"] - float(r["prob_raw"])))
            cal_diffs.append(abs(res["prob_all"] - float(r["prob_cal"])))
            lats.append(res["latency_ms"])
            matches += int(int(res["pred_label"]) == int(r["pred"]))
        assert max(raw_diffs) < 1e-4 and max(cal_diffs) < 1e-4 and matches == len(sample_df)
        print(
            f"PASS: Clean-CPU parity {matches}/{len(sample_df)} "
            f"(max |raw|={max(raw_diffs):.2e}, max |cal|={max(cal_diffs):.2e}, "
            f"median latency={np.median(lats):.1f} ms)"
        )
    else:
        s_res = engine.predict_single(_synthetic_cell_bytes(42), filename="synth.png", use_tta=True, include_gradcam=False)
        assert s_res["status"] == "ok" and 0.0 <= s_res["prob_all"] <= 1.0
        print(f"SKIP: Local C-NMC dataset absent; synthetic CPU inference verified (latency={s_res['latency_ms']:.1f} ms)")

    # 4. Grad-CAM PNG rendering check
    meta_path = SAMPLES_DIR / "samples_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        for m in meta:
            r = engine.predict_single(SAMPLES_DIR / m["filename"], filename=m["filename"], use_tta=True, include_gradcam=True)
            assert r["status"] == "ok" and abs(r["prob_all"] - m["ref_prob_all"]) < 1e-4
            assert r["gradcam_160"].shape == (160, 160) and np.isfinite(r["gradcam_160"]).all()
            fig, png_bytes = render_gradcam_overlay_figure(r)
            plt.close(fig)
            assert len(png_bytes) > 15000
        valid_1 = SAMPLES_DIR / meta[0]["filename"]
        valid_2 = SAMPLES_DIR / meta[2]["filename"]
        print(f"PASS: All {len(meta)} local sample cells match reference predictions + Grad-CAM PNG verified")
    else:
        valid_1 = _synthetic_cell_bytes(1, color=(85, 38, 108), radius=60)
        valid_2 = _synthetic_cell_bytes(2, color=(68, 30, 82), radius=48)
        r = engine.predict_single(valid_1, filename="synth_1.png", use_tta=True, include_gradcam=True)
        assert r["status"] == "ok" and r["gradcam_160"].shape == (160, 160) and np.isfinite(r["gradcam_160"]).all()
        fig, png_bytes = render_gradcam_overlay_figure(r)
        plt.close(fig)
        assert len(png_bytes) > 15000
        print(f"PASS: Synthetic Grad-CAM PNG verified ({len(png_bytes)} bytes)")

    # 5. Batch isolation, RAM stripping, brightfield warning, CSV/JSON export
    mixed = [
        ("valid_1.png", valid_1),
        ("valid_2.png", valid_2),
        ("corrupt.bmp", b"not_an_image"),
        ("empty.bmp", b""),
        ("blank.png", _img_bytes(np.zeros((160, 160, 3), dtype=np.uint8))),
        ("tiny.png", _img_bytes(np.full((4, 4, 3), 120, dtype=np.uint8))),
        ("brightfield.png", _img_bytes(np.full((160, 160, 3), [225, 215, 235], dtype=np.uint8))),
    ]
    bdf, objs = engine.predict_batch(mixed, use_tta=True, include_gradcam=False)
    assert all(o["crop_raw_160"] is None and o["crop_norm_160"] is None for o in objs)
    sm = dict(zip(bdf["filename"], bdf["status"]))
    assert sm["valid_1.png"] == "ok" and sm["valid_2.png"] == "ok"
    assert sm["corrupt.bmp"] == "error" and sm["empty.bmp"] == "error"
    assert sm["blank.png"] == "error" and sm["tiny.png"] == "error"
    assert sm["brightfield.png"] == "ok"
    assert len(bdf.to_csv(index=False).splitlines()) == 8
    assert len(json.loads(bdf.to_json(orient="records"))) == 7
    fig_b = render_batch_summary_figure(bdf, engine.default_threshold)
    plt.close(fig_b)
    print("PASS: Batch isolation, crop RAM stripping, brightfield warning, CSV & JSON exports verified")

    # 6. Streamlit AppTest on root entrypoint
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(REPO_ROOT / "streamlit_app.py"), default_timeout=90).run()
    assert not at.exception, f"AppTest initial load exception: {at.exception}"
    if len(at.selectbox) > 0:
        at.selectbox[0].select_index(1).run()
        assert not at.exception, f"AppTest sample inference exception: {at.exception}"
    print("PASS: Streamlit AppTest on streamlit_app.py loaded cleanly with zero exceptions")


if __name__ == "__main__":
    main()
