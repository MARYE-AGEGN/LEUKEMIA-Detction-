"""End-to-end verification suite for the C-NMC Gated-Fusion inference engine & Streamlit app.

Tests:
1. Exact numerical parity on 25 unseen C-NMC external-test images against e2e_fusion_ext_predictions.csv
   (max |prob_cal_diff| < 1e-4, max |prob_raw_diff| < 1e-4, 25/25 exact label match).
2. Grad-CAM output shape (160, 160), finite [0, 1], non-blank variance, and PNG rendering.
3. Error handling & batch isolation: valid images + corrupt bytes + 0-byte file + pure black blank
   image + tiny 4x4 image + unsegmented brightfield image (warning triggered, zero crashes).
4. Model loading safety: missing/corrupted checkpoint raises ModelLoadError.
5. Streamlit AppTest smoke test: renders cleanly with zero uncaught exceptions.
"""

from __future__ import annotations

import io
import pathlib
import sys
import tempfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from inference_engine import (
    ART_DIR,
    FusionInferenceEngine,
    ModelLoadError,
    render_batch_summary_figure,
    render_gradcam_overlay_figure,
)


def _img_bytes(arr: np.ndarray, fmt: str = "PNG") -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format=fmt)
    return buf.getvalue()


def main() -> None:
    # 1. Model loading safety checks
    with tempfile.TemporaryDirectory() as td:
        missing_ckpt = pathlib.Path(td) / "does_not_exist.pt"
        try:
            FusionInferenceEngine(ckpt_path=missing_ckpt)
            raise AssertionError("Expected ModelLoadError for missing checkpoint")
        except ModelLoadError:
            pass

        corrupt_ckpt = pathlib.Path(td) / "corrupt.pt"
        corrupt_ckpt.write_bytes(b"not a pytorch checkpoint")
        try:
            FusionInferenceEngine(ckpt_path=corrupt_ckpt)
            raise AssertionError("Expected ModelLoadError for corrupt checkpoint")
        except ModelLoadError:
            pass
    print("PASS: Safe ModelLoadError handling verified (missing & corrupt checkpoints)")

    # 2. Load production engine & check exact parity on 25 unseen C-NMC external-test images
    engine = FusionInferenceEngine()
    ref_df = pd.read_csv(ART_DIR / "e2e_fusion_ext_predictions.csv")
    # Pick 13 ALL + 12 HEM across distinct unseen patients
    all_sub = ref_df[ref_df["label"] == 1].iloc[::90].head(13)
    hem_sub = ref_df[ref_df["label"] == 0].iloc[::50].head(12)
    sample_df = pd.concat([all_sub, hem_sub], ignore_index=True)
    assert len(sample_df) == 25

    raw_diffs, cal_diffs, label_matches = [], [], 0
    for _, r in sample_df.iterrows():
        res = engine.predict_single(r["path"], filename=r["filename"], use_tta=True, include_gradcam=False)
        assert res["status"] == "ok", f"Unexpected error on unseen test image {r['path']}: {res['error']}"
        raw_diffs.append(abs(res["prob_raw"] - float(r["prob_raw"])))
        cal_diffs.append(abs(res["prob_all"] - float(r["prob_cal"])))
        if int(res["pred_label"]) == int(r["pred"]):
            label_matches += 1

    max_raw = max(raw_diffs)
    max_cal = max(cal_diffs)
    assert max_raw < 1e-4, f"Raw prob parity drift too large: {max_raw}"
    assert max_cal < 1e-4, f"Cal prob parity drift too large: {max_cal}"
    assert label_matches == 25, f"Expected 25/25 label match, got {label_matches}/25"
    print(f"PASS: Exact parity on 25 unseen C-NMC images (max |raw_diff|={max_raw:.2e}, max |cal_diff|={max_cal:.2e}, matches=25/25)")

    # 3. Grad-CAM & PNG rendering check
    g_res = engine.predict_single(sample_df.iloc[0]["path"], filename=sample_df.iloc[0]["filename"], use_tta=True, include_gradcam=True)
    cam = g_res["gradcam_160"]
    assert cam is not None and cam.shape == (160, 160)
    assert np.isfinite(cam).all() and cam.min() >= 0.0 and cam.max() <= 1.0
    assert cam.std() > 0.05, f"Grad-CAM variance too low: {cam.std()}"
    fig, png_bytes = render_gradcam_overlay_figure(g_res, alpha=0.48)
    plt.close(fig)
    assert len(png_bytes) > 15000
    print(f"PASS: Grad-CAM verified (shape={cam.shape}, std={cam.std():.3f}, png={len(png_bytes)} bytes)")

    # 4. Mixed batch error isolation + brightfield warning check
    blank_img = _img_bytes(np.zeros((160, 160, 3), dtype=np.uint8))
    tiny_img = _img_bytes(np.full((4, 4, 3), 120, dtype=np.uint8))
    bright_img = _img_bytes(np.full((160, 160, 3), [225, 215, 235], dtype=np.uint8))
    mixed_items = [
        ("valid_1.bmp", str(sample_df.iloc[0]["path"])),
        ("valid_2.bmp", str(sample_df.iloc[-1]["path"])),
        ("corrupt.bmp", b"not_an_image_payload_12345"),
        ("empty.bmp", b""),
        ("blank.png", blank_img),
        ("tiny.png", tiny_img),
        ("brightfield.png", bright_img),
    ]
    bdf, _objs = engine.predict_batch(mixed_items, use_tta=True, include_gradcam=False)
    status_map = dict(zip(bdf["filename"], bdf["status"]))
    warn_map = dict(zip(bdf["filename"], bdf["warning"]))
    assert status_map["valid_1.bmp"] == "ok" and status_map["valid_2.bmp"] == "ok"
    assert status_map["corrupt.bmp"] == "error"
    assert status_map["empty.bmp"] == "error"
    assert status_map["blank.png"] == "error"
    assert status_map["tiny.png"] == "error"
    assert status_map["brightfield.png"] == "ok" and "unsegmented" in warn_map["brightfield.png"].lower()
    csv_out = bdf.to_csv(index=False)
    assert len(csv_out.splitlines()) == 8  # header + 7 rows
    fig_b = render_batch_summary_figure(bdf, engine.default_threshold)
    plt.close(fig_b)
    print("PASS: Mixed batch error isolation, brightfield domain warning, CSV export, and summary chart verified")

    # 5. Streamlit AppTest smoke test
    from streamlit.testing.v1 import AppTest
    app_path = pathlib.Path(__file__).resolve().parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=60).run()
    assert not at.exception, f"Streamlit AppTest raised exception: {at.exception}"
    print("PASS: Streamlit AppTest smoke test loaded cleanly with zero exceptions")


if __name__ == "__main__":
    main()
