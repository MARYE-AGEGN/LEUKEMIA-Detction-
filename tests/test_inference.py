"""Inference engine verification tests (loading safety, parity, Grad-CAM, batch, UI)."""

from __future__ import annotations

import io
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
    render_batch_summary_figure,
    render_gradcam_overlay_figure,
)


def _img_bytes(arr: np.ndarray, fmt: str = "PNG") -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format=fmt)
    return buf.getvalue()


def main() -> None:
    # 1. Checkpoint loading error handling
    with tempfile.TemporaryDirectory() as td:
        missing_ckpt = pathlib.Path(td) / "missing.pt"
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
    print("PASS: Safe ModelLoadError handling (missing & corrupt checkpoints)")

    # 2. Exact numerical parity on 25 unseen C-NMC external-test images (when local dataset exists)
    engine = FusionInferenceEngine()
    ref_csv = REPO_ROOT / "cnmc_corrected" / "artifacts" / "e2e_fusion_ext_predictions.csv"
    if ref_csv.exists():
        ref_df = pd.read_csv(ref_csv)
        ref_df = ref_df[ref_df["path"].apply(lambda p: pathlib.Path(str(p)).exists())]
    else:
        ref_df = pd.DataFrame()

    if len(ref_df) >= 25:
        sample_df = pd.concat(
            [
                ref_df[ref_df["label"] == 1].iloc[::90].head(13),
                ref_df[ref_df["label"] == 0].iloc[::50].head(12),
            ],
            ignore_index=True,
        )
        raw_diffs, cal_diffs, matches = [], [], 0
        for _, r in sample_df.iterrows():
            res = engine.predict_single(r["path"], filename=r["filename"], use_tta=True, include_gradcam=False)
            assert res["status"] == "ok", f"Unexpected error on {r['path']}: {res['error']}"
            raw_diffs.append(abs(res["prob_raw"] - float(r["prob_raw"])))
            cal_diffs.append(abs(res["prob_all"] - float(r["prob_cal"])))
            matches += int(int(res["pred_label"]) == int(r["pred"]))
        assert max(raw_diffs) < 1e-4 and max(cal_diffs) < 1e-4 and matches == 25
        print(
            f"PASS: Parity on 25 unseen C-NMC images "
            f"(max |raw|={max(raw_diffs):.2e}, max |cal|={max(cal_diffs):.2e}, matches=25/25)"
        )
        valid_1 = str(sample_df.iloc[0]["path"])
        valid_2 = str(sample_df.iloc[-1]["path"])
    else:
        rng = np.random.default_rng(7)
        arr = np.zeros((224, 224, 3), dtype=np.uint8)
        yy, xx = np.ogrid[:224, :224]
        m = (yy - 112) ** 2 + (xx - 112) ** 2 <= 56 ** 2
        arr[m] = np.clip(90 + rng.integers(-12, 13, (224, 224, 3)), 10, 240)[m]
        valid_1 = _img_bytes(arr)
        valid_2 = _img_bytes(arr)
        print("SKIP: Local C-NMC dataset absent; using synthetic images for smoke checks")

    # 3. Grad-CAM & PNG rendering
    g_res = engine.predict_single(valid_1, filename="sample_1.png", use_tta=True, include_gradcam=True)
    cam = g_res["gradcam_160"]
    assert cam is not None and cam.shape == (160, 160)
    assert np.isfinite(cam).all() and cam.min() >= 0.0 and cam.max() <= 1.0 and cam.std() > 0.01
    fig, png_bytes = render_gradcam_overlay_figure(g_res, alpha=0.48)
    plt.close(fig)
    assert len(png_bytes) > 15000
    print(f"PASS: Grad-CAM verified (shape={cam.shape}, std={cam.std():.3f}, png={len(png_bytes)} bytes)")

    # 4. Mixed batch error isolation & brightfield domain-shift warning
    mixed = [
        ("valid_1.png", valid_1),
        ("valid_2.png", valid_2),
        ("corrupt.bmp", b"not_an_image_payload"),
        ("empty.bmp", b""),
        ("blank.png", _img_bytes(np.zeros((160, 160, 3), dtype=np.uint8))),
        ("tiny.png", _img_bytes(np.full((4, 4, 3), 120, dtype=np.uint8))),
        ("brightfield.png", _img_bytes(np.full((160, 160, 3), [225, 215, 235], dtype=np.uint8))),
    ]
    bdf, _objs = engine.predict_batch(mixed, use_tta=True, include_gradcam=False)
    sm = dict(zip(bdf["filename"], bdf["status"]))
    wm = dict(zip(bdf["filename"], bdf["warning"]))
    assert sm["valid_1.png"] == "ok" and sm["valid_2.png"] == "ok"
    assert sm["corrupt.bmp"] == "error" and sm["empty.bmp"] == "error"
    assert sm["blank.png"] == "error" and sm["tiny.png"] == "error"
    assert sm["brightfield.png"] == "ok" and "unsegmented" in wm["brightfield.png"].lower()
    assert len(bdf.to_csv(index=False).splitlines()) == 8
    fig_b = render_batch_summary_figure(bdf, engine.default_threshold)
    plt.close(fig_b)
    print("PASS: Batch error isolation, brightfield warning, CSV export, and summary chart verified")

    # 5. Streamlit AppTest smoke test
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(REPO_ROOT / "streamlit_app.py"), default_timeout=90).run()
    assert not at.exception, f"Streamlit AppTest raised exception: {at.exception}"
    print("PASS: Streamlit AppTest loaded cleanly with zero exceptions")


if __name__ == "__main__":
    main()
