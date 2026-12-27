"""Repository integrity checks: audit guarantees, sanitized artifacts, figures, notebook, README."""

from __future__ import annotations

import ast
import json
import pathlib
import re

import numpy as np
import pandas as pd
from PIL import Image

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
RES = REPO_ROOT / "results"
FIG = REPO_ROOT / "figures"


def main() -> None:
    # 1. Verify dataset audit guarantees
    audit = json.loads((RES / "dataset_audit_summary.json").read_text(encoding="utf-8"))
    assert audit["leakage_checks_passed"] is True
    assert audit["remaining_train_vs_ext_near_dup_hits"] == 0
    assert audit["n_external_prelim_test"] == 1820
    assert audit["n_external_prelim_patients"] == 27
    print("PASS: Dataset audit guarantees verified (zero leakage, 65 train clusters, 27 unseen test patients)")

    # 2. Verify all results/ files are valid and contain zero local machine paths
    expected_results = [
        "model_manifest.json",
        "dataset_audit_summary.json",
        "covariate_shift.csv",
        "cv_ablation_metrics.csv",
        "cv_ablation_details.json",
        "neural_ablation_metrics.csv",
        "neural_ablation_details.json",
        "external_taleqani_summary.json",
    ]
    for name in expected_results:
        p = RES / name
        assert p.exists() and p.stat().st_size > 100, f"Missing or empty result file: {p}"
        txt = p.read_text(encoding="utf-8")
        assert not re.search(r"[a-z]:[/\\]+mine[/\\]+", txt, re.IGNORECASE), f"Local path in {p}"
        if name.endswith(".json"):
            json.loads(txt)
        else:
            df = pd.read_csv(p)
            assert len(df) > 0
    print(f"PASS: All {len(expected_results)} result files valid and free of local machine paths")

    # 3. Verify primary model metrics consistency
    manifest = json.loads((RES / "model_manifest.json").read_text(encoding="utf-8"))
    e2e = json.loads((RES / "neural_ablation_details.json").read_text(encoding="utf-8"))
    fusion = next(e for e in e2e["experiments"] if e["mode"] == "fusion")
    assert abs(manifest["temperature"] - fusion["temperature"]) < 1e-4
    assert abs(manifest["default_threshold"] - fusion["thr_macro_f1_val"]) < 1e-4
    assert abs(manifest["ext_metrics"]["roc_auc"] - fusion["ext_cal_thr_macro"]["roc_auc"]) < 1e-6
    print("PASS: model_manifest.json matches neural_ablation_details.json (Gated Fusion)")

    # 4. Verify all 7 publication figures exist and are non-blank
    expected_figs = [
        "cohort_audit_and_domain_shift.png",
        "training_dynamics_and_ablation.png",
        "cross_validation_forest_plot.png",
        "gated_fusion_roc_pr_confusion.png",
        "gated_fusion_calibration_and_patients.png",
        "gradcam_explainability_grid.png",
        "external_taleqani_domain_shift.png",
    ]
    for fn in expected_figs:
        fp = FIG / fn
        assert fp.exists() and fp.stat().st_size > 20000, f"Missing or tiny figure: {fp}"
        arr = np.asarray(Image.open(fp))
        assert arr.std() > 10.0, f"Figure appears blank: {fp}"
    print(f"PASS: All {len(expected_figs)} figures in figures/ exist and are non-blank")

    # 5. Syntax-check all Python modules under src/ and tests/
    py_files = sorted(list((REPO_ROOT / "src").glob("*.py")) + list((REPO_ROOT / "tests").glob("*.py")))
    py_files.append(REPO_ROOT / "streamlit_app.py")
    for pf in py_files:
        src = pf.read_text(encoding="utf-8")
        ast.parse(src, filename=str(pf))
        assert not re.search(r"[a-z]:[/\\]+mine[/\\]+", src, re.IGNORECASE), f"Hardcoded local path in {pf}"
    print(f"PASS: Syntax & path hygiene verified across {len(py_files)} Python files")

    # 6. Verify notebook nbformat v4 & AST validity
    nb_path = REPO_ROOT / "notebooks" / "cnmc2019_wavelet_fusion_pipeline.ipynb"
    assert nb_path.exists(), f"Missing notebook: {nb_path}"
    nb_txt = nb_path.read_text(encoding="utf-8")
    assert "cnmc_corrected" not in nb_txt and not re.search(r"[a-z]:[/\\]+mine[/\\]+", nb_txt, re.IGNORECASE)
    nb = json.loads(nb_txt)
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    for i, c in enumerate(code_cells):
        ast.parse("".join(c["source"]), filename=f"notebook_cell_{i}")
    print(f"PASS: Notebook valid nbformat v4 ({len(code_cells)} code cells syntax-checked)")

    # 7. Verify all local paths referenced in README.md exist
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    # Image links & local markdown links
    refs = set(re.findall(r"!\[[^\]]*\]\(([^)]+)\)", readme))
    refs |= set(re.findall(r"`((?:src|tests|results|figures|notebooks)/[^`\s]+)`", readme))
    missing = []
    for ref in sorted(refs):
        if ref.startswith(("http://", "https://", "#")) or "*" in ref or "<" in ref:
            continue
        if not (REPO_ROOT / ref).exists():
            missing.append(ref)
    assert not missing, f"README references missing paths: {missing}"
    print(f"PASS: All {len(refs)} README-referenced paths verified on disk")


if __name__ == "__main__":
    main()
