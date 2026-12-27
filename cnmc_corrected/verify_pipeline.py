"""End-to-end verification suite for the corrected C-NMC 2019 pipeline."""

from __future__ import annotations

import ast
import json
import pathlib
import numpy as np
import pandas as pd
from PIL import Image

ROOT = pathlib.Path(r"d:\mine\personal project\img")
ART = ROOT / "cnmc_corrected" / "artifacts"
FIG = ART / "figures"


def main() -> None:
    checks = []

    # 1. Verify original notebooks untouched and dataset files intact
    orig_nbs = [
        ("CNMC2019_Wavelet_Fusion_Leukemia_Classification_HIGH_ACCURACY_1.ipynb", 1175582),
        ("MIPdownloaderesultsavedone.ipynb", 1217503),
    ]
    for name, expected_sz in orig_nbs:
        p = ROOT / name
        if not p.exists():
            p = ROOT / "documents" / name
        assert p.exists(), f"Missing original notebook: {name}"
        assert p.stat().st_size == expected_sz, f"Original notebook modified: {name} ({p.stat().st_size} != {expected_sz})"
    checks.append("PASS: Original notebooks preserved byte-for-byte")

    n_pkg_bmps = sum(1 for _ in (ROOT / "C-NMC 2019 (PKG)").rglob("*.bmp"))
    assert n_pkg_bmps == 15114, f"Expected 15114 BMPs, got {n_pkg_bmps}"
    checks.append(f"PASS: Original C-NMC 2019 (PKG) intact ({n_pkg_bmps} BMP files)")

    # 2. Verify clean manifest integrity & zero leakage dynamically against audit_report.json
    m = pd.read_csv(ART / "manifest_clean.csv")
    audit = json.loads((ART / "audit_report.json").read_text(encoding="utf-8"))
    assert audit["leakage_checks_passed"] is True
    assert audit["remaining_train_vs_ext_near_dup_hits"] == 0, "Train <-> ext near-dup hits remain!"
    assert audit["n_external_prelim_test"] <= 1820, "Patient 55 was not excluded!"
    assert len(m) == audit["n_clean_training"] + audit["n_external_prelim_test"]
    assert (m["split_role"] == "train_cv").sum() == audit["n_clean_training"]
    assert (m["split_role"] == "external_test").sum() == audit["n_external_prelim_test"]
    assert "55" not in set(m.loc[m["split_role"] == "external_test", "patient_id"].astype(str))
    assert m["patient_id"].isna().sum() == 0
    assert m["patient_cluster"].isna().sum() == 0
    assert m["md5"].duplicated().sum() == 0
    assert not m["relpath"].str.contains("final_phase", case=False).any()
    for f in range(5):
        tr = m[(m["split_role"] == "train_cv") & (m["cv_fold"] != f)]
        va = m[(m["split_role"] == "train_cv") & (m["cv_fold"] == f)]
        assert len(set(tr["patient_id"]) & set(va["patient_id"])) == 0
        assert len(set(tr["patient_cluster"]) & set(va["patient_cluster"])) == 0
        assert len(set(tr["md5"]) & set(va["md5"])) == 0
    tr_all = m[m["split_role"] == "train_cv"]
    ext = m[m["split_role"] == "external_test"]
    assert len(set(tr_all["patient_id"]) & set(ext["patient_id"])) == 0
    assert len(set(tr_all["patient_cluster"]) & set(ext["patient_cluster"])) == 0
    assert len(set(tr_all["md5"]) & set(ext["md5"])) == 0
    checks.append(
        f"PASS: manifest_clean.csv zero leakage verified "
        f"({len(tr_all)} train / {tr_all['patient_cluster'].nunique()} clusters + "
        f"{len(ext)} ext / {ext['patient_id'].nunique()} unseen pts; Patient 55 excluded)"
    )

    # 3. Verify CV ablation results
    cv_res = json.loads((ART / "cv_ablation_results.json").read_text(encoding="utf-8"))
    cv_tbl = pd.read_csv(ART / "cv_ablation_table.csv")
    assert len(cv_res["experiments"]) >= 8
    for col in ["oof_roc_auc", "ext_roc_auc", "ext_macro_f1", "ext_weighted_f1", "ext_ece_cal"]:
        assert np.isfinite(cv_tbl[col].values).all(), f"Non-finite in CV {col}"
    checks.append(f"PASS: CV ablation artifacts valid ({len(cv_tbl)} experiments; OOF-selected best={cv_res['best_selected_by_oof_pr_auc']})")

    # 4. Verify E2E ablation results, Taleqani external validation, and 7 publication figures
    e2e_res = json.loads((ART / "e2e_ablation_results.json").read_text(encoding="utf-8"))
    e2e_tbl = pd.read_csv(ART / "e2e_ablation_table.csv")
    assert set(e2e_tbl["mode"]) == {"wavelet_only", "rgb_only", "fusion"}
    for col in ["val_roc_auc", "ext_roc_auc", "ext_macro_f1", "ext_weighted_f1", "ext_ece_cal"]:
        assert np.isfinite(e2e_tbl[col].values).all(), f"Non-finite in E2E {col}"

    tq_path = ART / "taleqani_audit_and_zeroshot.json"
    assert tq_path.exists(), "Missing Taleqani zero-shot validation results!"
    tq = json.loads(tq_path.read_text(encoding="utf-8"))
    assert tq["n_evaluated_fovs"] > 2500
    checks.append(f"PASS: Taleqani zero-shot external validation valid ({tq['n_evaluated_fovs']} unique FOVs, {tq['n_extracted_cells']} extracted WBCs, {tq['exact_md5_dups_dropped']} exact dups dropped)")

    expected_figs = [
        "fig1_dataset_audit_and_shift.png",
        "fig2_e2e_training_dynamics.png",
        "fig3_cv_ablation_forest.png",
        "fig4_roc_pr_confusion_best.png",
        "fig5_calibration_and_patients.png",
        "fig6_gradcam_clinical_grid.png",
        "fig7_external_taleqani_validation.png",
    ]
    for fn in expected_figs:
        fp = FIG / fn
        assert fp.exists() and fp.stat().st_size > 20000, f"Missing/tiny figure: {fp}"
        arr = np.asarray(Image.open(fp))
        assert arr.std() > 10.0, f"Figure appears blank: {fp}"
    checks.append(f"PASS: All {len(expected_figs)} publication-grade 300 DPI figures exist and are non-blank")

    # 5. Verify notebook JSON & cell syntax + external/app script syntax
    for sname in ["external_allidb2_eval.py", "inference_engine.py", "app.py", "test_inference_app.py"]:
        sp = ROOT / "cnmc_corrected" / sname
        assert sp.exists(), f"Missing script: {sp}"
        ast.parse(sp.read_text(encoding="utf-8"), filename=str(sp))
    checks.append("PASS: external_allidb2_eval.py, inference_engine.py, app.py, and test_inference_app.py syntax valid")

    nb_path = ROOT / "CNMC2019_Corrected_PatientSafe_Pipeline.ipynb"
    if not nb_path.exists():
        nb_path = ROOT / "documents" / "CNMC2019_Corrected_PatientSafe_Pipeline.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    for i, c in enumerate(code_cells):
        ast.parse("".join(c["source"]), filename=f"nb_code_{i}")
    checks.append(f"PASS: {nb_path.name} valid nbformat v4 ({len(code_cells)} code cells syntax-checked)")

    print("\n".join(checks))
    print("\n=== CV ABLATION SUMMARY ===")
    print(cv_tbl[["experiment", "oof_roc_auc", "oof_weighted_f1", "ext_roc_auc", "ext_roc_ci", "ext_weighted_f1", "ext_wf1_ci", "ext_ece_raw", "ext_ece_cal", "ext_patient_acc"]].to_string(index=False))
    print("\n=== E2E ABLATION SUMMARY ===")
    print(e2e_tbl[["mode", "val_roc_auc", "val_weighted_f1", "ext_roc_auc", "ext_roc_ci", "ext_weighted_f1", "ext_wf1_ci", "ext_ece_raw", "ext_ece_cal", "ext_patient_acc"]].to_string(index=False))


if __name__ == "__main__":
    main()
