# Acute Lymphoblastic Leukemia Classification with Residual Gated RGB–Haar Wavelet Fusion

[![Python 3.11+](figures/badges/python.svg)](https://www.python.org/downloads/)
[![PyTorch](figures/badges/pytorch.svg)](https://pytorch.org/)
[![Streamlit](figures/badges/streamlit.svg)](https://streamlit.io/)
[![License: MIT](figures/badges/license-mit.svg)](LICENSE)
[![Research Only](figures/badges/research-only.svg)](#limitations-and-responsible-research-use)

[Overview](#project-overview) · [Key Findings](#main-scientific-findings) · [Architecture](#preprocessing-and-model-architectures) · [Results](#results) · [External Validation](#4-cross-institutional-zero-shot-external-validation-taleqani-hospital-all) · [Quickstart](#installation--quickstart) · [Structure](#repository-structure) · [Limitations](#limitations-and-responsible-research-use) · [Citation](#citation)

---

## Project Overview

**Acute Lymphoblastic Leukemia (ALL)** is an aggressive blood cancer in which immature white blood cells (**lymphoblasts**) proliferate in bone marrow and peripheral blood. Distinguishing malignant lymphoblasts (`ALL`) from healthy hematopoietic cells (`HEM`) under microscopy is challenging because cell morphology overlaps closely across patients and staining conditions.

This repository delivers a **strictly patient-disjoint biomedical deep learning pipeline** on the **C-NMC 2019 (ISBI)** benchmark—combining an **EfficientNet-B0** RGB encoder with a **high-frequency 2D Haar wavelet texture branch** via **residual gated fusion**, audited for duplicate/patient leakage, evaluated on a locked 27-patient test set, stress-tested zero-shot on an independent hospital dataset, and packaged as an interactive **Streamlit** Grad-CAM web application.

| Dimension | Summary |
| :--- | :--- |
| **Clinical Task** | Binary single-cell microscopy classification: **ALL** (leukemic blast) vs. **HEM** (healthy cell) |
| **Primary Model** | Residual Gated Fusion: EfficientNet-B0 + High-Frequency Haar Wavelets (`LH/HL/HH`, `4.58M` params) |
| **Data Integrity** | `15,114` raw BMPs audited · `106` train duplicates removed · `73 → 65` disjoint clusters · Pt 55 leak excluded |
| **Locked Test Set** | **`1,820` unseen cells from `27` patients** (`12` ALL, `15` HEM) — zero patient or duplicate overlap |
| **Headline Performance** | **ROC-AUC `0.870`** `[0.755, 0.936]` · **PR-AUC `0.894`** · **wF1 `0.792`** · **Sens `94.3%`** · **Spec `55.2%`** |
| **Cross-Hospital Test** | **Taleqani Hospital ALL** (`3,216` FOVs) — zero-shot transfer **fails** (`FOV ROC-AUC = 0.348–0.558`) |
| **Interactive App** | CPU-optimized Streamlit UI (`streamlit_app.py`) with 4× TTA, Grad-CAM & CSV/JSON batch export |

![Grad-CAM spatial explainability grid on unseen C-NMC 2019 test cells](figures/gradcam_explainability_grid.png)

*Example predictions and Grad-CAM spatial attention from the Residual Gated-Fusion model on **strictly unseen external-test cells** (C-NMC 2019): true positives (`ALL → ALL`), true negatives (`HEM → HEM`), false positives (`HEM → ALL`), and false negatives (`ALL → HEM`).*

---

## Main Scientific Findings

```mermaid
flowchart LR
    A["1. Integrity Audit<br/>15,114 raw BMPs<br/>106 train dups removed<br/>73 IDs -> 65 clusters<br/>Pt 55 leak excluded"] --> B["2. Gated Fusion Model<br/>EffNet-B0 + HF Haar (LH/HL/HH)<br/>FG norm · FP32 · EMA · 4x TTA"]
    B --> C["3. Locked Internal Test<br/>27 unseen patients (1,820 cells)<br/>ROC-AUC = 0.870 | PR-AUC = 0.894<br/>wF1 = 0.792 | Sens 94.3% | Spec 55.2%"]
    B --> D["4. Cross-Hospital Test<br/>Taleqani ALL (3,216 FOVs)<br/>FOV ROC-AUC = 0.348–0.558<br/>Zero-shot transfer fails"]
```

1. **Hidden leakage in C-NMC 2019 inflates naive splits:** Auditing all `15,114` BMPs uncovered `104` exact MD5 duplicates and `2` shifted exact copies in training, merged near-duplicate donors from `73` IDs into `65` strictly disjoint patient clusters, and identified preliminary **Patient 55** sharing `39/47` cells with training Patient 51 (all `47` excluded before testing).
2. **Residual gated fusion outperforms both single modalities:** Combining EfficientNet-B0 RGB embeddings with high-frequency Haar detail subbands (`LH/HL/HH`, dropping `LL` to avoid cell-size shortcuts) improves unseen-patient **ROC-AUC to `0.870`** (`PR-AUC = 0.894`, `Weighted F1 = 0.792`) compared with **RGB-only (`0.845`)** and **Wavelet-only (`0.825`)**.
3. **Foreground normalization and patient balancing reduce shortcut learning:** Handcrafted morphology/stain features alone collapse from `0.833` OOF to `0.623` external ROC-AUC. Patient-balanced sampling adds `+0.044` ROC-AUC over uniform sampling (`0.734 → 0.778`), and end-to-end foreground-normalized gated fusion raises healthy (`HEM`) specificity from **`39.8%` (frozen XGBoost)** to **`55.2%`**.
4. **Healthy-donor false positives remain the dominant error mode:** At the validation-tuned threshold (`t = 0.465`), the model catches **`94.3%` of leukemic blasts (`1,105/1,172`; `12/12` ALL patients)** but misclassifies **`44.8%` of healthy cells (`FP = 290`, `TN = 358`; `7/15` HEM patients)** due to strong inter-patient healthy-cell shift (`SMD = +0.86 to +0.93` in intensity, color ratio, and cell area).
5. **Zero-shot cross-hospital generalization fails without domain adaptation:** Without retraining, all models collapse on **Taleqani Hospital ALL** brightfield smears (`FOV ROC-AUC = 0.348–0.558` across `3,216` unique FOVs / `12,335` extracted WBCs). The audit also revealed **`198/804` (`24.6%`) blank black images** in the dataset's official `Segmented/Pro` folder.

---

## Datasets and Cohort Integrity Control

| Dataset | Role | Composition | Notes & Integrity Handling |
| :--- | :--- | :--- | :--- |
| **C-NMC 2019 Training Set** (`AIIMS`) | 5-fold patient-cluster CV & model training | `10,555` clean cells / `65` patient clusters | Verified against `C-NMC_Leukemia.sums` (`15,114` total BMPs). Removed `104` exact MD5 duplicates and `2` shifted exact copies; merged verified near-duplicate donor clusters (`73` IDs → `65` strictly disjoint clusters) using full `UID_` parsing for both `ALL` and `HEM` (`UID_H...`, `UID_h3`). |
| **C-NMC 2019 Preliminary Test** (`AIIMS`) | **Locked internal held-out test set** | `1,820` unseen cells / `27` patients (`12` ALL, `15` HEM) | Excluded all `47` cells from preliminary **Patient 55** because `39/47` cells are exact or re-segmented duplicates of training Patient 51. Zero patient, cluster, or MD5 overlap with training verified. |
| **C-NMC 2019 Final Test** (`AIIMS`) | Excluded from supervised evaluation | `2,586` unlabeled `600×600` images | No public ground-truth labels exist; excluded from all supervised metrics. Also note `1,867` basename collisions exist between preliminary and final test folders, so full relative paths are used throughout. |
| **Taleqani Hospital ALL** (Iran) | Cross-institutional zero-shot external test | `3,216` unique FOVs / `12,335` extracted WBCs | Dropped `40` exact MD5 duplicates from `Original/`. Audit found **`198/804` (`24.6%`) of official `Segmented/Pro` images are blank black**, so all WBC crops were extracted directly from `Original/`. No Taleqani data entered training. |

![Dataset integrity audit and covariate shift](figures/cohort_audit_and_domain_shift.png)

**Covariate shift finding:** Even within the same hospital (C-NMC 2019), healthy (`HEM`) cells exhibit substantial distribution shift between training and preliminary test patients—most strongly in green intensity (`SMD = +0.934`), red/blue ratio (`+0.933`), luminance p25 (`+0.910`), red intensity (`+0.901`), equivalent diameter (`+0.877`), and cell area fraction (`+0.859`). This shift directly drives false-positive rates on unseen healthy donors.

---

## Preprocessing and Model Architectures

```mermaid
flowchart LR
    I["Single-Cell Input<br/>320x320 centroid crop<br/>-> 160x160 FG-normalized"] --> R["RGB Branch<br/>EfficientNet-B0<br/>z_rgb (256-d)"]
    I --> W["High-Freq Haar Branch<br/>LH/HL/HH (9 ch, no LL)<br/>GroupNorm + SE -> z_wav (256-d)"]
    R --> G["Residual Gate<br/>g = sigmoid(W_g([z_rgb, z_wav]))<br/>z = z_rgb + g * z_wav"]
    W --> G
    G --> O["Linear Head + Temp Scaling<br/>4x D4 TTA -> Calibrated P(ALL)"]
```

1. **Fixed-scale cell-centered cropping:** Foreground-centroid `320×320` crop resized to `160×160` (bilinear), discarding uninformative black borders while preserving absolute physical cell scale.
2. **Foreground stain/contrast normalization:** Per-image channel standardization computed strictly over foreground pixels (`mean = 0.50`, `std = 0.18`, clipped to `[0.02, 0.99]`) with black background fixed at `0`, reducing inter-patient exposure and stain drift.
3. **High-frequency Haar wavelet branch (`WaveletBranch`):** Fixed orthonormal 2D Haar decomposition keeping only the **9 detail subbands (`LH, HL, HH × 3 RGB`)** and dropping `LL` approximation channels to discourage low-frequency cell-size/brightness shortcuts. Uses **GroupNorm** and squeeze-excitation (`SEBlock`) blocks for stability across patient batches.
4. **Residual gated fusion (`CNMCNet`):** Combines ImageNet-pretrained **EfficientNet-B0** embeddings (`z_rgb`, `256-d`) with wavelet embeddings (`z_wav`, `256-d`) via:

   $$z = z_{\text{rgb}} + \sigma\big(W_g([z_{\text{rgb}}, z_{\text{wav}}])\big) \odot z_{\text{wav}}$$

   Gate bias is initialized at `-1.5` so optimization starts near the pretrained RGB representation and selectively incorporates high-frequency chromatin texture.
5. **Training & calibration:** Pure **FP32** (preventing Turing FP16 overflow in SE/norm layers), full-epoch sampling, **Exponential Moving Average (`EMA = 0.992`)**, linear warmup followed by cosine decay, label smoothing (`0.03`), stacked **4× dihedral TTA** (original, horizontal flip, vertical flip, `rot90`), and **validation-only temperature scaling** (`T = 0.8663`) + macro-F1 threshold tuning (`t = 0.465`).

---

## Results

All confidence intervals below are **95% patient-cluster bootstrap CIs** (resampling patients, not i.i.d. cells, with 1,000 replicates). No external test images were used for training, checkpoint selection, calibration, or threshold tuning.

### 1. Primary End-to-End Neural Ablation (Locked 27-Patient External Test)

| Model | Params | Best Ep | Val ROC-AUC | Ext ROC-AUC `[95% CI]` | Ext PR-AUC | Ext Macro F1 | Ext Weighted F1 `[95% CI]` | Sens (ALL) | Spec (HEM) | ECE (Raw / Cal) | Patient Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Wavelet-Only (HF Haar) | `0.114M` | 5 | `0.9425` | `0.8251 [0.708, 0.901]` | `0.8638` | `0.7555` | `0.7802 [0.681, 0.863]` | `88.3%` | `61.0%` | `0.055 / 0.102` | `81.5%` (22/27) |
| RGB-Only (EffNet-B0) | `4.338M` | 10 | `0.8236` | `0.8452 [0.745, 0.904]` | `0.8881` | `0.7205` | `0.7563 [0.625, 0.866]` | `94.8%` | `46.5%` | `0.076 / 0.075` | `63.0%` (17/27) |
| **Residual Gated Fusion** | **`4.583M`** | **10** | **`0.9011`** | **`0.8698 [0.755, 0.936]`** | **`0.8936`** | **`0.7641`** | **`0.7920 [0.675, 0.889]`** | **`94.3%`** | **`55.2%`** | **`0.060 / 0.076`** | **`70.4%` (19/27)** |

![Training dynamics and neural ablation](figures/training_dynamics_and_ablation.png)

**Primary model performance (Residual Gated Fusion, `t = 0.465`):**

![Gated fusion ROC, PR, and confusion matrix](figures/gated_fusion_roc_pr_confusion.png)

| | Predicted HEM (`0`) | Predicted ALL (`1`) | Row Total |
| :--- | :---: | :---: | :---: |
| **True HEM (`0`)** | **TN = `358` (`55.2%`)** | **FP = `290` (`44.8%`)** | `648` |
| **True ALL (`1`)** | **FN = `67` (`5.7%`)** | **TP = `1,105` (`94.3%`)** | `1,172` |

- Overall cell accuracy: **`80.4%`** (`1,463 / 1,820`), balanced accuracy: **`74.8%`**, ALL precision (PPV): **`79.2%`**, HEM precision (NPV): **`84.2%`**.
- Patient-level accuracy (mean calibrated probability `≥ 0.465`): **`19/27 (70.4%)`** — **`12/12` ALL patients** and **`7/15` HEM patients** correctly identified.

![Calibration and per-patient accuracy](figures/gated_fusion_calibration_and_patients.png)

### 2. Confusion Matrix & Error Analysis (Why HEM False Positives Persist)

Under the pre-specified validation-tuned threshold `t = 0.465`, the Residual Gated-Fusion model maintains high sensitivity (`94.3%`, only `67` missed blasts) while keeping true negatives above false positives (`TN = 358 > FP = 290`, `55.2%` specificity). In contrast, the frozen-feature XGBoost baseline (`cv_ablation_metrics.csv`, tuned to `t = 0.35` on OOF data) exhibited substantially lower specificity (`TN = 258 [39.8%] < FP = 390 [60.2%]` at its OOF threshold, `ROC-AUC = 0.829`, `Patient Acc = 51.9%`), demonstrating why end-to-end foreground-normalized gated fusion is the primary model.

Because `HEM` cells shift strongly in intensity, color ratio, and cell area between training and held-out test patients (`SMD = +0.86 to +0.93`), healthy-donor false positives remain the dominant error mode. For reference only (exploratory post-hoc analysis on the external test set — **not** used for model selection or default deployment settings), adjusting the decision threshold trades sensitivity for specificity:

| Threshold `t` | TN (HEM Spec) | FP (HEM Err) | FN (ALL Err) | TP (ALL Sens) | Balanced Acc | Weighted F1 | Patient Acc (ALL / HEM) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.465` *(default, val-tuned)* | `358 (55.2%)` | `290 (44.8%)` | `67 (5.7%)` | `1,105 (94.3%)` | `0.748` | `0.792` | `19/27` (`12/12` / `7/15`) |
| `0.500` *(post-hoc)* | `376 (58.0%)` | `272 (42.0%)` | `75 (6.4%)` | `1,097 (93.6%)` | `0.758` | `0.800` | `19/27` (`12/12` / `7/15`) |
| `0.550` *(post-hoc)* | `399 (61.6%)` | `249 (38.4%)` | `94 (8.0%)` | `1,078 (92.0%)` | `0.768` | `0.805` | `21/27` (`12/12` / `9/15`) |
| `0.650` *(post-hoc)* | `455 (70.2%)` | `193 (29.8%)` | `132 (11.3%)` | `1,040 (88.7%)` | `0.795` | `0.819` | `24/27` (`11/12` / `13/15`) |

### 3. Five-Fold Patient-Cluster CV Baselines (Frozen Features)

![5-fold patient-cluster CV ablation forest plot](figures/cross_validation_forest_plot.png)

| Experiment | OOF ROC-AUC | OOF wF1 | Ext ROC-AUC `[95% CI]` | Ext Macro F1 | Ext wF1 `[95% CI]` | Patient Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| RGB + Haar + Morph (LogReg) | `0.8423` | `0.8211` | `0.8311 [0.725, 0.898]` | `0.7468` | `0.7735 [0.684, 0.848]` | `74.1%` (20/27) |
| RGB + Haar Fusion (XGB) | `0.8925` | `0.8528` | `0.8293 [0.728, 0.901]` | `0.6824` | `0.7253 [0.591, 0.838]` | `51.9%` (14/27) |
| RGB + Haar Fusion (LogReg) | `0.8359` | `0.8175` | `0.8133 [0.700, 0.884]` | `0.7217` | `0.7548 [0.649, 0.848]` | `59.3%` (16/27) |
| RGB Raw + FG-Norm (LogReg) | `0.8357` | `0.8149` | `0.8076 [0.700, 0.873]` | `0.6998` | `0.7378 [0.616, 0.842]` | `51.9%` (14/27) |
| Haar Wavelet Only (XGB) | `0.8861` | `0.8508` | `0.8054 [0.680, 0.887]` | `0.6936` | `0.7301 [0.607, 0.832]` | `55.6%` (15/27) |
| Haar Wavelet Only (LogReg) | `0.8558` | `0.8311` | `0.7949 [0.664, 0.883]` | `0.7013` | `0.7383 [0.611, 0.842]` | `59.3%` (16/27) |
| RGB EffNet-B0 (Pat-Bal) | `0.8253` | `0.8030` | `0.7779 [0.690, 0.837]` | `0.6586` | `0.7057 [0.556, 0.832]` | `44.4%` (12/27) |
| RGB EffNet-B0 FG-Norm (Pat-Bal) | `0.8524` | `0.8116` | `0.7487 [0.628, 0.827]` | `0.6879` | `0.7256 [0.607, 0.822]` | `51.9%` (14/27) |
| RGB EffNet-B0 (Uniform) | `0.8215` | `0.8075` | `0.7337 [0.649, 0.796]` | `0.5913` | `0.6531 [0.472, 0.809]` | `44.4%` (12/27) |
| Morphology & Stain Only (LogReg) | `0.8334` | `0.8032` | `0.6233 [0.443, 0.750]` | `0.5921` | `0.6298 [0.497, 0.745]` | `48.1%` (13/27) |

### 4. Cross-Institutional Zero-Shot External Validation (Taleqani Hospital ALL)

**Zero-shot cross-hospital generalization does NOT succeed.** Evaluated directly without retraining on `3,216` unique Taleqani brightfield FOVs (`12,335` segmented WBC crops extracted from `Original/`):

| Model (Zero-Shot, Frozen) | Cell ROC-AUC | FOV ROC-AUC | FOV PR-AUC | Benign Spec | Early Sens | Pre-B Sens | Pro-B Sens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| EffNet-B0 FG-Norm (LogReg) | `0.5713` | `0.5584` | `0.8759` | `98.4%` | `2.1%` | `11.5%` | `0.1%` |
| RGB-Only (EffNet-B0) | `0.4643` | `0.4356` | `0.8224` | `100.0%` | `0.0%` | `0.0%` | `0.0%` |
| FG-Norm EffNet + Haar (XGB) | `0.4381` | `0.3992` | `0.8234` | `100.0%` | `0.0%` | `0.0%` | `0.0%` |
| Wavelet-Only (HF Haar) | `0.4046` | `0.3640` | `0.8006` | `100.0%` | `0.0%` | `0.0%` | `0.0%` |
| Residual Gated Fusion | `0.4170` | `0.3482` | `0.7893` | `99.6%` | `0.0%` | `0.0%` | `0.0%` |

Models collapse toward predicting `Benign/HEM` due to brightfield-versus-darkfield background artifacts, staining chemistry differences, and magnification mismatch. These results are reported transparently as a negative generalization finding motivating future multi-center domain adaptation.

![External Taleqani Hospital zero-shot validation](figures/external_taleqani_domain_shift.png)

---

## Installation & Quickstart

### Run the Streamlit Inference App (Minimal CPU Environment)

```bash
pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

On Windows, you can also run `launch_app.bat` or `./launch_app.ps1`.

The app automatically resolves the trained checkpoint from a local folder (`models/`), caches downloads safely, or fetches `cnmc_effnetb0_fusion_best.pt` from GitHub Release `v1.0-models` with strict **SHA-256 verification** (`704022bdb9fad88c...`).

**Streamlit Community Cloud deployment:**
1. Point Streamlit Cloud to `streamlit_app.py` (Python 3.11+ with `requirements.txt`).
2. If this repository is **public**, zero secrets are required. If kept **private**, add `GITHUB_TOKEN = "<fine-grained PAT with repo read>"` under **App Settings → Secrets**.

### Reproduce the Full Research Pipeline

```bash
pip install -r requirements.txt -r requirements-dev.txt

python src/audit.py
python src/preprocessing.py
python src/cross_validation.py
python src/train.py
python src/external_taleqani.py
python src/plotting.py
```

Once official ALL-IDB2 access is granted by the University of Milan:

```bash
python src/external_allidb2.py --data-dir ./ALL_IDB2
```

### Run Verification Tests

```bash
python tests/test_repository.py
python tests/test_inference.py
python src/external_allidb2.py --self-test
```

For clean CPU-only deployment verification inside a fresh virtual environment installed strictly from `requirements.txt`:

```bash
python tests/test_deployment.py
```

See `notebooks/cnmc2019_wavelet_fusion_pipeline.ipynb` for a concise interactive walkthrough of all study outputs.

---

## Repository Structure

```text
.
├── src/
│   ├── audit.py                 # C-NMC 2019 MD5/near-duplicate audit & patient clustering
│   ├── preprocessing.py         # Fixed-scale 320->160 cropping, FG norm, Haar & morphology features
│   ├── architectures.py         # CNMCNet (wavelet_only, rgb_only, residual gated fusion) + Grad-CAM
│   ├── evaluation.py            # Calibration (ECE/temperature), metrics, patient-cluster bootstrap CIs
│   ├── cross_validation.py      # 5-fold patient-cluster CV ablation across 10 feature baselines
│   ├── train.py                 # End-to-end FP32 + EMA + warmup/cosine training & evaluation
│   ├── external_taleqani.py     # Taleqani Hospital ALL dataset audit & zero-shot evaluation
│   ├── external_allidb2.py      # Ready-to-run zero-shot evaluator for official ALL-IDB2
│   ├── inference.py             # Lightweight CPU inference engine (SHA-256 verified release loading)
│   ├── web_app.py               # Streamlit single-image & batch inference UI with Grad-CAM
│   └── plotting.py              # Publication figure generator (300 DPI)
├── notebooks/
│   └── cnmc2019_wavelet_fusion_pipeline.ipynb   # Reproducible study walkthrough notebook
├── results/
│   ├── model_manifest.json              # Checkpoint metadata, SHA-256, temperature & threshold
│   ├── dataset_audit_summary.json       # Verified cohort counts & zero-leakage assertions
│   ├── covariate_shift.csv              # Train vs. preliminary test standardized mean differences
│   ├── cv_ablation_metrics.csv          # Summary table: 10 feature-level CV baselines
│   ├── cv_ablation_details.json         # Detailed OOF/test metrics & patient-cluster bootstrap CIs
│   ├── neural_ablation_metrics.csv      # Summary table: wavelet_only, rgb_only, fusion
│   ├── neural_ablation_details.json     # Epoch histories, CIs, calibration & operating thresholds
│   └── external_taleqani_summary.json   # Taleqani audit & zero-shot evaluation results
├── figures/
│   ├── badges/                  # Self-hosted vector SVG badges for reliable rendering
│   └── *.png                    # 7 publication-grade 300 DPI study figures
├── tests/
│   ├── test_inference.py        # Parity, Grad-CAM, batch isolation & AppTest checks
│   ├── test_deployment.py       # Clean CPU-only venv, release download & SHA-256 checks
│   └── test_repository.py       # Audit, artifact hygiene, figures, notebook & README checks
├── .streamlit/config.toml       # Streamlit server configuration
├── streamlit_app.py             # Root entrypoint for Streamlit Community Cloud
├── requirements.txt             # Minimal runtime dependencies (CPU inference + web UI)
├── requirements-dev.txt         # Full training, CV, audit & plotting dependencies
├── launch_app.bat               # Windows double-click launcher
├── launch_app.ps1               # PowerShell launcher
├── CITATION.cff                 # Machine-readable academic citation metadata
└── LICENSE                      # MIT License
```

Raw datasets, local feature caches, personal documents, and model weight binaries (`.pt`) are excluded via `.gitignore`. The trained `cnmc_effnetb0_fusion_best.pt` checkpoint (`18.6 MB`, SHA-256 verified) is distributed through GitHub Release `v1.0-models`.

---

## Limitations and Responsible Research Use

- **Single-institution training:** All supervised models were trained strictly on C-NMC 2019 pre-segmented single-cell crops from AIIMS New Delhi. As shown on Taleqani Hospital smears, zero-shot generalization to different microscopes, staining protocols, or brightfield crops fails.
- **Wide patient-level uncertainty:** With `27` held-out test patients (`12` ALL, `15` HEM), patient-cluster bootstrap 95% confidence intervals are wide (`ROC-AUC: 0.755–0.936`; `Weighted F1: 0.675–0.889`).
- **Healthy-cell false positives:** Inter-patient `HEM` covariate shift produces a `44.8%` false-positive rate at the sensitivity-prioritized default threshold (`t = 0.465`).
- **Temperature scaling under shift:** Fold-0 temperature scaling (`T = 0.8663`) slightly sharpens probabilities and marginally increases external test ECE (`0.060 → 0.076`) compared with raw logits.
- **No clinical validation:** This repository and its interactive web application are strictly for **academic research and educational demonstration**. They are **not** certified medical devices and must **not** be used for clinical diagnosis, screening, or treatment decisions.

---

## Citation

If you use this code, model weights, or findings in academic work, please cite this repository (also available via GitHub's **Cite this repository** button from [CITATION.cff](CITATION.cff)):

```bibtex
@software{gebrie2026cnmc_fusion,
  author  = {Gebrie, Marye Agegn},
  title   = {Acute Lymphoblastic Leukemia Classification with Residual Gated RGB-Haar Wavelet Fusion},
  year    = {2026},
  version = {1.0.0},
  license = {MIT},
  url     = {https://github.com/MARYE-AGEGN/LEUKEMIA-Detction-}
}
```

---

## License

The source code in this repository is licensed under the [MIT License](LICENSE) — Copyright (c) 2026 Marye Agegn Gebrie.

Third-party datasets referenced by this study (**C-NMC 2019**, **Taleqani Hospital ALL**, and **ALL-IDB2**) are not redistributed here and remain governed by their respective original licenses and access terms.
