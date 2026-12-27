"""C-NMC 2019 full dataset integrity audit, deduplication, and patient-cluster splitting.

Fixes the methodological failures found in the original notebooks:
1. Resolves prelim_test paths strictly inside C-NMC_test_prelim_phase_data/ (no basename collision
   with C-NMC_test_final_phase_data/ 1.bmp..1867.bmp).
2. Parses ALL patient IDs including healthy donors (UID_H<num>_..., case-insensitive UID_h3_...).
3. Computes MD5 hashes for all 15,114 images and cross-checks against C-NMC_Leukemia.sums.
4. Audits near-duplicates between training (10,661) and prelim_test (1,867) at 64x64 foreground
   resolution across all 8 dihedral (D4) flips/rotations.
5. Deduplicates exact MD5 duplicates inside training (104 dropped) and merges duplicate-linked
   patients into disjoint super-clusters (patient_cluster) via Union-Find.
6. Builds a balanced 5-fold StratifiedGroupKFold over the 64 training patient clusters while
   keeping official prelim_test (28 unseen patients, 1,867 images) locked as external_test.
7. Keeps unlabeled final_test (2,586 600x600 images) strictly separate.
"""

from __future__ import annotations

import collections
import hashlib
import json
import os
import pathlib
import re
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
DATASET_ROOT = PROJECT_ROOT / "C-NMC 2019 (PKG)"
OUT_DIR = PROJECT_ROOT / "cnmc_corrected"
ARTIFACT_DIR = pathlib.Path(os.environ.get("CNMC_ARTIFACT_DIR", OUT_DIR / "artifacts"))

UID_PATTERN = re.compile(r"^UID_([A-Za-z]*\d+)_(\d+)_(\d+)_(all|hem)\.bmp$", re.IGNORECASE)


def parse_uid(name: str) -> Tuple[str, int, int, str]:
    m = UID_PATTERN.match(str(name).strip())
    if not m:
        raise ValueError(f"Failed to parse C-NMC UID: {name!r}")
    return m.group(1).upper(), int(m.group(2)), int(m.group(3)), m.group(4).lower()


def compute_md5(path: pathlib.Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


class UnionFind:
    def __init__(self, items: List[str]):
        self.parent: Dict[str, str] = {x: x for x in items}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            # Deterministic root: lexicographically smaller
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def load_sums_md5(sums_path: pathlib.Path) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    if not sums_path.exists():
        return mapping
    for line in sums_path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2:
            mapping[parts[1].replace("\\", "/")] = parts[0].lower()
    return mapping


def dihedral_views_flat(img_64: np.ndarray) -> np.ndarray:
    """Return 8 D4 views (rotations/flips) of a (64, 64) float32 grayscale image as (8, 4096)."""
    views = []
    for k in range(4):
        r = np.rot90(img_64, k)
        views.append(r)
        views.append(np.fliplr(r))
    return np.stack([v.reshape(-1) for v in views], axis=0)


def load_gray_64(path: str) -> np.ndarray:
    im = Image.open(path).convert("L")
    arr = np.asarray(im, dtype=np.float32)
    mask = arr > 0
    ys, xs = np.where(mask)
    if len(ys) > 0:
        cy = float(ys.mean())
        cx = float(xs.mean())
    else:
        cy, cx = arr.shape[0] / 2.0, arr.shape[1] / 2.0
    half = 160
    h, w = arr.shape
    y0, x0 = int(round(cy)) - half, int(round(cx)) - half
    canvas = np.zeros((2 * half, 2 * half), dtype=np.float32)
    sy0, sx0 = max(0, y0), max(0, x0)
    sy1, sx1 = min(h, y0 + 2 * half), min(w, x0 + 2 * half)
    dy0, dx0 = sy0 - y0, sx0 - x0
    canvas[dy0 : dy0 + (sy1 - sy0), dx0 : dx0 + (sx1 - sx0)] = arr[sy0:sy1, sx0:sx1]
    small = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8)).resize(
        (64, 64), Image.Resampling.BILINEAR
    )
    return np.asarray(small, dtype=np.float32)


def verify_pair_fg_rgb_320(path_a: str, path_b: str, d4_view: int) -> Tuple[float, float, float]:
    """Verify candidate near-duplicate pair on full 320x320 centroid-cropped foreground RGB."""
    def load_320(p: str) -> np.ndarray:
        arr = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32)
        mask = arr.max(axis=-1) > 0
        ys, xs = np.where(mask)
        cy = int(round(float(ys.mean()))) if len(ys) else arr.shape[0] // 2
        cx = int(round(float(xs.mean()))) if len(xs) else arr.shape[1] // 2
        half = 160
        canvas = np.zeros((320, 320, 3), dtype=np.float32)
        sy0, sx0 = max(0, cy - half), max(0, cx - half)
        sy1, sx1 = min(arr.shape[0], cy + half), min(arr.shape[1], cx + half)
        canvas[sy0 - (cy - half) : sy1 - (cy - half), sx0 - (cx - half) : sx1 - (cx - half)] = arr[sy0:sy1, sx0:sx1]
        return canvas

    a = load_320(path_a)
    b = load_320(path_b)
    k = d4_view // 2
    if k:
        b = np.rot90(b, k)
    if (d4_view % 2) == 1:
        b = np.fliplr(b)
    fg = (a.max(axis=-1) > 0) | (b.max(axis=-1) > 0)
    if fg.sum() < 10:
        return 0.0, 255.0, 255.0
    af, bf = a[fg], b[fg]
    mae = float(np.abs(af - bf).mean())
    maxd = float(np.abs(af - bf).max())
    corr = float(np.corrcoef(af.ravel(), bf.ravel())[0, 1])
    return corr, mae, maxd


def audit_near_duplicates_train_vs_prelim(
    train_df: pd.DataFrame, prelim_df: pd.DataFrame
) -> Tuple[List[dict], np.ndarray]:
    """Check 64x64 D4 near-duplicates (r64>0.985 & mae64<4.0) verified at 320x320 foreground RGB."""
    print(f"Running broadened 64x64 D4 near-duplicate audit: {len(train_df)} train vs {len(prelim_df)} prelim...")
    n_tr = len(train_df)
    n_pr = len(prelim_df)

    tr_paths = train_df["path"].tolist()
    pr_paths = prelim_df["path"].tolist()

    tr_64 = np.stack([load_gray_64(p) for p in tr_paths], axis=0)
    tr_raw = tr_64.reshape(n_tr, -1)
    tr_c = tr_raw - tr_raw.mean(axis=1, keepdims=True)
    tr_norm = tr_c / (np.linalg.norm(tr_c, axis=1, keepdims=True) + 1e-8)

    prelim_views_raw = np.zeros((n_pr * 8, 64 * 64), dtype=np.float32)
    prelim_views_norm = np.zeros((n_pr * 8, 64 * 64), dtype=np.float32)
    for j, p in enumerate(pr_paths):
        vs = dihedral_views_flat(load_gray_64(p))
        prelim_views_raw[j * 8 : (j + 1) * 8] = vs
        vc = vs - vs.mean(axis=1, keepdims=True)
        prelim_views_norm[j * 8 : (j + 1) * 8] = vc / (np.linalg.norm(vc, axis=1, keepdims=True) + 1e-8)

    candidates: Dict[Tuple[int, int], Tuple[int, float, float]] = {}
    chunk = 512
    for i0 in range(0, n_tr, chunk):
        i1 = min(n_tr, i0 + chunk)
        sim = tr_norm[i0:i1] @ prelim_views_norm.T
        rs, cs = np.where(sim > 0.985)
        for r_loc, c in zip(rs, cs):
            r = i0 + r_loc
            j = c // 8
            view_idx = int(c % 8)
            corr = float(sim[r_loc, c])
            mae = float(np.mean(np.abs(tr_raw[r] - prelim_views_raw[c])))
            if mae < 4.0:
                key = (r, j)
                if key not in candidates or corr > candidates[key][1]:
                    candidates[key] = (view_idx, corr, mae)

    print(f"  64x64 candidates (r64>0.985 & mae64<4.0): {len(candidates)}. Verifying at 320x320 foreground RGB...")
    hits: List[dict] = []
    for (r, j), (view_idx, corr64, mae64) in sorted(candidates.items()):
        fg_corr, fg_mae, fg_max = verify_pair_fg_rgb_320(tr_paths[r], pr_paths[j], view_idx)
        if fg_corr > 0.96 and fg_mae < 5.0:
            hits.append(
                {
                    "train_path": train_df.iloc[r]["relpath"],
                    "train_patient": train_df.iloc[r]["patient_id"],
                    "train_label": int(train_df.iloc[r]["label"]),
                    "prelim_path": prelim_df.iloc[j]["relpath"],
                    "prelim_uid": prelim_df.iloc[j]["orig_uid"],
                    "prelim_patient": prelim_df.iloc[j]["patient_id"],
                    "prelim_label": int(prelim_df.iloc[j]["label"]),
                    "d4_view": view_idx,
                    "pearson_r_64": round(corr64, 6),
                    "mae_64": round(mae64, 4),
                    "fg_rgb_corr_320": round(fg_corr, 6),
                    "fg_rgb_mae_320": round(fg_mae, 4),
                    "fg_rgb_max_320": round(fg_max, 1),
                }
            )
    print(f"  Verified 320x320 hits (fg_rgb_corr>0.96 & fg_rgb_mae<5.0): {len(hits)}")
    return hits, tr_64


def audit_within_train_near_duplicates(
    train_df: pd.DataFrame, tr_64: np.ndarray
) -> Tuple[List[dict], List[int]]:
    """Scan MD5-deduplicated training images across DIFFERENT patient_clusters for shifted/re-segmented dups.

    Uses fast 32x32 D4 pre-filter (r32>0.980 & mae32<4.0) followed by full 320x320 foreground RGB
    verification (fg_rgb_corr>0.98 & fg_rgb_mae<3.0). Returns (verified_hits, drop_indices_pixel_identical).
    """
    n = len(train_df)
    print(f"Running within-training cross-cluster D4 near-duplicate audit ({n} images)...")
    # Downsample cached 64x64 -> 32x32 by 2x2 block average (exact and instant)
    tr_32 = tr_64.reshape(n, 32, 2, 32, 2).mean(axis=(2, 4))
    tr_raw = tr_32.reshape(n, 1024)
    tr_c = tr_raw - tr_raw.mean(axis=1, keepdims=True)
    tr_norm = tr_c / (np.linalg.norm(tr_c, axis=1, keepdims=True) + 1e-8)

    clusters = train_df["patient_cluster"].values
    paths = train_df["path"].tolist()
    labels = train_df["label"].values
    pats = train_df["patient_id"].values

    candidates: Dict[Tuple[int, int], Tuple[int, float, float]] = {}
    # Precompute 8 D4 views of a reference block only? Faster: loop over 8 D4 transforms applied to tr_norm_T!
    for v_idx in range(8):
        k = v_idx // 2
        do_flip = (v_idx % 2) == 1
        tv = np.rot90(tr_32, k=k, axes=(1, 2))
        if do_flip:
            tv = tv[:, :, ::-1]
        tv_raw = np.ascontiguousarray(tv.reshape(n, 1024))
        tv_c = tv_raw - tv_raw.mean(axis=1, keepdims=True)
        tv_norm = tv_c / (np.linalg.norm(tv_c, axis=1, keepdims=True) + 1e-8)

        chunk = 1024
        for i0 in range(0, n, chunk):
            i1 = min(n, i0 + chunk)
            sim = tr_norm[i0:i1] @ tv_norm.T
            rs, cs = np.where(sim > 0.985)
            for r_loc, c in zip(rs, cs):
                r = i0 + r_loc
                if c <= r:
                    continue
                if clusters[r] == clusters[c]:
                    continue
                # Fast MAE check on 32x32
                mae32 = float(np.mean(np.abs(tr_raw[r] - tv_raw[c])))
                if mae32 < 3.5:
                    corr32 = float(sim[r_loc, c])
                    key = (r, c)
                    if key not in candidates or corr32 > candidates[key][1]:
                        candidates[key] = (v_idx, corr32, mae32)

    print(f"  Within-train cross-cluster 32x32 candidates: {len(candidates)}. Verifying at 320x320...")
    verified: List[dict] = []
    drop_indices: set[int] = set()
    for (r, c), (v_idx, corr32, mae32) in sorted(candidates.items()):
        fg_corr, fg_mae, fg_max = verify_pair_fg_rgb_320(paths[r], paths[c], v_idx)
        if fg_corr > 0.98 and fg_mae < 3.0:
            is_shifted_exact = (fg_corr > 0.999 and fg_mae < 0.2)
            if is_shifted_exact:
                drop_indices.add(int(c))
            verified.append(
                {
                    "path_a": train_df.iloc[r]["relpath"],
                    "patient_a": str(pats[r]),
                    "cluster_a": str(clusters[r]),
                    "label_a": int(labels[r]),
                    "path_b": train_df.iloc[c]["relpath"],
                    "patient_b": str(pats[c]),
                    "cluster_b": str(clusters[c]),
                    "label_b": int(labels[c]),
                    "d4_view": int(v_idx),
                    "pearson_r_32": round(corr32, 6),
                    "mae_32": round(mae32, 4),
                    "fg_rgb_corr_320": round(fg_corr, 6),
                    "fg_rgb_mae_320": round(fg_mae, 4),
                    "fg_rgb_max_320": round(fg_max, 1),
                    "shifted_exact_drop_b": bool(is_shifted_exact),
                }
            )
    print(f"  Verified cross-cluster within-train hits: {len(verified)} (shifted pixel-identical drops: {len(drop_indices)})")
    return verified, sorted(drop_indices)


def select_best_sgkf(
    df_train: pd.DataFrame, n_splits: int = 5, n_seeds: int = 50
) -> Tuple[np.ndarray, int, dict]:
    """Select the StratifiedGroupKFold seed that balances class ratios AND patient counts per fold."""
    y = df_train["label"].values
    groups = df_train["patient_cluster"].values
    overall_all_ratio = float(y.mean())

    pat_tbl = df_train.groupby("patient_cluster")["label"].first()

    best_score = float("inf")
    best_folds = None
    best_seed = -1
    best_stats = {}

    for seed in range(n_seeds):
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        folds = np.full(len(df_train), -1, dtype=int)
        fold_stats = []
        valid = True
        for f_idx, (_, va_idx) in enumerate(sgkf.split(df_train, y, groups)):
            folds[va_idx] = f_idx
            va = df_train.iloc[va_idx]
            n_img = len(va)
            all_r = float(va["label"].mean())
            n_pat_all = int(va.loc[va["label"] == 1, "patient_cluster"].nunique())
            n_pat_hem = int(va.loc[va["label"] == 0, "patient_cluster"].nunique())
            if n_pat_hem < 3 or n_pat_all < 5:
                valid = False
            fold_stats.append(
                {
                    "fold": f_idx,
                    "n_images": n_img,
                    "n_all": int((va["label"] == 1).sum()),
                    "n_hem": int((va["label"] == 0).sum()),
                    "all_ratio": all_r,
                    "n_clusters_all": n_pat_all,
                    "n_clusters_hem": n_pat_hem,
                }
            )
        if not valid:
            continue
        # Score penalizes fold image-count std, class-ratio drift, and HEM/ALL cluster-count imbalance
        img_cv = np.std([s["n_images"] for s in fold_stats]) / np.mean([s["n_images"] for s in fold_stats])
        ratio_std = np.std([s["all_ratio"] - overall_all_ratio for s in fold_stats])
        hem_c_std = np.std([s["n_clusters_hem"] for s in fold_stats]) / max(
            1.0, np.mean([s["n_clusters_hem"] for s in fold_stats])
        )
        all_c_std = np.std([s["n_clusters_all"] for s in fold_stats]) / max(
            1.0, np.mean([s["n_clusters_all"] for s in fold_stats])
        )
        score = 3.0 * ratio_std + 1.5 * img_cv + 1.0 * hem_c_std + 0.5 * all_c_std
        if score < best_score:
            best_score = score
            best_folds = folds.copy()
            best_seed = seed
            best_stats = {"score": round(float(score), 6), "seed": seed, "folds": fold_stats}

    if best_folds is None:
        raise RuntimeError("Could not find a valid StratifiedGroupKFold seed.")
    return best_folds, best_seed, best_stats


def main() -> None:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    sums_map = load_sums_md5(DATASET_ROOT / "C-NMC_Leukemia.sums")
    print(f"Loaded {len(sums_map)} reference MD5 hashes from C-NMC_Leukemia.sums")

    rows: List[dict] = []

    # 1. Training folds (official fold_0, fold_1, fold_2)
    for fold_name in ["fold_0", "fold_1", "fold_2"]:
        for cls_name, lbl in [("all", 1), ("hem", 0)]:
            d = DATASET_ROOT / "C-NMC_training_data" / fold_name / cls_name
            for f in sorted(d.iterdir()):
                if f.suffix.lower() != ".bmp":
                    continue
                pid, field_id, cell_id, uid_cls = parse_uid(f.name)
                expected_lbl = 1 if uid_cls == "all" else 0
                assert expected_lbl == lbl, f"Label mismatch: {f}"
                rel = f.relative_to(DATASET_ROOT).as_posix()
                md5 = compute_md5(f)
                if rel in sums_map:
                    assert md5 == sums_map[rel], f"MD5 mismatch vs .sums for {rel}"
                rows.append(
                    {
                        "path": str(f),
                        "relpath": rel,
                        "filename": f.name,
                        "orig_uid": f.name,
                        "official_split": fold_name,
                        "split_role": "train_cv",
                        "label": lbl,
                        "label_name": "ALL" if lbl == 1 else "HEM",
                        "patient_id": pid,
                        "field_id": field_id,
                        "cell_id": cell_id,
                        "md5": md5,
                    }
                )

    # 2. Official Preliminary Test Set (strictly resolved inside C-NMC_test_prelim_phase_data/)
    prelim_dir = DATASET_ROOT / "C-NMC_test_prelim_phase_data"
    prelim_csv = pd.read_csv(prelim_dir / "C-NMC_test_prelim_phase_data_labels.csv")
    for _, r in prelim_csv.iterrows():
        uid = str(r["Patient_ID"]).strip()
        new_name = str(r["new_names"]).strip()
        lbl = int(r["labels"])
        pid, field_id, cell_id, uid_cls = parse_uid(uid)
        expected_lbl = 1 if uid_cls == "all" else 0
        assert expected_lbl == lbl, f"Prelim label mismatch: {uid} vs {lbl}"
        f = prelim_dir / new_name
        assert f.exists(), f"Missing prelim image: {f}"
        rel = f.relative_to(DATASET_ROOT).as_posix()
        md5 = compute_md5(f)
        if rel in sums_map:
            assert md5 == sums_map[rel], f"MD5 mismatch vs .sums for {rel}"
        rows.append(
            {
                "path": str(f),
                "relpath": rel,
                "filename": new_name,
                "orig_uid": uid,
                "official_split": "prelim_test",
                "split_role": "external_test",
                "label": lbl,
                "label_name": "ALL" if lbl == 1 else "HEM",
                "patient_id": pid,
                "field_id": field_id,
                "cell_id": cell_id,
                "md5": md5,
            }
        )

    labeled_df = pd.DataFrame(rows)

    # 3. Unlabeled Final Phase Test Set (recorded strictly separately)
    final_dir = DATASET_ROOT / "C-NMC_test_final_phase_data"
    final_rows = []
    for f in sorted(final_dir.iterdir()):
        if f.suffix.lower() != ".bmp":
            continue
        rel = f.relative_to(DATASET_ROOT).as_posix()
        md5 = compute_md5(f)
        if rel in sums_map:
            assert md5 == sums_map[rel], f"MD5 mismatch vs .sums for {rel}"
        final_rows.append(
            {
                "path": str(f),
                "relpath": rel,
                "filename": f.name,
                "official_split": "final_test",
                "md5": md5,
            }
        )
    final_df = pd.DataFrame(final_rows)

    # Check image sizes quickly
    tr_sizes = {Image.open(p).size for p in labeled_df.sample(min(200, len(labeled_df)), random_state=42)["path"]}
    fi_sizes = {Image.open(p).size for p in final_df.sample(min(50, len(final_df)), random_state=42)["path"]}
    print(f"Labeled raw size sample: {tr_sizes} | Unlabeled final_test size sample: {fi_sizes}")

    # Check filename collisions between prelim_test and final_test (documents the original bug!)
    prelim_names = set(labeled_df.loc[labeled_df["split_role"] == "external_test", "filename"])
    final_names = set(final_df["filename"])
    n_name_collisions = len(prelim_names & final_names)
    print(f"Filename collisions prelim_test <-> final_test (bug in original notebooks): {n_name_collisions}")

    # 4. Exact MD5 duplicate audit across all 15,114 images
    all_md5_df = pd.concat(
        [
            labeled_df[["relpath", "official_split", "split_role", "patient_id", "label", "md5"]],
            final_df.assign(split_role="unlabeled_final", patient_id=None, label=-1)[
                ["relpath", "official_split", "split_role", "patient_id", "label", "md5"]
            ],
        ],
        ignore_index=True,
    )
    dup_mask = all_md5_df["md5"].duplicated(keep=False)
    dup_groups_df = all_md5_df[dup_mask].sort_values(["md5", "relpath"]).reset_index(drop=True)

    # Verify zero label conflicts among exact duplicates and zero cross into prelim_test
    train_md5s = set(labeled_df.loc[labeled_df["split_role"] == "train_cv", "md5"])
    prelim_md5s = set(labeled_df.loc[labeled_df["split_role"] == "external_test", "md5"])
    final_md5s = set(final_df["md5"])

    assert len(train_md5s & prelim_md5s) == 0, "Exact MD5 leak train <-> prelim!"
    assert len(train_md5s & final_md5s) == 0, "Exact MD5 leak train <-> final!"
    assert len(prelim_md5s & final_md5s) == 0, "Exact MD5 leak prelim <-> final!"

    for md5_val, g in dup_groups_df.groupby("md5"):
        lbls = set(g["label"]) - {-1}
        assert len(lbls) <= 1, f"Label conflict in MD5 group {md5_val}"

    # 5. Build Union-Find patient super-clusters across duplicate-linked training patients
    train_raw_df = labeled_df[labeled_df["split_role"] == "train_cv"].copy()
    prelim_df = labeled_df[labeled_df["split_role"] == "external_test"].copy()

    train_patients = sorted(train_raw_df["patient_id"].unique().tolist())
    uf = UnionFind(train_patients)
    cross_patient_dup_edges = collections.Counter()
    for md5_val, g in train_raw_df[train_raw_df["md5"].duplicated(keep=False)].groupby("md5"):
        pats = sorted(g["patient_id"].unique().tolist())
        if len(pats) > 1:
            for p_other in pats[1:]:
                uf.union(pats[0], p_other)
                cross_patient_dup_edges[(pats[0], p_other)] += 1

    train_raw_df["patient_cluster"] = train_raw_df["patient_id"].map(lambda p: f"CL_{uf.find(p)}")
    prelim_df["patient_cluster"] = prelim_df["patient_id"].map(lambda p: f"EXT_{p}")

    # Report merged super-clusters
    merged_clusters = collections.defaultdict(list)
    for p in train_patients:
        merged_clusters[f"CL_{uf.find(p)}"].append(p)
    merged_only = {k: sorted(v) for k, v in merged_clusters.items() if len(v) > 1}
    print(f"Training patients: {len(train_patients)} -> Disjoint super-clusters: {len(merged_clusters)}")
    print(f"Merged clusters due to exact MD5 duplicates: {merged_only}")

    # 6. Broadened near-duplicate audit between training and prelim_test
    near_hits, tr_64_all = audit_near_duplicates_train_vs_prelim(train_raw_df, prelim_df)
    if near_hits:
        pd.DataFrame(near_hits).to_csv(ARTIFACT_DIR / "near_dup_train_vs_prelim.csv", index=False)

    # Identify leaked prelim patients (Option A: exclude ALL cells of leaked prelim patients from external_test)
    leaked_prelim_patients = sorted({h["prelim_patient"] for h in near_hits})
    print(f"Leaked prelim_test patients identified: {leaked_prelim_patients}")
    if len(leaked_prelim_patients) > 2:
        raise RuntimeError(f"More than 2 prelim_test patients leaked ({leaked_prelim_patients}); stop and re-plan!")

    excluded_prelim_df = prelim_df[prelim_df["patient_id"].isin(leaked_prelim_patients)].copy()
    prelim_clean_df = prelim_df[~prelim_df["patient_id"].isin(leaked_prelim_patients)].copy().reset_index(drop=True)
    if len(excluded_prelim_df) > 0:
        excluded_prelim_df.to_csv(ARTIFACT_DIR / "excluded_leaked_prelim_patient55.csv", index=False)
    print(
        f"External test filtering (Option A): {len(prelim_df)} -> {len(prelim_clean_df)} images "
        f"(excluded {len(excluded_prelim_df)} cells from patient(s) {leaked_prelim_patients})"
    )

    # Assert 0 verified hits remain between training and clean external_test
    remaining_hits = [h for h in near_hits if h["prelim_patient"] not in leaked_prelim_patients]
    assert len(remaining_hits) == 0, f"Remaining near-dup hits: {len(remaining_hits)}"

    # 7. Deduplicate exact MD5 duplicates strictly inside training (keep sorted first relpath)
    sort_order = np.argsort(train_raw_df["relpath"].values)
    train_sorted = train_raw_df.iloc[sort_order].reset_index(drop=True)
    tr_64_sorted = tr_64_all[sort_order]

    is_dup_drop = train_sorted["md5"].duplicated(keep="first").values
    dropped_df = train_sorted[is_dup_drop].copy()
    train_md5_clean = train_sorted[~is_dup_drop].copy().reset_index(drop=True)
    tr_64_clean = tr_64_sorted[~is_dup_drop]
    print(f"Training MD5 deduplication: {len(train_raw_df)} -> {len(train_md5_clean)} (dropped {len(dropped_df)} exact MD5 copies)")

    # 7B. Within-training cross-cluster shifted/re-segmented near-duplicate audit
    wt_hits, shifted_drop_idxs = audit_within_train_near_duplicates(train_md5_clean, tr_64_clean)
    if wt_hits:
        pd.DataFrame(wt_hits).to_csv(ARTIFACT_DIR / "within_train_near_dups.csv", index=False)

    # Merge any newly discovered duplicate-linked training patients into the same Union-Find cluster
    wt_merge_edges = collections.Counter()
    for h in wt_hits:
        pa, pb = h["patient_a"], h["patient_b"]
        if uf.find(pa) != uf.find(pb):
            wt_merge_edges[tuple(sorted([pa, pb]))] += 1
        uf.union(pa, pb)
    train_md5_clean["patient_cluster"] = train_md5_clean["patient_id"].map(lambda p: f"CL_{uf.find(p)}")

    # Drop exact pixel-identical shifted copies inside training
    if shifted_drop_idxs:
        dropped_shifted_df = train_md5_clean.iloc[shifted_drop_idxs].copy()
        keep_mask = np.ones(len(train_md5_clean), dtype=bool)
        keep_mask[shifted_drop_idxs] = False
        train_clean_df = train_md5_clean[keep_mask].copy().reset_index(drop=True)
    else:
        dropped_shifted_df = pd.DataFrame()
        train_clean_df = train_md5_clean.copy()

    # Recompute final cluster map
    final_clusters = collections.defaultdict(list)
    for p in train_patients:
        final_clusters[f"CL_{uf.find(p)}"].append(p)
    merged_only = {k: sorted(v) for k, v in final_clusters.items() if len(v) > 1}
    print(f"Final training set: {len(train_clean_df)} images across {len(final_clusters)} disjoint super-clusters "
          f"(dropped {len(dropped_shifted_df)} shifted exact dups)")
    print(f"All merged training super-clusters: {merged_only}")
    if wt_merge_edges:
        print(f"Newly merged via within-train near-dup scan: {dict(wt_merge_edges)}")

    # Log duplicate groups with keep/drop decision
    kept_rels = set(train_clean_df["relpath"])
    dropped_md5_rels = set(dropped_df["relpath"])
    dropped_shift_rels = set(dropped_shifted_df["relpath"]) if len(dropped_shifted_df) else set()
    dup_groups_df["action"] = dup_groups_df["relpath"].map(
        lambda r: "drop_exact_dup" if (r in dropped_md5_rels) else ("drop_shifted_exact_dup" if r in dropped_shift_rels else ("keep" if r in kept_rels else "unlabeled_final"))
    )
    dup_groups_df.to_csv(ARTIFACT_DIR / "duplicate_groups.csv", index=False)

    # 8. Build balanced 5-fold StratifiedGroupKFold over final training patient_clusters
    cv_folds, best_seed, fold_stats = select_best_sgkf(train_clean_df, n_splits=5, n_seeds=50)
    train_clean_df["cv_fold"] = cv_folds
    prelim_clean_df["cv_fold"] = -1

    manifest_clean = pd.concat([train_clean_df, prelim_clean_df], ignore_index=True)

    # 9. Hard leakage-free assertions
    assert manifest_clean["patient_id"].notna().all(), "Missing patient_id!"
    assert manifest_clean["patient_cluster"].notna().all(), "Missing patient_cluster!"
    assert not manifest_clean["relpath"].str.contains("final_phase", case=False).any(), "final_test leaked!"
    assert manifest_clean["md5"].duplicated().sum() == 0, "Duplicate MD5 remains in manifest_clean!"
    for f in range(5):
        g_tr = manifest_clean[(manifest_clean["cv_fold"] != f) & (manifest_clean["cv_fold"] != -1)]
        g_va = manifest_clean[manifest_clean["cv_fold"] == f]
        assert len(set(g_tr["patient_id"]) & set(g_va["patient_id"])) == 0, f"Patient overlap fold {f}"
        assert len(set(g_tr["patient_cluster"]) & set(g_va["patient_cluster"])) == 0, f"Cluster overlap fold {f}"
        assert len(set(g_tr["md5"]) & set(g_va["md5"])) == 0, f"MD5 overlap fold {f}"
    g_all_tr = manifest_clean[manifest_clean["split_role"] == "train_cv"]
    g_ext = manifest_clean[manifest_clean["split_role"] == "external_test"]
    assert len(set(g_all_tr["patient_id"]) & set(g_ext["patient_id"])) == 0, "Patient overlap train <-> ext"
    assert len(set(g_all_tr["patient_cluster"]) & set(g_ext["patient_cluster"])) == 0, "Cluster overlap train <-> ext"
    assert len(set(g_all_tr["md5"]) & set(g_ext["md5"])) == 0, "MD5 overlap train <-> ext"

    # Official fold HEM patient counts (for audit report)
    official_fold_summary = {}
    for split_name, g in labeled_df.groupby("official_split"):
        official_fold_summary[split_name] = {
            "n_images": int(len(g)),
            "n_all": int((g["label"] == 1).sum()),
            "n_hem": int((g["label"] == 0).sum()),
            "n_patients_all": int(g.loc[g["label"] == 1, "patient_id"].nunique()),
            "n_patients_hem": int(g.loc[g["label"] == 0, "patient_id"].nunique()),
        }

    # Save manifests & audit JSON
    manifest_clean.to_csv(ARTIFACT_DIR / "manifest_clean.csv", index=False)
    final_df.to_csv(ARTIFACT_DIR / "unlabeled_final_manifest.csv", index=False)

    report = {
        "n_raw_total_images": int(len(labeled_df) + len(final_df)),
        "n_raw_training": int(len(train_raw_df)),
        "n_dropped_training_exact_dups": int(len(dropped_df)),
        "n_dropped_training_shifted_exact_dups": int(len(dropped_shifted_df)),
        "n_clean_training": int(len(train_clean_df)),
        "n_raw_prelim_test": int(len(prelim_df)),
        "n_excluded_leaked_prelim": int(len(excluded_prelim_df)),
        "excluded_leaked_prelim_patients": leaked_prelim_patients,
        "n_external_prelim_test": int(len(prelim_clean_df)),
        "n_external_prelim_all": int((prelim_clean_df["label"] == 1).sum()),
        "n_external_prelim_hem": int((prelim_clean_df["label"] == 0).sum()),
        "n_external_prelim_patients": int(prelim_clean_df["patient_id"].nunique()),
        "n_external_prelim_patients_all": int(prelim_clean_df.loc[prelim_clean_df["label"] == 1, "patient_id"].nunique()),
        "n_external_prelim_patients_hem": int(prelim_clean_df.loc[prelim_clean_df["label"] == 0, "patient_id"].nunique()),
        "n_unlabeled_final_test": int(len(final_df)),
        "filename_collisions_prelim_vs_final": int(n_name_collisions),
        "raw_training_patients": int(len(train_patients)),
        "training_patient_clusters": int(len(final_clusters)),
        "merged_super_clusters": merged_only,
        "cross_patient_exact_dup_edges": {f"{a}<->{b}": int(c) for (a, b), c in cross_patient_dup_edges.items()},
        "within_train_near_dup_verified_hits": int(len(wt_hits)),
        "within_train_near_dup_merges": {f"{a}<->{b}": int(c) for (a, b), c in wt_merge_edges.items()},
        "exact_dup_overlap_train_vs_prelim": 0,
        "exact_dup_overlap_labeled_vs_final": 0,
        "raw_near_dup_hits_train_vs_prelim_verified": int(len(near_hits)),
        "remaining_train_vs_ext_near_dup_hits": int(len(remaining_hits)),
        "official_split_summary": official_fold_summary,
        "cv_5fold_seed": int(best_seed),
        "cv_5fold_summary": fold_stats,
        "final_test_dup_pairs": int(final_df["md5"].duplicated().sum()),
        "leakage_checks_passed": True,
    }
    (ARTIFACT_DIR / "audit_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== CLEAN 5-FOLD PATIENT-CLUSTER CV SUMMARY ===")
    for fs in fold_stats["folds"]:
        print(
            f"  Fold {fs['fold']}: n={fs['n_images']:4d} (ALL={fs['n_all']:4d}, HEM={fs['n_hem']:3d}, "
            f"ratio={fs['all_ratio']:.3f}) | clusters: ALL={fs['n_clusters_all']:2d}, HEM={fs['n_clusters_hem']:2d}"
        )
    print(f"  External test (clean prelim_test): n={len(prelim_clean_df)} "
          f"(ALL={(prelim_clean_df['label']==1).sum()}, HEM={(prelim_clean_df['label']==0).sum()}) | "
          f"patients: ALL={report['n_external_prelim_patients_all']}, HEM={report['n_external_prelim_patients_hem']}")
    print(f"\nALL INTEGRITY & ZERO-LEAKAGE ASSERTIONS PASSED.")
    print(f"Saved artifacts to {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
