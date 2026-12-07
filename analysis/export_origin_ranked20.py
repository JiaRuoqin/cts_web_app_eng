"""Export four exploratory Origin panels from selected 20-photo training sets.

This script never modifies raw feature tables or photograph splits. The two
ranked20 selections require image/experiment QC before manuscript use.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.stats import chi2
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

LEVELS = ("0.00", "7.10", "33.15", "50.28", "95.89", "162.16", "219.18", "555.55")
COLORS = ("#315C8A", "#49A1C4", "#7C71B5", "#BD6D9B",
          "#D58255", "#C9A73E", "#56A182", "#47633A")
COLOR_MAP = dict(zip(LEVELS, COLORS))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_selection(path: Path, matrix: str, train_ids: set[str]) -> tuple[set[str], pd.DataFrame]:
    manifest = pd.read_csv(path, dtype=str)
    expected = ("matrix", "cohort", "experiment_id", "status")
    if tuple(manifest.columns) != expected:
        raise ValueError(f"Unexpected selection manifest columns: {path}")
    rows = manifest.loc[manifest.matrix.eq(matrix) & manifest.cohort.eq("ranked20")].copy()
    if len(rows) != 30 or rows.experiment_id.duplicated().any():
        raise ValueError(f"Expected one ranked20 row for each training photo: {path}")
    if set(rows.experiment_id) != train_ids or set(rows.status) != {"keep", "exclude"}:
        raise ValueError(f"Selection differs from the 30 training photos: {path}")
    kept = set(rows.loc[rows.status.eq("keep"), "experiment_id"])
    if len(kept) != 20:
        raise ValueError(f"Expected exactly 20 retained training photos: {path}")
    return kept, rows


def ellipse_rows(coords: np.ndarray, level: str, count: int = 181) -> list[dict]:
    center = coords.mean(axis=0)
    covariance = np.cov(coords, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    if np.any(eigenvalues <= 1e-12):
        raise ValueError(f"Singular PCA covariance for {level}")
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    radius = np.sqrt(chi2.ppf(.95, df=2))
    angles = np.linspace(0, 2*np.pi, count)
    circle = np.vstack((np.cos(angles), np.sin(angles)))
    points = center[:, None] + eigenvectors @ np.diag(radius*np.sqrt(eigenvalues)) @ circle
    return [{"Con_uM": float(level), "Con_label": f"{level} μM", "curve_index": i + 1,
             "PC1": float(points[0, i]), "PC2": float(points[1, i]),
             "color_hex": COLOR_MAP[level]} for i in range(count)]


def export_matrix(root: Path, out: Path, matrix: str, features: tuple[str, ...],
                  manifest: pd.DataFrame, selection_path: Path) -> dict:
    from cts_plate_ml.dataset import load_full_table
    source_path = root / "data" / "processed" / f"{matrix}_36level_16features.csv"
    source = load_full_table(source_path, matrix)
    merged = source.merge(manifest, on=["matrix", "experiment_id"],
                          how="left", validate="many_to_one")
    if merged.split.isna().any():
        raise ValueError(f"Missing split for {matrix}")
    train_ids = set(merged.loc[merged.split.eq("train"), "experiment_id"])
    kept, selection = read_selection(selection_path, matrix, train_ids)
    selected = merged.loc[merged.split.eq("train") &
                          merged.experiment_id.isin(kept) &
                          merged.Con.isin(LEVELS)].copy().reset_index(drop=True)
    if len(selected) != 160 or selected.groupby("Con").size().to_dict() != {x: 20 for x in LEVELS}:
        raise ValueError(f"Incomplete 20 × 8 subset for {matrix}")
    if selected.experiment_id.nunique() != 20 or selected.well_order.ne(selected.Con.map(
            {level: [f"{x:.2f}" for x in sorted({float(y) for y in source.Con})].index(level) + 1
             for level in LEVELS})).any():
        raise ValueError(f"Photo/well order mismatch for {matrix}")

    scaled = StandardScaler().fit_transform(selected.loc[:, list(features)].to_numpy(dtype=float))
    pca = PCA(n_components=2, svd_solver="full")
    coords = pca.fit_transform(scaled)
    labels = selected.Con.map({level: i for i, level in enumerate(LEVELS)}).to_numpy()
    tree = linkage(scaled, method="ward", metric="euclidean", optimal_ordering=True)
    clusters = fcluster(tree, t=8, criterion="maxclust")
    d = dendrogram(tree, no_plot=True, color_threshold=0)

    points = selected[["experiment_id", "well_order", "Con"]].copy()
    points.insert(0, "Con_uM", points.Con.astype(float))
    points.insert(1, "Con_label", points.Con.map(lambda x: f"{x} μM"))
    points = points.drop(columns="Con")
    points["PC1"] = coords[:, 0]
    points["PC2"] = coords[:, 1]
    points["color_hex"] = selected.Con.map(COLOR_MAP)
    points.to_csv(out / f"{matrix}_PCA_points.csv", index=False, float_format="%.10f", encoding="utf-8-sig")

    ellipses = []
    for level in LEVELS:
        ellipses.extend(ellipse_rows(coords[selected.Con.eq(level).to_numpy()], level))
    pd.DataFrame(ellipses).to_csv(out / f"{matrix}_PCA_ellipses95.csv", index=False,
                                  float_format="%.10f", encoding="utf-8-sig")

    segments = []
    for segment_id, (xs, ys) in enumerate(zip(d["icoord"], d["dcoord"]), 1):
        segments.extend({"segment_id": segment_id, "point_index": i,
                         "X_leaf": float(x), "Y_Ward_distance": float(y)}
                        for i, (x, y) in enumerate(zip(xs, ys), 1))
        segments.append({"segment_id": "", "point_index": "", "X_leaf": "", "Y_Ward_distance": ""})
    pd.DataFrame(segments).to_csv(out / f"{matrix}_HCA_segments.csv", index=False,
                                   float_format="%.10f", encoding="utf-8-sig")

    top = float(tree[-1, 2])
    leaves = []
    for leaf_index, original_index in enumerate(d["leaves"], 1):
        record = selected.iloc[original_index]
        leaves.append({"leaf_index": leaf_index, "X_leaf": 5 + 10*(leaf_index - 1),
                       "Y_strip": -0.035*top, "Con_uM": float(record.Con),
                       "Con_label": f"{record.Con} μM", "experiment_id": record.experiment_id,
                       "well_order": int(record.well_order),
                       "cluster_8": int(clusters[original_index]),
                       "color_hex": COLOR_MAP[record.Con]})
    pd.DataFrame(leaves).to_csv(out / f"{matrix}_HCA_leaves.csv", index=False,
                                float_format="%.10f", encoding="utf-8-sig")
    selection.sort_values("experiment_id").to_csv(out / f"{matrix}_selection_ranked20.csv",
                                                    index=False, encoding="utf-8-sig")
    return {
        "matrix": matrix, "photos": 20, "wells": 160, "levels_uM": LEVELS,
        "pca_pc1_variance_ratio": float(pca.explained_variance_ratio_[0]),
        "pca_pc2_variance_ratio": float(pca.explained_variance_ratio_[1]),
        "pca_2d_true_label_silhouette": float(silhouette_score(coords, labels)),
        "hca_8cluster_ari": float(adjusted_rand_score(labels, clusters)),
        "hca_max_distance": top,
        "source_csv_sha256": sha256(source_path),
        "selection_manifest_sha256": sha256(selection_path),
        "kept_photo_ids": sorted(kept),
        "excluded_photo_ids": sorted(train_ids - kept),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--water-selection", type=Path)
    parser.add_argument("--serum-selection", type=Path)
    args = parser.parse_args()
    root = args.project_root.resolve()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(root / "src"))
    from cts_plate_ml.dataset import FEATURES, load_split_assignments
    split_path = root / "data" / "manifests" / "split_assignments.csv"
    manifest = load_split_assignments(split_path)
    selection_paths = {
        "water": args.water_selection or root / "data/manifests/water_selection_ranked20.csv",
        "serum": args.serum_selection or root / "data/manifests/serum_selection_ranked20.csv",
    }
    results = {matrix: export_matrix(root, out, matrix, FEATURES, manifest, selection_paths[matrix])
               for matrix in ("water", "serum")}
    metadata = {
        "status": "EXPLORATORY_ORIGIN_DRAWING_DATA_NOT_VALIDATED_MANUSCRIPT_DATA",
        "selection": "Ranked20 whole training photographs in each matrix; objective QC pending",
        "preprocessing": "16 features standardized separately within each selected 20-photo matrix",
        "pca": "Two components refit separately on each matrix's 160 selected wells",
        "ellipse": "95% chi-square(df=2) covariance contour of 2D PCA scores; not a mean confidence interval",
        "hca": "Ward/Euclidean on the selected 160 standardized wells; optimal leaf ordering",
        "hca_segments": "Each branch is four XY points; a blank row ends the branch for Origin line plotting",
        "validation_photos_used": 0, "test_photos_used": 0,
        "split_manifest_sha256": sha256(split_path),
        "matrices": results,
    }
    (out / "provenance.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
    pd.DataFrame([{k: v for k, v in result.items() if isinstance(v, (int, float, str))}
                  for result in results.values()]).to_csv(out / "panel_summary.csv", index=False,
                                                      float_format="%.10f", encoding="utf-8-sig")
    print(pd.read_csv(out / "panel_summary.csv").to_string(index=False))


if __name__ == "__main__":
    main()
