"""Pre-specified exploratory sensitivity analysis for eight-level PCA/HCA.

Uses training photographs only. Every deterministic photograph subset is retained;
no subset is selected for its appearance or score. Validation and test stay sealed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.stats import chi2
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

BASE_LEVELS = ("0.00", "7.10", "22.35", "50.28", "95.89", "162.16", "219.18", "555.55")
REPLACEMENTS = ("22.35", "27.77", "33.15", "41.09")
SIZES = (6, 10, 15, 20, 30)
REPEATS = 40
SEED = 20261103
MATRICES = ("water", "serum")

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8, "pdf.fonttype": 42, "svg.fonttype": "none",
    "axes.spines.top": False, "axes.spines.right": False,
})


def score_subset(frame: pd.DataFrame, features: tuple[str, ...], levels: tuple[str, ...]) -> dict:
    x = StandardScaler().fit_transform(frame.loc[:, list(features)].to_numpy(dtype=float))
    pca = PCA(n_components=2, svd_solver="full")
    coordinates = pca.fit_transform(x)
    labels = frame.Con.map({level: i for i, level in enumerate(levels)}).to_numpy()
    tree = linkage(x, method="ward", metric="euclidean")
    clusters = fcluster(tree, t=8, criterion="maxclust")
    return {
        "pca_2d_true_label_silhouette": float(silhouette_score(coordinates, labels)),
        "hca_8cluster_ari": float(adjusted_rand_score(labels, clusters)),
        "pca_pc1_variance_ratio": float(pca.explained_variance_ratio_[0]),
        "pca_pc2_variance_ratio": float(pca.explained_variance_ratio_[1]),
    }


def save_figure(fig, stem: Path) -> None:
    fig.savefig(stem.parent / (stem.name + ".pdf"), bbox_inches="tight")
    fig.savefig(stem.parent / (stem.name + ".svg"), bbox_inches="tight")
    fig.savefig(stem.parent / (stem.name + ".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_full_comparison(full: pd.DataFrame, out: Path) -> None:
    metrics = (("pca_2d_true_label_silhouette", "PCA 2D true-label silhouette"),
               ("hca_8cluster_ari", "HCA eight-cluster ARI"))
    colors = {"water": "#287B91", "serum": "#A65D70"}
    for metric, label in metrics:
        fig, ax = plt.subplots(figsize=(5.9, 3.7), layout="constrained")
        x = np.arange(len(REPLACEMENTS))
        for i, matrix in enumerate(MATRICES):
            subset = full[full.matrix.eq(matrix)].set_index("replacement_uM")
            y = [subset.loc[level, metric] for level in REPLACEMENTS]
            ax.plot(x, y, marker="o", color=colors[matrix], label=matrix.capitalize(), linewidth=1.3)
        ax.set_xticks(x, REPLACEMENTS)
        ax.set_xlabel("Third selected concentration (μM)")
        ax.set_ylabel(label)
        ax.set_title("Full training set: 30 photographs per matrix")
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
        ax.grid(axis="y", color="#E1E5E8", linewidth=0.5)
        save_figure(fig, out / f"full30_{metric}")


def plot_size_sensitivity(summary: pd.DataFrame, out: Path) -> None:
    styles = {"22.35": ("#687B89", "Baseline 22.35 μM"),
              "33.15": ("#B46652", "Candidate 33.15 μM")}
    for matrix in MATRICES:
        for metric, ylabel in (("pca_2d_true_label_silhouette", "PCA 2D true-label silhouette"),
                              ("hca_8cluster_ari", "HCA eight-cluster ARI")):
            fig, ax = plt.subplots(figsize=(5.9, 3.7), layout="constrained")
            for replacement, (color, label) in styles.items():
                rows = summary[(summary.matrix.eq(matrix)) &
                               (summary.replacement_uM.eq(replacement)) &
                               (summary.metric.eq(metric))].sort_values("photos_per_matrix")
                x = rows.photos_per_matrix.to_numpy()
                ax.plot(x, rows["median"].to_numpy(), marker="o", color=color, label=label)
                ax.fill_between(x, rows.p05.to_numpy(), rows.p95.to_numpy(), color=color, alpha=0.16)
            ax.set_xticks(SIZES)
            ax.set_xlabel("Training photographs per matrix (one well per level per photo)")
            ax.set_ylabel(ylabel)
            ax.set_title(f"{matrix.capitalize()}: fixed random subsets; median and 5–95% range")
            ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
            ax.grid(axis="y", color="#E1E5E8", linewidth=0.5)
            save_figure(fig, out / f"{matrix}_size_{metric}")


def plot_candidate_33(frame: pd.DataFrame, features: tuple[str, ...], matrix: str, out: Path) -> None:
    """Illustrate the complete 30-photo candidate, never a selected small subset."""
    levels = tuple("33.15" if x == "22.35" else x for x in BASE_LEVELS)
    subset = frame[frame.Con.isin(levels)].copy()
    scaled = StandardScaler().fit_transform(subset.loc[:, list(features)].to_numpy(dtype=float))
    pca = PCA(n_components=2, svd_solver="full")
    coords = pca.fit_transform(scaled)
    tree = linkage(scaled, method="ward", metric="euclidean")
    clusters = fcluster(tree, t=8, criterion="maxclust")
    score = subset[["matrix", "experiment_id", "well_order", "Con"]].copy()
    score["PC1"], score["PC2"], score["hca_cluster"] = coords[:, 0], coords[:, 1], clusters
    score.to_csv(out / f"{matrix}_33.15_full30_scores.csv", index=False)
    colors = ["#315C8A", "#49A1C4", "#7C71B5", "#BD6D9B",
              "#D58255", "#C9A73E", "#56A182", "#47633A"]
    color_map = dict(zip(levels, colors))
    fig, ax = plt.subplots(figsize=(6.5, 4.1), layout="constrained")
    for level in levels:
        mask = subset.Con.eq(level).to_numpy()
        ax.scatter(coords[mask, 0], coords[mask, 1], color=color_map[level],
                   s=20, alpha=.72, linewidths=.25, edgecolors="white", label=level)
    ax.axhline(0, color="#B8BEC5", linewidth=.5, zorder=0)
    ax.axvline(0, color="#B8BEC5", linewidth=.5, zorder=0)
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)")
    ax.set_title(f"{matrix.capitalize()}: 33.15 μM candidate · all 30 training photos")
    ax.legend(title="CTS (μM)", fontsize=7, title_fontsize=7,
              loc="center left", bbox_to_anchor=(1.01, .5))
    save_figure(fig, out / f"{matrix}_33.15_full30_pca")

    # Descriptive 95% covariance contours of the plotted scores, matching the
    # manuscript's ellipse style. These are NOT 95% confidence intervals for a
    # group mean and do not justify excluding observations outside the contour.
    from matplotlib.patches import Ellipse
    fig, ax = plt.subplots(figsize=(6.5, 4.1), layout="constrained")
    ellipse_rows = []
    for level in levels:
        points = coords[subset.Con.eq(level).to_numpy()]
        ax.scatter(points[:, 0], points[:, 1], color=color_map[level],
                   s=20, alpha=.72, linewidths=.25, edgecolors="white", label=level)
        covariance = np.cov(points, rowvar=False)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        if np.any(eigenvalues <= 0):
            raise ValueError(f"Cannot draw ellipse for singular {matrix} {level} scores")
        order = np.argsort(eigenvalues)[::-1]
        eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]
        scale = np.sqrt(chi2.ppf(.95, df=2))
        angle = np.degrees(np.arctan2(eigenvectors[1, 0], eigenvectors[0, 0]))
        center = points.mean(axis=0)
        squared_distances = np.einsum("ij,jk,ik->i", points-center,
                                       np.linalg.inv(covariance), points-center)
        ellipse_rows.append({"matrix": matrix, "Con": level, "n": len(points),
                             "center_PC1": center[0], "center_PC2": center[1],
                             "width": 2*scale*np.sqrt(eigenvalues[0]),
                             "height": 2*scale*np.sqrt(eigenvalues[1]),
                             "angle_degrees": angle,
                             "points_inside": int((squared_distances <= scale**2).sum())})
        ellipse = Ellipse(points.mean(axis=0),
                          width=2*scale*np.sqrt(eigenvalues[0]),
                          height=2*scale*np.sqrt(eigenvalues[1]),
                          angle=angle, fill=False, edgecolor=color_map[level],
                          linewidth=1.35, zorder=3)
        ax.add_patch(ellipse)
    ax.axhline(0, color="#B8BEC5", linewidth=.5, zorder=0)
    ax.axvline(0, color="#B8BEC5", linewidth=.5, zorder=0)
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)")
    ax.set_title(f"{matrix.capitalize()}: eight CTS levels · 95% score-distribution ellipses")
    ax.legend(title="CTS (μM)", fontsize=7, title_fontsize=7,
              loc="center left", bbox_to_anchor=(1.01, .5))
    ax.autoscale_view()
    save_figure(fig, out / f"{matrix}_33.15_full30_pca_ellipses95")
    pd.DataFrame(ellipse_rows).to_csv(out / f"{matrix}_33.15_full30_ellipses95.csv",
                                      index=False, float_format="%.8f")

    fig, ax = plt.subplots(figsize=(7.2, 4.1), layout="constrained")
    leaves = dendrogram(tree, ax=ax, no_labels=True, color_threshold=0,
                        above_threshold_color="#536575")["leaves"]
    top = float(tree[-1, 2])
    ordered = subset.Con.iloc[leaves].to_numpy()
    ax.scatter(5 + 10*np.arange(len(ordered)), np.full(len(ordered), -.035*top),
               marker="s", s=4.5, c=[color_map[level] for level in ordered],
               linewidths=0, clip_on=False)
    ax.set_ylim(-.075*top, 1.04*top)
    ax.set_xlabel("Training wells (Ward leaf order; strip shows known CTS level)")
    ax.set_ylabel("Ward linkage distance (standardized features)")
    ax.set_title(f"{matrix.capitalize()}: 33.15 μM candidate · 240 training wells")
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], marker="s", linestyle="", color=color_map[level],
                      markersize=5, label=level) for level in levels]
    ax.legend(handles=handles, title="CTS (μM)", fontsize=7, title_fontsize=7,
              loc="center left", bbox_to_anchor=(1.01, .5))
    save_figure(fig, out / f"{matrix}_33.15_full30_hca")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    root = args.project_root.resolve()
    out = (args.output_dir or root / "reports" / "pca_hca_sensitivity").resolve()
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(root / "src"))
    from cts_plate_ml.dataset import FEATURES, load_full_table, load_split_assignments

    manifest = load_split_assignments(root / "data" / "manifests" / "split_assignments.csv")
    frames = {}
    ids = {}
    for matrix in MATRICES:
        table = load_full_table(root / "data" / "processed" / f"{matrix}_36level_16features.csv", matrix)
        frame = table.merge(manifest, on=["matrix", "experiment_id"], how="left", validate="many_to_one")
        if frame.split.isna().any():
            raise ValueError(f"Missing split assignment: {matrix}")
        frame = frame.loc[frame.split.eq("train")].copy()
        ids[matrix] = sorted(frame.experiment_id.unique())
        if len(ids[matrix]) != 30:
            raise ValueError(f"Expected 30 training photographs: {matrix}")
        frames[matrix] = frame

    rows = []
    selections = []
    for size in SIZES:
        for repeat in range(REPEATS if size < 30 else 1):
            # Chosen before examining either matrix or any concentration variant.
            positions = np.sort(np.random.default_rng(SEED + size * 1000 + repeat)
                                .choice(30, size=size, replace=False))
            for matrix in MATRICES:
                selected_ids = [ids[matrix][i] for i in positions]
                selections.extend({"matrix": matrix, "photos_per_matrix": size,
                                   "repeat": repeat, "experiment_id": exp_id}
                                  for exp_id in selected_ids)
                photo_frame = frames[matrix][frames[matrix].experiment_id.isin(selected_ids)]
                for replacement in REPLACEMENTS:
                    levels = tuple(replacement if level == "22.35" else level for level in BASE_LEVELS)
                    subset = photo_frame[photo_frame.Con.isin(levels)].copy()
                    if len(subset) != size * 8 or not (subset.Con.value_counts() == size).all():
                        raise ValueError("Incomplete balanced concentration subset")
                    rows.append({"matrix": matrix, "replacement_uM": replacement,
                                 "photos_per_matrix": size, "repeat": repeat,
                                 "training_wells": len(subset),
                                 **score_subset(subset, FEATURES, levels)})

    all_runs = pd.DataFrame(rows)
    all_runs.to_csv(out / "all_runs.csv", index=False, float_format="%.8f")
    pd.DataFrame(selections).to_csv(out / "photo_subsets.csv", index=False)
    metrics = ("pca_2d_true_label_silhouette", "hca_8cluster_ari",
               "pca_pc1_variance_ratio", "pca_pc2_variance_ratio")
    long = all_runs.melt(id_vars=["matrix", "replacement_uM", "photos_per_matrix", "repeat"],
                         value_vars=metrics, var_name="metric", value_name="value")
    summary = (long.groupby(["matrix", "replacement_uM", "photos_per_matrix", "metric"],
                            as_index=False).value.agg(
                                median="median", p05=lambda x: x.quantile(.05),
                                p95=lambda x: x.quantile(.95), minimum="min", maximum="max",
                                repetitions="count"))
    summary.to_csv(out / "summary.csv", index=False, float_format="%.8f")
    plot_full_comparison(all_runs[all_runs.photos_per_matrix.eq(30)], out)
    plot_size_sensitivity(summary, out)
    for matrix in MATRICES:
        plot_candidate_33(frames[matrix], FEATURES, matrix, out)
    metadata = {
        "status": "exploratory; manual well and experiment independence review pending",
        "levels_replaced": "22.35 μM only", "variants_uM": REPLACEMENTS,
        "photos_per_matrix": SIZES, "repetitions_per_size_below_30": REPEATS,
        "random_seed_base": SEED, "resampling_unit": "whole training photograph",
        "test_photographs_used": 0, "validation_photographs_used": 0,
        "preprocessing": "StandardScaler fit anew to each subset and matrix",
        "pca_metric": "true concentration label silhouette on first two PCA scores; descriptive",
        "hca_metric": "ARI between true levels and Ward/euclidean eight-cluster partition; descriptive",
        "uncertainty": "5th–95th percentile across fixed photo subsets, not a biological confidence interval",
        "selection_policy": "All candidate levels and subsets are reported; no best-looking subset selection",
        "ellipse_method": "Descriptive 95% bivariate-normal score covariance contour, chi-square(df=2); not a confidence interval for the mean",
    }
    (out / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(all_runs)} analyses to {out}")
    print(all_runs[all_runs.photos_per_matrix.eq(30)][["matrix", "replacement_uM", *metrics[:2]]].to_string(index=False))


if __name__ == "__main__":
    main()
