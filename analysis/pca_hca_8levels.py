"""Exploratory eight-concentration PCA/HCA on training photographs only.

No model selection, feature screening, or test-set evaluation happens here.
The source tables and manual well review are still provisional.
"""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from cts_plate_ml.dataset import EIGHT_LEVELS, FEATURES, load_full_table, load_split_assignments, training_eight_levels

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "sans-serif"],
    "font.size": 7,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "legend.frameon": False,
})

COLORS = ["#315C8A", "#49A1C4", "#7C71B5", "#BD6D9B", "#D58255", "#C9A73E", "#56A182", "#47633A"]


def export_single_panel(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def pca_plot(frame: pd.DataFrame, coordinates: np.ndarray, variance: np.ndarray, matrix: str, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 4.3), layout="constrained")
    for color, level in zip(COLORS, EIGHT_LEVELS):
        mask = frame.Con.eq(level).to_numpy()
        ax.scatter(coordinates[mask, 0], coordinates[mask, 1], color=color,
                   s=22, alpha=0.75, linewidths=0.25, edgecolors="white", label=level)
    ax.axhline(0, color="#B8BEC5", linewidth=0.5, zorder=0)
    ax.axvline(0, color="#B8BEC5", linewidth=0.5, zorder=0)
    ax.set_xlabel(f"PC1 ({variance[0] * 100:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({variance[1] * 100:.1f}% variance)")
    ax.set_title(f"{matrix.capitalize()}: eight CTS concentrations · training photographs", fontsize=8)
    ax.legend(title="CTS (μM)", fontsize=6.5, title_fontsize=7, loc="center left",
              bbox_to_anchor=(1.01, 0.5), markerscale=1.2)
    export_single_panel(fig, out / f"{matrix}_pca_train")


def hca_plot(linkage_matrix: np.ndarray, frame: pd.DataFrame, matrix: str, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.3), layout="constrained")
    tree = dendrogram(linkage_matrix, ax=ax, no_labels=True, color_threshold=0,
                      above_threshold_color="#536575", link_color_func=lambda _: "#536575")
    top = float(linkage_matrix[-1, 2])
    ordered = frame.Con.iloc[tree["leaves"]].to_numpy()
    xs = 5 + 10 * np.arange(len(ordered))
    mapping = dict(zip(EIGHT_LEVELS, COLORS))
    ax.scatter(xs, np.full(len(xs), -0.035 * top), marker="s", s=4.5,
               c=[mapping[x] for x in ordered], linewidths=0, clip_on=False)
    ax.set_ylim(-0.075 * top, 1.04 * top)
    ax.set_xlabel("Training wells (Ward leaf order; strip shows known CTS level)")
    ax.set_ylabel("Ward linkage distance (standardized features)")
    ax.set_title(f"{matrix.capitalize()}: hierarchical clustering · 240 training wells", fontsize=8)
    handles = [Line2D([0], [0], marker="s", linestyle="", color=color, markersize=5,
                      label=level) for level, color in mapping.items()]
    ax.legend(handles=handles, title="CTS (μM)", fontsize=6.5, title_fontsize=7,
              loc="center left", bbox_to_anchor=(1.01, 0.5))
    export_single_panel(fig, out / f"{matrix}_hca_train")


def main() -> None:
    out = ROOT / "reports" / "pca_hca_8levels"
    out.mkdir(parents=True, exist_ok=True)
    manifest = load_split_assignments(ROOT / "data" / "manifests" / "split_assignments.csv")
    results = {
        "analysis_status": "exploratory_pending_manual_well_and_experiment_review",
        "source_feature_schema": "audit-v1",
        "well_level_rows_per_matrix": 240,
        "photographs_per_matrix": 30,
        "test_photographs_used": 0,
        "validation_photographs_used": 0,
        "levels_uM": list(EIGHT_LEVELS),
        "preprocessing": "StandardScaler fitted separately on each matrix's training subset",
        "pca": "two components fitted separately on each matrix's training subset",
        "hca": "Ward linkage with Euclidean distance on standardized training features",
        "matrices": {},
    }
    for matrix in ("water", "serum"):
        full = load_full_table(ROOT / "data" / "processed" / f"{matrix}_36level_16features.csv", matrix)
        frame = training_eight_levels(full, manifest)
        X = frame.loc[:, list(FEATURES)].to_numpy(dtype=float)
        scaled = StandardScaler().fit_transform(X)
        pca = PCA(n_components=2, svd_solver="full")
        coordinates = pca.fit_transform(scaled)
        tree = linkage(scaled, method="ward", metric="euclidean", optimal_ordering=True)
        clusters = fcluster(tree, t=8, criterion="maxclust")
        truth = frame.Con.map({level: i for i, level in enumerate(EIGHT_LEVELS)}).to_numpy()
        rho, _ = spearmanr(coordinates[:, 0], frame.Con.astype(float))
        results["matrices"][matrix] = {
            "training_wells": len(frame),
            "training_photographs": frame.experiment_id.nunique(),
            "wells_per_level": frame.Con.value_counts().sort_index().to_dict(),
            "pca_explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
            "pca_pc1_spearman_rho_with_concentration": float(rho),
            "hca_eight_cluster_adjusted_rand_index": float(adjusted_rand_score(truth, clusters)),
            "hca_eight_cluster_silhouette": float(silhouette_score(scaled, clusters)),
            "hca_cluster_sizes": {str(k): int(v) for k, v in zip(*np.unique(clusters, return_counts=True))},
        }
        score = frame[["matrix", "experiment_id", "well_order", "Con"]].copy()
        score["PC1"] = coordinates[:, 0]
        score["PC2"] = coordinates[:, 1]
        score.to_csv(out / f"{matrix}_pca_scores_train.csv", index=False)
        score["hca_cluster"] = clusters
        score.to_csv(out / f"{matrix}_hca_clusters_train.csv", index=False)
        pca_plot(frame, coordinates, pca.explained_variance_ratio_, matrix, out)
        hca_plot(tree, frame, matrix, out)
    (out / "summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
