"""Training-photo QC diagnostic for eight-level water/serum PCA and HCA.

Rename this file freely. The script never edits the 17-column source tables.
It compares complete, fixed-random, and anomaly-ranked whole-photo subsets.
Ranked subsets are diagnostic only: review original images and experiment logs
before using any exclusion in a manuscript. Validation/test stay sealed.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse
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
SEED = 20261103

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8, "svg.fonttype": "none", "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
})


def photo_anomaly_scores(frame: pd.DataFrame, features: tuple[str, ...]) -> pd.DataFrame:
    """Robust feature deviation within each known concentration; no PCA scores used."""
    parts = []
    for level in LEVELS:
        block = frame[frame.Con.eq(level)].copy()
        values = block.loc[:, list(features)].to_numpy(dtype=float)
        center = np.median(values, axis=0)
        mad_scale = 1.4826 * np.median(np.abs(values-center), axis=0)
        fallback = np.std(values, axis=0, ddof=1)
        scale = np.where(mad_scale > 1e-12, mad_scale,
                         np.where(fallback > 1e-12, fallback, 1.0))
        z = np.abs((values-center) / scale)
        block["level_median_abs_robust_z"] = np.median(z, axis=1)
        parts.append(block[["experiment_id", "Con", "level_median_abs_robust_z"]])
    wells = pd.concat(parts, ignore_index=True)
    worst = wells.sort_values(["experiment_id", "level_median_abs_robust_z", "Con"],
                              ascending=[True, False, True]).drop_duplicates("experiment_id")
    typical = wells.groupby("experiment_id").level_median_abs_robust_z.median()
    scores = worst.rename(columns={"Con": "worst_level_uM",
                                   "level_median_abs_robust_z": "max_level_score"})
    scores["median_level_score"] = scores.experiment_id.map(typical)
    scores = scores.sort_values(["max_level_score", "experiment_id"],
                                ascending=[False, True]).reset_index(drop=True)
    scores.insert(1, "anomaly_rank_high_to_low", np.arange(1, len(scores)+1))
    return scores


def save_figure(fig, stem: Path) -> None:
    fig.savefig(stem.parent / (stem.name + ".pdf"), bbox_inches="tight")
    fig.savefig(stem.parent / (stem.name + ".svg"), bbox_inches="tight")
    fig.savefig(stem.parent / (stem.name + ".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_pca(frame: pd.DataFrame, cohort: str, variance: np.ndarray,
             x_limits: tuple[float, float], y_limits: tuple[float, float],
             out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.1), layout="constrained")
    colors = dict(zip(LEVELS, COLORS))
    for level in LEVELS:
        points = frame.loc[frame.Con.eq(level), ["PC1", "PC2"]].to_numpy()
        ax.scatter(points[:, 0], points[:, 1], color=colors[level], s=22,
                   alpha=.75, linewidths=.25, edgecolors="white", label=level)
        covariance = np.cov(points, rowvar=False)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        if np.all(eigenvalues > 1e-12):
            order = np.argsort(eigenvalues)[::-1]
            eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]
            radius = np.sqrt(chi2.ppf(.95, df=2))
            angle = np.degrees(np.arctan2(eigenvectors[1, 0], eigenvectors[0, 0]))
            ax.add_patch(Ellipse(points.mean(axis=0),
                                 2*radius*np.sqrt(eigenvalues[0]),
                                 2*radius*np.sqrt(eigenvalues[1]),
                                 angle=angle, fill=False, edgecolor=colors[level],
                                 linewidth=1.3, zorder=3))
    ax.axhline(0, color="#B8BEC5", linewidth=.5, zorder=0)
    ax.axvline(0, color="#B8BEC5", linewidth=.5, zorder=0)
    ax.set_xlim(*x_limits)
    ax.set_ylim(*y_limits)
    ax.set_xlabel(f"PC1 ({variance[0]*100:.1f}% variance; full-30 training fit)")
    ax.set_ylabel(f"PC2 ({variance[1]*100:.1f}% variance)")
    ax.set_title(f"{cohort}: {frame.experiment_id.nunique()} complete training photos · QC diagnostic")
    ax.legend(title="CTS (μM)", fontsize=7, title_fontsize=7,
              loc="center left", bbox_to_anchor=(1.01, .5))
    save_figure(fig, out / f"{cohort}_pca_ellipses95_DIAGNOSTIC")


def plot_hca(frame: pd.DataFrame, cohort: str, tree: np.ndarray, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.1), layout="constrained")
    leaves = dendrogram(tree, ax=ax, no_labels=True, color_threshold=0,
                        above_threshold_color="#536575")["leaves"]
    ordered = frame.Con.iloc[leaves].to_numpy()
    colors = dict(zip(LEVELS, COLORS))
    top = float(tree[-1, 2])
    ax.scatter(5 + 10*np.arange(len(ordered)), np.full(len(ordered), -.035*top),
               marker="s", s=5, c=[colors[level] for level in ordered],
               linewidths=0, clip_on=False)
    ax.set_ylim(-.075*top, 1.04*top)
    ax.set_xlabel("Training wells (Ward leaf order; strip shows CTS level)")
    ax.set_ylabel("Ward linkage distance (full-30 standardized features)")
    ax.set_title(f"{cohort}: {len(frame)} wells · QC diagnostic")
    handles = [Line2D([0], [0], marker="s", linestyle="", color=colors[level],
                      markersize=5, label=level) for level in LEVELS]
    ax.legend(handles=handles, title="CTS (μM)", fontsize=7, title_fontsize=7,
              loc="center left", bbox_to_anchor=(1.01, .5))
    save_figure(fig, out / f"{cohort}_hca_DIAGNOSTIC")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--matrix", choices=("water", "serum"), default="water")
    parser.add_argument("--sizes", type=int, nargs="+", default=[20, 10])
    parser.add_argument("--run-name", default="photo_qc_trial")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--exclude", nargs="*", default=[], metavar="EXPERIMENT_ID",
                        help="Optional photo IDs excluded for documented image/experiment QC")
    parser.add_argument("--exclude-reason", default="",
                        help="Required if --exclude is used; describe the objective image/experiment QC fault")
    parser.add_argument("--output-dir", type=Path, help="Optional full output path")
    parser.add_argument("--check-input", action="store_true", help="Validate input only; write nothing")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_name):
        parser.error("--run-name may contain only letters, numbers, _ and -")
    if len(set(args.sizes)) != len(args.sizes) or any(not 3 <= n < 30 for n in args.sizes):
        parser.error("--sizes must be unique values from 3 to 29")
    root = args.project_root.resolve()
    sys.path.insert(0, str(root / "src"))
    from cts_plate_ml.dataset import FEATURES, load_full_table, load_split_assignments

    full = load_full_table(root / "data" / "processed" /
                           f"{args.matrix}_36level_16features.csv", args.matrix)
    manifest = load_split_assignments(root / "data" / "manifests" / "split_assignments.csv")
    frame = full.merge(manifest, on=["matrix", "experiment_id"],
                       how="left", validate="many_to_one")
    if frame.split.isna().any():
        raise ValueError("Missing photograph split assignment")
    frame = frame.loc[frame.split.eq("train") & frame.Con.isin(LEVELS)].copy()
    photo_ids = sorted(frame.experiment_id.unique())
    if len(photo_ids) != 30 or len(frame) != 240 or not (frame.Con.value_counts() == 30).all():
        raise ValueError("Expected 30 training photos, each with eight selected wells")
    unknown = sorted(set(args.exclude) - set(photo_ids))
    if unknown:
        parser.error(f"--exclude IDs are not training photos: {unknown}")
    if args.exclude and not args.exclude_reason.strip():
        parser.error("--exclude requires --exclude-reason documenting the QC fault")
    if args.check_input:
        print(f"PASS: {args.matrix}, 30 training photos × 8 levels, validation/test unused")
        return

    out = (args.output_dir or root / "reports" / "photo_subset_diagnostic" /
           args.run_name).resolve()
    if out.exists() and any(out.iterdir()):
        parser.error(f"Output directory is not empty: {out}; choose a new --run-name")
    out.mkdir(parents=True, exist_ok=True)
    ranking = photo_anomaly_scores(frame, FEATURES)
    ranking.to_csv(out / "photo_anomaly_ranking_DIAGNOSTIC.csv", index=False,
                   float_format="%.8f")

    random_order = list(np.random.default_rng(args.seed).permutation(photo_ids))
    ranked_order = ranking.sort_values(["max_level_score", "experiment_id"],
                                       ascending=[True, True]).experiment_id.tolist()
    cohorts = {"full30": set(photo_ids)}
    for size in args.sizes:
        cohorts[f"random{size}"] = set(random_order[:size])
        cohorts[f"ranked{size}"] = set(ranked_order[:size])
    if args.exclude:
        remaining = set(photo_ids) - set(args.exclude)
        if len(remaining) < 3:
            parser.error("Manual exclusions leave fewer than three photos")
        cohorts["manual_qc"] = remaining

    x_full = StandardScaler().fit_transform(frame.loc[:, list(FEATURES)].to_numpy(dtype=float))
    pca = PCA(n_components=2, svd_solver="full")
    coords = pca.fit_transform(x_full)
    frame["PC1"], frame["PC2"] = coords[:, 0], coords[:, 1]
    score_table = frame[["matrix", "experiment_id", "well_order", "Con", "PC1", "PC2"]]
    score_table.to_csv(out / "full30_pca_scores_DIAGNOSTIC.csv", index=False)
    x_span, y_span = np.ptp(coords[:, 0]), np.ptp(coords[:, 1])
    x_limits = (float(coords[:, 0].min()-.15*x_span), float(coords[:, 0].max()+.15*x_span))
    y_limits = (float(coords[:, 1].min()-.15*y_span), float(coords[:, 1].max()+.15*y_span))
    selection, metrics = [], []
    for cohort, kept in cohorts.items():
        for exp_id in photo_ids:
            selection.append({"matrix": args.matrix, "cohort": cohort,
                              "experiment_id": exp_id, "status": "keep" if exp_id in kept else "exclude"})
        subset = frame[frame.experiment_id.isin(kept)].copy()
        scaled = x_full[frame.experiment_id.isin(kept).to_numpy()]
        truth = subset.Con.map({level: i for i, level in enumerate(LEVELS)}).to_numpy()
        tree = linkage(scaled, method="ward", metric="euclidean")
        clusters = fcluster(tree, t=8, criterion="maxclust")
        metrics.append({"matrix": args.matrix, "cohort": cohort, "n_photos": len(kept),
                        "n_wells": len(subset),
                        "pca_2d_true_label_silhouette": silhouette_score(subset[["PC1", "PC2"]], truth),
                        "hca_8cluster_ari": adjusted_rand_score(truth, clusters),
                        "pca_pc1_full30_variance_ratio": pca.explained_variance_ratio_[0],
                        "pca_pc2_full30_variance_ratio": pca.explained_variance_ratio_[1]})
        plot_pca(subset, cohort, pca.explained_variance_ratio_, x_limits, y_limits, out)
        plot_hca(subset, cohort, tree, out)
    pd.DataFrame(selection).to_csv(out / "photo_selection_manifest.csv", index=False)
    pd.DataFrame(metrics).to_csv(out / "comparison_metrics_DIAGNOSTIC.csv", index=False,
                                 float_format="%.8f")
    metadata = {
        "status": "EXPLORATORY_QC_DIAGNOSTIC_NOT_MANUSCRIPT_EVIDENCE",
        "matrix": args.matrix, "levels_uM": LEVELS, "seed": args.seed,
        "random_subset": "one fixed permutation; 10-photo set nested within 20-photo set",
        "ranked_subset": "keeps photos with lowest max per-level median absolute robust feature z-score",
        "manual_exclusions": args.exclude,
        "manual_exclusion_reason": args.exclude_reason,
        "exclusion_unit": "whole photograph, all eight concentration wells together",
        "pca_scaler_and_axes": "fit once on all 30 training photos, shared by all cohorts",
        "ellipse": "descriptive 95% chi-square covariance contour of scores, not a confidence interval for the mean",
        "validation_photos_used": 0, "test_photos_used": 0,
        "manuscript_rule": "Only independently documented image/experiment QC can justify exclusion; do not select ranked subset by visual appearance",
    }
    (out / "run_manifest.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2),
                                            encoding="utf-8")
    print(f"Output: {out}")
    print(pd.DataFrame(metrics)[["cohort", "n_photos", "pca_2d_true_label_silhouette",
                                 "hca_8cluster_ari"]].to_string(index=False))
    print("Share comparison_metrics_DIAGNOSTIC.csv, photo_selection_manifest.csv, "
          "photo_anomaly_ranking_DIAGNOSTIC.csv, run_manifest.json, and the PNG figures for review.")


if __name__ == "__main__":
    main()
