"""Six full-model ExtraTrees SHAP dependence panels and Origin source CSVs.

The six descriptors are selected for explanation from the existing 16-feature
TreeSHAP ranking. This script does not fit or evaluate a six-feature model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize



TOP6 = ("C", "R/G", "A", "R", "S", "R/B")
SAFE_NAME = {"C": "C", "R/G": "R_over_G", "A": "A", "R": "R", "S": "S", "R/B": "R_over_B"}
X_LABEL = {
    "C": "C (CMYK fraction)",
    "R/G": "R/G (ratio)",
    "A": "A (CIELAB a*)",
    "R": "R (0–255 intensity)",
    "S": "S (HSV fraction)",
    "R/B": "R/B (ratio)",
}
INK = "#203444"
MUTED = "#5d7180"
ZERO = "#718491"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare(summary_csv: Path, source_csv: Path, rank_csv: Path, output: Path) -> tuple[list[pd.DataFrame], list[dict]]:
    total = pd.read_csv(summary_csv)
    source = pd.read_csv(source_csv)
    ranking = pd.read_csv(rank_csv).sort_values("rank")

    assert tuple(ranking.feature.head(6)) == TOP6
    assert len(total) == len(source) == 30 * 36 * 16
    assert total.Feature.nunique() == source.feature.nunique() == 16
    assert total.Photo_group.nunique() == source.experiment_id.nunique() == 30
    assert total.CTS_uM.nunique() == source.true_uM.nunique() == 36
    assert total.groupby("Feature").size().eq(1080).all()
    assert source.groupby("feature").size().eq(1080).all()

    source_check = source.rename(columns={
        "outer_fold": "Outer_fold", "experiment_id": "Photo_group",
        "well_order": "Well_order", "true_uM": "CTS_uM",
        "feature": "Feature", "feature_value": "Feature_value",
        "shap_value_uM": "TreeSHAP_uM",
    })
    key = ["Outer_fold", "Photo_group", "Well_order", "Feature"]
    assert not total.duplicated(key).any() and not source_check.duplicated(key).any()
    match = total.merge(source_check[key + ["CTS_uM", "Feature_value", "TreeSHAP_uM"]],
                        on=key, how="outer", suffixes=("_fig2a", "_source"), validate="one_to_one")
    assert len(match) == len(total)
    for column in ("CTS_uM", "Feature_value", "TreeSHAP_uM"):
        delta = np.abs(match[f"{column}_fig2a"] - match[f"{column}_source"])
        assert np.isfinite(delta).all() and delta.max() < 1e-10, (column, delta.max())

    additivity = source.groupby(["outer_fold", "experiment_id", "well_order"]).agg(
        shap_sum=("shap_value_uM", "sum"), prediction=("pred_uM", "first"),
        baseline=("expected_value_uM", "first"))
    max_additivity_error = float(np.abs(additivity.shap_sum -
                                         (additivity.prediction - additivity.baseline)).max())
    assert max_additivity_error < 1e-3

    output.mkdir(parents=True, exist_ok=True)
    subsets: list[pd.DataFrame] = []
    diagnostics: list[dict] = []
    for index, feature in enumerate(TOP6, 1):
        group = total[total.Feature.eq(feature)].sort_values(
            ["Outer_fold", "Photo_group", "Well_order"]).reset_index(drop=True)
        assert len(group) == 1080 and group.Photo_group.nunique() == 30
        assert group.CTS_uM.nunique() == 36
        assert group.groupby("CTS_uM").size().eq(30).all()
        assert group.groupby("Photo_group").Well_order.nunique().eq(36).all()
        plot = group[["CTS_uM", "Feature_value", "TreeSHAP_uM",
                      "Photo_group", "Outer_fold", "Well_order"]].rename(
            columns={"TreeSHAP_uM": "SHAP_uM"})
        assert plot.notna().all().all()
        filename = f"Feature_{index:02d}_{SAFE_NAME[feature]}.csv"
        plot.to_csv(output / filename, index=False, encoding="utf-8-sig", float_format="%.15g")
        subsets.append(plot)

        level = plot.groupby("CTS_uM").agg(
            median_feature=("Feature_value", "median"),
            median_shap=("SHAP_uM", "median"))
        concentration = pd.Series(level.index.to_numpy(), index=level.index)
        diagnostics.append({
            "rank": index, "feature": feature, "origin_csv": filename,
            "n_wells": len(plot), "n_photos": int(plot.Photo_group.nunique()),
            "n_concentrations": int(plot.CTS_uM.nunique()),
            "mean_abs_shap_uM": float(np.abs(plot.SHAP_uM).mean()),
            "x_min": float(plot.Feature_value.min()), "x_max": float(plot.Feature_value.max()),
            "shap_min_uM": float(plot.SHAP_uM.min()),
            "shap_max_uM": float(plot.SHAP_uM.max()),
            "spearman_level_median_feature_vs_cts": float(
                level.median_feature.corr(concentration, method="spearman")),
            "spearman_level_median_shap_vs_cts": float(
                level.median_shap.corr(concentration, method="spearman")),
            "spearman_well_feature_vs_shap": float(
                plot.Feature_value.corr(plot.SHAP_uM, method="spearman")),
        })

    metadata = {
        "status": "exploratory descriptive SHAP dependence; not a six-feature refit",
        "model": "same full-16-feature ExtraTrees outer-fold models as the global SHAP summary",
        "source_figure2a_sha256": sha256(summary_csv),
        "source_shap_long_sha256": sha256(source_csv),
        "source_rank_sha256": sha256(rank_csv),
        "n_photos": 30, "n_wells_per_feature": 1080,
        "n_concentrations": 36, "max_shap_additivity_error_uM": max_additivity_error,
        "ranked_features": list(TOP6), "descriptives": diagnostics,
    }
    (output / "data_checks.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return subsets, diagnostics


def draw(subsets: list[pd.DataFrame], output: Path) -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none", "pdf.fonttype": 42,
        "font.size": 7, "axes.labelsize": 7,
        "xtick.labelsize": 6.4, "ytick.labelsize": 6.4,
        "axes.titlesize": 8, "axes.linewidth": .7,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    norm = Normalize(0, 555.55)
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.25), dpi=300)
    fig.subplots_adjust(left=.095, right=.865, bottom=.125, top=.79,
                        wspace=.33, hspace=.57)
    fig.text(.095, .965, "ExtraTrees · dependence of six highly ranked descriptors",
             color=INK, fontsize=10, fontweight="bold", va="top")
    fig.text(.095, .915,
             "Water · 36 concentration levels · full 16-feature model · held-out wells",
             color=MUTED, fontsize=7.2, va="top")
    fig.text(.095, .045,
             "Each point is one held-out well; six descriptors are displayed, not used to refit the model.",
             color=MUTED, fontsize=6.5, va="bottom")

    for i, (feature, data, ax) in enumerate(zip(TOP6, subsets, axes.flat)):
        ax.scatter(data.Feature_value, data.SHAP_uM, c=data.CTS_uM,
                   cmap="RdYlBu", norm=norm, s=4.5, alpha=.33,
                   edgecolors="none", rasterized=True)
        ax.axhline(0, ls="--", lw=.65, color=ZERO, zorder=0)
        ax.margins(x=.06, y=.08)
        ax.set_xlabel(X_LABEL[feature])
        if i % 3 == 0:
            ax.set_ylabel("TreeSHAP value (μM)")
        ax.text(-.07, 1.08, chr(97 + i), transform=ax.transAxes,
                color=INK, fontsize=9, weight="bold", ha="left", va="bottom")
        ax.set_title(feature, loc="left", color=INK, fontweight="bold", pad=11)
        ax.tick_params(length=2.5, width=.6, colors=INK)

    cax = fig.add_axes([.905, .25, .018, .47])
    sm = mpl.cm.ScalarMappable(norm=norm, cmap="RdYlBu")
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, ticks=[0, 100, 200, 300, 400, 500, 555.55])
    cb.ax.tick_params(labelsize=6, length=2, pad=2)
    cb.ax.set_yticklabels(["0", "100", "200", "300", "400", "500", "555.55"])
    cb.set_label("Known CTS (μM)", fontsize=6.5, labelpad=4)
    cb.outline.set_linewidth(.5)

    stem = output / "Preview_ET_top6_SHAP_dependence_36levels"
    fig.canvas.draw()
    fig.savefig(str(stem) + ".pdf")
    fig.savefig(str(stem) + ".svg")
    fig.savefig(str(stem) + ".png", dpi=360)
    fig.savefig(str(stem) + ".tiff", dpi=600)
    plt.close(fig)


def main(summary_csv: Path, source_csv: Path, rank_csv: Path, output: Path) -> None:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    subsets, diagnostics = prepare(summary_csv, source_csv, rank_csv, output)
    draw(subsets, output)
    for item in diagnostics:
        print(item["feature"], item["n_wells"],
              "median value vs CTS rho", round(item["spearman_level_median_feature_vs_cts"], 3),
              "median SHAP vs CTS rho", round(item["spearman_level_median_shap_vs_cts"], 3),
              "value vs SHAP rho", round(item["spearman_well_feature_vs_shap"], 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary-csv", type=Path, required=True)
    parser.add_argument("--shap-long", type=Path, required=True)
    parser.add_argument("--rank-csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    main(args.summary_csv.resolve(), args.shap_long.resolve(), args.rank_csv.resolve(), args.output.resolve())
