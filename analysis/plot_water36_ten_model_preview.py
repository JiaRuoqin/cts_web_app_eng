"""Render an exploratory Figure-5c-style overview from the ten-model source CSV.

Core claim: overall RMSE/R² ranks ten prespecified algorithms on photograph-
group cross-validation, but does not establish analytical validation or low-
concentration quantification. Single-panel quantitative comparison.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main(source: Path, output_stem: Path) -> None:
    data = pd.read_csv(source)
    assert data.model.nunique() == 10 and len(data) == 10
    assert (data.overall_rmse_uM > 0).all()
    assert data.overall_r2.between(-1, 1).all()
    data = data.sort_values("overall_rmse_uM", ascending=False).reset_index(drop=True)
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none", "pdf.fonttype": 42,
        "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
        "ytick.labelsize": 8, "axes.spines.right": False,
        "axes.spines.top": False, "axes.linewidth": 0.8,
        "legend.frameon": False,
    })
    fig, ax = plt.subplots(figsize=(7.1, 4.8), dpi=600)
    fig.subplots_adjust(left=0.20, right=0.94, bottom=0.13, top=0.79)
    y = np.arange(len(data))
    ax.barh(y, data.overall_rmse_uM, color="#8fb7d1", edgecolor="#3c6687",
            linewidth=0.5, height=0.66, label="RMSE")
    ax.set_yticks(y, data.model)
    ax.set_xlim(0, 39)
    ax.set_xlabel("Overall RMSE (μM)")
    ax.grid(axis="x", color="#d9e1e6", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax2 = ax.twiny()
    ax2.set_xlim(0.94, 1.0)
    ax2.scatter(data.overall_r2, y, s=23, marker="D", facecolor="#d79245",
                edgecolor="#8e571e", linewidth=0.5, zorder=5, label="R²")
    ax2.set_xlabel("Overall R²")
    ax2.xaxis.set_label_position("top")
    ax2.tick_params(axis="x", labelsize=7)
    ax2.spines["right"].set_visible(False)
    ax2.spines["bottom"].set_visible(False)
    ax2.spines["top"].set_visible(True)
    ax2.spines["top"].set_linewidth(0.8)

    fig.text(0.20, 0.94, "Exploratory ten-model comparison", ha="left", va="center",
             fontsize=10, weight="bold", color="#172c3b")
    fig.text(0.20, 0.89, "Water · 36 concentration levels · 16 features · 30 photo groups",
             ha="left", va="center", fontsize=8, color="#3d5260")
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(output_stem) + ".pdf", bbox_inches="tight")
    fig.savefig(str(output_stem) + ".svg", bbox_inches="tight")
    fig.savefig(str(output_stem) + ".png", dpi=600, bbox_inches="tight")
    fig.savefig(str(output_stem) + ".tiff", dpi=600, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-stem", type=Path, required=True)
    args = parser.parse_args()
    main(args.source.resolve(), args.output_stem.resolve())
