"""Export the seven panels of the exploratory ExtraTrees figures for Origin.

Each output is a UTF-8-BOM CSV with one header row, numeric plotting columns,
and explicit panel-specific provenance. No model is refitted by this script.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def read(directories: dict[str, Path], key: str, filename: str) -> pd.DataFrame:
    return pd.read_csv(directories[key] / filename)

def write(df: pd.DataFrame, output: Path, filename: str) -> None:
    assert df.notna().all().all(), filename
    df.to_csv(output / filename, index=False, encoding="utf-8-sig", float_format="%.15g")


def main(directories: dict[str, Path], output: Path) -> None:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)

    screen = read(directories, "screen", "ten_models_band_summary.csv")
    overall = screen[screen.band.eq("overall")].sort_values("rmse_uM").reset_index(drop=True)
    assert len(overall) == overall.model.nunique() == 10
    fig1a = overall[["model", "rmse_uM", "mae_uM", "r2", "n_photos", "n_wells"]].copy()
    fig1a.insert(0, "Plot_order", np.arange(1, 11))
    fig1a.columns = ["Plot_order", "Model", "Overall_RMSE_uM", "Overall_MAE_uM", "Overall_R2", "Photo_groups", "Wells"]
    write(fig1a, output, "Fig1a_ten_model_full_range_RMSE.csv")

    pair = screen[screen.model.isin(["ExtraTrees", "KNN"])].set_index(["model", "band"])
    rows = []
    for order, (band, lo, hi) in enumerate([
        ("low", 0.00, 41.09),
        ("middle", 50.28, 189.19),
        ("high", 205.48, 555.55),
    ], 1):
        et = pair.loc[("ExtraTrees", band)]
        knn = pair.loc[("KNN", band)]
        rows.append({
            "Plot_order": order, "Band": band.capitalize(),
            "RMSE_plot_y": order - 0.15, "MAE_plot_y": order + 0.15,
            "Band_min_uM": lo, "Band_max_uM": hi,
            "ET_RMSE_uM": et.rmse_uM, "KNN_RMSE_uM": knn.rmse_uM,
            "ET_MAE_uM": et.mae_uM, "KNN_MAE_uM": knn.mae_uM,
            "ET_vs_KNN_RMSE_pct": (et.rmse_uM / knn.rmse_uM - 1) * 100,
            "ET_vs_KNN_MAE_pct": (et.mae_uM / knn.mae_uM - 1) * 100,
            "Photo_groups": int(et.n_photos), "Wells_per_model": int(et.n_wells),
        })
    fig1b = pd.DataFrame(rows)
    assert len(fig1b) == 3
    write(fig1b, output, "Fig1b_ET_vs_KNN_concentration_bands.csv")

    shap_folder = "shap"
    shap_long = read(directories, shap_folder, "extratrees_tree_shap_long.csv")
    shap_rank = read(directories, shap_folder, "extratrees_tree_shap_rank.csv").sort_values("rank")
    assert len(shap_long) == 1080 * 16 and len(shap_rank) == 16
    assert shap_long.groupby("feature").size().eq(1080).all()
    rng = np.random.default_rng(20261104)
    shap_parts = []
    for yi, feature in enumerate(shap_rank.feature):
        part = shap_long[shap_long.feature.eq(feature)].copy()
        point_order = rng.permutation(len(part))
        jitter = rng.uniform(-.23, .23, len(part))
        part = part.iloc[point_order].reset_index(drop=True)
        part.insert(0, "Plot_order", np.arange(1, len(part) + 1))
        part.insert(1, "Feature_rank", yi + 1)
        part.insert(2, "Plot_y", yi + jitter[point_order])
        shap_parts.append(part)
    fig2a = pd.concat(shap_parts, ignore_index=True)
    fig2a = fig2a[["Plot_order", "Feature_rank", "Plot_y", "feature",
                   "shap_value_uM", "true_uM", "feature_value", "outer_fold",
                   "experiment_id", "well_order"]]
    fig2a.columns = ["Point_order_within_feature", "Feature_rank", "Plot_y",
                     "Feature", "TreeSHAP_uM", "CTS_uM", "Feature_value",
                     "Outer_fold", "Photo_group", "Well_order"]
    assert len(fig2a) == 17_280
    write(fig2a, output, "Fig2a_ET_TreeSHAP_beeswarm_points.csv")

    native = read(directories, shap_folder, "extratrees_native_importance_rank.csv").sort_values("rank")
    assert len(native) == 16 and np.isclose(native.native_impurity_importance.sum(), 1)
    fig2b = native.rename(columns={"rank": "Plot_order", "feature": "Feature",
                                   "native_impurity_importance": "Native_impurity_importance_fraction"})
    write(fig2b, output, "Fig2b_ET_native_tree_importance.csv")

    perm = read(directories, "importance", "importance_four_definitions_comparison.csv")
    perm = perm[perm.model.eq("ExtraTrees")].sort_values("global_rmse_rank")
    assert len(perm) == 16
    fig2c = perm[["global_rmse_rank", "feature", "global_rmse_delta"]].rename(columns={
        "global_rmse_rank": "Plot_order", "feature": "Feature",
        "global_rmse_delta": "Delta_full_range_RMSE_uM"})
    write(fig2c, output, "Fig2c_ET_heldout_global_RMSE_permutation.csv")

    topk_folder = "ablation"
    topk = read(directories, topk_folder, "et_topk_band_summary.csv")
    topk = topk[topk.band.eq("overall")].sort_values("k")
    assert topk.k.tolist() == list(range(1, 17))
    fig3a = topk[["k", "rmse_uM", "mae_uM", "r2", "n_photos", "n_wells"]].copy()
    fig3a.columns = ["Number_of_features_k", "Overall_RMSE_uM", "Overall_MAE_uM",
                     "Overall_R2", "Photo_groups", "Wells"]
    write(fig3a, output, "Fig3a_ET_native_rank_topk_all_counts.csv")

    one = read(directories, "one_drop", "nested_one_drop_band_summary.csv")
    selected = read(directories, topk_folder, "et_inner_selected_pipeline_summary.csv")
    strategies = [
        ("Full 16", overall[overall.model.eq("ExtraTrees")].iloc[0], "Fixed complete feature set"),
        ("Selected one-drop", one[one.band.eq("overall")].iloc[0], "Inner-fold selection of zero or one deleted feature"),
        ("Selected top-k", selected[selected.band.eq("overall")].iloc[0], "Inner-fold feature ranking and k selection"),
    ]
    fig3b = pd.DataFrame([{
        "Plot_order": i, "Strategy": name, "Overall_RMSE_uM": row.rmse_uM,
        "Overall_MAE_uM": row.mae_uM, "Overall_R2": row.r2,
        "Photo_groups": int(row.n_photos), "Wells": int(row.n_wells),
        "Selection_rule": rule,
    } for i, (name, row, rule) in enumerate(strategies, 1)])
    assert abs(fig3a.iloc[-1].Overall_RMSE_uM - fig3b.iloc[0].Overall_RMSE_uM) < 1e-10
    write(fig3b, output, "Fig3b_ET_feature_selection_strategies.csv")

    for file in sorted(output.glob("Fig*.csv")):
        check = pd.read_csv(file)
        print(f"{file.name}: {len(check)} rows; {len(check.columns)} columns")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("screen", "shap", "importance", "ablation", "one_drop"):
        parser.add_argument("--" + key.replace("_", "-") + "-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    directories = {key: getattr(args, key + "_dir").resolve()
                   for key in ("screen", "shap", "importance", "ablation", "one_drop")}
    main(directories, args.output.resolve())
