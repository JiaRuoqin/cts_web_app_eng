"""ExtraTrees TreeSHAP and two importance definitions on the locked water folds.

The displayed permutation metric exactly matches the KNN panel-b definition.
Native mean-decrease-in-impurity importance is also exported separately to
support a direct methodological comparison with the historical tree figure.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold

from attribution_utils import permutation_deltas, choose_background


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(project: Path, comparison_dir: Path, output: Path, selected_configs: Path | None = None) -> None:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    import shap

    sys.path.insert(0, str(project / "src"))
    from cts_plate_ml.dataset import FEATURES, load_full_table, load_split_assignments

    features = list(FEATURES)
    data_path = project / "data/processed/water_36level_16features.csv"
    split_path = project / "data/manifests/split_assignments.csv"
    table = load_full_table(data_path, "water")
    table = table.merge(load_split_assignments(split_path),
                        on=["matrix", "experiment_id"], validate="many_to_one")
    train = table[table.split.eq("train")].reset_index(drop=True)
    train["Con"] = pd.to_numeric(train.Con, errors="raise")
    assert len(train) == 1080 and train.experiment_id.nunique() == 30
    selection_path = selected_configs or comparison_dir / "ten_models_selected_configs.csv"
    selection = pd.read_csv(selection_path)
    selection = selection[selection.model.eq("ExtraTrees")]
    assert len(selection) == 3
    assert all(json.loads(value)["min_samples_leaf"] == 1 for value in selection.config)
    prior = pd.read_csv(comparison_dir / "ten_models_outer_predictions.csv")
    prior = prior[prior.model.eq("ExtraTrees")]
    assert len(prior) == 1080

    rows = []
    native_rows = []
    perm_rows = []
    base_rows = []
    background_rows = []
    validation = []
    folds = GroupKFold(n_splits=3).split(train[features], train.Con, train.experiment_id)
    for fold, (fit_index, test_index) in enumerate(folds, start=1):
        fit_data = train.iloc[fit_index].reset_index(drop=True)
        held = train.iloc[test_index].sort_values(["experiment_id", "well_order"]).reset_index(drop=True)
        fitted = ExtraTreesRegressor(n_estimators=120, min_samples_leaf=1,
                                     random_state=20261104, n_jobs=1)
        fitted.fit(fit_data[features], fit_data.Con.to_numpy(float))
        X = held[features].to_numpy(float)
        predictions = fitted.predict(held[features])
        keys = ["outer_fold", "experiment_id", "well_order"]
        check = pd.DataFrame({"outer_fold": fold, "experiment_id": held.experiment_id,
                              "well_order": held.well_order, "pred_refit": predictions})
        check = check.merge(prior[keys + ["pred_uM"]], on=keys, validate="one_to_one")
        assert len(check) == 360
        max_prediction_delta = float(np.abs(check.pred_refit - check.pred_uM).max())
        assert max_prediction_delta < 1e-8

        background = choose_background(fit_data, features)
        background_values = background[features].to_numpy(float)
        explainer = shap.TreeExplainer(fitted, data=background_values,
                                      feature_perturbation="interventional",
                                      model_output="raw")
        attribution = np.asarray(explainer.shap_values(X, check_additivity=False), float)
        expected_value = float(np.asarray(explainer.expected_value).reshape(-1)[0])
        assert attribution.shape == (360, 16)
        residual = float(np.abs(expected_value + attribution.sum(axis=1) - predictions).max())
        print(f"fold {fold}: TreeSHAP additivity diagnostic {residual:.6g} μM; "
              f"expected {expected_value:.6g} μM", flush=True)
        assert residual < 1e-3
        validation.append({"outer_fold": fold, "max_prediction_delta_uM": max_prediction_delta,
                           "max_tree_shap_additivity_residual_uM": residual,
                           "expected_value_uM": expected_value})
        for _, row in background.iterrows():
            background_rows.append({"outer_fold": fold, "experiment_id": row.experiment_id,
                                    "well_order": int(row.well_order), "true_uM": float(row.Con)})
        for i, row in held.iterrows():
            common = {"outer_fold": fold, "experiment_id": row.experiment_id,
                      "well_order": int(row.well_order), "true_uM": float(row.Con),
                      "pred_uM": float(predictions[i]), "expected_value_uM": expected_value}
            base_rows.append(common)
            for j, feature in enumerate(features):
                rows.append({**common, "feature": feature,
                             "feature_value": float(row[feature]),
                             "shap_value_uM": float(attribution[i, j])})
        for feature, value in zip(features, fitted.feature_importances_):
            native_rows.append({"outer_fold": fold, "feature": feature,
                                "native_impurity_importance": float(value)})
        for item in permutation_deltas(fitted, held[features], held.Con.to_numpy(float),
                                       tuple(features), repeats=5, seed=20261104 + fold):
            perm_rows.append({"outer_fold": fold, **item})
        print(f"fold {fold}: 360 SHAP wells; max prediction delta {max_prediction_delta:.2e}; "
              f"max additivity residual {residual:.2e}", flush=True)

    output.mkdir(parents=True, exist_ok=True)
    shap_long = pd.DataFrame(rows)
    native = pd.DataFrame(native_rows)
    perm = pd.DataFrame(perm_rows)
    observed = pd.DataFrame(base_rows)
    assert len(shap_long) == 1080 * 16 and len(observed) == 1080
    shap_long.to_csv(output / "extratrees_tree_shap_long.csv", index=False, encoding="utf-8-sig")
    observed.to_csv(output / "extratrees_tree_shap_wells.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(background_rows).to_csv(output / "extratrees_tree_shap_background_wells.csv",
                                          index=False, encoding="utf-8-sig")
    native.to_csv(output / "extratrees_native_importance_folds.csv", index=False,
                  encoding="utf-8-sig")
    perm.to_csv(output / "extratrees_permutation_importance_long.csv", index=False,
                encoding="utf-8-sig")
    pd.DataFrame(validation).to_csv(output / "extratrees_validation_checks.csv", index=False,
                                    encoding="utf-8-sig")
    shap_rank = shap_long.groupby("feature").agg(
        mean_abs_shap_uM=("shap_value_uM", lambda x: np.abs(x).mean()),
        mean_signed_shap_uM=("shap_value_uM", "mean"),
        n_explained_wells=("shap_value_uM", "size"),
    ).reset_index().sort_values("mean_abs_shap_uM", ascending=False)
    shap_rank.insert(0, "rank", np.arange(1, 17))
    shap_rank.to_csv(output / "extratrees_tree_shap_rank.csv", index=False,
                     encoding="utf-8-sig")
    native_rank = native.groupby("feature").native_impurity_importance.mean().sort_values(
        ascending=False).reset_index()
    native_rank.insert(0, "rank", np.arange(1, 17))
    native_rank.to_csv(output / "extratrees_native_importance_rank.csv", index=False,
                       encoding="utf-8-sig")
    perm_rank = perm.groupby("feature").delta_loss.agg(["mean", "std"]).reset_index()
    perm_rank = perm_rank.rename(columns={"mean": "mean_delta_loss", "std": "sd_across_15_permutations"})
    perm_rank = perm_rank.sort_values("mean_delta_loss", ascending=False)
    perm_rank.insert(0, "rank", np.arange(1, 17))
    perm_rank.to_csv(output / "extratrees_permutation_importance_rank.csv", index=False,
                     encoding="utf-8-sig")
    (output / "analysis_metadata.json").write_text(json.dumps({
        "status": "exploratory; provisional photo groups; no independent experimental replication established",
        "model": "ExtraTreesRegressor(n_estimators=120,min_samples_leaf=1,random_state=20261104,n_jobs=1)",
        "hyperparameter_source": "selected independently within each outer training fold in the original comparison; all three selected leaf=1",
        "shap_method": "exact TreeSHAP for the fitted tree ensemble with an 8-well interventional background per outer fold",
        "shap_version": shap.__version__,
        "background_policy": "8 actual training wells per fold, using the recorded concentration-spread rule",
        "permutation_importance": "five permutations per feature per outer fold; change in low/middle normalized development loss",
        "native_importance": "sklearn mean decrease in impurity; separate descriptive ranking",
        "outer_folds": 3, "oof_photo_groups": 30, "oof_wells": 1080,
        "source_sha256": {"data": sha256(data_path), "splits": sha256(split_path),
                          "comparison_predictions": sha256(comparison_dir / "ten_models_outer_predictions.csv")},
        "warning": "SHAP and importance are attribution/sensitivity summaries, not causal effects; color columns are correlated.",
    }, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--comparison-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--selected-configs", type=Path, help="CSV with outer_fold, model and config; defaults to comparison-dir/ten_models_selected_configs.csv")
    args = parser.parse_args()
    main(args.project.resolve(), args.comparison_dir.resolve(), args.output.resolve(), args.selected_configs)
