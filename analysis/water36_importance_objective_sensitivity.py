"""Compare full-range and low/middle permutation definitions without retuning.

This is a diagnostic for the already-produced KNN and ExtraTrees figures.
Each outer fold refits its previously selected full-16 model on training photos.
The same held-out photos provide three scores:
  global_rmse: shuffle across all 36 levels; evaluate all 36 levels;
  legacy_lowmid: shuffle across all 36 levels; evaluate low/middle only;
  local_lowmid: shuffle within low/middle observations; evaluate low/middle.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold

from attribution_utils import loss, knn_model


def scores(y: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    return {
        "global_rmse_uM": float(np.sqrt(np.mean((prediction - y) ** 2))),
        "global_mae_uM": float(np.mean(np.abs(prediction - y))),
        "lowmid_loss": loss(y, prediction)[0],
    }


def main(project: Path, prior_path: Path, out: Path, models=("ExtraTrees",)) -> None:
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    sys.path.insert(0, str(project / "src"))
    from cts_plate_ml.dataset import FEATURES, load_full_table, load_split_assignments

    features = list(FEATURES)
    table = load_full_table(project / "data/processed/water_36level_16features.csv", "water")
    table = table.merge(load_split_assignments(project / "data/manifests/split_assignments.csv"),
                        on=["matrix", "experiment_id"], validate="many_to_one")
    train = table[table.split.eq("train")].reset_index(drop=True)
    train["Con"] = pd.to_numeric(train.Con, errors="raise")
    assert len(train) == 1080 and train.experiment_id.nunique() == 30
    prior = pd.read_csv(prior_path)
    records = []
    baselines = []
    outer = list(GroupKFold(n_splits=3).split(train[features], train.Con, train.experiment_id))
    for model_name in models:
        for fold, (fit_idx, test_idx) in enumerate(outer, start=1):
            fitting = train.iloc[fit_idx]
            held = train.iloc[test_idx].reset_index(drop=True)
            estimator = (knn_model() if model_name == "KNN" else
                         ExtraTreesRegressor(n_estimators=120, min_samples_leaf=1,
                                             random_state=20261104, n_jobs=1))
            estimator.fit(fitting[features], fitting.Con.to_numpy(float))
            X = held[features]
            y = held.Con.to_numpy(float)
            pred = estimator.predict(X)
            check = pd.DataFrame({"outer_fold": fold, "experiment_id": held.experiment_id,
                                  "well_order": held.well_order, "new_pred": pred})
            old = prior[prior.model.eq(model_name)]
            check = check.merge(old[["outer_fold", "experiment_id", "well_order", "pred_uM"]],
                                on=["outer_fold", "experiment_id", "well_order"],
                                validate="one_to_one")
            assert len(check) == 360 and np.abs(check.new_pred - check.pred_uM).max() < 1e-8
            lowmid_mask = y <= 189.19 + 1e-9
            assert lowmid_mask.sum() in (240, 250, 260, 270, 280)
            X_local = X.loc[lowmid_mask].reset_index(drop=True)
            y_local = y[lowmid_mask]
            base_full = scores(y, pred)
            base_local = scores(y_local, pred[lowmid_mask])
            baselines.append({"model": model_name, "outer_fold": fold,
                              "n_held_wells": len(y), "n_lowmid_wells": len(y_local),
                              "global_rmse_uM": base_full["global_rmse_uM"],
                              "global_mae_uM": base_full["global_mae_uM"],
                              "lowmid_loss": base_full["lowmid_loss"]})
            rng = np.random.default_rng(20261104 + fold)
            for feature in features:
                for repeat in range(1, 6):
                    shuffled = X.copy()
                    shuffled[feature] = rng.permutation(shuffled[feature].to_numpy())
                    changed = scores(y, estimator.predict(shuffled))
                    records.extend([
                        {"model": model_name, "outer_fold": fold,
                         "feature": feature, "repeat": repeat,
                         "protocol": "global_full_range", "metric": "delta_rmse_uM",
                         "delta": changed["global_rmse_uM"] - base_full["global_rmse_uM"]},
                        {"model": model_name, "outer_fold": fold,
                         "feature": feature, "repeat": repeat,
                         "protocol": "global_full_range", "metric": "delta_mae_uM",
                         "delta": changed["global_mae_uM"] - base_full["global_mae_uM"]},
                        {"model": model_name, "outer_fold": fold,
                         "feature": feature, "repeat": repeat,
                         "protocol": "legacy_all_range_shuffle_lowmid_score",
                         "metric": "delta_lowmid_loss", "delta": changed["lowmid_loss"] - base_full["lowmid_loss"]},
                    ])
                    local_shuffle = X_local.copy()
                    local_shuffle[feature] = rng.permutation(local_shuffle[feature].to_numpy())
                    changed_local = scores(y_local, estimator.predict(local_shuffle))
                    records.append({"model": model_name, "outer_fold": fold,
                                    "feature": feature, "repeat": repeat,
                                    "protocol": "local_lowmid_shuffle_lowmid_score",
                                    "metric": "delta_lowmid_loss",
                                    "delta": changed_local["lowmid_loss"] - base_local["lowmid_loss"]})
            print(f"{model_name}, fold {fold}: {len(y_local)} low/mid of 360 held-out wells", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    long = pd.DataFrame(records)
    long.to_csv(out / "importance_objective_sensitivity_long.csv", index=False,
                encoding="utf-8-sig")
    pd.DataFrame(baselines).to_csv(out / "importance_baselines_by_fold.csv", index=False,
                                   encoding="utf-8-sig")
    summary = long.groupby(["model", "protocol", "metric", "feature"]).delta.mean().reset_index()
    summary = summary.sort_values(["model", "protocol", "metric", "delta"],
                                  ascending=[True, True, True, False])
    summary["rank"] = summary.groupby(["model", "protocol", "metric"]).cumcount() + 1
    summary.to_csv(out / "importance_objective_sensitivity_rank.csv", index=False,
                   encoding="utf-8-sig")
    for model_name in models:
        for label, protocol, metric in [
            ("global_RMSE", "global_full_range", "delta_rmse_uM"),
            ("lowmid_local", "local_lowmid_shuffle_lowmid_score", "delta_lowmid_loss"),
        ]:
            selected = summary[summary.model.eq(model_name) &
                               summary.protocol.eq(protocol) & summary.metric.eq(metric)]
            selected[["rank", "feature", "delta"]].rename(columns={
                "rank": "Plot_order", "feature": "Feature",
                "delta": ("Delta_RMSE_uM" if label == "global_RMSE" else
                          "Delta_lowmid_loss_unitless"),
            }).to_csv(out / f"Origin_{model_name}_{label}_importance.csv",
                      index=False, encoding="utf-8-sig")
    comparisons = []
    for model_name in models:
        part = summary[summary.model.eq(model_name)]
        chosen = {}
        for label, protocol, metric in [
            ("global_rmse", "global_full_range", "delta_rmse_uM"),
            ("global_mae", "global_full_range", "delta_mae_uM"),
            ("legacy_lowmid", "legacy_all_range_shuffle_lowmid_score", "delta_lowmid_loss"),
            ("local_lowmid", "local_lowmid_shuffle_lowmid_score", "delta_lowmid_loss"),
        ]:
            sub = part[part.protocol.eq(protocol) & part.metric.eq(metric)]
            chosen[label] = sub.set_index("feature").loc[features]
        table = pd.DataFrame({"feature": features})
        for label, frame in chosen.items():
            table[f"{label}_rank"] = frame["rank"].to_numpy(int)
            table[f"{label}_delta"] = frame["delta"].to_numpy(float)
        table.insert(0, "model", model_name)
        comparisons.append(table)
        for label, frame in chosen.items():
            print(model_name, label, "top6:", ", ".join(frame.sort_values("rank").head(6).index),
                  flush=True)
        print(model_name, "rank Spearman global RMSE vs local low/mid:",
              spearmanr(chosen["global_rmse"]["rank"], chosen["local_lowmid"]["rank"]).statistic,
              flush=True)
    pd.concat(comparisons, ignore_index=True).to_csv(
        out / "importance_four_definitions_comparison.csv", index=False,
        encoding="utf-8-sig")
    (out / "metadata.json").write_text(json.dumps({
        "status": "post-hoc sensitivity audit, not an independent model-selection test",
        "models": list(models),
        "data": "same 30 provisional water photo groups, 3 outer GroupKFold folds, all 16 features",
        "permutation_repeats_per_feature_per_fold": 5,
        "global": "permute feature across all 36 concentration levels in the outer-held-out photos; score all wells",
        "legacy": "permute across all 36 levels; score low/middle wells only",
        "local": "permute only among the low/middle held-out wells; score low/middle wells",
        "lowmid_score": "mean of low and middle mean absolute error divided by concentration-dependent tolerance",
        "warning": "Permuted color components may be off-manifold due to correlated derived features. Rankings depend on the evaluation metric and permutation population.",
    }, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--prior-oof", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=["ExtraTrees", "KNN"], default=["ExtraTrees"])
    args = parser.parse_args()
    main(args.project.resolve(), args.prior_oof.resolve(), args.output.resolve(), args.models)
