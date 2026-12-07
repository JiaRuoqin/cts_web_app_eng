"""Extend the locked seven-model water benchmark to ten models.

The original seven out-of-fold predictions are reused after source-hash checks.
Three new models use identical photograph folds and the same low/middle
development objective. All results remain exploratory because photograph IDs
have not been verified as independent preparation batches.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extra_grids() -> dict[str, list[dict]]:
    return {
        "PLS": [{"n_components": value} for value in (2, 5, 8)],
        "SVR-RBF": [
            {"C": 10.0, "gamma": "scale", "epsilon": 1.0},
            {"C": 100.0, "gamma": "scale", "epsilon": 1.0},
            {"C": 1000.0, "gamma": "scale", "epsilon": 1.0},
            {"C": 100.0, "gamma": 0.01, "epsilon": 1.0},
        ],
        "XGBoost": [
            {"max_depth": 2, "n_estimators": 200, "learning_rate": 0.05},
            {"max_depth": 4, "n_estimators": 200, "learning_rate": 0.05},
            {"max_depth": 3, "n_estimators": 300, "learning_rate": 0.05},
        ],
    }


def make_extra(name: str, cfg: dict):
    if name == "PLS":
        return make_pipeline(StandardScaler(), PLSRegression(n_components=cfg["n_components"], scale=False))
    if name == "SVR-RBF":
        return make_pipeline(StandardScaler(), SVR(**cfg))
    if name == "XGBoost":
        return XGBRegressor(**cfg, objective="reg:squarederror", subsample=0.8,
                            colsample_bytree=0.9, reg_lambda=1.0, random_state=20261104,
                            n_jobs=1, tree_method="hist", verbosity=0)
    raise KeyError(name)


def flat(pred) -> np.ndarray:
    return np.asarray(pred, dtype=float).reshape(-1)


def fit_predict(name: str, cfg: dict, X_train, y_train, X_test) -> np.ndarray:
    return flat(make_extra(name, cfg).fit(X_train, y_train).predict(X_test))


def tune(name: str, configs: list[dict], X: pd.DataFrame, y: np.ndarray,
         groups: np.ndarray, band_lib) -> tuple[dict, list[dict]]:
    inner = list(GroupKFold(n_splits=3).split(X, y, groups))
    search = []
    for index, cfg in enumerate(configs):
        pred = np.full(len(y), np.nan)
        for tr, te in inner:
            pred[te] = fit_predict(name, cfg, X.iloc[tr], y[tr], X.iloc[te])
        assert np.isfinite(pred).all()
        score, low, middle = band_lib.primary_loss(y, pred)
        search.append({"config_id": index, "config": json.dumps(cfg, sort_keys=True),
                       "inner_primary_loss": score, "inner_low_loss": low,
                       "inner_middle_loss": middle})
    best = min(search, key=lambda row: (row["inner_primary_loss"], row["config_id"]))
    return configs[best["config_id"]], search


def summarize(predictions: pd.DataFrame, band_lib) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    band_rows, level_rows, plot_rows = [], [], []
    for name, group in predictions.groupby("model", sort=False):
        y = group.true_uM.to_numpy(dtype=float)
        p = group.pred_uM.to_numpy(dtype=float)
        primary, low, middle = band_lib.primary_loss(y, p)
        row_plot = {"model": name, "primary_low_middle_loss": primary,
                    "low_loss": low, "middle_loss": middle}
        for band_name, part in [("overall", group), *list(group.groupby("band", sort=False))]:
            metric = band_lib.metrics(part.true_uM.to_numpy(), part.pred_uM.to_numpy(), band_name)
            metric.update({"model": name, "n_photos": part.experiment_id.nunique(),
                           "r2": float(r2_score(part.true_uM, part.pred_uM)),
                           "primary_low_middle_loss": primary, "low_loss": low,
                           "middle_loss": middle})
            band_rows.append(metric)
            row_plot[f"{band_name}_rmse_uM"] = metric["rmse_uM"]
            row_plot[f"{band_name}_mae_uM"] = metric["mae_uM"]
            row_plot[f"{band_name}_r2"] = metric["r2"]
        plot_rows.append(row_plot)
        for value, part in group.groupby("true_uM", sort=True):
            metric = band_lib.metrics(part.true_uM.to_numpy(), part.pred_uM.to_numpy(), str(value))
            metric.update({"model": name, "true_uM": value, "n_photos": part.experiment_id.nunique(),
                           "mean_pred_uM": float(part.pred_uM.mean()),
                           "bias_pct": float((part.pred_uM.mean() - value) / value * 100) if value else np.nan,
                           "provisional_photo_cv_pct": float(part.pred_uM.std(ddof=1) / part.pred_uM.mean() * 100)
                           if value and part.pred_uM.mean() > 0 else np.nan})
            level_rows.append(metric)
    plot = pd.DataFrame(plot_rows).sort_values("primary_low_middle_loss").reset_index(drop=True)
    return pd.DataFrame(band_rows), pd.DataFrame(level_rows), plot


def grouped_metrics(predictions: pd.DataFrame, group_key: str, band_lib) -> pd.DataFrame:
    rows = []
    for (model, group_value), group in predictions.groupby(["model", group_key], sort=False):
        for band_name, part in [("overall", group), *list(group.groupby("band", sort=False))]:
            row = band_lib.metrics(part.true_uM.to_numpy(), part.pred_uM.to_numpy(), band_name)
            row.update({"model": model, group_key: group_value})
            rows.append(row)
    return pd.DataFrame(rows)


def main(project: Path, prior: Path, out: Path) -> None:
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    data_path = project / "data/processed/water_36level_16features.csv"
    split_path = project / "data/manifests/split_assignments.csv"
    old_script = project / "analysis/reproduce_36level_winner_first.py"
    old_meta = json.loads((prior / "metadata.json").read_text(encoding="utf-8-sig"))
    assert old_meta["data_sha256"] == file_hash(data_path)
    assert old_meta["split_sha256"] == file_hash(split_path)
    assert old_meta["model_script_sha256"] == file_hash(old_script)
    band_lib = load_module("band_priority_lib", Path(__file__).with_name("water36_band_priority_round.py"))
    old_model_lib = load_module("original_model_lib", old_script)
    sys.path.insert(0, str(project / "src"))
    from cts_plate_ml.dataset import FEATURES, load_full_table, load_split_assignments

    df = load_full_table(data_path, "water").merge(load_split_assignments(split_path),
                                                   on=["matrix", "experiment_id"], validate="many_to_one")
    train = df[df.split.eq("train")].reset_index(drop=True)
    development = df[df.split.eq("val")].reset_index(drop=True)
    assert len(train) == 1080 and train.experiment_id.nunique() == 30
    assert len(development) == 360 and development.experiment_id.nunique() == 10
    X = train[list(FEATURES)]
    y = train.Con.to_numpy(dtype=float)
    groups = train.experiment_id.to_numpy()
    old_pred = pd.read_csv(prior / "outer_predictions.csv")
    assert old_pred.model.nunique() == 7 and len(old_pred) == 7 * len(train)
    folds = list(GroupKFold(n_splits=3).split(X, y, groups))
    new_pred, search_rows, selections = [], [], []
    grids = extra_grids()
    for fold, (tr, te) in enumerate(folds, start=1):
        X_tr, y_tr, g_tr = X.iloc[tr].reset_index(drop=True), y[tr], groups[tr]
        for name, configs in grids.items():
            best, rows = tune(name, configs, X_tr, y_tr, g_tr, band_lib)
            search_rows.extend({"outer_fold": fold, "model": name, **row} for row in rows)
            selections.append({"outer_fold": fold, "model": name,
                               "config": json.dumps(best, sort_keys=True)})
            pred = fit_predict(name, best, X.iloc[tr], y[tr], X.iloc[te])
            part = train.iloc[te]
            new_pred.append(pd.DataFrame({"outer_fold": fold, "model": name,
                                          "experiment_id": part.experiment_id.to_numpy(),
                                          "well_order": part.well_order.to_numpy(),
                                          "true_uM": y[te], "pred_uM": pred,
                                          "error_uM": pred - y[te], "band": band_lib.band(y[te])}))
            print(f"fold={fold} model={name} config={best}", flush=True)
    added = pd.concat(new_pred, ignore_index=True)
    combined = pd.concat([old_pred, added], ignore_index=True)
    assert combined.model.nunique() == 10 and len(combined) == 10 * len(train)
    assert combined.groupby(["model", "experiment_id", "true_uM"]).size().eq(1).all()
    band_summary, level_summary, origin = summarize(combined, band_lib)
    combined.to_csv(out / "ten_models_outer_predictions.csv", index=False, encoding="utf-8-sig")
    band_summary.to_csv(out / "ten_models_band_summary.csv", index=False, encoding="utf-8-sig")
    level_summary.to_csv(out / "ten_models_per_level_summary.csv", index=False, encoding="utf-8-sig")
    origin.to_csv(out / "ten_models_origin_plot_data.csv", index=False, encoding="utf-8-sig")
    grouped_metrics(combined, "outer_fold", band_lib).to_csv(
        out / "ten_models_outer_fold_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(search_rows).to_csv(out / "new_models_inner_tuning.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(selections).to_csv(out / "new_models_outer_configs.csv", index=False, encoding="utf-8-sig")

    # Reused 10-photo development set is reported separately and never used to
    # change the fixed grid or select a model for the main comparison.
    all_grids = {**old_model_lib.candidates(), **grids}
    dev_pred, dev_config = [], []
    for name, configs in all_grids.items():
        if name in grids:
            best, rows = tune(name, configs, X, y, groups, band_lib)
            pred = fit_predict(name, best, X, y, development[list(FEATURES)])
        else:
            # The exact same low/middle tuning rule is used for legacy models.
            scored = []
            inner = list(GroupKFold(n_splits=3).split(X, y, groups))
            for index, cfg in enumerate(configs):
                inner_pred = np.full(len(y), np.nan)
                for itr, ite in inner:
                    fitted = old_model_lib.make_model(name, cfg).fit(X.iloc[itr], y[itr])
                    inner_pred[ite] = flat(fitted.predict(X.iloc[ite]))
                score, _, _ = band_lib.primary_loss(y, inner_pred)
                scored.append((score, index, cfg))
            _, _, best = min(scored)
            fitted = old_model_lib.make_model(name, best).fit(X, y)
            pred = flat(fitted.predict(development[list(FEATURES)]))
        dev_config.append({"model": name, "config": json.dumps(best, sort_keys=True)})
        dev_y = development.Con.to_numpy(dtype=float)
        dev_pred.append(pd.DataFrame({"model": name,
                                      "experiment_id": development.experiment_id.to_numpy(),
                                      "well_order": development.well_order.to_numpy(),
                                      "true_uM": dev_y, "pred_uM": pred,
                                      "error_uM": pred - dev_y, "band": band_lib.band(dev_y)}))
        print(f"development model={name} config={best}", flush=True)
    dev_frame = pd.concat(dev_pred, ignore_index=True)
    dev_band, dev_level, dev_origin = summarize(dev_frame, band_lib)
    dev_frame.to_csv(out / "reused_development_predictions.csv", index=False, encoding="utf-8-sig")
    dev_band.to_csv(out / "reused_development_band_summary.csv", index=False, encoding="utf-8-sig")
    dev_level.to_csv(out / "reused_development_per_level_summary.csv", index=False, encoding="utf-8-sig")
    dev_origin.to_csv(out / "reused_development_origin_plot_data.csv", index=False, encoding="utf-8-sig")
    grouped_metrics(dev_frame, "experiment_id", band_lib).to_csv(
        out / "reused_development_photo_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(dev_config).to_csv(out / "reused_development_configs.csv", index=False, encoding="utf-8-sig")
    (out / "metadata.json").write_text(json.dumps({
        "status": "exploratory; photograph groups provisional; validation photos reused in prior work",
        "water_photos_available": 45, "training_photos_used_in_nested_comparison": 30,
        "reused_development_photos_scored_separately": 10, "engineering_test_photos_not_used": 5,
        "data_sha256": file_hash(data_path), "split_sha256": file_hash(split_path),
        "prior_seven_prediction_sha256": file_hash(prior / "outer_predictions.csv"),
        "original_seven_model_script_sha256": file_hash(old_script),
        "added_models": grids, "all_model_names": list(all_grids),
        "primary_selection_loss": "equal low/middle mean(|prediction-nominal|/development tolerance); high reported separately",
        "versions": {"python": sys.version, "pandas": pd.__version__, "numpy": np.__version__,
                     "sklearn": sklearn.__version__, "xgboost": __import__("xgboost").__version__},
    }, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--prior-run-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    main(args.project_root.resolve(), args.prior_run_dir.resolve(), args.run_dir.resolve())
