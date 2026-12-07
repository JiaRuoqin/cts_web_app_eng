"""Exploratory 36-level water reanalysis with one RMSE tuning objective.

The 30 provisional photograph groups are used for grouped nested evaluation.
The previously seen 10 development photographs are scored separately.  The
five engineering-test photographs are never loaded into fitted/evaluated data.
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
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold


SEED = 20261104
BAND_CUTS = (41.09, 189.19)


def module_at(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def groups_cv(frame: pd.DataFrame):
    return list(GroupKFold(n_splits=3).split(frame, frame.Con, frame.experiment_id))


def band(y: np.ndarray) -> np.ndarray:
    return np.where(y <= BAND_CUTS[0], "low", np.where(y <= BAND_CUTS[1], "middle", "high"))


def score(y: np.ndarray, pred: np.ndarray) -> dict:
    y, pred = np.asarray(y, float).reshape(-1), np.asarray(pred, float).reshape(-1)
    return {"n_wells": len(y), "rmse_uM": float(np.sqrt(mean_squared_error(y, pred))),
            "mae_uM": float(mean_absolute_error(y, pred)),
            "r2": float(r2_score(y, pred)),
            "p95_abs_uM": float(np.quantile(np.abs(y - pred), .95))}


def model_for(name: str, config: dict, original, added):
    return original.make_model(name, config) if name in original.candidates() else added.make_extra(name, config)


def predict(name: str, config: dict, fit: pd.DataFrame, held: pd.DataFrame,
            columns: list[str], original, added) -> np.ndarray:
    fitted = model_for(name, config, original, added)
    fitted.fit(fit[columns], fit.Con.to_numpy(float))
    return np.asarray(fitted.predict(held[columns]), float).reshape(-1)


def tune(frame: pd.DataFrame, columns: list[str], name: str, configs: list[dict],
         original, added):
    truth = frame.Con.to_numpy(float)
    all_rows = []
    for index, config in enumerate(configs):
        inner_oof = np.full(len(frame), np.nan)
        for fit_idx, held_idx in groups_cv(frame):
            inner_oof[held_idx] = predict(name, config, frame.iloc[fit_idx],
                                          frame.iloc[held_idx], columns, original, added)
        assert np.isfinite(inner_oof).all()
        all_rows.append({"config_index": index, "config": json.dumps(config, sort_keys=True),
                         "inner_rmse_uM": score(truth, inner_oof)["rmse_uM"]})
    best = min(all_rows, key=lambda row: (row["inner_rmse_uM"], row["config_index"]))
    return configs[best["config_index"]], all_rows


def rows_for(frame: pd.DataFrame, pred: np.ndarray, name: str, fold: int,
             stage: str, k: int = 16) -> pd.DataFrame:
    return pd.DataFrame({"stage": stage, "model": name, "outer_fold": fold, "k": k,
                         "experiment_id": frame.experiment_id.to_numpy(),
                         "well_order": frame.well_order.to_numpy(int),
                         "true_uM": frame.Con.to_numpy(float), "pred_uM": pred,
                         "band": band(frame.Con.to_numpy(float))})


def summarise(predictions: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    result = []
    for key, block in predictions.groupby(by, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        head = dict(zip(by, key))
        for label in ("overall", "low", "middle", "high"):
            part = block if label == "overall" else block[block.band.eq(label)]
            result.append({**head, "band": label, "n_photos": part.experiment_id.nunique(),
                           **score(part.true_uM, part.pred_uM)})
    return pd.DataFrame(result)


def extra_trees_rank(frame: pd.DataFrame, features: list[str]) -> list[str]:
    ranker = ExtraTreesRegressor(n_estimators=120, min_samples_leaf=1,
                                 random_state=SEED, n_jobs=1)
    ranker.fit(frame[features], frame.Con.to_numpy(float))
    return sorted(features, key=lambda col: (-ranker.feature_importances_[features.index(col)],
                                              features.index(col)))


def canonical_subset(features: list[str], ranked: list[str], k: int) -> list[str]:
    """Keep the chosen set in its original column order for reproducible trees."""
    selected = set(ranked[:k])
    return [feature for feature in features if feature in selected]


def run_ablation(train: pd.DataFrame, features: list[str], configs: list[dict],
                 original, added, out: Path) -> None:
    tuning_rows, ranking_rows, predictions, selected_rows = [], [], [], []
    for fold, (fit_idx, held_idx) in enumerate(groups_cv(train), 1):
        fit = train.iloc[fit_idx].reset_index(drop=True)
        held = train.iloc[held_idx].reset_index(drop=True)
        inner = groups_cv(fit)
        inner_ranks = {}
        for inner_fold, (itr, _) in enumerate(inner, 1):
            inner_ranks[inner_fold] = extra_trees_rank(fit.iloc[itr], features)
        outer_rank = extra_trees_rank(fit, features)
        ranking_rows.extend({"outer_fold": fold, "rank": number, "feature": feature}
                            for number, feature in enumerate(outer_rank, 1))

        fold_tune = []
        for config_index, config in enumerate(configs):
            # One inner fit per k uses a ranking learned only from inner training photos.
            inner_pred = {k: np.full(len(fit), np.nan) for k in range(1, 17)}
            for inner_fold, (itr, ite) in enumerate(inner, 1):
                inner_fit, inner_held = fit.iloc[itr], fit.iloc[ite]
                ranked = inner_ranks[inner_fold]
                for k in range(1, 17):
                    columns = canonical_subset(features, ranked, k)
                    inner_pred[k][ite] = predict("ExtraTrees", config, inner_fit,
                                                  inner_held, columns, original, added)
            for k in range(1, 17):
                assert np.isfinite(inner_pred[k]).all()
                row = {"outer_fold": fold, "k": k, "config_index": config_index,
                       "config": json.dumps(config, sort_keys=True),
                       "inner_rmse_uM": score(fit.Con, inner_pred[k])["rmse_uM"]}
                tuning_rows.append(row)
                fold_tune.append(row)

        chosen_by_k = {}
        for k in range(1, 17):
            choice = min((row for row in fold_tune if row["k"] == k),
                         key=lambda row: (row["inner_rmse_uM"], row["config_index"]))
            chosen_by_k[k] = choice
            config = configs[choice["config_index"]]
            columns = canonical_subset(features, outer_rank, k)
            pred = predict("ExtraTrees", config, fit, held, columns, original, added)
            predictions.append(rows_for(held, pred, "ExtraTrees", fold, "outer_ablation", k))
        selected = min(fold_tune,
                       key=lambda row: (row["inner_rmse_uM"], row["k"], row["config_index"]))
        selected_rows.append({**selected, "selected_features": "|".join(outer_rank[:selected["k"]])})
        print(f"ET ablation fold {fold}: inner-selected k={selected['k']}, "
              f"inner RMSE={selected['inner_rmse_uM']:.3f}", flush=True)

    all_pred = pd.concat(predictions, ignore_index=True)
    selected = pd.DataFrame(selected_rows)
    assert len(all_pred) == 16 * len(train)
    all_pred.to_csv(out / "et_topk_outer_predictions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(tuning_rows).to_csv(out / "et_topk_inner_tuning.csv", index=False,
                                     encoding="utf-8-sig")
    pd.DataFrame(ranking_rows).to_csv(out / "et_outer_train_native_rank.csv", index=False,
                                      encoding="utf-8-sig")
    selected.to_csv(out / "et_inner_selected_k.csv", index=False, encoding="utf-8-sig")
    summarise(all_pred, ["k"]).to_csv(out / "et_topk_band_summary.csv", index=False,
                                        encoding="utf-8-sig")
    summarise(all_pred, ["outer_fold", "k"]).to_csv(out / "et_topk_fold_summary.csv",
                                                      index=False, encoding="utf-8-sig")
    picked = all_pred.merge(selected[["outer_fold", "k"]],
                            on=["outer_fold", "k"], validate="many_to_one")
    assert len(picked) == len(train)
    summarise(picked, ["model"]).to_csv(out / "et_inner_selected_pipeline_summary.csv",
                                          index=False, encoding="utf-8-sig")
    picked.to_csv(out / "et_inner_selected_pipeline_predictions.csv", index=False,
                  encoding="utf-8-sig")


def main(project: Path, out: Path, include_ablation: bool = False) -> None:
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty output: {out}")
    out.mkdir(parents=True, exist_ok=True)
    model_path = project / "analysis/reproduce_36level_winner_first.py"
    original = module_at("water36_original_models", model_path)
    added = module_at("water36_added_models", Path(__file__).with_name(
        "water36_ten_model_extension.py"))
    sys.path.insert(0, str(project / "src"))
    from cts_plate_ml.dataset import FEATURES, load_full_table, load_split_assignments

    source = project / "data/processed/water_36level_16features.csv"
    split = project / "data/manifests/split_assignments.csv"
    frame = load_full_table(source, "water")
    frame = frame.merge(load_split_assignments(split), on=["matrix", "experiment_id"],
                        validate="many_to_one")
    train = frame[frame.split.eq("train")].reset_index(drop=True)
    dev = frame[frame.split.eq("val")].reset_index(drop=True)
    assert len(FEATURES) == 16
    assert len(train) == 1080 and train.experiment_id.nunique() == 30
    assert len(dev) == 360 and dev.experiment_id.nunique() == 10
    assert train.groupby("experiment_id").size().eq(36).all()
    assert dev.groupby("experiment_id").size().eq(36).all()
    assert set(train.experiment_id).isdisjoint(set(dev.experiment_id))
    models = {**original.candidates(), **added.extra_grids()}
    assert len(models) == 10
    features = list(FEATURES)

    outer_predictions, inner_rows, configs_rows = [], [], []
    for fold, (fit_idx, held_idx) in enumerate(groups_cv(train), 1):
        fit, held = train.iloc[fit_idx].reset_index(drop=True), train.iloc[held_idx]
        for name, configs in models.items():
            chosen, candidates = tune(fit, features, name, configs, original, added)
            inner_rows.extend({"outer_fold": fold, "model": name, **row} for row in candidates)
            configs_rows.append({"outer_fold": fold, "model": name,
                                 "config": json.dumps(chosen, sort_keys=True)})
            pred = predict(name, chosen, fit, held, features, original, added)
            outer_predictions.append(rows_for(held, pred, name, fold, "outer_10model"))
            print(f"screen fold {fold}: {name}, RMSE {score(held.Con, pred)['rmse_uM']:.3f}",
                  flush=True)

    outer = pd.concat(outer_predictions, ignore_index=True)
    assert len(outer) == 10 * len(train)
    outer.to_csv(out / "ten_models_outer_predictions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(inner_rows).to_csv(out / "ten_models_inner_tuning.csv", index=False,
                                    encoding="utf-8-sig")
    pd.DataFrame(configs_rows).to_csv(out / "ten_models_selected_configs.csv", index=False,
                                      encoding="utf-8-sig")
    summary = summarise(outer, ["model"])
    summary.to_csv(out / "ten_models_band_summary.csv", index=False, encoding="utf-8-sig")
    summarise(outer, ["outer_fold", "model"]).to_csv(out / "ten_models_fold_summary.csv",
                                                   index=False, encoding="utf-8-sig")
    overall = summary[summary.band.eq("overall")].sort_values("rmse_uM")
    print("Full-range RMSE rank:", overall[["model", "rmse_uM", "mae_uM"]].to_string(index=False),
          flush=True)

    dev_rows = []
    for name in ("ExtraTrees", "KNN"):
        chosen, _ = tune(train, features, name, models[name], original, added)
        pred = predict(name, chosen, train, dev, features, original, added)
        dev_rows.append(rows_for(dev, pred, name, 0, "reused_development"))
    dev_frame = pd.concat(dev_rows, ignore_index=True)
    dev_frame.to_csv(out / "reused_dev_predictions.csv", index=False, encoding="utf-8-sig")
    summarise(dev_frame, ["model"]).to_csv(out / "reused_dev_band_summary.csv", index=False,
                                              encoding="utf-8-sig")

    if include_ablation:
        run_ablation(train, features, models["ExtraTrees"], original, added, out)
    (out / "metadata.json").write_text(json.dumps({
        "status": "exploratory; photograph groups are provisional, not proven independent batches",
        "ablation_included": include_ablation,
        "selection_objective": "pooled inner photo-group RMSE across all 36 levels, same for all models",
        "model_selection_note": "outer scores are also used to choose an algorithm; not independent final validation",
        "k_ranking": "ExtraTrees native impurity importance, fitted within each training fold only",
        "k_selection": "inner grouped RMSE jointly selects k and min_samples_leaf; outer fold evaluates",
        "n_train_photos": 30, "n_reused_dev_photos": 10,
        "n_engineering_test_photos_loaded": 0,
        "band_cutoffs_uM": BAND_CUTS,
        "source_sha256": {"data": digest(source), "splits": digest(split),
                          "model_script": digest(model_path)},
        "versions": {"python": sys.version, "numpy": np.__version__,
                     "pandas": pd.__version__, "sklearn": sklearn.__version__},
    }, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--include-ablation", action="store_true",
                        help="Also run top-k ablation; normally use the separate canonical entry")
    args = parser.parse_args()
    main(args.project.resolve(), args.output.resolve(), args.include_ablation)
