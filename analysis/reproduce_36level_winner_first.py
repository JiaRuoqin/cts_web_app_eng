"""Water 36-level, winner-first exploratory reproduction.

All displayed selection is based on training photographs only. The historical
experiment_id is currently a photograph ID; this run is not publication evidence.
The 10-photo validation set is read only after model/k selection, and the
5-photo engineering holdout is never loaded into a fitted/evaluated array.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "reports" / "model_reproduction" / "water36_winner_first"
SEED = 20261104
N_OUTER = 3
N_INNER = 3
HISTORICAL_FIVE = ("R", "R/G", "R/B", "A", "C")


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save(frame: pd.DataFrame, name: str) -> None:
    frame.to_csv(OUT / name, index=False, encoding="utf-8-sig")


def metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    return {"rmse_uM": float(np.sqrt(mean_squared_error(y, pred))),
            "mae_uM": float(mean_absolute_error(y, pred)),
            "r2": float(r2_score(y, pred)),
            "sse": float(np.square(y - pred).sum()), "n": int(len(y))}


def candidates() -> dict[str, list[dict]]:
    return {
        "Linear": [{}],
        "Ridge": [{"alpha": 1.0}, {"alpha": 100.0}],
        "Lasso": [{"alpha": 0.01}, {"alpha": 1.0}],
        "RF": [{"min_samples_leaf": 1}, {"min_samples_leaf": 3}],
        "ExtraTrees": [{"min_samples_leaf": 1}, {"min_samples_leaf": 3}],
        "GBDT": [{"max_depth": 2}, {"max_depth": 3}],
        "KNN": [{"n_neighbors": 3}, {"n_neighbors": 7}],
    }


def make_model(name: str, cfg: dict):
    if name == "Linear":
        return make_pipeline(StandardScaler(), LinearRegression())
    if name == "Ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=cfg["alpha"]))
    if name == "Lasso":
        return make_pipeline(StandardScaler(), Lasso(alpha=cfg["alpha"], max_iter=100000,
                                                    random_state=SEED))
    if name == "RF":
        return RandomForestRegressor(n_estimators=120, min_samples_leaf=cfg["min_samples_leaf"],
                                     random_state=SEED, n_jobs=1)
    if name == "ExtraTrees":
        return ExtraTreesRegressor(n_estimators=120, min_samples_leaf=cfg["min_samples_leaf"],
                                   random_state=SEED, n_jobs=1)
    if name == "GBDT":
        return GradientBoostingRegressor(n_estimators=180, learning_rate=0.05,
                                         max_depth=cfg["max_depth"], random_state=SEED)
    if name == "KNN":
        return make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=cfg["n_neighbors"],
                                                                   weights="distance"))
    raise KeyError(name)


def load():
    sys.path.insert(0, str(PROJECT / "src"))
    from cts_plate_ml.dataset import FEATURES, load_full_table, load_split_assignments

    source = PROJECT / "data/processed/water_36level_16features.csv"
    split = PROJECT / "data/manifests/split_assignments.csv"
    frame = load_full_table(source, "water")
    manifest = load_split_assignments(split)
    frame = frame.merge(manifest, on=["matrix", "experiment_id"], validate="many_to_one")
    counts = frame.split.value_counts().to_dict()
    if counts != {"train": 1080, "val": 360, "test": 180}:
        raise ValueError(f"Unexpected split counts: {counts}")
    train = frame.loc[frame.split.eq("train")].reset_index(drop=True)
    val = frame.loc[frame.split.eq("val")].reset_index(drop=True)
    if train.experiment_id.nunique() != 30 or val.experiment_id.nunique() != 10:
        raise ValueError("Unexpected number of training/development photographs")
    return train, val, list(FEATURES), source, split


def folds_for(frame: pd.DataFrame, n: int):
    return list(GroupKFold(n_splits=n).split(frame, frame.Con.astype(float), frame.experiment_id))


def evaluate_configs(frame: pd.DataFrame, features: list[str], name: str,
                     inner_folds: list, cfgs: list[dict], rank_by_fold: Optional[dict] = None,
                     k: Optional[int] = None) -> tuple[dict, list[dict]]:
    y = frame.Con.astype(float).to_numpy()
    rows = []
    for cfg_index, cfg in enumerate(cfgs):
        sse, total = 0.0, 0
        for fold, (tr, te) in enumerate(inner_folds, 1):
            if rank_by_fold is None:
                cols = features
            else:
                selected = set(rank_by_fold[fold][:k])
                cols = [f for f in features if f in selected]
            fitted = make_model(name, cfg).fit(frame.iloc[tr][cols], y[tr])
            pred = fitted.predict(frame.iloc[te][cols])
            sse += float(np.square(y[te] - pred).sum())
            total += len(te)
        rows.append({"config_index": cfg_index, "config": json.dumps(cfg, sort_keys=True),
                     "inner_rmse_uM": float(np.sqrt(sse / total)), "sse": sse, "n": total})
    best = min(rows, key=lambda row: (row["inner_rmse_uM"], row["config_index"]))
    return cfgs[best["config_index"]], rows


def crossfit_permutation_rank(frame: pd.DataFrame, features: list[str], name: str,
                              cfg: dict, n_folds: int, seed_offset: int = 0):
    y = frame.Con.astype(float).to_numpy()
    raw = []
    for fold, (tr, te) in enumerate(folds_for(frame, n_folds), 1):
        fitted = make_model(name, cfg).fit(frame.iloc[tr][features], y[tr])
        perm = permutation_importance(fitted, frame.iloc[te][features], y[te],
                                      scoring="neg_root_mean_squared_error", n_repeats=2,
                                      random_state=SEED + seed_offset + fold, n_jobs=1)
        raw.extend({"rank_fold": fold, "feature": f, "delta_rmse_uM": float(v),
                    "n_photos": int(frame.iloc[te].experiment_id.nunique())}
                   for f, v in zip(features, perm.importances_mean))
    table = pd.DataFrame(raw)
    means = table.groupby("feature").delta_rmse_uM.mean()
    order = sorted(features, key=lambda f: (-means[f], features.index(f)))
    return order, table


def inner_rankings(frame: pd.DataFrame, features: list[str], name: str,
                   rank_cfg: dict, inner_folds: list, offset: int):
    ranks = {}
    for fold, (tr, _) in enumerate(inner_folds, 1):
        subtrain = frame.iloc[tr].reset_index(drop=True)
        ranks[fold], _ = crossfit_permutation_rank(subtrain, features, name, rank_cfg,
                                                   n_folds=2, seed_offset=offset + fold * 10)
    return ranks


def predictions_table(frame: pd.DataFrame, indices: np.ndarray, pred: np.ndarray,
                      model: str, fold: int, k: int, stage: str):
    subset = frame.iloc[indices]
    return pd.DataFrame({"stage": stage, "model": model, "fold": fold, "k": k,
                         "experiment_id": subset.experiment_id.to_numpy(),
                         "well_order": subset.well_order.to_numpy(),
                         "true_uM": subset.Con.astype(float).to_numpy(), "pred_uM": pred,
                         "error_uM": pred - subset.Con.astype(float).to_numpy()})


def explain_full_model(name: str, fitted, train: pd.DataFrame, features: list[str]):
    import shap
    if name in {"RF", "ExtraTrees", "GBDT"}:
        explained = train.copy()
        values = np.asarray(shap.TreeExplainer(fitted, feature_perturbation="tree_path_dependent")
                            .shap_values(explained[features]))
        method = "TreeExplainer(tree_path_dependent); all 30 train photos"
    else:
        # Balanced deterministic subset. Model-agnostic SHAP is costly and is
        # explicitly marked approximate; it is never used for choosing k.
        photo_ids = sorted(train.experiment_id.unique())[::5][:6]
        explained = train.loc[train.experiment_id.isin(photo_ids)].copy()
        background = train.groupby("Con", sort=False).head(1)[features].head(36)
        explainer = shap.Explainer(lambda x: fitted.predict(pd.DataFrame(x, columns=features)),
                                  background, algorithm="permutation")
        values = np.asarray(explainer(explained[features], max_evals=2 * len(features) + 1).values)
        method = "PermutationExplainer; 6 photos / 216 wells; 36-row balanced background; approximate"
    if values.shape != (len(explained), len(features)):
        raise ValueError(f"Unexpected SHAP shape: {values.shape}")
    wide = pd.DataFrame(values, columns=features)
    wide.insert(0, "experiment_id", explained.experiment_id.to_numpy())
    wide.insert(1, "well_order", explained.well_order.to_numpy())
    wide.insert(2, "Con", explained.Con.to_numpy())
    summary = pd.DataFrame({"feature": features, "mean_abs_shap_uM": np.abs(values).mean(axis=0)})
    summary = summary.sort_values("mean_abs_shap_uM", ascending=False, kind="stable")
    save(wide, "winner_shap16_values_wide.csv")
    save(summary, "winner_shap16_rank.csv")
    return method


def main():
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f"Run directory is not empty: {OUT}. Choose a new --run-dir.")
    OUT.mkdir(parents=True, exist_ok=True)
    train, val, features, source, split = load()
    cfgs = candidates()
    outer_folds = folds_for(train, N_OUTER)
    outer_records, screen_predictions, tuning_records = [], [], []
    per_outer = {}
    print("full16 tuned screen", flush=True)
    for outer_fold, (tr, te) in enumerate(outer_folds, 1):
        train_fold = train.iloc[tr].reset_index(drop=True)
        y = train.Con.astype(float).to_numpy()
        inner_folds = folds_for(train_fold, N_INNER)
        inner_winners = {}
        for name, grid in cfgs.items():
            best_cfg, rows = evaluate_configs(train_fold, features, name, inner_folds, grid)
            best_inner = min(row["inner_rmse_uM"] for row in rows)
            inner_winners[name] = (best_inner, best_cfg)
            for row in rows:
                tuning_records.append({"outer_fold": outer_fold, "model": name, **row})
            fitted = make_model(name, best_cfg).fit(train.iloc[tr][features], y[tr])
            pred = fitted.predict(train.iloc[te][features])
            outer_records.append({"outer_fold": outer_fold, "model": name,
                                  "config": json.dumps(best_cfg, sort_keys=True),
                                  "inner_rmse_uM": best_inner, **metrics(y[te], pred)})
            screen_predictions.append(predictions_table(train, te, pred, name, outer_fold,
                                                         len(features), "full16_screen"))
            print(f"  fold {outer_fold} {name}: {np.sqrt(np.square(y[te]-pred).mean()):.3f}", flush=True)
        per_outer[outer_fold] = inner_winners
    save(pd.DataFrame(tuning_records), "full16_inner_search.csv")
    save(pd.DataFrame(outer_records), "full16_outer_folds.csv")
    save(pd.concat(screen_predictions, ignore_index=True), "full16_outer_predictions.csv")
    screen = pd.DataFrame(outer_records).groupby("model").agg(sse=("sse", "sum"), n=("n", "sum"),
                                                               mean_fold_rmse=("rmse_uM", "mean")).reset_index()
    screen["outer_rmse_uM"] = np.sqrt(screen.sse / screen.n)
    screen = screen.sort_values("outer_rmse_uM", kind="stable")
    save(screen, "full16_screen_summary.csv")
    winner = str(screen.iloc[0].model)
    print(f"full16 provisional winner: {winner}", flush=True)

    # All feature rankings below are recomputed without using the outer held-out groups.
    print("winner-only nested top-k", flush=True)
    curve_records, curve_predictions, pipeline_records, pipeline_predictions = [], [], [], []
    fold_selection = {}
    for outer_fold, (tr, te) in enumerate(outer_folds, 1):
        fit_frame = train.iloc[tr].reset_index(drop=True)
        inner_folds = folds_for(fit_frame, N_INNER)
        y = train.Con.astype(float).to_numpy()

        # Evaluate the globally selected algorithm conditionally. Its identity
        # came from all outer folds, so these scores are not the full-procedure estimate.
        cfg_for_rank = per_outer[outer_fold][winner][1]
        ranks = inner_rankings(fit_frame, features, winner, cfg_for_rank, inner_folds,
                               offset=outer_fold * 100)
        outer_order, _ = crossfit_permutation_rank(fit_frame, features, winner, cfg_for_rank,
                                                  n_folds=N_INNER, seed_offset=outer_fold * 1000)
        inner_for_k = []
        for k in range(1, len(features) + 1):
            best_cfg, rows = evaluate_configs(fit_frame, features, winner, inner_folds, cfgs[winner],
                                              rank_by_fold=ranks, k=k)
            best_inner_rmse = min(row["inner_rmse_uM"] for row in rows)
            inner_for_k.append((k, best_inner_rmse, best_cfg))
            selected = set(outer_order[:k])
            cols = [f for f in features if f in selected]
            fitted = make_model(winner, best_cfg).fit(train.iloc[tr][cols], y[tr])
            pred = fitted.predict(train.iloc[te][cols])
            curve_records.append({"outer_fold": outer_fold, "model": winner, "k": k,
                                  "features": "|".join(cols),
                                  "inner_rmse_uM": best_inner_rmse,
                                  "config": json.dumps(best_cfg, sort_keys=True),
                                  **metrics(y[te], pred)})
            curve_predictions.append(predictions_table(train, te, pred, winner, outer_fold,
                                                        k, "conditional_topk"))
        fold_selection[outer_fold] = min(inner_for_k, key=lambda row: (row[1], row[0]))

        # The full procedure chooses the algorithm from this fold's training
        # groups only, then chooses k using its inner folds only.
        selected_model = min(per_outer[outer_fold],
                             key=lambda name: (per_outer[outer_fold][name][0], list(cfgs).index(name)))
        if selected_model == winner:
            choice_k, choice_inner_rmse, choice_cfg = fold_selection[outer_fold]
            pipeline_order = outer_order
        else:
            rank_cfg = per_outer[outer_fold][selected_model][1]
            other_ranks = inner_rankings(fit_frame, features, selected_model, rank_cfg,
                                         inner_folds, offset=outer_fold * 100 + 500)
            other_inner = []
            for k in range(1, len(features) + 1):
                best_cfg, rows = evaluate_configs(fit_frame, features, selected_model,
                                                  inner_folds, cfgs[selected_model],
                                                  rank_by_fold=other_ranks, k=k)
                other_inner.append((k, min(r["inner_rmse_uM"] for r in rows), best_cfg))
            choice_k, choice_inner_rmse, choice_cfg = min(other_inner, key=lambda row: (row[1], row[0]))
            pipeline_order, _ = crossfit_permutation_rank(fit_frame, features, selected_model,
                                                          rank_cfg, n_folds=N_INNER,
                                                          seed_offset=outer_fold * 1000 + 500)
        selected = set(pipeline_order[:choice_k])
        cols = [f for f in features if f in selected]
        fitted = make_model(selected_model, choice_cfg).fit(train.iloc[tr][cols], y[tr])
        pred = fitted.predict(train.iloc[te][cols])
        pipeline_records.append({"outer_fold": outer_fold, "model": selected_model,
                                 "k": choice_k, "features": "|".join(cols),
                                 "inner_rmse_uM": choice_inner_rmse,
                                 "config": json.dumps(choice_cfg, sort_keys=True),
                                 **metrics(y[te], pred)})
        pipeline_predictions.append(predictions_table(train, te, pred, selected_model, outer_fold,
                                                      choice_k, "complete_pipeline"))
        print(f"  fold {outer_fold}: inner chose {selected_model}/{choice_k}", flush=True)

    curve_frame = pd.DataFrame(curve_records)
    save(curve_frame, "winner_topk_outer_folds.csv")
    save(pd.concat(curve_predictions, ignore_index=True), "winner_topk_outer_predictions.csv")
    curve = curve_frame.groupby("k").agg(sse=("sse", "sum"), n=("n", "sum"),
                                          mean_fold_rmse=("rmse_uM", "mean")).reset_index()
    curve["outer_rmse_uM"] = np.sqrt(curve.sse / curve.n)
    save(curve, "winner_topk_curve.csv")
    chosen_k = int(curve.sort_values(["outer_rmse_uM", "k"]).iloc[0].k)
    save(pd.DataFrame(pipeline_records), "complete_pipeline_outer_folds.csv")
    pipeline_frame = pd.concat(pipeline_predictions, ignore_index=True)
    save(pipeline_frame, "complete_pipeline_outer_predictions.csv")
    pipeline_score = metrics(pipeline_frame.true_uM.to_numpy(), pipeline_frame.pred_uM.to_numpy())

    # Final development fit, still only training photos. The validation photos
    # are evaluated once for the preselected winner/selected-k alternatives.
    full_inner = folds_for(train, N_INNER)
    full_cfg, full_search = evaluate_configs(train, features, winner, full_inner, cfgs[winner])
    save(pd.DataFrame(full_search), "winner_full16_fulltrain_search.csv")
    rank_order, importance_folds = crossfit_permutation_rank(train, features, winner,
                                                             full_cfg, n_folds=5,
                                                             seed_offset=9000)
    save(importance_folds, "winner_importance_folds.csv")
    importance = importance_folds.groupby("feature").delta_rmse_uM.agg(["mean", "std"]).reset_index()
    importance.columns = ["feature", "mean_delta_rmse_uM", "sd_delta_rmse_uM"]
    importance["rank"] = importance.feature.map({f: i + 1 for i, f in enumerate(rank_order)})
    save(importance.sort_values("rank"), "winner_importance16.csv")
    fitted_full = make_model(winner, full_cfg).fit(train[features], train.Con.astype(float))
    shap_method = explain_full_model(winner, fitted_full, train, features)
    selected_set = set(rank_order[:chosen_k])
    selected_cols = [f for f in features if f in selected_set]
    # Retune the selected-k model without using validation. Each inner fold's
    # ranking is calculated solely within its own training groups.
    ranks = inner_rankings(train, features, winner, full_cfg, full_inner, offset=9900)
    compact_cfg, compact_search = evaluate_configs(train, features, winner, full_inner,
                                                   cfgs[winner], rank_by_fold=ranks, k=chosen_k)
    save(pd.DataFrame(compact_search), "winner_selectedk_fulltrain_search.csv")
    fitted_compact = make_model(winner, compact_cfg).fit(train[selected_cols], train.Con.astype(float))
    val_y = val.Con.astype(float).to_numpy()
    validation = [predictions_table(val, np.arange(len(val)), fitted_full.predict(val[features]),
                                    winner, 0, len(features), "development_full16"),
                  predictions_table(val, np.arange(len(val)), fitted_compact.predict(val[selected_cols]),
                                    winner, 0, chosen_k, "development_selectedk")]
    save(pd.concat(validation, ignore_index=True), "development_validation_predictions.csv")
    validation_summary = []
    for part in validation:
        validation_summary.append({"stage": part.stage.iloc[0], "model": winner,
                                   "k": int(part.k.iloc[0]),
                                   **metrics(val_y, part.pred_uM.to_numpy())})
    save(pd.DataFrame(validation_summary), "development_validation_summary.csv")

    metadata = {
        "status": "exploratory; photograph groups provisional; fixed candidate grid",
        "date": "2026-11-04", "source_sha256": file_hash(source),
        "split_sha256": file_hash(split), "script_sha256": file_hash(Path(__file__)),
        "seed": SEED, "outer_group_folds": N_OUTER, "inner_group_folds": N_INNER,
        "candidate_grids": cfgs, "screen_winner_16_features": winner,
        "winner_full16_config": full_cfg, "winner_full16_importance_order": rank_order,
        "winner_topk_min_outer_rmse": chosen_k, "selected_features": selected_cols,
        "selectedk_config": compact_cfg,
        "complete_pipeline_outer_metrics": pipeline_score,
        "shap_method": shap_method,
        "warning": "The conditional top-k curve conditions on a model chosen from all outer folds; "
                   "use complete_pipeline_outer_predictions for the full-procedure development estimate. "
                   "The 5 engineering photos have been viewed before and are not a final blinded test.",
        "versions": {"python": sys.version, "numpy": np.__version__, "pandas": pd.__version__,
                     "sklearn": sklearn.__version__, "shap": __import__("shap").__version__},
    }
    (OUT / "run_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2),
                                            encoding="utf-8")
    print(f"done: {winner}, k={chosen_k}, pipeline RMSE={pipeline_score['rmse_uM']:.3f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    PROJECT = args.project_root.resolve()
    OUT = args.run_dir.resolve()
    main()
