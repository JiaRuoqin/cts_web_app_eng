"""Exploratory water-36 full-feature model screen prioritising low and middle levels.

Only 30 training photographs are used. Photograph IDs are provisional groups,
not confirmed independent preparation batches. Existing validation/test photos
are not opened here. This is model development, not analytical validation.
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
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupKFold

LOW_MAX = 41.09
MID_MAX = 189.19
LOWEST_NONZERO = 1.41
LOWEST_TOLERANCE = LOWEST_NONZERO * 0.20


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def band(y: np.ndarray) -> np.ndarray:
    return np.where(y <= LOW_MAX, "low", np.where(y <= MID_MAX, "middle", "high"))


def reference_tolerance(y: np.ndarray) -> np.ndarray:
    # Development loss only. This is NOT a validated per-sample acceptance rule.
    return np.where(y <= LOWEST_NONZERO + 1e-9, LOWEST_TOLERANCE, 0.15 * y)


def primary_loss(y: np.ndarray, pred: np.ndarray) -> tuple[float, float, float]:
    labels = band(y)
    ratio = np.abs(pred - y) / reference_tolerance(y)
    low = float(ratio[labels == "low"].mean())
    middle = float(ratio[labels == "middle"].mean())
    return (low + middle) / 2, low, middle


def metrics(y: np.ndarray, pred: np.ndarray, name: str) -> dict:
    error = pred - y
    ae = np.abs(error)
    positive = y > 0
    return {
        "band": name,
        "n_wells": len(y),
        "rmse_uM": float(np.sqrt(mean_squared_error(y, pred))),
        "mae_uM": float(mean_absolute_error(y, pred)),
        "bias_uM": float(error.mean()),
        "p90_abs_uM": float(np.quantile(ae, 0.90)),
        "p95_abs_uM": float(np.quantile(ae, 0.95)),
        "max_abs_uM": float(ae.max()),
        "mean_ape_pct": float(np.mean(ae[positive] / y[positive]) * 100) if positive.any() else np.nan,
        "p90_ape_pct": float(np.quantile(ae[positive] / y[positive], 0.9) * 100) if positive.any() else np.nan,
        "fraction_within_development_tolerance": float(np.mean(ae <= reference_tolerance(y))),
    }


def main(project: Path, out: Path) -> None:
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Output is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    source = project / "data/processed/water_36level_16features.csv"
    split = project / "data/manifests/split_assignments.csv"
    model_script = project / "analysis/reproduce_36level_winner_first.py"
    sys.path.insert(0, str(project / "src"))
    from cts_plate_ml.dataset import FEATURES, load_full_table, load_split_assignments

    spec = importlib.util.spec_from_file_location("winner_first_models", model_script)
    model_module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(model_module)
    df = load_full_table(source, "water")
    df = df.merge(load_split_assignments(split), on=["matrix", "experiment_id"], validate="many_to_one")
    train = df[df.split == "train"].reset_index(drop=True)
    assert len(train) == 1080 and train.experiment_id.nunique() == 30
    assert train.groupby("experiment_id").size().eq(36).all()
    levels = sorted(train.Con.astype(float).unique())
    assert len(levels) == 36
    assert [sum(np.array(levels) <= LOW_MAX), sum((np.array(levels) > LOW_MAX) & (np.array(levels) <= MID_MAX)), sum(np.array(levels) > MID_MAX)] == [12, 12, 12]
    assert len(FEATURES) == 16
    X = train[list(FEATURES)]
    y = train.Con.to_numpy(dtype=float)
    groups = train.experiment_id.to_numpy()
    grids = model_module.candidates()
    outer = list(GroupKFold(n_splits=3).split(X, y, groups))
    tuning, predictions, selections = [], [], []
    for fold_no, (outer_tr, outer_te) in enumerate(outer, start=1):
        inner_frame = train.iloc[outer_tr].reset_index(drop=True)
        inner_X = inner_frame[list(FEATURES)]
        inner_y = inner_frame.Con.to_numpy(dtype=float)
        inner_groups = inner_frame.experiment_id.to_numpy()
        inner = list(GroupKFold(n_splits=3).split(inner_X, inner_y, inner_groups))
        for model_name, configs in grids.items():
            config_scores = []
            for config_id, config in enumerate(configs):
                inner_pred = np.full(len(inner_y), np.nan)
                for itr, ite in inner:
                    fitted = model_module.make_model(model_name, config).fit(inner_X.iloc[itr], inner_y[itr])
                    inner_pred[ite] = fitted.predict(inner_X.iloc[ite])
                assert np.isfinite(inner_pred).all()
                score, low_loss, mid_loss = primary_loss(inner_y, inner_pred)
                config_scores.append((score, config_id, config))
                tuning.append({"outer_fold": fold_no, "model": model_name, "config_id": config_id,
                               "config": json.dumps(config, sort_keys=True), "inner_primary_loss": score,
                               "inner_low_loss": low_loss, "inner_middle_loss": mid_loss})
            score, config_id, config = min(config_scores)
            fitted = model_module.make_model(model_name, config).fit(X.iloc[outer_tr], y[outer_tr])
            pred = fitted.predict(X.iloc[outer_te])
            select = {"outer_fold": fold_no, "model": model_name, "config_id": config_id,
                      "config": json.dumps(config, sort_keys=True), "inner_primary_loss": score}
            selections.append(select)
            part = train.iloc[outer_te]
            predictions.append(pd.DataFrame({"outer_fold": fold_no, "model": model_name,
                                             "experiment_id": part.experiment_id.to_numpy(),
                                             "well_order": part.well_order.to_numpy(),
                                             "true_uM": y[outer_te], "pred_uM": pred,
                                             "error_uM": pred - y[outer_te], "band": band(y[outer_te])}))
            print(f"fold={fold_no} model={model_name} inner_loss={score:.3f}", flush=True)
    pred_frame = pd.concat(predictions, ignore_index=True)
    expected = len(train) * len(grids)
    assert len(pred_frame) == expected
    assert pred_frame.groupby(["model", "experiment_id"]).size().eq(36).all()
    pd.DataFrame(tuning).to_csv(out / "inner_tuning.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(selections).to_csv(out / "selected_configs.csv", index=False, encoding="utf-8-sig")
    pred_frame.to_csv(out / "outer_predictions.csv", index=False, encoding="utf-8-sig")
    summary, per_level = [], []
    for model_name, model_pred in pred_frame.groupby("model", sort=False):
        score, low_loss, mid_loss = primary_loss(model_pred.true_uM.to_numpy(), model_pred.pred_uM.to_numpy())
        for name, part in [("overall", model_pred), *list(model_pred.groupby("band", sort=False))]:
            row = metrics(part.true_uM.to_numpy(), part.pred_uM.to_numpy(), name)
            row.update({"model": model_name, "n_photos": part.experiment_id.nunique(),
                        "primary_low_middle_loss": score, "low_loss": low_loss, "middle_loss": mid_loss})
            summary.append(row)
        for level, part in model_pred.groupby("true_uM", sort=True):
            row = metrics(part.true_uM.to_numpy(), part.pred_uM.to_numpy(), str(level))
            row.update({"model": model_name, "true_uM": level, "n_photos": part.experiment_id.nunique(),
                        "mean_pred_uM": part.pred_uM.mean(),
                        "bias_pct": (part.pred_uM.mean() - level) / level * 100 if level else np.nan,
                        "provisional_photo_cv_pct": part.pred_uM.std(ddof=1) / part.pred_uM.mean() * 100 if level and part.pred_uM.mean() else np.nan})
            per_level.append(row)
    summary = pd.DataFrame(summary).sort_values(["band", "primary_low_middle_loss", "model"])
    summary.to_csv(out / "band_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(per_level).to_csv(out / "per_level_summary.csv", index=False, encoding="utf-8-sig")
    (out / "metadata.json").write_text(json.dumps({
        "status": "exploratory; not independent experiment validation",
        "data_sha256": sha256(source), "split_sha256": sha256(split), "model_script_sha256": sha256(model_script),
        "levels_per_band": [12, 12, 12], "n_training_photos": 30,
        "outer_group_folds": 3, "inner_group_folds": 3,
        "primary_selection_loss": "mean of low and middle band mean(|pred-true|/reference_tolerance)",
        "reference_tolerance": "0 or 1.41 uM: 0.282 uM; otherwise 15% of nominal; development loss only",
        "high_concentration": "reported separately; not part of tuning loss",
        "zero_concentration": "loss denominator only, not a validated blank acceptance threshold",
        "no_validation_or_test_rows_used_for_fitting_or_scoring": True,
        "versions": {"python": sys.version, "pandas": pd.__version__, "numpy": np.__version__, "sklearn": sklearn.__version__},
    }, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    main(args.project_root.resolve(), args.run_dir.resolve())
