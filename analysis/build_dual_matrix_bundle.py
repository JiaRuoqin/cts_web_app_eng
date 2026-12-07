"""Build provisional, separately fitted water/serum regression bundles.

Only the 30 designated training photographs per matrix are used. Photograph
groups are provisional until the experiment log establishes independence.
The ten development and five engineering photographs are not scored here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from cts_plate_ml.dataset import FEATURES, load_full_table, load_split_assignments  # noqa: E402

SEED = 20261104
CONFIGS = {
    "ExtraTrees": ({"min_samples_leaf": 1}, {"min_samples_leaf": 3}),
}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def make_model(name: str, config: dict):
    if name == "ExtraTrees":
        return ExtraTreesRegressor(
            n_estimators=120, min_samples_leaf=config["min_samples_leaf"],
            random_state=SEED, n_jobs=1,
        )
    raise ValueError(name)


def grouped_folds(frame: pd.DataFrame):
    return GroupKFold(n_splits=3).split(frame, frame.Con, frame.experiment_id)


def select_config(frame: pd.DataFrame, name: str) -> tuple[dict, list[dict]]:
    x = frame.loc[:, FEATURES]
    y = frame.Con.astype(float).to_numpy()
    rows = []
    for index, config in enumerate(CONFIGS[name]):
        prediction = np.full(len(frame), np.nan)
        for fit_idx, held_idx in grouped_folds(frame):
            model = make_model(name, config).fit(x.iloc[fit_idx], y[fit_idx])
            prediction[held_idx] = model.predict(x.iloc[held_idx])
        if not np.isfinite(prediction).all():
            raise ValueError("Incomplete grouped inner predictions")
        rows.append({"index": index, "config": config,
                     "inner_rmse_uM": float(np.sqrt(mean_squared_error(y, prediction)))})
    best = min(rows, key=lambda row: (row["inner_rmse_uM"], row["index"]))
    return best["config"], rows


def evaluate(frame: pd.DataFrame, matrix: str, name: str) -> tuple[pd.DataFrame, list[dict]]:
    x = frame.loc[:, FEATURES]
    y = frame.Con.astype(float).to_numpy()
    predictions = []
    selections = []
    for outer_fold, (fit_idx, held_idx) in enumerate(grouped_folds(frame), start=1):
        fit = frame.iloc[fit_idx].reset_index(drop=True)
        config, inner_scores = select_config(fit, name)
        model = make_model(name, config).fit(fit.loc[:, FEATURES], fit.Con.astype(float))
        pred = model.predict(x.iloc[held_idx])
        held = frame.iloc[held_idx]
        predictions.append(pd.DataFrame({
            "matrix": matrix, "model": name, "outer_fold": outer_fold,
            "experiment_id": held.experiment_id.to_numpy(),
            "well_order": held.well_order.to_numpy(int),
            "true_uM": y[held_idx], "pred_uM": pred,
        }))
        selections.append({"matrix": matrix, "model": name, "outer_fold": outer_fold,
                           "selected_config": config, "inner_scores": inner_scores})
    oof = pd.concat(predictions, ignore_index=True)
    if len(oof) != 1080 or oof.duplicated(["experiment_id", "well_order"]).any():
        raise ValueError("Each of 30 training photographs must have 36 held-group predictions")
    return oof, selections


def metrics(part: pd.DataFrame) -> dict:
    y = part.true_uM.to_numpy(float)
    pred = part.pred_uM.to_numpy(float)
    return {"n_wells": len(part), "n_photos": part.experiment_id.nunique(),
            "rmse_uM": float(np.sqrt(mean_squared_error(y, pred))),
            "mae_uM": float(mean_absolute_error(y, pred)),
            "r2": float(r2_score(y, pred))}


def summarize(oof: pd.DataFrame) -> list[dict]:
    y = oof.true_uM
    bands = {"overall": oof, "low": oof.loc[y.le(41.09)],
             "middle": oof.loc[y.gt(41.09) & y.le(189.19)],
             "high": oof.loc[y.gt(189.19)]}
    return [{"matrix": oof.matrix.iloc[0], "model": oof.model.iloc[0],
             "band": band, **metrics(part)} for band, part in bands.items()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    out.mkdir(parents=True)
    manifest_path = PROJECT / "data/manifests/split_assignments.csv"
    manifest = load_split_assignments(manifest_path)
    all_oof, all_selections, all_summary = [], [], []
    registry = {"status": "provisional_engineering_only", "schema": "audit-v1-16",
                "target_unit": "uM", "features": list(FEATURES), "models": {}}
    sources = {}
    for matrix in ("water", "serum"):
        source = PROJECT / "data/processed" / f"{matrix}_36level_16features.csv"
        full = load_full_table(source, matrix)
        joined = full.merge(manifest, on=["matrix", "experiment_id"], validate="many_to_one")
        train = joined.loc[joined.split.eq("train")].reset_index(drop=True)
        if len(train) != 1080 or train.experiment_id.nunique() != 30:
            raise ValueError(f"Wrong training subset for {matrix}")
        sources[matrix] = digest(source)
        for name in ("ExtraTrees",):
            oof, selections = evaluate(train, matrix, name)
            all_oof.append(oof)
            all_selections.extend(selections)
            all_summary.extend(summarize(oof))
            print(matrix, name, "outer grouped RMSE", summarize(oof)[0]["rmse_uM"], flush=True)
        config, full_inner = select_config(train, "ExtraTrees")
        fitted = make_model("ExtraTrees", config).fit(
            train.loc[:, FEATURES], train.Con.astype(float).to_numpy())
        filename = f"{matrix}_extratrees_full16.joblib"
        joblib.dump({"matrix": matrix, "features": list(FEATURES),
                     "schema": "audit-v1-16", "estimator": fitted}, out / filename)
        registry["models"][matrix] = {
            "file": filename, "sha256": digest(out / filename),
            "algorithm": "ExtraTreesRegressor", "config": config,
            "training_photos": 30, "training_wells": 1080,
            "full_training_inner_scores": full_inner,
        }
    pd.concat(all_oof, ignore_index=True).to_csv(
        out / "grouped_outer_predictions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(all_summary).to_csv(
        out / "grouped_band_summary.csv", index=False, encoding="utf-8-sig")
    (out / "inner_selection.json").write_text(
        json.dumps(all_selections, indent=2, ensure_ascii=False), encoding="utf-8")
    registry.update({"source_sha256": sources, "split_sha256": digest(manifest_path),
                     "script_sha256": digest(Path(__file__)),
                     "python": sys.version.split()[0], "sklearn": sklearn.__version__,
                     "numpy": np.__version__, "pandas": pd.__version__,
                     "evaluation": "three outer GroupKFold; three inner GroupKFold on 30 provisional photo groups",
                     "limitations": ["Photo IDs not yet confirmed as independent experiments",
                                     "Manual ROI/well review incomplete",
                                     "10 development and 5 engineering photos not scored in this run",
                                     "Do not cite grouped scores as blind test performance"]})
    (out / "registry.json").write_text(
        json.dumps(registry, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved provisional bundles: {out}", flush=True)


if __name__ == "__main__":
    main()
