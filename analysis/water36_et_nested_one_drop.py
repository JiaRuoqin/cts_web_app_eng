"""Select full16 versus any one-feature deletion inside each outer training fold."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

import water36_rmse_extratrees_round as analysis


def main(project: Path, output: Path) -> None:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)
    original = analysis.module_at("water36_original_models", project /
                                  "analysis/reproduce_36level_winner_first.py")
    added = analysis.module_at("water36_added_models", Path(__file__).with_name(
        "water36_ten_model_extension.py"))
    sys.path.insert(0, str(project / "src"))
    from cts_plate_ml.dataset import FEATURES, load_full_table, load_split_assignments
    data = load_full_table(project / "data/processed/water_36level_16features.csv", "water")
    data = data.merge(load_split_assignments(project / "data/manifests/split_assignments.csv"),
                      on=["matrix", "experiment_id"], validate="many_to_one")
    train = data[data.split.eq("train")].reset_index(drop=True)
    assert len(train) == 1080 and train.experiment_id.nunique() == 30
    features = list(FEATURES)
    candidates = {"full16": features}
    candidates.update({f"drop_{feature}": [f for f in features if f != feature]
                       for feature in features})
    tuning, selections, predicted = [], [], []
    for fold, (itr, ite) in enumerate(analysis.groups_cv(train), 1):
        fit, held = train.iloc[itr].reset_index(drop=True), train.iloc[ite]
        choices = []
        for label, columns in candidates.items():
            cfg, records = analysis.tune(fit, columns, "ExtraTrees",
                                         original.candidates()["ExtraTrees"], original, added)
            for row in records:
                tuning.append({"outer_fold": fold, "feature_set": label, **row})
            best = min(records, key=lambda row: (row["inner_rmse_uM"], row["config_index"]))
            choices.append({"feature_set": label, "columns": columns,
                            "config": cfg, "inner_rmse_uM": best["inner_rmse_uM"]})
        winner = min(choices, key=lambda item: (item["inner_rmse_uM"],
                                                0 if item["feature_set"] == "full16" else 1,
                                                item["feature_set"]))
        pred = analysis.predict("ExtraTrees", winner["config"], fit, held,
                                winner["columns"], original, added)
        block = analysis.rows_for(held, pred, "ExtraTrees", fold,
                                  "nested_one_drop", len(winner["columns"]))
        block["feature_set"] = winner["feature_set"]
        predicted.append(block)
        selections.append({"outer_fold": fold, "feature_set": winner["feature_set"],
                           "k": len(winner["columns"]),
                           "config": json.dumps(winner["config"], sort_keys=True),
                           "inner_rmse_uM": winner["inner_rmse_uM"]})
        print(f"fold {fold}: {winner['feature_set']} "
              f"inner RMSE={winner['inner_rmse_uM']:.3f}", flush=True)
    predictions = pd.concat(predicted, ignore_index=True)
    assert len(predictions) == 1080
    predictions.to_csv(output / "nested_one_drop_outer_predictions.csv", index=False,
                       encoding="utf-8-sig")
    pd.DataFrame(tuning).to_csv(output / "nested_one_drop_inner_tuning.csv", index=False,
                                encoding="utf-8-sig")
    pd.DataFrame(selections).to_csv(output / "nested_one_drop_selection.csv", index=False,
                                    encoding="utf-8-sig")
    analysis.summarise(predictions, ["model"]).to_csv(
        output / "nested_one_drop_band_summary.csv", index=False, encoding="utf-8-sig")
    analysis.summarise(predictions, ["outer_fold"]).to_csv(
        output / "nested_one_drop_fold_summary.csv", index=False, encoding="utf-8-sig")
    (output / "metadata.json").write_text(json.dumps({
        "status": "exploratory; model/selection rules decided after inspecting existing data",
        "candidate_subsets": "full16 plus each of 16 single deletions",
        "inner_objective": "grouped RMSE across 36 concentrations",
        "outer_unit": "provisional photograph group, not proven independent experiment",
    }, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    main(args.project.resolve(), args.output.resolve())
