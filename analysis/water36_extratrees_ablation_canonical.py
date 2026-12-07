"""Rerun only ExtraTrees ablation with canonical feature order and a 16-feature check."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import water36_rmse_extratrees_round as analysis


def main(project: Path, comparison: Path, output: Path) -> None:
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
    analysis.run_ablation(train, list(FEATURES), original.candidates()["ExtraTrees"],
                          original, added, output)

    screened = pd.read_csv(comparison / "ten_models_outer_predictions.csv")
    screened = screened[screened.model.eq("ExtraTrees")]
    ablated = pd.read_csv(output / "et_topk_outer_predictions.csv")
    ablated = ablated[ablated.k.eq(16)]
    keys = ["outer_fold", "experiment_id", "well_order"]
    checked = screened[keys + ["pred_uM"]].merge(
        ablated[keys + ["pred_uM"]], on=keys, validate="one_to_one", suffixes=("_screen", "_top16"))
    assert len(checked) == 1080
    max_delta = float(np.abs(checked.pred_uM_screen - checked.pred_uM_top16).max())
    assert max_delta < 1e-8, f"k=16 did not reproduce screen: max delta {max_delta}"
    (output / "checks.json").write_text(json.dumps({
        "status": "passed",
        "k16_prediction_matches_uniform_rmse_screen": True,
        "max_absolute_prediction_delta_uM": max_delta,
        "n_compared_wells": len(checked),
        "column_order_rule": "subset in canonical source order after ranking by training-fold importance",
        "supersedes": "earlier ranked-column-order ablation; the screen is verified separately",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"k=16 exact prediction check passed; max delta {max_delta:.3g} μM", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    main(args.project.resolve(), args.comparison.resolve(), args.output.resolve())
