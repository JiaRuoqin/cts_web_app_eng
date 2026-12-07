"""Predict selected wells from an image for the current web API and offline checks."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from .color_features import extract_color_features
from .serving import load_matrix_model, predict_feature_rows
from .well_geometry import number_fluorescent_wells


def predict_selected_wells(image_bgr: np.ndarray, detections: Sequence[Mapping],
                           selected_orders: Sequence[int], matrix: str,
                           bundle_dir: Path) -> list[dict]:
    """Predict selected fluorescent wells by physical 1–36 order, never YOLO ID."""
    if matrix not in {"water", "serum"}:
        raise ValueError("matrix must be water or serum")
    selected = list(selected_orders)
    if not selected or any(type(value) is not int or value < 1 or value > 36 for value in selected):
        raise ValueError("Select one or more physical fluorescent well numbers from 1 to 36")
    if len(selected) != len(set(selected)):
        raise ValueError("A fluorescent well was selected more than once")
    numbered = number_fluorescent_wells(detections)
    by_order = {item["well_order"]: item for item in numbered}
    chosen = [by_order[order] for order in selected]
    features = [extract_color_features(image_bgr, item["bbox"]) for item in chosen]
    model = load_matrix_model(bundle_dir, matrix)
    predicted = predict_feature_rows(model, features)
    return [{"matrix": matrix, "well_order": order,
             "predicted_concentration_uM": float(value),
             "bbox": list(item["bbox"]), "features": row}
            for order, item, row, value in zip(selected, chosen, features, predicted)]
