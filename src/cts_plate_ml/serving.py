"""Strict 16-feature prediction interface for separately trained matrices.

The caller must supply geometrically verified well IDs and feature values.
This module does not identify wells or calculate image features.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Mapping, Sequence

import joblib
import numpy as np
import pandas as pd
import sklearn

from .dataset import FEATURES


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_matrix_model(bundle_dir: Path, matrix: str):
    """Load one locally generated, trusted bundle after schema/hash checks."""
    if matrix not in {"water", "serum"}:
        raise ValueError("matrix must be water or serum")
    bundle_dir = Path(bundle_dir)
    registry = json.loads((bundle_dir / "registry.json").read_text(encoding="utf-8"))
    if registry.get("schema") != "audit-v1-16" or tuple(registry.get("features", [])) != FEATURES:
        raise ValueError("Model registry feature schema differs from the 16-feature dataset")
    if registry.get("sklearn") != sklearn.__version__:
        raise ValueError("Model sklearn version differs from the current runtime")
    entry = registry["models"][matrix]
    filename = entry["file"]
    if Path(filename).name != filename:
        raise ValueError("Model filename must not include a directory")
    model_path = bundle_dir / filename
    if _sha256(model_path) != entry["sha256"]:
        raise ValueError("Model file hash differs from registry")
    payload = joblib.load(model_path)
    if (payload.get("matrix") != matrix or payload.get("schema") != "audit-v1-16"
            or tuple(payload.get("features", [])) != FEATURES):
        raise ValueError("Model payload is incompatible with requested matrix/schema")
    return payload["estimator"]


def predict_feature_rows(model, rows: Sequence[Mapping[str, float]]) -> np.ndarray:
    """Predict verified wells; each mapping must contain exactly the 16 named features."""
    if not rows:
        raise ValueError("At least one selected fluorescent well is required")
    if any(set(row) != set(FEATURES) for row in rows):
        raise ValueError("Each selected well must have exactly the 16 expected features")
    values = pd.DataFrame([{name: row[name] for name in FEATURES} for row in rows],
                          columns=FEATURES)
    try:
        numeric = values.astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError("All features must be numeric") from exc
    if not np.isfinite(numeric.to_numpy()).all():
        raise ValueError("All features must be finite")
    predictions = np.asarray(model.predict(numeric), dtype=float).reshape(-1)
    if len(predictions) != len(rows) or not np.isfinite(predictions).all():
        raise ValueError("Model returned invalid predictions")
    return predictions
