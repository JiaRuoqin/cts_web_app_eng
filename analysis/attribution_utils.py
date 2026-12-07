"""Shared attribution helpers with the original numerical definitions."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def knn_model():
    return make_pipeline(StandardScaler(),
                         KNeighborsRegressor(n_neighbors=3, weights="distance", p=2))

def loss(y: np.ndarray, pred: np.ndarray) -> tuple[float, float, float]:
    ratio = np.abs(pred - y) / np.where(y <= 1.41 + 1e-9, 0.282, 0.15 * y)
    low = float(ratio[y <= 41.09].mean())
    middle = float(ratio[(y > 41.09) & (y <= 189.19)].mean())
    return (low + middle) / 2, low, middle

def permutation_deltas(estimator, X: pd.DataFrame, y: np.ndarray,
                       features: tuple[str, ...], repeats: int,
                       seed: int) -> list[dict]:
    baseline = loss(y, estimator.predict(X))[0]
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    for feature in features:
        for repeat in range(repeats):
            shuffled = X.copy()
            shuffled[feature] = rng.permutation(shuffled[feature].to_numpy())
            changed = loss(y, estimator.predict(shuffled))[0]
            rows.append({"feature": feature, "repeat": repeat + 1,
                         "baseline_loss": baseline, "permuted_loss": changed,
                         "delta_loss": changed - baseline})
    return rows

def choose_background(part: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Select eight actual training wells, spread over the concentration grid."""
    levels = np.sort(part.Con.unique())
    assert len(levels) == 36
    chosen_levels = levels[np.rint(np.linspace(0, 35, 8)).astype(int)]
    scaler = StandardScaler().fit(part[features].to_numpy(float))
    rows = []
    for level in chosen_levels:
        candidates = part[np.isclose(part.Con, level)]
        standardized = scaler.transform(candidates[features].to_numpy(float))
        median = np.median(standardized, axis=0)
        distances = np.sum((standardized - median) ** 2, axis=1)
        best = np.flatnonzero(np.isclose(distances, distances.min()))
        selected = candidates.iloc[best].sort_values("experiment_id").iloc[0]
        rows.append(selected)
    return pd.DataFrame(rows).reset_index(drop=True)
