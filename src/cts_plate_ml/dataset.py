"""Validate the full 16-feature tables and preserve photograph-level splits."""

from pathlib import Path
import re

import numpy as np
import pandas as pd

FEATURES = (
    "R", "G", "B", "R/G", "R/B", "G/B", "H", "S", "B.1",
    "L", "A", "B.2", "C", "M", "Y", "K",
)
COLUMNS = ("Con",) + FEATURES
EIGHT_LEVELS = (
    "0.00", "7.10", "33.15", "50.28", "95.89", "162.16", "219.18", "555.55",
)


def load_full_table(path: Path, matrix: str) -> pd.DataFrame:
    """Load one 45 × 36 table; retain exact two-decimal concentration labels."""
    if matrix not in {"water", "serum"}:
        raise ValueError("matrix must be water or serum")
    table = pd.read_csv(path, dtype={"Con": str})
    if tuple(table.columns) != COLUMNS:
        raise ValueError(f"Unexpected feature schema in {path}")
    if len(table) != 45 * 36:
        raise ValueError(f"Expected 1620 wells in {path}; found {len(table)}")
    if not table.Con.map(lambda value: bool(re.fullmatch(r"\d+\.\d{2}", value))).all():
        raise ValueError("Con must use exactly two decimals")
    levels = tuple(f"{x:.2f}" for x in sorted({float(x) for x in table.Con}))
    if len(levels) != 36:
        raise ValueError("Expected 36 unique concentration levels")
    for photo in range(45):
        block = table.Con.iloc[photo * 36:(photo + 1) * 36]
        if tuple(block) != levels:
            raise ValueError(f"Concentration order differs in {matrix} photo {photo + 1}")
    values = table.loc[:, list(FEATURES)].apply(pd.to_numeric, errors="coerce").to_numpy()
    if not np.isfinite(values).all():
        raise ValueError("Feature values contain missing or nonfinite entries")
    table.insert(0, "matrix", matrix)
    table.insert(1, "experiment_id", [f"{matrix}_exp{i:03d}" for i in range(1, 46) for _ in range(36)])
    table.insert(2, "well_order", np.tile(np.arange(1, 37), 45))
    return table


def load_split_assignments(path: Path) -> pd.DataFrame:
    """Use the external split manifest; never infer splits from well rows."""
    manifest = pd.read_csv(path, dtype=str)
    if tuple(manifest.columns) != ("matrix", "experiment_id", "split"):
        raise ValueError("Unexpected split-manifest schema")
    if len(manifest) != 90 or manifest.duplicated(["matrix", "experiment_id"]).any():
        raise ValueError("Expected one split for each of 90 photographs")
    for matrix in ("water", "serum"):
        subset = manifest[manifest.matrix.eq(matrix)]
        if set(subset.experiment_id) != {f"{matrix}_exp{i:03d}" for i in range(1, 46)}:
            raise ValueError(f"Missing or unknown {matrix} photograph IDs")
        if subset.split.value_counts().to_dict() != {"train": 30, "val": 10, "test": 5}:
            raise ValueError(f"Wrong split counts for {matrix}")
    return manifest


def training_eight_levels(full: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    """Select the fixed eight concentrations from training photographs only."""
    merged = full.merge(manifest, on=["matrix", "experiment_id"], how="left", validate="many_to_one")
    if merged.split.isna().any():
        raise ValueError("A photograph is missing from the split manifest")
    selected = merged.loc[merged.split.eq("train") & merged.Con.isin(EIGHT_LEVELS)].copy()
    if len(selected) != 30 * len(EIGHT_LEVELS):
        raise ValueError("Incomplete eight-level training subset")
    if selected.groupby("Con").size().to_dict() != {x: 30 for x in EIGHT_LEVELS}:
        raise ValueError("Eight-level training classes are not balanced")
    return selected
