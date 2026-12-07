"""Order the 36 fluorescent wells in a portrait microplate photograph.

Order 1 is the top well of the rightmost fluorescent column; proceed down
each six-well column, then move one column left, ending at 36 bottom-left.
Geometry is a candidate mapping and does not replace visual ROI review.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np


def number_fluorescent_wells(detections: Sequence[Mapping]) -> list[dict]:
    """Return copies with physical `well_order` (1–36), rejecting ambiguous grids."""
    if len(detections) != 36:
        raise ValueError(f"Expected 36 fluorescent wells; found {len(detections)}")
    wells = []
    for index, detection in enumerate(detections):
        box = detection.get("bbox")
        if box is None or len(box) != 4:
            raise ValueError("Each detection requires bbox=[x1,y1,x2,y2]")
        x1, y1, x2, y2 = map(float, box)
        if not np.isfinite((x1, y1, x2, y2)).all() or x2 <= x1 or y2 <= y1:
            raise ValueError("Invalid detection bounding box")
        wells.append({"index": index, "cx": (x1 + x2) / 2,
                      "cy": (y1 + y2) / 2, "width": x2 - x1, "height": y2 - y1})
    median_height = float(np.median([well["height"] for well in wells]))
    median_width = float(np.median([well["width"] for well in wells]))
    rows: list[list[dict]] = []
    for well in sorted(wells, key=lambda item: item["cy"]):
        if rows and abs(well["cy"] - np.mean([item["cy"] for item in rows[-1]])) <= .6 * median_height:
            rows[-1].append(well)
        else:
            rows.append([well])
    if len(rows) != 6 or any(len(row) != 6 for row in rows):
        raise ValueError("Detections do not form six rows of six fluorescent wells")
    if any(max(item["cy"] for item in row) - min(item["cy"] for item in row) > .6 * median_height
           for row in rows):
        raise ValueError("Row alignment is ambiguous")
    columns: list[list[dict]] = [[] for _ in range(6)]
    for row_number, row in enumerate(rows, start=1):
        for column_number, well in enumerate(sorted(row, key=lambda item: item["cx"]), start=1):
            well["row"] = row_number
            well["column"] = column_number
            columns[column_number - 1].append(well)
    if any(max(item["cx"] for item in column) - min(item["cx"] for item in column) > .6 * median_width
           for column in columns):
        raise ValueError("Column alignment is ambiguous")
    numbered = []
    for well in wells:
        result = dict(detections[well["index"]])
        result["well_order"] = (6 - well["column"]) * 6 + well["row"]
        numbered.append(result)
    if sorted(item["well_order"] for item in numbered) != list(range(1, 37)):
        raise ValueError("Duplicate or missing fluorescent well number")
    return sorted(numbered, key=lambda item: item["well_order"])
