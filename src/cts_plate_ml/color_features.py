"""Recalculate the exact audit-v1 16 color features from a detected ROI."""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from .dataset import FEATURES


def _rgb_to_lab(r: float, g: float, b: float) -> tuple[float, float, float]:
    channels = [value / 255.0 for value in (r, g, b)]
    linear = [value / 12.92 if value <= .04045 else ((value + .055) / 1.055) ** 2.4
              for value in channels]
    r, g, b = linear
    x = (r * .4124 + g * .3576 + b * .1805) / .95047
    y = r * .2126 + g * .7152 + b * .0722
    z = (r * .0193 + g * .1192 + b * .9505) / 1.08883
    fx, fy, fz = [value ** (1 / 3) if value > .008856 else 7.787 * value + 16 / 116
                  for value in (x, y, z)]
    return 116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)


def _rgb_to_cmyk(r: float, g: float, b: float) -> tuple[float, float, float, float]:
    r, g, b = (r / 255.0, g / 255.0, b / 255.0)
    k = 1 - max(r, g, b)
    if k == 1:
        return 0.0, 0.0, 0.0, 1.0
    return ((1 - r - k) / (1 - k), (1 - g - k) / (1 - k),
            (1 - b - k) / (1 - k), k)


def extract_color_features(image_bgr: np.ndarray, bbox: Sequence[int],
                           center_ratio: float = .5) -> dict[str, float]:
    """Use the central half of the YOLO box; reject invalid color measurements."""
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError("Expected a BGR image with three channels")
    if len(bbox) != 4 or not 0 < center_ratio <= 1:
        raise ValueError("Invalid bbox or center ratio")
    x1, y1, x2, y2 = map(int, bbox)
    height, width = image_bgr.shape[:2]
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError("Detection bbox is outside the image")
    center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2
    roi_width = int((x2 - x1) * center_ratio)
    roi_height = int((y2 - y1) * center_ratio)
    rx1, ry1 = max(0, center_x - roi_width // 2), max(0, center_y - roi_height // 2)
    rx2, ry2 = min(width, rx1 + roi_width), min(height, ry1 + roi_height)
    roi = image_bgr[ry1:ry2, rx1:rx2]
    if roi.shape[0] < 5 or roi.shape[1] < 5:
        raise ValueError("Color ROI is smaller than 5 pixels")
    b, g, r = cv2.mean(roi)[:3]
    if b <= 0 or g <= 0:
        raise ValueError("Color ratio denominator is zero")
    lab_l, lab_a, lab_b = _rgb_to_lab(r, g, b)
    c, m, y, k = _rgb_to_cmyk(r, g, b)
    hsv = cv2.cvtColor(
        np.array([[[r / 255, g / 255, b / 255]]], dtype=np.float32),
        cv2.COLOR_RGB2HSV,
    )[0, 0]
    values = (r, g, b, r / g, r / b, g / b, float(hsv[0]), float(hsv[1]),
              float(hsv[2]), lab_l, lab_a, lab_b, c, m, y, k)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite color feature")
    return dict(zip(FEATURES, map(float, values)))
