"""Load the existing local YOLOv5 checkpoint and locate fluorescent wells."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from threading import Lock

import numpy as np


class ModelResourceError(RuntimeError):
    """A local model cannot load because the machine has insufficient resources."""


class YoloV5WellDetector:
    """YOLO only locates wells; color values are computed by color_features."""

    def __init__(self, repo: Path, weights: Path):
        self.repo = Path(repo).resolve()
        self.weights = Path(weights).resolve()
        if not (self.repo / "models" / "experimental.py").is_file():
            raise FileNotFoundError(f"Local YOLOv5 source is missing: {self.repo}")
        if not self.weights.is_file():
            raise FileNotFoundError(f"YOLOv5 checkpoint is missing: {self.weights}")
        self._model = None
        self._lock = Lock()

    def _load(self):
        runtime = Path.cwd() / "reports" / "web_runtime_config"
        runtime.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("YOLO_CONFIG_DIR", str(runtime))
        os.environ.setdefault("MPLCONFIGDIR", str(runtime / "matplotlib"))
        os.environ["YOLO_AUTOINSTALL"] = "false"
        os.environ["YOLOv5_AUTOINSTALL"] = "false"
        if str(self.repo) not in sys.path:
            sys.path.insert(0, str(self.repo))
        try:
            import torch
        except OSError as exc:
            if getattr(exc, "winerror", None) == 1455:
                raise ModelResourceError(
                    "Windows memory/page file is insufficient to load YOLO. "
                    "Close other memory-intensive processes "
                    "and try again."
                ) from exc
            raise
        from models.common import AutoShape
        from models.experimental import attempt_load

        torch.set_num_threads(4)
        model = AutoShape(attempt_load(str(self.weights), device=torch.device("cpu"), fuse=True))
        model.conf = .25
        model.iou = .45
        model.max_det = 1000
        self._model = model

    def detect(self, image_rgb: np.ndarray) -> list[dict]:
        """Return boxes in detector order; physical numbering is done separately."""
        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError("YOLO input must be an RGB image")
        with self._lock:
            if self._model is None:
                self._load()
            raw = self._model(image_rgb, size=640).xyxy[0].cpu().numpy()
        height, width = image_rgb.shape[:2]
        detections = []
        for index, row in enumerate(raw, start=1):
            x1, y1, x2, y2 = map(int, row[:4])
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(width, x2), min(height, y2)
            box_width, box_height = x2 - x1, y2 - y1
            if min(box_width, box_height) <= 0 or max(box_width / box_height, box_height / box_width) > 1.5:
                continue
            detections.append({"detector_id": index, "bbox": [x1, y1, x2, y2],
                               "confidence": float(row[4]), "class_id": int(row[5])})
        return detections
