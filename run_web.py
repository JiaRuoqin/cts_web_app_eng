"""Start the local 96-well plate web interface from PyCharm with one click."""

from __future__ import annotations

import os
import sys
import threading
import webbrowser
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR / "src"))


def build_app():
    """Build the same application for PyCharm and Flask's existing run target."""
    from cts_plate_ml.detector import YoloV5WellDetector
    from cts_plate_ml.web import create_app

    yolo_repo = PROJECT_DIR / "yolov5_master"
    weights = yolo_repo / "weights" / "best.pt"
    bundle = PROJECT_DIR / "reports" / "model_bundles" / "dual_matrix_extratrees_full16"
    storage = PROJECT_DIR / "reports" / "web_uploads"
    for required in (yolo_repo / "models" / "yolo.py", weights, bundle / "registry.json"):
        if not required.is_file():
            raise FileNotFoundError(f"Required project file is missing: {required}")

    return create_app(bundle, storage, YoloV5WellDetector(yolo_repo, weights))


def main() -> None:
    app = build_app()
    url = "http://127.0.0.1:5000/"
    print(f"CTS Plate Vision: {url}", flush=True)
    print(f"Python interpreter: {sys.executable}", flush=True)
    if os.environ.get("CTS_OPEN_BROWSER", "1") != "0":
        timer = threading.Timer(2.0, webbrowser.open, args=(url,))
        timer.daemon = True
        timer.start()
    app.run(host="127.0.0.1", port=5000, debug=False)


if __name__ == "__main__":
    main()
