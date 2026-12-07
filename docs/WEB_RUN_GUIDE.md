# Local web application

## Prerequisites

Install the Python package with its web extras (`python -m pip install -e ".[web]"`) in the PyCharm interpreter. The interpreter also needs PyTorch and dependencies compatible with the selected local YOLOv5 checkout; the web extras cover this project's direct dependencies. The app expects these local, Git-ignored assets relative to the project root:

```text
yolov5_master/models/yolo.py
yolov5_master/weights/best.pt
reports/model_bundles/dual_matrix_extratrees_full16/registry.json
reports/model_bundles/dual_matrix_extratrees_full16/water_extratrees_full16.joblib
reports/model_bundles/dual_matrix_extratrees_full16/serum_extratrees_full16.joblib
```

Only load checkpoints and `.joblib` bundles from a trusted source. The pinned ECharts file and its license are included under `src/cts_plate_ml/static/vendor/`; charts do not require an external CDN.

## Start in PyCharm

Open the project folder, select the configured Python interpreter, and run `run_web.py` using the Run button. The browser should open at `http://127.0.0.1:5000/`. The root `app.py` remains a compatibility target for an existing Flask run configuration. The server listens on the local machine.

## Workflow

1. Select Water or Bovine serum. Each matrix has its own ExtraTrees model.
2. Upload a portrait JPEG or PNG plate photograph (up to 25 MB) and click **Detect wells**. Review the numbered overlay before prediction. Detection must yield the complete fluorescent 6 × 6 region; empty wells are never selected.
3. Select individual wells or use **Select all**. Click **Predict concentration** to obtain per-well predictions and the 16 measured color features.
4. Inspect the plate map, concentration scatter, or feature scatter. The SVG export and Figure view controls are for presentation; they do not change predictions.
5. Download the current CSV or use **CSV history** to refresh, download, or delete earlier exports. Each prediction is saved under `reports/web_exports/`; uploaded and annotated images remain under `reports/web_uploads/`.

The plate image is scaled only for screen display. Feature extraction uses the uploaded image pixels. Gray map cells mean no prediction, not zero concentration. Detection confidence is not regression uncertainty. Current examples and bundled models are engineering checks pending manual well verification and experiment-level grouping.
