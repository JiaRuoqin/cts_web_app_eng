# CTS Plate Vision

CTS Plate Vision locates the 36 fluorescent wells in a portrait 96-well plate photograph, extracts 16 color features from each well, and predicts cytisine concentration with separate water and diluted bovine-serum ExtraTrees models. Wells are numbered down the rightmost fluorescent column, then down each column to the left. Empty wells are excluded.

The detector and regressors are separate: YOLOv5 locates wells; the center ROI supplies color features; the selected matrix determines which regressor is loaded. The web interface supports individual or batch well selection, an annotated plate, per-well results, SVG charts, and CSV export/history.

## Research status

The current water and serum tables each represent 45 selected photographs and 36 wells per photograph. Photo IDs are **provisional grouping units**, not yet verified independent experimental preparations. Automated geometry and feature-recalculation checks have been run, but complete manual well review and original batch-record reconciliation are outstanding. The bundled models and exploratory figures must not be described as independently validated performance.

## Project layout

```text
src/cts_plate_ml/      Detection, feature extraction, inference, and web app
analysis/              Reproducible exploratory analysis and model-building scripts
tests/                 Geometry, inference, and web API tests
data/README.md         Dataset schema and local-data layout
data/manifests/        Photo index and provisional photo-group split assignments
docs/                  Current English run and reproduction notes
run_web.py             One-click PyCharm launcher
app.py                 Compatibility entry for an existing Flask run configuration
pyproject.toml         Python dependencies and package metadata
```

Research photographs and YOLO training images/labels are stored in a separate `training_image_datasets` package outside this application folder. Its layout and local access instructions are described in `data/README.md`. Full feature tables (`data/processed/`), fitted models and generated results (`reports/`), and the third-party detector runtime/weights (`yolov5_master/`) remain local and are excluded from Git. Historical prototypes and exploratory outputs were moved out of the project into a separate local archive. They are not part of the public source tree.

## Run locally

Use Python 3.9–3.12. Install the application requirements with `python -m pip install -e ".[web]"`; install `".[analysis]"` as well for SHAP analysis. Place a compatible YOLOv5 checkout at `yolov5_master/`, its trusted checkpoint at `yolov5_master/weights/best.pt`, and the two-model bundle at `reports/model_bundles/dual_matrix_extratrees_full16/`. The bundle must contain `registry.json` and both matrix-specific `.joblib` files. These files are not supplied by a public clone.

In PyCharm, open the project folder, select the interpreter with the installed dependencies, and run `run_web.py`. Choose a photograph from the external dataset package or upload a new plate image; the historical training photographs are no longer stored inside the application folder. The browser opens at `http://127.0.0.1:5000/`. The existing `app.py` Flask configuration opens the same application. See [web run guide](docs/WEB_RUN_GUIDE.md) for controls and local asset requirements.

## Reproduce analyses

The 17-column tables belong at `data/processed/water_36level_16features.csv` and `data/processed/serum_36level_16features.csv`. See [data layout](data/README.md) for the exact schema and external image package.

The current ExtraTrees reproduction entries cover a uniform full-range RMSE ten-model screen, held-out TreeSHAP, native and permutation importance, training-fold feature-count selection, one-feature deletion, Origin source tables and six-descriptor dependence plots. Follow the commands and input contracts in [ExtraTrees reproduction](docs/EXTRATREES_REPRODUCTION.md). The earlier low/middle-tuned screen is documented separately in [ten-model comparison](docs/TEN_MODEL_COMPARISON.md); its tuning objective and outputs should not be conflated with the uniform-RMSE rerun.

For the existing eight-level PCA/HCA selection, the exporter defaults to the two frozen photograph manifests under `data/manifests/`:

```powershell
python analysis/export_origin_ranked20.py --project-root . --output-dir reports/reproduction/pca_hca_origin
```

Use fresh output directories. Generated figures and intermediate results are written under Git-ignored `reports/`. The model definitions in `analysis/reproduce_36level_winner_first.py` and the additional model definitions in `water36_ten_model_extension.py` are still used by the current route. See [file map](docs/PROJECT_FILE_MAP.md) for maintained entries.

## Release boundary

No raw images, model weights, fitted models, or experimental result tables are included in this source repository. Authors must verify rights and provenance before distributing them. A project license and public data/weight access route have not yet been chosen.


