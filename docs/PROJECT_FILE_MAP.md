# Project file map

This map describes every maintained, Git-visible project file. A separate local CSV inventory lists **every physical file**, including raw photographs, generated reports, IDE state, Git internals, and the third-party YOLOv5 checkout. Those local assets are summarized below because their individual image and vendor filenames do not represent separate application functions.

| Path | Purpose |
| --- | --- |
| `.gitignore` | Excludes raw data, fitted models, detector checkout, generated reports, caches, and local settings. |
| `README.md` | Project overview, local setup, current ten-model reproduction route, and release limits. |
| `pyproject.toml` | Package metadata and application/analysis dependency groups. |
| `run_web.py` | One-click PyCharm launcher that locates local detector and model assets. |
| `app.py` | Compatibility entry for an existing Flask run configuration. |
| `data/README.md` | Exact 17-column feature-table schema and local data layout. |
| `data/manifests/photo_index.csv` | Retained photo IDs, relative paths, provisional experiment IDs, splits, and SHA-256 hashes. |
| `data/manifests/split_assignments.csv` | Provisional photograph-group train/validation/test assignments. |
| `docs/DETECTOR_ASSETS.md` | YOLOv5 runtime, training evidence, checkpoint identity, and release boundaries. |
| `docs/PROJECT_FILE_MAP.md` | This file map. |
| `docs/REPRODUCTION_STATUS.md` | Current experimental verification limits. |
| `docs/TEN_MODEL_COMPARISON.md` | Methods, values, and interpretation of the current ten-model plot. |
| `docs/WEB_RUN_GUIDE.md` | PyCharm startup and web workflow. |
| `analysis/build_dual_matrix_bundle.py` | Fits separate provisional water and serum ExtraTrees bundles. |
| `analysis/export_origin_ranked20.py` | Exports exploratory 20-photo PCA/HCA data for Origin. |
| `analysis/pca_hca_8levels.py` | Eight-concentration exploratory PCA/HCA on training photographs. |
| `analysis/photo_subset_diagnostic.py` | Compares specified photo subsets for QC sensitivity. |
| `analysis/plot_water36_ten_model_preview.py` | Renders the ten-model RMSE/R² comparison from its CSV. |
| `analysis/reproduce_36level_winner_first.py` | Earlier seven-model definitions and winner-first analysis; used by the current seven-model baseline. |
| `analysis/sensitivity_8levels.py` | Eight-level concentration and whole-photo subset sensitivity analysis. |
| `analysis/water36_band_priority_round.py` | Seven-model grouped baseline using the low/middle development loss. |
| `analysis/water36_ten_model_extension.py` | Adds PLS, SVR-RBF, and XGBoost on identical folds with input-hash checks. |
| `analysis/attribution_utils.py` | Shared deterministic background, normalized loss and permutation helpers. |
| `analysis/water36_rmse_extratrees_round.py` | Ten-model screen with one full-range inner RMSE objective; optional top-k run. |
| `analysis/water36_extratrees_shap_importance.py` | Locked ExtraTrees TreeSHAP and native importance with prior-prediction checks. |
| `analysis/water36_importance_objective_sensitivity.py` | Held-out full-range and low/middle permutation metric comparison. |
| `analysis/water36_extratrees_ablation_canonical.py` | Training-fold top-k selection and a canonical-order k=16 prediction check. |
| `analysis/water36_et_nested_one_drop.py` | Inner-fold selection among full16 and single-feature deletion candidates. |
| `analysis/export_water36_et_origin_panels.py` | Exports seven current ExtraTrees figure-source tables from explicit input directories. |
| `analysis/plot_et_top6_shap_dependence.py` | Exports six locked full-model SHAP subsets and standard matplotlib dependence plots. |
| `data/manifests/water_selection_ranked20.csv` | Frozen keep/exclude mapping for the 20-photo water PCA/HCA subset. |
| `data/manifests/serum_selection_ranked20.csv` | Frozen keep/exclude mapping for the 20-photo serum PCA/HCA subset. |
| `docs/EXTRATREES_REPRODUCTION.md` | Current full-range analysis commands, input contracts and historical-route distinctions. |
| `src/cts_plate_ml/__init__.py` | Package marker and version. |
| `src/cts_plate_ml/color_features.py` | Computes the audit-v1 16 color features from well ROIs. |
| `src/cts_plate_ml/dataset.py` | Validates data schema and joins provisional photo-group assignments. |
| `src/cts_plate_ml/detector.py` | Loads local YOLOv5 and returns candidate well boxes. |
| `src/cts_plate_ml/inference.py` | Shared image-to-feature-to-prediction path. |
| `src/cts_plate_ml/serving.py` | Strict matrix-specific 16-feature model interface. |
| `src/cts_plate_ml/web.py` | Flask routes for upload, detection, prediction, chart data, and CSV history. |
| `src/cts_plate_ml/well_geometry.py` | Validates the 6 × 6 fluorescent grid and assigns physical well numbers. |
| `src/cts_plate_ml/templates/index.html` | Maintained English web page. |
| `src/cts_plate_ml/static/css/app.css` | Responsive web layout and color system. |
| `src/cts_plate_ml/static/js/app.js` | Client interactions, ECharts, selection, and CSV controls. |
| `src/cts_plate_ml/static/vendor/echarts.min.js` | Pinned third-party plotting library. |
| `src/cts_plate_ml/static/vendor/ECHARTS_LICENSE.txt` | License shipped with that plotting library. |
| `tests/test_inference_inputs.py` | Rejects invalid inference inputs and well identities. |
| `tests/test_web.py` | Tests matrix isolation and web API behavior without YOLO weights. |
| `tests/test_well_geometry.py` | Tests physical well ordering and missing/duplicate detections. |

Local, Git-ignored directories: the external `training_image_datasets` package holds source plate photographs and YOLO training image/label pairs; `data/processed/` holds complete 16-feature tables; `reports/model_bundles/` holds the two fitted web models; `reports/web_uploads/` and `reports/web_exports/` hold local session artifacts; `yolov5_master/` holds the third-party runtime and detector checkpoint; training inputs and historical evidence are maintained separately; `.idea/` and `.git/` hold local editor and repository state. The local CSV inventory gives a row and role description for each individual file under these directories.

