# ExtraTrees reproduction

Use the project root as the working directory. Install the declared analysis dependencies. Input tables and the provisional photo split are described in `data/README.md`. All commands below use fresh output directories. They are examples for an intentional rerun; organizing the source files does not run them or replace existing models.

## Current full-range route

The current route compares ten regressors with a pooled inner-fold RMSE objective across all 36 water concentration levels. It then explains the complete 16-feature ExtraTrees model and evaluates feature reduction inside training folds. This differs from the earlier low/middle-tuned screen; use the configuration and prediction files from the same run, and do not combine their metrics.

```powershell
python analysis/water36_rmse_extratrees_round.py --project . --output reports/reproduction/screen
python analysis/water36_extratrees_shap_importance.py --project . --comparison-dir reports/reproduction/screen --output reports/reproduction/shap
python analysis/water36_importance_objective_sensitivity.py --project . --prior-oof reports/reproduction/screen/ten_models_outer_predictions.csv --output reports/reproduction/importance
python analysis/water36_extratrees_ablation_canonical.py --project . --comparison reports/reproduction/screen --output reports/reproduction/ablation
python analysis/water36_et_nested_one_drop.py --project . --output reports/reproduction/one_drop
```

The screen runs ten-model comparison and descriptive predictions for the previously used development photographs. It does not replace the separately fitted water/serum web model bundle. Optional `--include-ablation` also runs the top-k analysis in its output folder; normally use the separate canonical ablation entry above, which verifies that k=16 reproduces the screen predictions.

The SHAP script verifies that all three stored ExtraTrees configurations use the locked leaf=1 setting and that its refitted predictions match the supplied outer predictions. To reproduce the earlier locked SHAP analysis, use `--selected-configs PATH` if its selected-configuration file is stored separately. A mismatch must be investigated; the script does not silently substitute a different fitted model.

Attribution uses eight actual training wells per outer fold as an interventional TreeSHAP background. Held-out wells are explained. Native tree importance is averaged across folds. The attribution script also exports the historical low/middle-loss permutation definition. The separate sensitivity script supplies the full-range RMSE permutation definition used in panel c. Its default is ExtraTrees; `--models ExtraTrees KNN` additionally checks the fixed k=3 KNN reference against the supplied predictions.

`attribution_utils.py` holds the original background, normalized-loss, fixed-KNN and permutation helpers. Their numerical definitions are preserved without retaining the old standalone KNN training scripts.

## Origin source tables

```powershell
python analysis/export_water36_et_origin_panels.py --screen-dir reports/reproduction/screen --shap-dir reports/reproduction/shap --importance-dir reports/reproduction/importance --ablation-dir reports/reproduction/ablation --one-drop-dir reports/reproduction/one_drop --output reports/reproduction/origin
python analysis/plot_et_top6_shap_dependence.py --summary-csv reports/reproduction/origin/Fig2a_ET_TreeSHAP_beeswarm_points.csv --shap-long reports/reproduction/shap/extratrees_tree_shap_long.csv --rank-csv reports/reproduction/shap/extratrees_tree_shap_rank.csv --output reports/reproduction/dependence
```

The first command exports seven tables for model comparison, attribution and feature reduction. It reads the actual metrics; it does not require ExtraTrees to beat KNN in every band. The second splits the locked leading six descriptors from the same full-model SHAP values, checks row identity and additivity, exports six CSVs and draws dependence panels. It does not fit a six-feature model. The six-descriptor order is checked against the locked ranking; review that policy before applying it to a changed dataset.

Generated figures remain under Git-ignored `reports/`. The plotting entry uses standard matplotlib and does not require the private panel-alignment utility from the working archive. Publication layout QA is a separate step.

## PCA/HCA

Frozen whole-photo choices are supplied as `data/manifests/water_selection_ranked20.csv` and `serum_selection_ranked20.csv`. Their keep/exclude status is unchanged. The existing exporter now defaults to those files:

```powershell
python analysis/export_origin_ranked20.py --project-root . --output-dir reports/reproduction/pca_hca_origin
```

No images are required to repeat analyses on the frozen feature tables. Source photographs and YOLO labels remain in the external dataset package; the original project directory structure is retained empty. The frozen 20-photo choices are post-hoc exploratory subsets, not an independent validation sample.

## Retained and retired entries

`reproduce_36level_winner_first.py` remains because the current model definitions are loaded from it. `water36_band_priority_round.py` and `water36_ten_model_extension.py` preserve the earlier low/middle screen and the three added model definitions. Their hashes and original inputs identify the earlier run.

The former `compare_baselines_ablation.py` and `export_figure5_tables.py` were retired from the project after these current entry points were integrated. Their old output schemas must not be relabeled as the new run. Root `app.py`, `run_web.py`, the inference package and tests remain.

These are internal grouped development analyses. Photo IDs are provisional groups; no independent experimental or external validation is introduced by this source reorganization.

