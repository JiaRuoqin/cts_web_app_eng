# Ten-model water comparison

This is an exploratory 36-concentration, 16-feature comparison based on 30 provisional water-photo groups. Each of the ten algorithms produces one held-out prediction per training well under the same three outer `GroupKFold` partitions. Parameter choices are made in inner grouped folds. The seven-model baseline is extended with PLS, SVR-RBF, and XGBoost; the extension verifies hashes of the original source table, split manifest, seven-model script, and seven-model predictions before reusing those predictions.

The supplied full-range plot is ordered by pooled out-of-fold **RMSE across all 36 levels**. Its diamonds show pooled out-of-fold R² on a separate upper axis. Inner-fold hyperparameters were chosen using the equally weighted low- and middle-band relative development loss; the high band is reported but is not part of that tuning loss. The two objectives must not be described as identical.

| Model | Overall RMSE (µM) | Overall R² | Pooled low/middle loss |
| --- | ---: | ---: | ---: |
| ExtraTrees | 13.89 | 0.9924 | 0.269 |
| KNN | 14.19 | 0.9920 | 0.237 |
| Random forest | 18.88 | 0.9859 | 0.367 |
| XGBoost | 19.11 | 0.9856 | 1.131 |
| GBDT | 20.28 | 0.9837 | 1.743 |
| SVR-RBF | 31.61 | 0.9605 | 1.298 |
| Linear regression | 31.61 | 0.9605 | 3.043 |
| Lasso | 31.71 | 0.9602 | 3.161 |
| PLS | 32.64 | 0.9579 | 4.602 |
| Ridge | 33.25 | 0.9563 | 2.963 |

The table matches the stored exploratory ten-model Origin source CSV. Its input table SHA-256 is `e3d3479251d7b0978b22af3eff291ce863720834a94c058fc10de44dbaa11055`; its split-manifest SHA-256 is `7f7b9a6bb9ce5d466033cced7bb062158b492df5bd6a71f9af874f4efd076925`. These hashes identify the current local run inputs, not a public data release.

## Reproduce the earlier low/middle-tuned comparison

Install `python -m pip install -e ".[analysis]"`, place the local input tables as described in `data/README.md`, and run the original baseline, extension and preview:
```powershell
python analysis/water36_band_priority_round.py --project-root . --run-dir reports/model_reproduction/seven_model_run
python analysis/water36_ten_model_extension.py --project-root . --prior-run-dir reports/model_reproduction/seven_model_run --run-dir reports/model_reproduction/ten_model_run
python analysis/plot_water36_ten_model_preview.py --source reports/model_reproduction/ten_model_run/ten_models_origin_plot_data.csv --output-stem reports/model_reproduction/ten_model_run/ten_model_comparison
```
See [ExtraTrees reproduction](EXTRATREES_REPRODUCTION.md) for the subsequent uniform full-range RMSE route. The first script writes the seven-model predictions and metadata; the second verifies and extends them; the third renders the RMSE/R² panel from `ten_models_origin_plot_data.csv`. Keep the complete prediction, fold-metric, configuration, and metadata CSV/JSON files with any figure considered for a manuscript.

ExtraTrees has the smallest full-range RMSE, while KNN has the smallest low/middle development loss. The difference is descriptive: the current photograph grouping has not been verified against independent preparation or plate records, and no new blinded experimental test set was evaluated. The result does not establish that either algorithm is universally best. Feature attribution and ablation must be identified as analyses of the chosen ExtraTrees model, not as a criterion that retrospectively chose it.
