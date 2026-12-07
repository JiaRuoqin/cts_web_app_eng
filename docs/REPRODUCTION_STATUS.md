# Eight-concentration reproduction status

Date: 2026-11-03. This is an exploratory analysis of the current audit-v1 feature tables. It is **not** a replacement for the manuscript's seven-concentration Figure 4 or a validated final result.

| Matrix | Training photographs | Wells per level | PC1 | PC2 | Ward eight-cluster ARI |
|---|---:|---:|---:|---:|---:|
| Water | 30 | 30 | 60.9% | 23.0% | 0.874 |
| Diluted bovine serum | 30 | 30 | 68.2% | 15.9% | 0.618 |

The predefined eight levels are 0.00, 7.10, 22.35, 50.28, 95.89, 162.16, 219.18, and 555.55 μM. Standardization and PCA were fit separately within each matrix's 30 training photographs. HCA used Ward linkage and Euclidean distance on all 240 standardized training wells per matrix. The adjusted Rand index compares the resulting eight clusters to the known concentration labels **descriptively**; it is not supervised classification accuracy or an independent test score. Validation and test photographs remained unused.

The serum PCA shows overlap between neighboring concentrations. Thus a claim that all eight levels separate without overlap is not supported by this exploratory run. The historical seven-level study used a different `n` and its feature extraction source has not been recovered; its reported explained-variance percentages cannot be reused.

Outstanding gates before manuscript figures or predictive models:

1. Human check of all selected well identities, order and color ROIs, with corrections recorded separately from the modeling tables.
2. Reconcile whether 45 photographs per matrix are independent experiments or technical repeat photographs. Current photo-level splits may share a capture burst; inferential claims need verified plate/batch identity or sensitivity analyses grouped by the true experimental unit.
3. Check historical 16-feature scales and formulas against the original input workbook if recovered. Do not splice the old five-feature workbook into the audit-v1 full table.
4. Predefine water-only feature screening and ablation as a new analysis if that is the authors' intended design; the surviving SHAP script points to a serum file, so the historical Figure 5 source remains unresolved.
5. After locking preprocessing and model choices on training/validation photographs, evaluate the untouched test photographs once. Run independent 36-concentration regression for water and serum and revise the paper according to measured results.

The tables under `data/processed` and plots under `reports` are Git-ignored pending a deliberate public data release.

An additional pre-specified exploratory sensitivity analysis compared 22.35, 27.77, 33.15 and 41.09 μM for the third level, and whole-photo subsets of 6, 10, 15, 20 and all 30 training photos. The 33.15 μM candidate improves both PCA two-dimensional label silhouette and HCA ARI for both matrices on all 30 training photos; smaller subsets show substantial photo-selection variability. The method remains available in `analysis/sensitivity_8levels.py`; generated figures and detailed working notes are in the separate local research archive. This is label-informed concentration selection on training data, so it cannot be presented as independently validated or as a reason to discard photographs. The ten sensitivity-analysis PDFs passed the 6.5 pt text floor and collision audit.

Figure QA for the four single-panel exploratory PDFs: plotting-source audit found no failure; all rendered text is at least 6.5 pt; all four rendered collision audits passed without warnings. Water and serum PCA and HCA panels were visually inspected. The source audit's remaining advisories (300-dpi PNG, no TIFF, nonstandard final width) are intentional for this exploratory stage and must be resolved if these are promoted to journal-submission figures.
