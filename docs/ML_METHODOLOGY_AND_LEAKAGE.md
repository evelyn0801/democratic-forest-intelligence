# Machine Learning Methodology, Spatial Leakage, and Uncertainty Quantification

This document specifies the Phase 2 scientific modeling standards implemented in `src/dfi/models.py` and `notebooks/02_classical_ml_and_spatial_leakage.ipynb`.

## 1. Rejecting Arbitrary "Ecological Value Scores"

All predictive models target **independent, physically observable quantities** rather than invented composite scores:

1. **`canopy_structure_sar` (Primary Benchmark):** Predicts calibrated 25 m ALOS-2 PALSAR-2 L-band cross-polarized radar backscatter ($\gamma^0_{\text{HV}}$ in dB, an independent physical proxy for 3D woody trunk/branch volume) strictly from **non-SAR** optical (Sentinel-2), land-cover geometry (WorldCover), and topographic/hydrologic (DEM/TWI) features. Optical predictors come from the **baseline** composite so they are contemporaneous with the baseline-aligned SAR mosaic (see §2.1).
2. **`disturbance_susceptibility` (Temporal Anti-Leakage Benchmark):** Predicts baseline-to-recent forest canopy disturbance ($\Delta\text{NBR}$) on forested units using **strictly pre-disturbance baseline features** (zero recent-year or delta columns).
3. **`disturbance_occurrence` (Classification Progression):** Classifies whether a forested unit shows observable canopy disturbance (≥ 15% of valid Sentinel-2 pixels with $\Delta\text{NBR} \ge 0.10$) using the same strictly pre-disturbance predictors, trained with the `DummyPrior → LogisticRegression → DecisionTree → RandomForest → LightGBM` progression and scored with ROC-AUC, PR-AUC (against the positive-class prevalence), Brier score, log loss, and balanced accuracy on pooled out-of-fold probabilities.
4. **`site_potential_structure` (Abiotic Site-Index Model):** Trains strictly on mature forested units (`forest_frac >= 0.65`) using **only static abiotic site variables** (elevation, slope, TRI, TWI, waterway proximity) to estimate achievable mature woody canopy structure and 90% uncertainty intervals on open candidate restoration units.

## 2. Anti-Leakage Enforcement

- **Coordinate & ID Exclusion:** `centroid_x`, `centroid_y`, `unit_id`, `grid_row`, `grid_col`, `spatial_block_id`, `spatial_cv_fold`, `restoration_pathway`, and observer-biased GBIF columns are programmatically banned via `FORBIDDEN_FEATURE_COLS`.
- **In-Fold Preprocessing:** Median imputation and feature standardization live strictly inside scikit-learn `Pipeline` objects fitted inside each training fold.
- **Three-Way Cross-Validation Comparison:** Every model in the classical progression (`DummyBaseline → RidgeLinear → DecisionTree → RandomForest → LightGBM`) is evaluated under:
  1. `random_kfold` (exposes spatial leakage inflation),
  2. `spatial_block` (holds out geographic blocks), and
  3. `buffered_spatial_block` (holds out geographic blocks and drops training units within a buffer of held-out fold boundaries).
- **Landscape-Adaptive Block Design:** Block size defaults to the study area's own spatial autocorrelation range (first distance band where Moran's I < 0.1 across key predictors; Roberts et al. 2017), capped so each fold receives at least three blocks; the buffer is half the block size (≥ 2 planning units) and the fold count drops automatically for very small areas. The design is saved in `ecology_baseline_summary.json` and reused by Notebooks 02–03. If the cap binds, the landscape is smaller than its autocorrelation range and spatial-CV skill should be read as optimistic.
- **Temporal Anti-Leakage Contract:** Tasks flagged `pre_disturbance_only` may never use post-baseline columns (`*_recent`, `dnbr_*`, `dnd*`, `disturbed_pixel_frac`); `get_task_spec()` raises if a specification violates this (`POST_BASELINE_COLS`).
- **Residual Spatial Autocorrelation:** Global Moran's $I$ is recomputed on out-of-fold spatial residuals to detect unmodeled geographic drivers (e.g., soil depth, stand age, land-use history).

## 3. Spatially Calibrated Conformalized Quantile Regression (CQR)

Following Romano, Patterson & Candes (2019), LightGBM quantile models ($\alpha/2$, $0.50$, $1 - \alpha/2$) are trained on buffered spatial blocks and calibrated on a separate held-out spatial block to produce finite-sample conformal adjustments $\hat{q}$. Every output carries:
- Predicted median (`pred_median`)
- Spatially adaptive 90% prediction interval (`pred_ci_low`, `pred_ci_high`, `pred_ci_width`)
- Verified empirical coverage on unseen geographic blocks.

### 2.1 SAR Epoch Alignment (Why the ALOS PALSAR Year Matters)

ALOS PALSAR backscatter plays two roles: it is the *target* of `canopy_structure_sar`
and a *pre-disturbance predictor* in `disturbance_susceptibility` / `disturbance_occurrence`.
A SAR mosaic acquired **after** the baseline year would already contain the disturbance
being predicted (e.g., a 2021 mosaic for the Cascadia preset's 2019 baseline already shows
the September 2020 Holiday Farm Fire), silently inflating skill.

- `StudyAreaConfig.sar_mosaic_year()` selects the latest annual ALOS-2 mosaic that does
  **not** post-date `baseline_year` (2015–2021 on Planetary Computer).
- `load_alos_palsar()` searches that year, then *earlier* years, and only as a last resort a
  later year — recording `year` and `temporal_alignment` (`pre_or_at_baseline` /
  `post_baseline`) in `audit_summary.json` and in the cached NetCDF attributes.
- `prepare_task_dataset(..., sar_temporal_alignment=...)` drops SAR predictors (with a
  warning) from pre-disturbance tasks whenever the cached mosaic post-dates the baseline.
  `infer_sar_temporal_alignment()` also handles audit files written before epochs were
  recorded explicitly.

Consequence for Phase 5: the "current" woody structure used for the structural-deficit
carbon proxy refers to the SAR epoch (≤ baseline year), which is stated explicitly in the
optimizer's assumptions.

## 4. Statistical Inference on Model Comparisons

Point estimates of out-of-fold skill are not evidence that one model is better. Two
inferential safeguards make the comparisons scientifically defensible:

- **Paired spatial-block bootstrap (`compare_models_spatial_bootstrap`).** Whole spatial
  blocks are resampled with replacement (out-of-fold errors are spatially autocorrelated, so
  resampling single units would understate uncertainty), and every model is scored on the
  same resampled units. This yields 95% intervals for $R^2$ and for
  $\Delta R^2 = R^2(m) - R^2(\text{reference})$. A model is `credibly_better` only when the
  interval excludes zero. Classical models are compared against `RidgeLinear` (Notebook 02);
  neural models against the best classical model on identical units (Notebook 03).
- **Permutation test for Moran's I (`compute_morans_i(..., n_permutations=199)`).** Spatial
  dependence in predictors and residuals is reported with a z-score and pseudo p-value, so
  "residuals remain spatially structured" is a tested claim rather than a reading of a number.

## 5. Study-Area Boundary Effects

Rasters end at the bounding box, so forest just beyond it is invisible. Near the boundary,
interior-core fractions are inflated, distances to seed sources are overstated, and
connectivity ignores patches outside the area. Every planning unit therefore carries
`dist_to_aoi_boundary_m` and an `aoi_edge_effect` flag (centroid closer to the boundary than
the interior-edge buffer plus half a cell). Interpret flagged units with care, or pad the
bounding box beyond the decision area. Both columns are banned as ML features because they
encode position relative to an arbitrary box.
