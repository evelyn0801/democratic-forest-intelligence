# Machine Learning Methodology, Spatial Leakage, and Uncertainty Quantification

This document specifies the Phase 2 scientific modeling standards implemented in `src/dfi/models.py` and `notebooks/02_classical_ml_and_spatial_leakage.ipynb`.

## 1. Rejecting Arbitrary "Ecological Value Scores"

All predictive models target **independent, physically observable quantities** rather than invented composite scores:

1. **`canopy_structure_sar` (Primary Benchmark):** Predicts calibrated 25 m ALOS-2 PALSAR-2 L-band cross-polarized radar backscatter ($\gamma^0_{\text{HV}}$ in dB, an independent physical proxy for 3D woody trunk/branch volume) strictly from **non-SAR** optical (Sentinel-2), land-cover geometry (WorldCover), and topographic/hydrologic (DEM/TWI) features.
2. **`disturbance_susceptibility` (Temporal Anti-Leakage Benchmark):** Predicts baseline-to-recent forest canopy disturbance ($\Delta\text{NBR}$) on forested units using **strictly pre-disturbance baseline features** (zero recent-year or delta columns).
3. **`site_potential_structure` (Abiotic Site-Index Model):** Trains strictly on mature forested units (`forest_frac >= 0.65`) using **only static abiotic site variables** (elevation, slope, TRI, TWI, waterway proximity) to estimate achievable mature woody canopy structure and 90% uncertainty intervals on open candidate restoration units.

## 2. Anti-Leakage Enforcement

- **Coordinate & ID Exclusion:** `centroid_x`, `centroid_y`, `unit_id`, `grid_row`, `grid_col`, `spatial_block_id`, `spatial_cv_fold`, `restoration_pathway`, and observer-biased GBIF columns are programmatically banned via `FORBIDDEN_FEATURE_COLS`.
- **In-Fold Preprocessing:** Median imputation and feature standardization live strictly inside scikit-learn `Pipeline` objects fitted inside each training fold.
- **Three-Way Cross-Validation Comparison:** Every model in the classical progression (`DummyBaseline → RidgeLinear → DecisionTree → RandomForest → LightGBM`) is evaluated under:
  1. `random_kfold` (exposes spatial leakage inflation),
  2. `spatial_block` (holds out 3 km geographic blocks), and
  3. `buffered_spatial_block` (holds out 3 km geographic blocks and drops training units within 500 m of held-out fold boundaries).
- **Residual Spatial Autocorrelation:** Global Moran's $I$ is recomputed on out-of-fold spatial residuals to detect unmodeled geographic drivers (e.g., soil depth, stand age, land-use history).

## 3. Spatially Calibrated Conformalized Quantile Regression (CQR)

Following Romano, Patterson & Candes (2019), LightGBM quantile models ($\alpha/2$, $0.50$, $1 - \alpha/2$) are trained on buffered spatial blocks and calibrated on a separate held-out spatial block to produce finite-sample conformal adjustments $\hat{q}$. Every output carries:
- Predicted median (`pred_median`)
- Spatially adaptive 90% prediction interval (`pred_ci_low`, `pred_ci_high`, `pred_ci_width`)
- Verified empirical coverage on unseen geographic blocks.
