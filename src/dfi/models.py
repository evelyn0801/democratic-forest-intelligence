"""Classical ML, spatial-leakage diagnostics, interpretability, and Conformal UQ (Phase 2).

Implements scientifically defensible, observable ecological prediction tasks
with strict anti-leakage feature whitelists:
1. ``canopy_structure_sar``: Predict independent L-band radar canopy volume
   (ALOS PALSAR HV dB) from strictly non-SAR optical, terrain, and landscape
   features.
2. ``disturbance_susceptibility``: Predict multi-year canopy disturbance
   severity (dNBR) on forested units using strictly pre-disturbance baseline
   features (zero temporal leakage).
3. ``site_potential_structure``: Predict mature forest structural potential
   purely from abiotic microsite features (elevation, slope, TRI, TWI, waterway
   proximity), enabling uncertainty-aware site-index estimation on candidate
   restoration units for Phase 5 optimization.
"""

from __future__ import annotations

import json
import os
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from sklearn.base import RegressorMixin, clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from dfi.ecology import compute_morans_i

# Explicitly banned identifier/coordinate/leakage columns that must NEVER enter X
FORBIDDEN_FEATURE_COLS: frozenset[str] = frozenset(
    {
        "unit_id",
        "grid_row",
        "grid_col",
        "centroid_x",
        "centroid_y",
        "geometry",
        "spatial_block_id",
        "spatial_cv_fold",
        "restoration_pathway",
        "restorable_area_ha",
        "is_restoration_candidate",
        "gbif_obs_count_biased",
        "gbif_species_count_biased",
    }
)


@dataclass(frozen=True)
class EcologicalTaskSpec:
    """Strict specification of an observable ecological prediction task."""

    task_id: str
    title: str
    target_col: str
    target_units: str
    feature_cols: tuple[str, ...]
    filter_forest_only: bool = False
    min_forest_frac: float = 0.0
    description: str = ""


ECOLOGICAL_TASKS: dict[str, EcologicalTaskSpec] = {
    "canopy_structure_sar": EcologicalTaskSpec(
        task_id="canopy_structure_sar",
        title="3D Woody Canopy Structure (ALOS PALSAR HV dB from Non-SAR Features)",
        target_col="sar_hv_mean_db",
        target_units="dB (gamma0 HV)",
        feature_cols=(
            "forest_frac",
            "interior_forest_frac",
            "forest_edge_m_per_ha",
            "shrub_frac",
            "grass_frac",
            "crop_frac",
            "built_frac",
            "water_frac",
            "wetland_frac",
            "shannon_lc_diversity",
            "mean_dist_to_forest_m",
            "elev_mean_m",
            "elev_std_m",
            "slope_mean_deg",
            "slope_p90_deg",
            "tri_mean_m",
            "twi_mean",
            "twi_p90",
            "ndvi_recent",
            "ndmi_recent",
            "nbr_recent",
            "evi_recent",
            "dist_to_road_m",
            "dist_to_waterway_m",
            "dist_to_protected_m",
        ),
        filter_forest_only=False,
        description=(
            "Tests whether optical reflectance, land-cover geometry, and terrain "
            "features can predict independent L-band radar woody biomass structure."
        ),
    ),
    "disturbance_susceptibility": EcologicalTaskSpec(
        task_id="disturbance_susceptibility",
        title="Forest Canopy Disturbance Severity (dNBR from Strictly Pre-Disturbance Features)",
        target_col="dnbr_mean",
        target_units="dNBR (baseline − recent)",
        feature_cols=(
            "forest_frac",
            "interior_forest_frac",
            "forest_edge_m_per_ha",
            "shannon_lc_diversity",
            "elev_mean_m",
            "elev_std_m",
            "slope_mean_deg",
            "slope_p90_deg",
            "tri_mean_m",
            "twi_mean",
            "twi_p90",
            "ndvi_base",
            "ndmi_base",
            "nbr_base",
            "evi_base",
            "sar_hv_mean_db",
            "sar_hv_std_db",
            "sar_hv_hh_ratio_db",
            "dist_to_road_m",
            "dist_to_waterway_m",
            "dist_to_protected_m",
        ),
        filter_forest_only=True,
        min_forest_frac=0.40,
        description=(
            "Predicts baseline-to-recent canopy disturbance severity (windthrow, "
            "pests, fire, drought) using strictly pre-disturbance predictors "
            "(zero temporal leakage from recent imagery)."
        ),
    ),
    "site_potential_structure": EcologicalTaskSpec(
        task_id="site_potential_structure",
        title="Abiotic Site-Index Woody Potential (Mature Forest HV dB from Terrain & Hydrology)",
        target_col="sar_hv_mean_db",
        target_units="dB (expected mature forest HV)",
        feature_cols=(
            "elev_mean_m",
            "elev_std_m",
            "slope_mean_deg",
            "slope_p90_deg",
            "tri_mean_m",
            "twi_mean",
            "twi_p90",
            "dist_to_waterway_m",
        ),
        filter_forest_only=True,
        min_forest_frac=0.65,
        description=(
            "Trained strictly on intact/mature forested units using static abiotic "
            "site factors to estimate achievable woody canopy structure on open "
            "candidate restoration units without relying on current tree cover."
        ),
    ),
}


def get_task_spec(task_id: str) -> EcologicalTaskSpec:
    """Retrieve a verified ecological task specification and enforce anti-leakage checks."""
    if task_id not in ECOLOGICAL_TASKS:
        raise KeyError(f"Unknown task_id {task_id!r}. Choose from {sorted(ECOLOGICAL_TASKS)}.")
    spec = ECOLOGICAL_TASKS[task_id]
    overlap = FORBIDDEN_FEATURE_COLS.intersection(spec.feature_cols)
    if overlap or spec.target_col in spec.feature_cols:
        raise AssertionError(f"Leakage detected in task {task_id!r}: {overlap}")
    return spec


def prepare_task_dataset(
    units_gdf: gpd.GeoDataFrame,
    task_id: str = "canopy_structure_sar",
    min_s2_obs: int = 1,
) -> tuple[gpd.GeoDataFrame, list[str], EcologicalTaskSpec]:
    """Filter planning units and validate feature/target columns for a task."""
    spec = get_task_spec(task_id)
    available_features = [c for c in spec.feature_cols if c in units_gdf.columns]
    if not available_features:
        raise ValueError(f"None of the required feature columns for {task_id!r} exist in units_gdf.")

    df = units_gdf.copy()
    mask = np.isfinite(df[spec.target_col].to_numpy(dtype=np.float64))
    if "s2_median_valid_obs" in df.columns:
        mask &= df["s2_median_valid_obs"].fillna(0).to_numpy() >= min_s2_obs
    if spec.filter_forest_only:
        mask &= df["forest_frac"].to_numpy() >= spec.min_forest_frac
    # Drop all-NaN feature columns (e.g., if OSM roads/protected areas were empty)
    df = df.loc[mask].reset_index(drop=True)
    usable_features = [c for c in available_features if df[c].notna().mean() >= 0.25]
    return df, usable_features, spec


# Cap worker threads cleanly to prevent nested OpenMP/joblib oversubscription
DEFAULT_N_JOBS: int = min(4, os.cpu_count() or 2)


def build_classical_model_registry(seed: int = 42, n_jobs: int = DEFAULT_N_JOBS) -> dict[str, Pipeline]:
    """Return the standardized 5-model classical progression (Baseline -> LightGBM).

    Every preprocessing step (median imputation, standardization) lives strictly
    inside the scikit-learn Pipeline so it is fitted ONLY on each training fold.
    """
    return {
        "DummyBaseline": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("model", DummyRegressor(strategy="mean")),
            ]
        ),
        "RidgeLinear": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=10.0)),
            ]
        ),
        "DecisionTree": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    DecisionTreeRegressor(
                        max_depth=6,
                        min_samples_leaf=20,
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "RandomForest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=200,
                        max_depth=14,
                        min_samples_leaf=5,
                        n_jobs=n_jobs,
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "LightGBM": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    LGBMRegressor(
                        n_estimators=250,
                        learning_rate=0.05,
                        num_leaves=31,
                        min_child_samples=20,
                        subsample=0.8,
                        subsample_freq=1,
                        colsample_bytree=0.8,
                        random_state=seed,
                        n_jobs=n_jobs,
                        verbose=-1,
                    ),
                ),
            ]
        ),
    }


def make_cv_splits(
    df: pd.DataFrame,
    scheme: str,
    n_splits: int = 5,
    buffer_m: float = 500.0,
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate train/test index pairs for Random, Spatial Block, or Buffered Spatial CV.

    Parameters
    ----------
    scheme:
        - ``"random_kfold"``: Standard shuffled K-fold (demonstrates spatial leakage).
        - ``"spatial_block"``: Holds out entire geographic blocks (`spatial_cv_fold`).
        - ``"buffered_spatial_block"``: Holds out entire geographic blocks AND removes
          any training unit within ``buffer_m`` meters of the held-out validation fold
          to eliminate boundary adjacency leakage.
    """
    n = len(df)
    if scheme == "random_kfold":
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
        return [(tr, va) for tr, va in kf.split(np.arange(n))]

    if "spatial_cv_fold" not in df.columns:
        raise ValueError("df must contain 'spatial_cv_fold' from Phase 1 assign_spatial_blocks().")

    folds = df["spatial_cv_fold"].to_numpy()
    unique_folds = sorted(int(f) for f in np.unique(folds))
    coords = np.column_stack([df["centroid_x"].to_numpy(dtype=np.float64), df["centroid_y"].to_numpy(dtype=np.float64)])

    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for f in unique_folds:
        val_idx = np.flatnonzero(folds == f)
        train_idx = np.flatnonzero(folds != f)
        if len(val_idx) == 0 or len(train_idx) == 0:
            continue
        if scheme == "buffered_spatial_block" and buffer_m > 0:
            val_tree = cKDTree(coords[val_idx])
            dists, _ = val_tree.query(coords[train_idx], k=1)
            keep = dists > float(buffer_m)
            # Guard against extreme small grids where buffer removes almost everything
            if keep.sum() >= max(20, int(0.15 * len(train_idx))):
                train_idx = train_idx[keep]
        elif scheme != "spatial_block":
            raise ValueError(f"Unknown CV scheme {scheme!r}")
        splits.append((train_idx, val_idx))
    return splits


def evaluate_cv_scheme(
    df: gpd.GeoDataFrame,
    feature_cols: list[str],
    target_col: str,
    models: dict[str, RegressorMixin],
    scheme: str,
    buffer_m: float = 500.0,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Evaluate all candidate models under a specified cross-validation scheme."""
    X = df[feature_cols].copy()
    y = df[target_col].to_numpy(dtype=np.float64)
    splits = make_cv_splits(df, scheme=scheme, buffer_m=buffer_m, seed=seed)

    records: list[dict[str, Any]] = []
    oof_preds: dict[str, np.ndarray] = {}

    for model_name, estimator in models.items():
        preds = np.full(len(df), np.nan, dtype=np.float64)
        fold_r2s: list[float] = []
        fold_rmses: list[float] = []
        train_secs = 0.0
        infer_secs = 0.0
        n_train_mean: list[int] = []

        for tr_idx, va_idx in splits:
            m = clone(estimator)
            X_tr, y_tr = X.iloc[tr_idx], y[tr_idx]
            X_va, y_va = X.iloc[va_idx], y[va_idx]
            n_train_mean.append(len(tr_idx))

            t0 = time.perf_counter()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m.fit(X_tr, y_tr)
            train_secs += time.perf_counter() - t0

            t1 = time.perf_counter()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                va_pred = m.predict(X_va)
            infer_secs += time.perf_counter() - t1

            preds[va_idx] = va_pred
            fold_r2s.append(float(r2_score(y_va, va_pred)))
            fold_rmses.append(float(root_mean_squared_error(y_va, va_pred)))

        valid = np.isfinite(preds)
        oof_r2 = float(r2_score(y[valid], preds[valid]))
        oof_rmse = float(root_mean_squared_error(y[valid], preds[valid]))
        oof_mae = float(mean_absolute_error(y[valid], preds[valid]))
        rho, _ = spearmanr(y[valid], preds[valid])
        rho_val = float(rho) if np.isfinite(rho) else 0.0

        # Residual Moran's I diagnostic on out-of-fold spatial errors
        tmp = df[["centroid_x", "centroid_y"]].copy()
        tmp["oof_residual"] = y - preds
        res_moran = compute_morans_i(tmp, "oof_residual")["morans_i"]

        oof_preds[model_name] = preds
        records.append(
            {
                "cv_scheme": scheme,
                "model": model_name,
                "oof_r2": round(oof_r2, 4),
                "fold_r2_mean": round(float(np.mean(fold_r2s)), 4),
                "fold_r2_std": round(float(np.std(fold_r2s)), 4),
                "oof_rmse": round(oof_rmse, 4),
                "oof_mae": round(oof_mae, 4),
                "spearman_rho": round(rho_val, 4),
                "residual_morans_i": round(float(res_moran), 4) if np.isfinite(res_moran) else np.nan,
                "mean_train_rows": round(float(np.mean(n_train_mean))),
                "total_train_sec": round(train_secs, 3),
                "total_infer_sec": round(infer_secs, 4),
            }
        )

    return pd.DataFrame(records), oof_preds


def run_spatial_leakage_benchmark(
    df: gpd.GeoDataFrame,
    feature_cols: list[str],
    target_col: str,
    buffer_m: float = 500.0,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, np.ndarray]]]:
    """Compare Random K-Fold, Spatial Block CV, and Buffered Spatial Block CV.

    Returns
    -------
    metrics_df:
        Full per-scheme, per-model evaluation table.
    leakage_df:
        Direct leakage inflation summary per model comparing Random vs. Spatial
        and Buffered Spatial CV (``delta_r2_leakage``, ``rmse_inflation_ratio``).
    oof_by_scheme:
        Nested dict ``scheme -> model_name -> OOF prediction array``.
    """
    models = build_classical_model_registry(seed=seed)
    all_frames: list[pd.DataFrame] = []
    oof_by_scheme: dict[str, dict[str, np.ndarray]] = {}

    for scheme in ("random_kfold", "spatial_block", "buffered_spatial_block"):
        res_df, oof = evaluate_cv_scheme(
            df,
            feature_cols=feature_cols,
            target_col=target_col,
            models=models,
            scheme=scheme,
            buffer_m=buffer_m,
            seed=seed,
        )
        all_frames.append(res_df)
        oof_by_scheme[scheme] = oof

    metrics_df = pd.concat(all_frames, ignore_index=True)

    # Pivot leakage diagnostics cleanly
    rand = metrics_df[metrics_df["cv_scheme"] == "random_kfold"].set_index("model")
    spat = metrics_df[metrics_df["cv_scheme"] == "spatial_block"].set_index("model")
    buff = metrics_df[metrics_df["cv_scheme"] == "buffered_spatial_block"].set_index("model")

    leak_rows = []
    for model_name in models:
        r_r2, s_r2, b_r2 = rand.loc[model_name, "oof_r2"], spat.loc[model_name, "oof_r2"], buff.loc[model_name, "oof_r2"]
        r_rm, b_rm = rand.loc[model_name, "oof_rmse"], buff.loc[model_name, "oof_rmse"]
        leak_rows.append(
            {
                "model": model_name,
                "random_r2": r_r2,
                "spatial_r2": s_r2,
                "buffered_spatial_r2": b_r2,
                "r2_leakage_inflation": round(float(r_r2 - b_r2), 4),
                "random_rmse": r_rm,
                "buffered_spatial_rmse": b_rm,
                "rmse_inflation_ratio": round(float(b_rm / max(r_rm, 1e-9)), 3),
                "buffered_residual_morans_i": buff.loc[model_name, "residual_morans_i"],
            }
        )
    leakage_df = pd.DataFrame(leak_rows)
    return metrics_df, leakage_df, oof_by_scheme


def fit_spatial_conformal_quantile_intervals(
    df: gpd.GeoDataFrame,
    feature_cols: list[str],
    target_col: str,
    alpha: float = 0.10,
    buffer_m: float = 500.0,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute spatially calibrated Conformalized Quantile Regression (CQR) intervals.

    Follows Romano, Patterson & Candes (2019) adapted to Spatial Block CV:
    - For each held-out spatial fold, fits LightGBM median (0.50), lower
      (``alpha/2``), and upper (``1 - alpha/2``) quantile models strictly on
      training spatial blocks (splitting 1 internal spatial block as calibration
      set to compute the finite-sample conformal adjustment ``q_hat``).
    - Produces spatially adaptive ``(1 - alpha)`` prediction intervals and
      reports empirical out-of-sample spatial coverage and interval width.
    """
    X = df[feature_cols].copy()
    y = df[target_col].to_numpy(dtype=np.float64)
    folds = df["spatial_cv_fold"].to_numpy()
    unique_folds = sorted(int(f) for f in np.unique(folds))
    coords = np.column_stack(
        [df["centroid_x"].to_numpy(dtype=np.float64), df["centroid_y"].to_numpy(dtype=np.float64)]
    )

    pred_med = np.full(len(df), np.nan, dtype=np.float64)
    pred_lo = np.full(len(df), np.nan, dtype=np.float64)
    pred_hi = np.full(len(df), np.nan, dtype=np.float64)
    q_hats: list[float] = []

    def _make_q_pipe(q: float) -> Pipeline:
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    LGBMRegressor(
                        objective="quantile",
                        alpha=q,
                        n_estimators=220,
                        learning_rate=0.05,
                        num_leaves=23,
                        min_child_samples=20,
                        subsample=0.8,
                        subsample_freq=1,
                        colsample_bytree=0.8,
                        random_state=seed,
                        n_jobs=DEFAULT_N_JOBS,
                        verbose=-1,
                    ),
                ),
            ]
        )

    for idx_pos, test_fold in enumerate(unique_folds):
        # Pick one distinct spatial fold as internal calibration fold
        cal_fold = unique_folds[(idx_pos + 1) % len(unique_folds)]
        test_idx = np.flatnonzero(folds == test_fold)
        cal_idx = np.flatnonzero(folds == cal_fold)
        tr_idx = np.flatnonzero((folds != test_fold) & (folds != cal_fold))

        if len(tr_idx) < 30 or len(cal_idx) < 10 or len(test_idx) == 0:
            continue

        # Buffer training fold away from both test and calibration fold boundaries
        if buffer_m > 0:
            excl_tree = cKDTree(coords[np.concatenate([test_idx, cal_idx])])
            d_tr, _ = excl_tree.query(coords[tr_idx], k=1)
            keep = d_tr > float(buffer_m)
            if keep.sum() >= max(25, int(0.20 * len(tr_idx))):
                tr_idx = tr_idx[keep]

        m_lo = _make_q_pipe(alpha / 2.0)
        m_med = _make_q_pipe(0.50)
        m_hi = _make_q_pipe(1.0 - alpha / 2.0)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m_lo.fit(X.iloc[tr_idx], y[tr_idx])
            m_med.fit(X.iloc[tr_idx], y[tr_idx])
            m_hi.fit(X.iloc[tr_idx], y[tr_idx])

            cal_lo = m_lo.predict(X.iloc[cal_idx])
            cal_hi = m_hi.predict(X.iloc[cal_idx])
            test_lo = m_lo.predict(X.iloc[test_idx])
            test_med = m_med.predict(X.iloc[test_idx])
            test_hi = m_hi.predict(X.iloc[test_idx])

        # Enforce non-crossing quantiles before conformal calibration
        cal_lo_c = np.minimum(cal_lo, cal_hi)
        cal_hi_c = np.maximum(cal_lo, cal_hi)
        test_lo_c = np.minimum(test_lo, test_hi)
        test_hi_c = np.maximum(test_lo, test_hi)

        # CQR nonconformity scores on held-out calibration spatial block
        scores = np.maximum(cal_lo_c - y[cal_idx], y[cal_idx] - cal_hi_c)
        n_cal = len(scores)
        q_level = min(1.0, np.ceil((1.0 - alpha) * (n_cal + 1)) / n_cal)
        q_hat = float(np.quantile(scores, q_level, method="higher"))
        q_hats.append(q_hat)

        pred_med[test_idx] = test_med
        pred_lo[test_idx] = test_lo_c - q_hat
        pred_hi[test_idx] = test_hi_c + q_hat

    valid = np.isfinite(pred_lo) & np.isfinite(pred_hi)
    covered = (y[valid] >= pred_lo[valid]) & (y[valid] <= pred_hi[valid])
    widths = pred_hi[valid] - pred_lo[valid]

    uq_df = pd.DataFrame(
        {
            "unit_id": df["unit_id"].to_numpy(),
            "y_true": y,
            "pred_median": np.round(pred_med, 4),
            "pred_ci_low": np.round(pred_lo, 4),
            "pred_ci_high": np.round(pred_hi, 4),
            "pred_ci_width": np.round(pred_hi - pred_lo, 4),
            "abs_error": np.round(np.abs(y - pred_med), 4),
            "covered": np.where(valid, (y >= pred_lo) & (y <= pred_hi), False),
        }
    )
    summary = {
        "target_coverage": round(1.0 - alpha, 3),
        "empirical_spatial_coverage": round(float(covered.mean()), 4) if len(covered) else None,
        "mean_interval_width": round(float(np.mean(widths)), 4) if len(widths) else None,
        "median_interval_width": round(float(np.median(widths)), 4) if len(widths) else None,
        "mean_conformal_q_hat": round(float(np.mean(q_hats)), 4) if q_hats else None,
        "n_evaluated": int(valid.sum()),
    }
    return uq_df, summary


def predict_site_potential_for_candidates(
    units_gdf: gpd.GeoDataFrame,
    alpha: float = 0.10,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Estimate abiotic mature-forest structural potential (+ CQR uncertainty) for all units.

    Trains LightGBM quantile regressors strictly on existing intact/mature
    forested units (``forest_frac >= 0.65``) using only static abiotic microsite
    variables (elevation, slope, TRI, TWI, waterway distance), then predicts
    achievable woody structure and 90% conformal uncertainty bands across every
    planning unit — feeding a physically grounded, uncertainty-aware biomass
    potential layer into Phase 5 multi-objective optimization.
    """
    forest_df, feat_cols, spec = prepare_task_dataset(units_gdf, task_id="site_potential_structure")
    if len(forest_df) < 60:
        raise ValueError(f"Too few mature forest units ({len(forest_df)}) to fit site-potential model.")

    # Spatial conformal calibration on forested units first to quantify honest UQ
    _, uq_meta = fit_spatial_conformal_quantile_intervals(
        forest_df, feat_cols, spec.target_col, alpha=alpha, buffer_m=500.0, seed=seed
    )
    q_hat = float(uq_meta["mean_conformal_q_hat"] or 0.0)

    # Fit final ensemble on all forested units to project abiotic potential onto all units
    X_all = units_gdf[feat_cols].copy()
    X_tr = forest_df[feat_cols].copy()
    y_tr = forest_df[spec.target_col].to_numpy(dtype=np.float64)

    def _fit_predict(q: float) -> np.ndarray:
        pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    LGBMRegressor(
                        objective="quantile",
                        alpha=q,
                        n_estimators=200,
                        learning_rate=0.05,
                        num_leaves=15,
                        min_child_samples=25,
                        subsample=0.8,
                        subsample_freq=1,
                        random_state=seed,
                        n_jobs=DEFAULT_N_JOBS,
                        verbose=-1,
                    ),
                ),
            ]
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pipe.fit(X_tr, y_tr)
            return pipe.predict(X_all)

    med = _fit_predict(0.50)
    lo = _fit_predict(alpha / 2.0)
    hi = _fit_predict(1.0 - alpha / 2.0)
    lo_c = np.minimum(lo, hi) - q_hat
    hi_c = np.maximum(lo, hi) + q_hat

    # Structural deficit = expected mature forest HV (dB) minus current HV (dB)
    cur_hv = units_gdf["sar_hv_mean_db"].to_numpy(dtype=np.float64)
    deficit = np.maximum(0.0, med - cur_hv)

    out_df = pd.DataFrame(
        {
            "unit_id": units_gdf["unit_id"].to_numpy(),
            "site_potential_hv_db": np.round(med, 3),
            "site_potential_ci_low_db": np.round(lo_c, 3),
            "site_potential_ci_high_db": np.round(hi_c, 3),
            "site_potential_ci_width_db": np.round(hi_c - lo_c, 3),
            "structural_deficit_db": np.round(np.nan_to_num(deficit, nan=0.0), 3),
        }
    )
    meta = {
        "n_mature_forest_training_units": len(forest_df),
        "abiotic_features_used": feat_cols,
        **uq_meta,
    }
    return out_df, meta


def compute_feature_importance(
    df: gpd.GeoDataFrame,
    feature_cols: list[str],
    target_col: str,
    seed: int = 42,
) -> pd.DataFrame:
    """Compute LightGBM SHAP mean |impact| and spatial held-out permutation importance."""
    X = df[feature_cols].copy()
    y = df[target_col].to_numpy(dtype=np.float64)

    # Fit on folds 0..3, evaluate permutation importance strictly on held-out spatial fold 4
    folds = df["spatial_cv_fold"].to_numpy()
    holdout_fold = int(np.max(folds))
    tr_mask = folds != holdout_fold
    va_mask = folds == holdout_fold

    pipe = build_classical_model_registry(seed=seed)["LightGBM"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe.fit(X.loc[tr_mask], y[tr_mask])
        perm = permutation_importance(
            pipe,
            X.loc[va_mask],
            y[va_mask],
            n_repeats=8,
            random_state=seed,
            scoring="neg_root_mean_squared_error",
            n_jobs=1,
        )

    # Compute exact TreeSHAP on held-out spatial fold
    shap_mean_abs = np.full(len(feature_cols), np.nan, dtype=np.float64)
    try:
        import shap

        X_va_imp = pd.DataFrame(
            pipe.named_steps["imputer"].transform(X.loc[va_mask]),
            columns=feature_cols,
        )
        explainer = shap.TreeExplainer(pipe.named_steps["model"])
        shap_vals = explainer.shap_values(X_va_imp)
        shap_mean_abs = np.mean(np.abs(shap_vals), axis=0)
    except (ImportError, ValueError, RuntimeError) as exc:
        warnings.warn(f"SHAP explanation skipped ({exc}); using spatial permutation importance.", stacklevel=2)

    imp_df = pd.DataFrame(
        {
            "feature": feature_cols,
            "shap_mean_abs": np.round(shap_mean_abs, 5),
            "perm_rmse_increase": np.round(perm.importances_mean, 5),
            "perm_std": np.round(perm.importances_std, 5),
        }
    ).sort_values("perm_rmse_increase", ascending=False).reset_index(drop=True)
    return imp_df


def save_classical_ml_artifacts(
    study_id: str,
    predictions_gdf: gpd.GeoDataFrame,
    benchmark_payload: dict[str, Any],
    output_dir: str | Path,
) -> dict[str, Path]:
    """Persist Phase 2 classical ML predictions, CQR uncertainty maps, and benchmarks."""
    out_dir = Path(output_dir) / study_id
    out_dir.mkdir(parents=True, exist_ok=True)

    pred_path = out_dir / "ml_predictions_classical.parquet"
    bench_path = out_dir / "ml_classical_benchmark.json"

    predictions_gdf.to_parquet(pred_path)
    bench_path.write_text(json.dumps(benchmark_payload, indent=2), encoding="utf-8")
    return {"predictions": pred_path, "benchmark": bench_path}
