"""Classical ML, spatial-leakage diagnostics, interpretability, and Conformal UQ (Phase 2).

Implements scientifically defensible, observable ecological prediction tasks
with strict anti-leakage feature whitelists:
1. ``canopy_structure_sar``: Predict independent L-band radar canopy volume
   (ALOS PALSAR HV dB) from strictly non-SAR optical, terrain, and landscape
   features observed in the same (baseline) epoch as the SAR mosaic.
2. ``disturbance_susceptibility``: Predict multi-year canopy disturbance
   severity (dNBR) on forested units using strictly pre-disturbance baseline
   features (zero temporal leakage).
3. ``site_potential_structure``: Predict mature forest structural potential
   purely from abiotic microsite features (elevation, slope, TRI, TWI, waterway
   proximity), enabling uncertainty-aware site-index estimation on candidate
   restoration units for Phase 5 optimization.
4. ``disturbance_occurrence`` (classification): Predict whether a forested
   unit experiences observable canopy disturbance (disturbed-pixel fraction
   above a threshold) from strictly pre-disturbance features, using the
   Logistic Regression -> Decision Tree -> Random Forest -> Gradient Boosting
   progression with calibrated probabilistic metrics (ROC-AUC, PR-AUC, Brier).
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
from lightgbm import LGBMClassifier, LGBMRegressor
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from sklearn.base import RegressorMixin, clone
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from dfi.ecology import compute_morans_i
from dfi.utils import log_experiment, write_json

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
        # Position relative to the arbitrary bounding box is a coordinate proxy, not ecology
        "dist_to_aoi_boundary_m",
        "aoi_edge_effect",
    }
)


# Columns that are only observable AFTER the baseline epoch (recent imagery or
# baseline->recent change). They must never predict a baseline->recent outcome.
POST_BASELINE_COLS: frozenset[str] = frozenset(
    {
        "ndvi_recent",
        "ndmi_recent",
        "nbr_recent",
        "evi_recent",
        "dnbr_mean",
        "dnbr_p90",
        "dndmi_mean",
        "dndvi_mean",
        "disturbed_pixel_frac",
    }
)

# SAR-derived columns. Their epoch is the ALOS PALSAR mosaic year recorded by
# ``dfi.data.load_alos_palsar`` (``temporal_alignment`` metadata).
SAR_FEATURE_PREFIX = "sar_"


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
    task_type: str = "regression"  # "regression" | "classification"
    positive_threshold: float | None = None  # classification: y = target >= threshold
    pre_disturbance_only: bool = False  # predictors must pre-date the outcome window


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
            "ndvi_base",
            "ndmi_base",
            "nbr_base",
            "evi_base",
            "dist_to_road_m",
            "dist_to_waterway_m",
            "dist_to_protected_m",
        ),
        filter_forest_only=False,
        description=(
            "Tests whether optical reflectance, land-cover geometry, and terrain "
            "features can predict independent L-band radar woody biomass structure. "
            "Optical predictors come from the baseline composite so they are "
            "contemporaneous with the (baseline-aligned) ALOS PALSAR mosaic."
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
            "(zero temporal leakage from recent imagery; SAR predictors are "
            "dropped automatically if the SAR epoch post-dates the baseline)."
        ),
        pre_disturbance_only=True,
    ),
    "disturbance_occurrence": EcologicalTaskSpec(
        task_id="disturbance_occurrence",
        title="Forest Canopy Disturbance Occurrence (Binary, from Pre-Disturbance Features)",
        target_col="disturbed_pixel_frac",
        target_units="P(disturbed-pixel fraction >= 0.15)",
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
            "Classifies whether a forested planning unit shows observable canopy "
            "disturbance (>= 15% of valid Sentinel-2 pixels with dNBR >= 0.10) between "
            "the baseline and recent epochs, using strictly pre-disturbance predictors. "
            "Evaluated with the Logistic -> Tree -> Forest -> Boosting progression."
        ),
        task_type="classification",
        positive_threshold=0.15,
        pre_disturbance_only=True,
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
    if spec.pre_disturbance_only:
        temporal = POST_BASELINE_COLS.intersection(spec.feature_cols)
        if temporal:
            raise AssertionError(
                f"Temporal leakage in task {task_id!r}: post-baseline predictors {sorted(temporal)}"
            )
    if spec.task_type not in {"regression", "classification"}:
        raise ValueError(f"Unknown task_type {spec.task_type!r} for task {task_id!r}.")
    if spec.task_type == "classification" and spec.positive_threshold is None:
        raise ValueError(f"Classification task {task_id!r} requires positive_threshold.")
    return spec


def infer_sar_temporal_alignment(audit_doc: dict[str, Any] | None) -> str | None:
    """Infer whether the cached SAR mosaic pre-dates the baseline from ``audit_summary.json``.

    Returns ``"pre_or_at_baseline"``, ``"post_baseline"``, or ``None`` when the
    audit document does not carry enough information. Works with audit files
    written before SAR epochs were recorded explicitly (``requested_year`` only).
    """
    if not isinstance(audit_doc, dict):
        return None
    audit = audit_doc.get("audit", audit_doc)
    sar_meta = audit.get("alos_palsar_meta", {}) if isinstance(audit, dict) else {}
    if not isinstance(sar_meta, dict):
        return None
    if sar_meta.get("temporal_alignment"):
        return str(sar_meta["temporal_alignment"])
    sar_year = sar_meta.get("year", sar_meta.get("requested_year"))
    study = audit_doc.get("study_area", {})
    baseline = sar_meta.get("baseline_year", study.get("baseline_year") if isinstance(study, dict) else None)
    if sar_year is None or baseline is None:
        return None
    return "post_baseline" if int(sar_year) > int(baseline) else "pre_or_at_baseline"


def resolve_spatial_buffer_m(
    study_dir: str | Path,
    requested_m: float | None = 0.0,
    default_m: float = 500.0,
) -> float:
    """Return the spatial-CV buffer for a study area.

    A positive ``requested_m`` wins. Otherwise the landscape-adaptive buffer
    recommended in Phase 1 (``ecology_baseline_summary.json`` -> ``spatial_cv``)
    is used, so classical (Notebook 02) and deep (Notebook 03) models are
    evaluated on identical, area-appropriate splits; ``default_m`` is the last
    resort for older caches.
    """
    if requested_m is not None and float(requested_m) > 0:
        return float(requested_m)
    summary_path = Path(study_dir) / "ecology_baseline_summary.json"
    if summary_path.exists():
        try:
            design = json.loads(summary_path.read_text(encoding="utf-8")).get("spatial_cv", {})
            buffer_m = float(design.get("buffer_m") or 0.0)
            if buffer_m > 0:
                return buffer_m
        except (json.JSONDecodeError, OSError, TypeError, ValueError):
            pass
    return float(default_m)


def task_target(df: pd.DataFrame, spec: EcologicalTaskSpec) -> np.ndarray:
    """Return the modeling target ``y`` (binary int labels for classification tasks)."""
    raw = df[spec.target_col].to_numpy(dtype=np.float64)
    if spec.task_type == "classification":
        return (raw >= float(spec.positive_threshold)).astype(np.int64)
    return raw


def prepare_task_dataset(
    units_gdf: gpd.GeoDataFrame,
    task_id: str = "canopy_structure_sar",
    min_s2_obs: int = 1,
    sar_temporal_alignment: str | None = None,
) -> tuple[gpd.GeoDataFrame, list[str], EcologicalTaskSpec]:
    """Filter planning units and validate feature/target columns for a task.

    Parameters
    ----------
    sar_temporal_alignment:
        ``"post_baseline"`` when the ALOS PALSAR mosaic was acquired after the
        baseline year (see :func:`infer_sar_temporal_alignment`). For tasks that
        must use strictly pre-disturbance predictors, SAR features are then
        dropped with a warning instead of silently leaking the outcome.
    """
    spec = get_task_spec(task_id)
    available_features = [c for c in spec.feature_cols if c in units_gdf.columns]
    if spec.pre_disturbance_only and sar_temporal_alignment == "post_baseline":
        dropped = [c for c in available_features if c.startswith(SAR_FEATURE_PREFIX)]
        if dropped:
            warnings.warn(
                f"Dropping SAR predictors {dropped} from {task_id!r}: the SAR mosaic "
                "post-dates the baseline year and would leak disturbance information.",
                UserWarning,
                stacklevel=2,
            )
            available_features = [c for c in available_features if c not in dropped]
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


def build_classical_classifier_registry(
    seed: int = 42, n_jobs: int = DEFAULT_N_JOBS
) -> dict[str, Pipeline]:
    """Return the 5-model classification progression (prior -> Logistic -> ... -> LightGBM).

    Mirrors :func:`build_classical_model_registry` for binary ecological
    outcomes. All preprocessing lives inside each Pipeline (fit per training
    fold only). Class imbalance is handled with balanced class weights rather
    than resampling, so out-of-fold probabilities remain comparable.
    """
    return {
        "DummyPrior": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("model", DummyClassifier(strategy="prior")),
            ]
        ),
        "LogisticRegression": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000)),
            ]
        ),
        "DecisionTree": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    DecisionTreeClassifier(
                        max_depth=6, min_samples_leaf=20, class_weight="balanced", random_state=seed
                    ),
                ),
            ]
        ),
        "RandomForest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=14,
                        min_samples_leaf=5,
                        class_weight="balanced_subsample",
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
                    LGBMClassifier(
                        n_estimators=250,
                        learning_rate=0.05,
                        num_leaves=31,
                        min_child_samples=20,
                        subsample=0.8,
                        subsample_freq=1,
                        colsample_bytree=0.8,
                        class_weight="balanced",
                        random_state=seed,
                        n_jobs=n_jobs,
                        verbose=-1,
                    ),
                ),
            ]
        ),
    }


def _positive_proba(model: Any, x: pd.DataFrame, n_rows: int) -> np.ndarray:
    """Return P(y=1) even when a training fold contained a single class."""
    proba = model.predict_proba(x)
    classes = list(getattr(model, "classes_", []))
    if 1 in classes:
        return proba[:, classes.index(1)].astype(np.float64)
    return np.zeros(n_rows, dtype=np.float64)


def evaluate_classification_cv(
    df: gpd.GeoDataFrame,
    feature_cols: list[str],
    spec: EcologicalTaskSpec,
    scheme: str = "buffered_spatial_block",
    buffer_m: float = 500.0,
    seed: int = 42,
    models: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Evaluate the classifier progression for a binary task under a CV scheme.

    Metrics are computed on pooled out-of-fold probabilities (robust when a
    spatial fold contains a single class): ROC-AUC, PR-AUC (average precision,
    compared against the positive-class prevalence), Brier score, log loss,
    and balanced accuracy at p >= 0.5.
    """
    if spec.task_type != "classification":
        raise ValueError(f"Task {spec.task_id!r} is not a classification task.")
    registry = models or build_classical_classifier_registry(seed=seed)
    X = df[feature_cols].copy()
    y = task_target(df, spec)
    if len(np.unique(y)) < 2:
        raise ValueError(
            f"Task {spec.task_id!r} has a single class (prevalence={y.mean():.3f}); "
            "adjust positive_threshold or the study period."
        )
    splits = make_cv_splits(df, scheme=scheme, buffer_m=buffer_m, seed=seed)
    prevalence = float(y.mean())

    records: list[dict[str, Any]] = []
    oof: dict[str, np.ndarray] = {}
    for model_name, estimator in registry.items():
        proba = np.full(len(df), np.nan, dtype=np.float64)
        train_secs = 0.0
        infer_secs = 0.0
        for tr_idx, va_idx in splits:
            m = clone(estimator)
            t0 = time.perf_counter()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m.fit(X.iloc[tr_idx], y[tr_idx])
            train_secs += time.perf_counter() - t0
            t1 = time.perf_counter()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                proba[va_idx] = _positive_proba(m, X.iloc[va_idx], len(va_idx))
            infer_secs += time.perf_counter() - t1

        valid = np.isfinite(proba)
        yv, pv = y[valid], np.clip(proba[valid], 1e-6, 1.0 - 1e-6)
        two_classes = len(np.unique(yv)) == 2
        records.append(
            {
                "cv_scheme": scheme,
                "model": model_name,
                "roc_auc": round(float(roc_auc_score(yv, pv)), 4) if two_classes else np.nan,
                "pr_auc": round(float(average_precision_score(yv, pv)), 4) if two_classes else np.nan,
                "positive_prevalence": round(prevalence, 4),
                "brier": round(float(brier_score_loss(yv, pv)), 4),
                "log_loss": round(float(log_loss(yv, pv, labels=[0, 1])), 4),
                "balanced_accuracy": round(float(balanced_accuracy_score(yv, pv >= 0.5)), 4),
                "n_evaluated": int(valid.sum()),
                "total_train_sec": round(train_secs, 3),
                "total_infer_sec": round(infer_secs, 4),
            }
        )
        oof[model_name] = proba
    return pd.DataFrame(records), oof


def run_classification_leakage_benchmark(
    df: gpd.GeoDataFrame,
    feature_cols: list[str],
    spec: EcologicalTaskSpec,
    buffer_m: float = 500.0,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare Random vs. Spatial vs. Buffered Spatial CV for a binary ecological task.

    Returns the full metrics table and a per-model leakage summary
    (``auc_leakage_inflation = AUC_random - AUC_buffered``).
    """
    frames = [
        evaluate_classification_cv(df, feature_cols, spec, scheme=sch, buffer_m=buffer_m, seed=seed)[0]
        for sch in ("random_kfold", "spatial_block", "buffered_spatial_block")
    ]
    metrics_df = pd.concat(frames, ignore_index=True)
    piv = metrics_df.pivot(index="model", columns="cv_scheme", values="roc_auc")
    brier = metrics_df.pivot(index="model", columns="cv_scheme", values="brier")
    leakage_df = pd.DataFrame(
        {
            "model": piv.index,
            "random_auc": piv["random_kfold"].to_numpy(),
            "spatial_auc": piv["spatial_block"].to_numpy(),
            "buffered_spatial_auc": piv["buffered_spatial_block"].to_numpy(),
            "auc_leakage_inflation": np.round(
                piv["random_kfold"].to_numpy() - piv["buffered_spatial_block"].to_numpy(), 4
            ),
            "buffered_spatial_brier": brier["buffered_spatial_block"].to_numpy(),
        }
    ).reset_index(drop=True)
    order = {name: i for i, name in enumerate(build_classical_classifier_registry(seed=seed))}
    leakage_df = leakage_df.sort_values("model", key=lambda s: s.map(order)).reset_index(drop=True)
    return metrics_df, leakage_df


def compare_models_spatial_bootstrap(
    y_true: np.ndarray,
    oof_preds: dict[str, np.ndarray],
    block_ids: np.ndarray,
    reference: str,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> pd.DataFrame:
    """Paired spatial-block bootstrap of skill differences against a reference model.

    The Sustainable-AI question ("does a 3% gain justify 50x more compute?")
    only makes sense if the gain is distinguishable from noise. Out-of-fold
    errors are spatially autocorrelated, so resampling individual units would
    understate uncertainty; instead whole spatial blocks are resampled with
    replacement, and every model is scored on the *same* resampled units
    (paired), which cancels shared landscape difficulty.

    Returns one row per model with point estimates and ``(1 - alpha)``
    percentile intervals for ``R^2`` and ``delta_r2 = R^2(model) - R^2(reference)``
    (plus the RMSE ratio), the bootstrap share of replicates in which the model
    beats the reference (``p_better``), and ``credibly_better`` /
    ``credibly_worse`` flags (interval excludes zero).
    """
    if reference not in oof_preds:
        raise KeyError(f"Reference model {reference!r} not in oof_preds {sorted(oof_preds)}.")
    y = np.asarray(y_true, dtype=np.float64)
    blocks = np.asarray(block_ids)
    valid = np.isfinite(y)
    for pred in oof_preds.values():
        valid &= np.isfinite(np.asarray(pred, dtype=np.float64))
    y, blocks = y[valid], blocks[valid]
    preds = {k: np.asarray(v, dtype=np.float64)[valid] for k, v in oof_preds.items()}
    unique_blocks, inverse = np.unique(blocks, return_inverse=True)
    n_blocks = len(unique_blocks)
    if n_blocks < 5:
        raise ValueError(f"Only {n_blocks} spatial blocks; too few for a block bootstrap.")
    members = [np.flatnonzero(inverse == b) for b in range(n_blocks)]

    def _r2_rmse(yt: np.ndarray, yp: np.ndarray) -> tuple[float, float]:
        ss_tot = float(np.sum((yt - yt.mean()) ** 2))
        sse = float(np.sum((yt - yp) ** 2))
        return (1.0 - sse / ss_tot if ss_tot > 0 else float("nan")), float(np.sqrt(sse / len(yt)))

    rng = np.random.default_rng(seed)
    names = list(preds)
    boot_r2 = np.full((n_boot, len(names)), np.nan)
    boot_rmse = np.full((n_boot, len(names)), np.nan)
    for b in range(n_boot):
        idx = np.concatenate([members[k] for k in rng.integers(0, n_blocks, n_blocks)])
        for j, name in enumerate(names):
            boot_r2[b, j], boot_rmse[b, j] = _r2_rmse(y[idx], preds[name][idx])

    ref_j = names.index(reference)
    lo_q, hi_q = 100 * alpha / 2, 100 * (1 - alpha / 2)
    rows: list[dict[str, Any]] = []
    for j, name in enumerate(names):
        r2, rmse = _r2_rmse(y, preds[name])
        d_r2 = boot_r2[:, j] - boot_r2[:, ref_j]
        ratio = boot_rmse[:, j] / np.maximum(boot_rmse[:, ref_j], 1e-12)
        d_lo, d_hi = np.nanpercentile(d_r2, [lo_q, hi_q])
        rows.append(
            {
                "model": name,
                "reference": reference,
                "r2": round(r2, 4),
                "r2_ci_low": round(float(np.nanpercentile(boot_r2[:, j], lo_q)), 4),
                "r2_ci_high": round(float(np.nanpercentile(boot_r2[:, j], hi_q)), 4),
                "rmse": round(rmse, 4),
                "delta_r2": round(r2 - _r2_rmse(y, preds[reference])[0], 4),
                "delta_r2_ci_low": round(float(d_lo), 4),
                "delta_r2_ci_high": round(float(d_hi), 4),
                "rmse_ratio_ci_low": round(float(np.nanpercentile(ratio, lo_q)), 4),
                "rmse_ratio_ci_high": round(float(np.nanpercentile(ratio, hi_q)), 4),
                "p_better": round(float(np.nanmean(d_r2 > 0)), 4),
                "credibly_better": bool(name != reference and d_lo > 0),
                "credibly_worse": bool(name != reference and d_hi < 0),
                "n_units": len(y),
                "n_blocks": int(n_blocks),
                "n_boot": int(n_boot),
                "ci_level": round(1 - alpha, 3),
            }
        )
    return pd.DataFrame(rows)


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
    write_json(bench_path, benchmark_payload)
    log_experiment(
        out_dir,
        "phase2_classical_ml",
        params={k: benchmark_payload.get(k) for k in ("primary_task", "spatial_buffer_m", "uq_alpha", "feature_cols")},
        metrics={"leakage_audit": benchmark_payload.get("leakage_audit"), "cqr": benchmark_payload.get("cqr_summary")},
        artifacts=[pred_path, bench_path],
    )
    return {"predictions": pred_path, "benchmark": bench_path}
