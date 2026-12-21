"""Unit tests for Phase 2 classical ML, anti-leakage guardrails, and Conformal UQ."""

from __future__ import annotations

import geopandas as gpd
import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Polygon

from dfi.ecology import assign_spatial_blocks
from dfi.models import (
    ECOLOGICAL_TASKS,
    FORBIDDEN_FEATURE_COLS,
    compute_feature_importance,
    fit_spatial_conformal_quantile_intervals,
    get_task_spec,
    make_cv_splits,
    predict_site_potential_for_candidates,
    prepare_task_dataset,
    run_spatial_leakage_benchmark,
)


def _synthetic_ecological_grid(rows: int = 16, cols: int = 16, size_m: float = 250.0) -> gpd.GeoDataFrame:
    """Create a realistic spatially structured landscape for ML & leakage tests."""
    rng = np.random.default_rng(42)
    recs = []
    geoms = []
    uid = 0
    for r in range(rows):
        for c in range(cols):
            uid += 1
            x0, y0 = c * size_m, r * size_m
            cx, cy = x0 + 0.5 * size_m, y0 + 0.5 * size_m
            geoms.append(
                Polygon([(x0, y0), (x0 + size_m, y0), (x0 + size_m, y0 + size_m), (x0, y0 + size_m)])
            )
            # Smooth elevation ridge + valley hydrology + spatial patchiness
            elev = 100.0 + 40.0 * np.sin(cx / 1200.0) + 25.0 * np.cos(cy / 1200.0)
            twi = 8.0 - 0.03 * (elev - 100.0) + rng.normal(0, 0.4)
            slope = abs(6.0 * np.cos(cx / 1200.0)) + rng.uniform(0.2, 1.5)
            forest_frac = float(np.clip(0.55 + 0.35 * np.sin((cx + cy) / 1400.0) + rng.normal(0, 0.08), 0.0, 1.0))
            ndvi = float(np.clip(0.25 + 0.55 * forest_frac + rng.normal(0, 0.04), 0.0, 0.95))
            # True physical relationship + spatially smooth unobserved soil effect
            soil_effect = 1.5 * np.sin(cx / 900.0) * np.cos(cy / 900.0)
            sar_hv = -21.0 + 9.0 * forest_frac + 0.25 * twi + soil_effect + rng.normal(0, 0.6)
            recs.append(
                {
                    "unit_id": uid,
                    "grid_row": r,
                    "grid_col": c,
                    "centroid_x": cx,
                    "centroid_y": cy,
                    "area_ha": (size_m * size_m) / 10000.0,
                    "forest_frac": forest_frac,
                    "interior_forest_frac": max(0.0, forest_frac - 0.25),
                    "forest_edge_m_per_ha": 120.0 * (1.0 - abs(2 * forest_frac - 1.0)),
                    "shrub_frac": 0.05,
                    "grass_frac": max(0.0, 1.0 - forest_frac - 0.05),
                    "crop_frac": 0.0,
                    "built_frac": 0.0,
                    "water_frac": 0.0,
                    "wetland_frac": 0.0,
                    "shannon_lc_diversity": 0.5,
                    "mean_dist_to_forest_m": 200.0 * (1.0 - forest_frac),
                    "elev_mean_m": elev,
                    "elev_std_m": 2.0,
                    "slope_mean_deg": slope,
                    "slope_p90_deg": slope * 1.4,
                    "tri_mean_m": slope * 0.5,
                    "twi_mean": twi,
                    "twi_p90": twi + 1.5,
                    "ndvi_base": ndvi,
                    "ndmi_base": ndvi - 0.2,
                    "nbr_base": ndvi - 0.1,
                    "evi_base": ndvi * 0.8,
                    "ndvi_recent": ndvi,
                    "ndmi_recent": ndvi - 0.2,
                    "nbr_recent": ndvi - 0.1,
                    "evi_recent": ndvi * 0.8,
                    "dnbr_mean": float(0.02 + 0.04 * (1.0 - forest_frac) + rng.normal(0, 0.02)),
                    "sar_hv_mean_db": float(sar_hv),
                    "sar_hv_std_db": 1.2,
                    "sar_hv_hh_ratio_db": -6.5,
                    "dist_to_road_m": 300.0,
                    "dist_to_waterway_m": 400.0,
                    "dist_to_protected_m": 500.0,
                    "s2_median_valid_obs": 5.0,
                }
            )
    gdf = gpd.GeoDataFrame(recs, geometry=geoms, crs="EPSG:32618")
    return assign_spatial_blocks(gdf, block_size_m=1000.0, n_folds=5)


def test_task_specs_enforce_anti_leakage() -> None:
    for task_id in ECOLOGICAL_TASKS:
        spec = get_task_spec(task_id)
        assert spec.target_col not in spec.feature_cols
        assert FORBIDDEN_FEATURE_COLS.isdisjoint(spec.feature_cols)

    # Canopy SAR task must never include SAR predictors
    sar_spec = get_task_spec("canopy_structure_sar")
    assert all(not c.startswith("sar_") for c in sar_spec.feature_cols)

    # Disturbance task must strictly use pre-disturbance baseline features (no recent/delta!)
    dist_spec = get_task_spec("disturbance_susceptibility")
    assert all(
        ("recent" not in c) and (not c.startswith("dnbr")) and (not c.startswith("dnd"))
        for c in dist_spec.feature_cols
    )

    # Site-potential task must only use static abiotic terrain/hydrology features
    site_spec = get_task_spec("site_potential_structure")
    assert all(("forest" not in c) and ("ndvi" not in c) and ("sar_" not in c) for c in site_spec.feature_cols)


def test_buffered_spatial_cv_enforces_distance_gap() -> None:
    gdf = _synthetic_ecological_grid(rows=16, cols=16, size_m=250.0)
    buffer_m = 500.0
    splits = make_cv_splits(gdf, scheme="buffered_spatial_block", buffer_m=buffer_m)
    assert len(splits) == 5

    coords = np.column_stack([gdf["centroid_x"].to_numpy(), gdf["centroid_y"].to_numpy()])
    for tr_idx, va_idx in splits:
        assert len(set(tr_idx).intersection(va_idx)) == 0
        tree = cKDTree(coords[va_idx])
        min_d, _ = tree.query(coords[tr_idx], k=1)
        assert float(np.min(min_d)) > buffer_m


def test_spatial_leakage_benchmark_and_cqr_uq() -> None:
    gdf = _synthetic_ecological_grid(rows=16, cols=16, size_m=250.0)
    spec = get_task_spec("canopy_structure_sar")
    feat_cols = list(spec.feature_cols)

    metrics_df, leakage_df, oof_map = run_spatial_leakage_benchmark(
        gdf, feature_cols=feat_cols, target_col=spec.target_col, buffer_m=300.0, seed=42
    )
    assert len(metrics_df) == 15  # 3 CV schemes x 5 models
    assert len(leakage_df) == 5
    # Nonlinear ensemble should beat DummyBaseline under buffered spatial CV
    buff = metrics_df[metrics_df["cv_scheme"] == "buffered_spatial_block"].set_index("model")
    assert buff.loc["LightGBM", "oof_r2"] > buff.loc["DummyBaseline", "oof_r2"] + 0.4
    assert "LightGBM" in oof_map["buffered_spatial_block"]

    # Conformalized Quantile Regression intervals
    uq_df, uq_meta = fit_spatial_conformal_quantile_intervals(
        gdf, feature_cols=feat_cols, target_col=spec.target_col, alpha=0.10, buffer_m=300.0, seed=42
    )
    assert (uq_df["pred_ci_high"] >= uq_df["pred_ci_low"]).all()
    assert uq_meta["empirical_spatial_coverage"] is not None
    assert 0.70 <= uq_meta["empirical_spatial_coverage"] <= 1.0

    # SHAP + Spatial permutation importance
    imp_df = compute_feature_importance(gdf, feat_cols, spec.target_col, seed=42)
    assert len(imp_df) == len(feat_cols)
    assert imp_df.iloc[0]["feature"] in {"forest_frac", "ndvi_recent", "interior_forest_frac", "mean_dist_to_forest_m"}


def test_site_potential_prediction_outputs_uncertainty_and_deficit() -> None:
    gdf = _synthetic_ecological_grid(rows=16, cols=16, size_m=250.0)
    site_df, meta = predict_site_potential_for_candidates(gdf, alpha=0.10, seed=42)
    assert len(site_df) == len(gdf)
    assert (site_df["site_potential_ci_high_db"] >= site_df["site_potential_ci_low_db"]).all()
    assert (site_df["structural_deficit_db"] >= 0.0).all()
    assert meta["n_mature_forest_training_units"] >= 60


def test_temporal_guard_drops_post_baseline_sar_predictors() -> None:
    import warnings

    from dfi.models import POST_BASELINE_COLS, infer_sar_temporal_alignment

    gdf = _synthetic_ecological_grid(rows=12, cols=12)
    for task_id in ("disturbance_susceptibility", "disturbance_occurrence"):
        spec = get_task_spec(task_id)
        assert spec.pre_disturbance_only
        assert POST_BASELINE_COLS.isdisjoint(spec.feature_cols)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _, feats, _ = prepare_task_dataset(
            gdf, task_id="disturbance_susceptibility", sar_temporal_alignment="post_baseline"
        )
    assert not any(f.startswith("sar_") for f in feats)
    assert any("post-dates the baseline" in str(w.message) for w in caught)

    _, feats_ok, _ = prepare_task_dataset(
        gdf, task_id="disturbance_susceptibility", sar_temporal_alignment="pre_or_at_baseline"
    )
    assert "sar_hv_mean_db" in feats_ok

    # Canopy-structure task uses SAR as its *target*, never as a predictor: unaffected
    _, canopy_feats, canopy_spec = prepare_task_dataset(
        gdf, task_id="canopy_structure_sar", sar_temporal_alignment="post_baseline"
    )
    assert canopy_spec.target_col == "sar_hv_mean_db" and "ndvi_base" in canopy_feats

    legacy_audit = {
        "study_area": {"baseline_year": 2019},
        "audit": {"alos_palsar_meta": {"requested_year": 2021}},
    }
    assert infer_sar_temporal_alignment(legacy_audit) == "post_baseline"
    assert infer_sar_temporal_alignment(None) is None


def test_disturbance_occurrence_classification_progression() -> None:
    from dfi.models import run_classification_leakage_benchmark, task_target

    gdf = _synthetic_ecological_grid(rows=16, cols=16)
    rng = np.random.default_rng(7)
    # Observable disturbance driven by exposed, steep, dry sites (pre-disturbance features)
    logit = 1.1 * (gdf["slope_mean_deg"] - gdf["slope_mean_deg"].mean()) - 0.9 * (
        gdf["twi_mean"] - gdf["twi_mean"].mean()
    )
    p = 1.0 / (1.0 + np.exp(-logit.to_numpy()))
    gdf["disturbed_pixel_frac"] = np.clip(0.3 * p + rng.normal(0, 0.04, len(gdf)), 0.0, 1.0)

    df, feats, spec = prepare_task_dataset(gdf, task_id="disturbance_occurrence")
    y = task_target(df, spec)
    assert set(np.unique(y)) == {0, 1}

    metrics, leakage = run_classification_leakage_benchmark(df, feats, spec, buffer_m=300.0)
    assert set(metrics["cv_scheme"]) == {"random_kfold", "spatial_block", "buffered_spatial_block"}
    assert list(leakage["model"]) == [
        "DummyPrior",
        "LogisticRegression",
        "DecisionTree",
        "RandomForest",
        "LightGBM",
    ]
    buff = metrics[metrics["cv_scheme"] == "buffered_spatial_block"].set_index("model")
    assert buff.loc["LogisticRegression", "roc_auc"] > 0.70
    assert buff.loc["LogisticRegression", "brier"] < buff.loc["DummyPrior", "brier"]


def test_paired_spatial_block_bootstrap_separates_real_gains_from_noise() -> None:
    from dfi.models import compare_models_spatial_bootstrap

    rng = np.random.default_rng(3)
    blocks = np.repeat(np.arange(30), 30)
    y = rng.normal(0, 1, 30)[blocks] + rng.normal(0, 1, len(blocks))
    preds = {
        "RidgeLinear": 0.6 * y + rng.normal(0, 0.7, len(y)),
        "Better": 0.9 * y + rng.normal(0, 0.3, len(y)),
        "SameAsRidge": 0.6 * y + rng.normal(0, 0.7, len(y)),
        "Noise": rng.normal(0, 1, len(y)),
    }
    out = compare_models_spatial_bootstrap(y, preds, blocks, reference="RidgeLinear", n_boot=300).set_index("model")
    assert out.loc["Better", "credibly_better"] and out.loc["Better", "delta_r2_ci_low"] > 0
    assert not out.loc["SameAsRidge", "credibly_better"]  # equal-skill model: interval spans 0
    assert out.loc["Noise", "credibly_worse"]
    assert out.loc["RidgeLinear", "delta_r2"] == 0.0
