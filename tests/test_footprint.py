"""Unit tests for Phase 4 Sustainable Forest AI footprinting, EIE, and Pareto selection."""

from __future__ import annotations

import numpy as np
import pandas as pd

from dfi.footprint import (
    HARDWARE_PROFILES,
    compare_compute_regions,
    compute_pareto_efficiency_table,
    estimate_resource_footprint,
    profile_callable,
    project_monitoring_scale,
    select_model_under_resource_caps,
)


def _sample_leaderboard() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"model": "DummyBaseline", "oof_r2": -0.005, "oof_rmse": 6.10, "total_train_sec": 0.04, "total_infer_sec": 0.005},
            {"model": "RidgeLinear", "oof_r2": 0.963, "oof_rmse": 1.18, "total_train_sec": 0.06, "total_infer_sec": 0.010},
            {"model": "DecisionTree", "oof_r2": 0.951, "oof_rmse": 1.35, "total_train_sec": 0.18, "total_infer_sec": 0.010},
            {"model": "RandomForest", "oof_r2": 0.965, "oof_rmse": 1.13, "total_train_sec": 8.10, "total_infer_sec": 0.500},
            {"model": "LightGBM", "oof_r2": 0.969, "oof_rmse": 1.07, "total_train_sec": 2.09, "total_infer_sec": 0.038},
            {"model": "PyTorchMLP", "oof_r2": 0.966, "oof_rmse": 1.13, "total_train_sec": 22.0, "total_infer_sec": 0.350},
            {"model": "PyTorchPatchCNN", "oof_r2": 0.952, "oof_rmse": 1.34, "total_train_sec": 157.6, "total_infer_sec": 5.200},
        ]
    )


def test_profile_callable_captures_telemetry() -> None:
    def _work(n: int) -> float:
        return float(np.sum(np.arange(n, dtype=np.float64) ** 2))

    out, tel = profile_callable("sum_sq", _work, 200_000)
    assert out > 0
    assert tel.wall_sec > 0
    assert tel.peak_rss_gb > 0
    assert tel.measurement_method in {
        "cpu_utilization_tdp_model",
        "nvml_gpu_direct_plus_cpu_tdp_model",
    }


def test_resource_footprint_bounds_and_regional_physics() -> None:
    fp_qc = estimate_resource_footprint(3600.0, compute_region="CA-QC", hardware=HARDWARE_PROFILES["workstation_cpu"])
    fp_on = estimate_resource_footprint(3600.0, compute_region="CA-ON", hardware=HARDWARE_PROFILES["workstation_cpu"])
    fp_us = estimate_resource_footprint(3600.0, compute_region="CLOUD-US-EAST", hardware=HARDWARE_PROFILES["workstation_cpu"])

    for fp in (fp_qc, fp_on, fp_us):
        assert fp["energy_wh_low"] < fp["energy_wh_mid"] < fp["energy_wh_high"]
        assert fp["total_carbon_g_low"] < fp["total_carbon_g_mid"] < fp["total_carbon_g_high"]
        assert fp["water_ml_low"] < fp["water_ml_mid"] < fp["water_ml_high"]

    # Operational carbon scales strictly with grid intensity: CA-QC < CA-ON < CLOUD-US-EAST
    assert fp_qc["op_carbon_g_mid"] < fp_on["op_carbon_g_mid"] < fp_us["op_carbon_g_mid"]
    # On clean hydro grids (Quebec/Ontario), embodied hardware carbon represents a much larger share!
    assert fp_qc["embodied_carbon_share"] > fp_us["embodied_carbon_share"]
    assert fp_qc["embodied_carbon_share"] > 0.50


def test_pareto_efficiency_eie_and_constrained_selector() -> None:
    df = _sample_leaderboard()
    audit = compute_pareto_efficiency_table(df, compute_region="CA-ON")
    by_m = audit.set_index("model")

    # RidgeLinear & LightGBM are strictly Pareto-efficient; CNN, MLP, RF, Tree are dominated
    assert bool(by_m.loc["RidgeLinear", "is_pareto_efficient"]) is True
    assert bool(by_m.loc["LightGBM", "is_pareto_efficient"]) is True
    assert bool(by_m.loc["PyTorchPatchCNN", "pareto_dominated"]) is True
    assert bool(by_m.loc["RandomForest", "pareto_dominated"]) is True
    assert bool(by_m.loc["DecisionTree", "pareto_dominated"]) is True

    # EIE of RidgeLinear must be orders of magnitude higher than PyTorchPatchCNN
    assert by_m.loc["RidgeLinear", "eie_skill_per_wh"] > 1000.0 * by_m.loc["PyTorchPatchCNN", "eie_skill_per_wh"]

    # Constrained compute budget selector
    tight_cap = float(by_m.loc["RidgeLinear", "energy_wh_mid"] * 2.0)
    pick_tight = select_model_under_resource_caps(audit, max_energy_wh=tight_cap)
    assert pick_tight["status"] == "feasible"
    assert pick_tight["selected_model"] == "RidgeLinear"

    relaxed_cap = float(by_m.loc["LightGBM", "energy_wh_mid"] * 1.5)
    pick_relaxed = select_model_under_resource_caps(audit, max_energy_wh=relaxed_cap)
    assert pick_relaxed["selected_model"] == "LightGBM"

    infeasible = select_model_under_resource_caps(audit, max_energy_wh=1e-12)
    assert infeasible["status"] == "infeasible"


def test_regional_comparison_and_scale_projection() -> None:
    df = _sample_leaderboard()
    reg_df = compare_compute_regions(df, regions=("CA-ON", "CLOUD-US-EAST"))
    assert len(reg_df) == 14

    audit_on = compute_pareto_efficiency_table(df, compute_region="CA-ON")
    scale_df = project_monitoring_scale(audit_on, study_area_ha=30_000.0)
    cnn_scales = scale_df[scale_df["model"] == "PyTorchPatchCNN"].sort_values("area_ha")
    assert (np.diff(cnn_scales["annual_energy_kwh"].to_numpy()) > 0).all()
    assert (np.diff(cnn_scales["annual_water_liters"].to_numpy()) > 0).all()


def test_layer3_cost_tag_contract_reads_notebook04_and_legacy_schemas() -> None:
    from dfi.footprint import extract_layer3_cost_tag

    nb04 = {
        "recommended_default_model": "RidgeLinear",
        "model_cost_tags": {
            "RidgeLinear": {"oof_r2": 0.41, "energy_wh_mid": 0.0012, "water_ml_mid": 0.002},
            "PyTorchPatchCNN": {"oof_r2": 0.44, "energy_wh_mid": 3.2},
        },
    }
    tag = extract_layer3_cost_tag(nb04)
    assert tag["model"] == "RidgeLinear"
    assert tag["energy_wh"] == 0.0012
    assert tag["max_model_name"] == "PyTorchPatchCNN" and tag["max_model_energy_wh"] == 3.2
    assert tag["source"] == "layer3_audit"

    legacy = {
        "recommended_model": "LightGBM",
        "model_table": [
            {"model": "LightGBM", "total_energy_wh": 0.05},
            {"model": "PyTorchPatchCNN", "total_energy_wh": 2.0},
        ],
    }
    assert extract_layer3_cost_tag(legacy)["energy_wh"] == 0.05
    assert extract_layer3_cost_tag({})["source"] == "documented_fallback_defaults"
    assert extract_layer3_cost_tag(None)["model"] == "LightGBM"


def test_lifecycle_accounting_is_consistent_and_nan_safe() -> None:
    lb = _sample_leaderboard()
    broken = pd.DataFrame(
        {
            "model": ["BrokenRun"],
            "oof_r2": [np.nan],
            "oof_rmse": [np.nan],
            "total_train_sec": [np.nan],
            "total_infer_sec": [np.nan],
        }
    )
    audit = compute_pareto_efficiency_table(pd.concat([lb, broken], ignore_index=True))
    for one_x, life in [
        ("energy_wh_mid", "lifecycle_energy_wh_mid"),
        ("total_carbon_g_mid", "lifecycle_carbon_g_mid"),
        ("water_ml_mid", "lifecycle_water_ml_mid"),
    ]:
        assert (audit[life] >= audit[one_x] - 1e-12).all(), life
    assert not bool(audit.set_index("model").loc["BrokenRun", "is_pareto_efficient"])


def test_profile_callable_captures_transient_peak_memory() -> None:
    import os
    import time

    import psutil

    base_gb = psutil.Process(os.getpid()).memory_info().rss / 1024**3

    def _alloc() -> float:
        arr = np.ones((4000, 4000))  # ~128 MB, freed before the function returns
        time.sleep(0.2)
        return float(arr.sum())

    _, tel = profile_callable("transient_alloc", _alloc)
    assert tel.peak_rss_gb > base_gb + 0.08


def test_codecarbon_cross_check_is_optional_and_safe() -> None:
    from dfi.footprint import COMPUTE_REGION_ISO3

    _, tel = profile_callable(
        "cc", lambda: float(np.ones((500, 500)).sum()), use_codecarbon=True,
        codecarbon_country_iso3=COMPUTE_REGION_ISO3["CA-ON"],
    )
    # Installed -> non-negative measurements; not installed -> None, never an exception
    assert tel.codecarbon_energy_kwh is None or tel.codecarbon_energy_kwh >= 0.0
    assert tel.wall_sec > 0


def test_extra_compute_is_justified_only_by_credible_gains() -> None:
    from dfi.footprint import attach_skill_uncertainty

    audit = compute_pareto_efficiency_table(_sample_leaderboard())
    boot = pd.DataFrame(
        [
            {"model": "RidgeLinear", "reference": "RidgeLinear", "delta_r2": 0.0, "delta_r2_ci_low": 0.0,
             "delta_r2_ci_high": 0.0, "p_better": 0.0, "credibly_better": False},
            {"model": "LightGBM", "reference": "RidgeLinear", "delta_r2": 0.006, "delta_r2_ci_low": -0.004,
             "delta_r2_ci_high": 0.015, "p_better": 0.86, "credibly_better": False},
            {"model": "PyTorchPatchCNN", "reference": "LightGBM", "delta_r2": 0.02, "delta_r2_ci_low": 0.005,
             "delta_r2_ci_high": 0.03, "p_better": 0.99, "credibly_better": True},
        ]
    )
    out = attach_skill_uncertainty(audit, boot).set_index("model")
    assert out.loc["LightGBM", "extra_compute_justified"] is False  # gain not distinguishable from 0
    assert out.loc["PyTorchPatchCNN", "extra_compute_justified"] is True
    assert out.loc["RidgeLinear", "extra_compute_justified"] is None  # it is the reference
    assert out.loc["DecisionTree", "extra_compute_justified"] is None  # no bootstrap row
