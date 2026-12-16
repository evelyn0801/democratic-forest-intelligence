"""Sustainable Forest AI: Physical resource accounting and EIE (Layer 3 / Artifact 2).

Treats AI as a physical, resource-consuming industrial system by translating
measured runtime, CPU/GPU telemetry, memory footprint, and FLOPs into bounded
estimates of:
- Operational electricity (Wh, IT + PUE facility overhead)
- Operational carbon emissions (gCO2e) across electricity grid regions
- Cooling & power-generation water consumption (mL, via WUE)
- Amortized embodied hardware carbon (gCO2e, following Gupta et al. / Luccioni et al.)
- Ecological Information Efficiency (EIE) and Pareto dominance across model families

All modeled quantities explicitly carry ``low / mid / high`` uncertainty bounds
rather than false single-point precision.
"""

from __future__ import annotations

import itertools
import json
import os
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil

from dfi.config import COMPUTE_REGIONS


@dataclass(frozen=True)
class HardwarePowerProfile:
    """Explicit physical power and embodied-carbon parameters for a compute host.

    Defaults correspond to a typical 4-vCPU cloud VM slice (~16 GB RAM) or an
    optional single NVIDIA T4 GPU (70 W TDP) as provided on public Google Colab.
    """

    name: str
    cpu_tdp_watts: float = 65.0
    cpu_idle_watts: float = 12.0
    ram_watts_per_gb: float = 0.375
    gpu_tdp_watts: float = 0.0
    gpu_idle_watts: float = 0.0
    # Amortized server/workstation manufacturing footprint (kg CO2e) over lifetime
    embodied_server_kg_co2e: float = 1200.0
    embodied_gpu_kg_co2e: float = 200.0
    hardware_lifetime_hours: float = 4.0 * 365.0 * 24.0  # 4 years = 35,040 h
    host_share_fraction: float = 0.25  # e.g., 4-vCPU VM slice on a 16-vCPU host
    power_uncertainty_low: float = 0.70
    power_uncertainty_high: float = 1.40


HARDWARE_PROFILES: dict[str, HardwarePowerProfile] = {
    "colab_cpu_vm": HardwarePowerProfile(
        name="Public Colab CPU VM (2-4 vCPU, ~12 GB RAM)",
        cpu_tdp_watts=45.0,
        cpu_idle_watts=8.0,
        gpu_tdp_watts=0.0,
        host_share_fraction=0.15,
    ),
    "workstation_cpu": HardwarePowerProfile(
        name="Local 8-Core Workstation / CloudTop CPU",
        cpu_tdp_watts=65.0,
        cpu_idle_watts=12.0,
        gpu_tdp_watts=0.0,
        host_share_fraction=0.50,
    ),
    "colab_t4_gpu": HardwarePowerProfile(
        name="Public Colab T4 GPU Runtime (NVIDIA T4 70W + 2 vCPU)",
        cpu_tdp_watts=45.0,
        cpu_idle_watts=8.0,
        gpu_tdp_watts=70.0,
        gpu_idle_watts=15.0,
        host_share_fraction=0.25,
    ),
}


@dataclass
class RunTelemetry:
    """Raw hardware/process telemetry measured directly during a model run."""

    label: str
    wall_sec: float
    cpu_sec: float
    active_cpu_fraction: float
    peak_rss_gb: float
    gpu_watts_direct: float | None
    measurement_method: str


def _read_gpu_power_watts() -> float | None:
    """Read instantaneous NVIDIA GPU power draw (W) via pynvml if available."""
    try:
        import pynvml  # type: ignore[import-not-found]

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        mw = pynvml.nvmlDeviceGetPowerUsage(handle)
        pynvml.nvmlShutdown()
        return float(mw) / 1000.0
    except Exception:  # noqa: BLE001
        return None


def profile_callable(
    label: str,
    fn: Callable[..., Any],
    *args: Any,
    **kwargs: Any,
) -> tuple[Any, RunTelemetry]:
    """Execute ``fn(*args, **kwargs)`` while measuring wall time, CPU time, RAM, and GPU W."""
    proc = psutil.Process(os.getpid())
    n_cores = max(1, os.cpu_count() or 1)

    cpu_before = proc.cpu_times()
    rss_before_gb = proc.memory_info().rss / (1024.0**3)
    gpu_w_start = _read_gpu_power_watts()

    t0 = time.perf_counter()
    result = fn(*args, **kwargs)
    wall_sec = max(time.perf_counter() - t0, 1e-6)

    cpu_after = proc.cpu_times()
    rss_after_gb = proc.memory_info().rss / (1024.0**3)
    gpu_w_end = _read_gpu_power_watts()

    cpu_sec = max(
        0.0,
        (cpu_after.user - cpu_before.user) + (cpu_after.system - cpu_before.system),
    )
    active_frac = float(np.clip(cpu_sec / (wall_sec * n_cores), 0.05, 1.0))
    peak_rss_gb = max(rss_before_gb, rss_after_gb)

    if gpu_w_start is not None and gpu_w_end is not None:
        gpu_w = 0.5 * (gpu_w_start + gpu_w_end)
        method = "nvml_gpu_direct_plus_cpu_tdp_model"
    else:
        gpu_w = None
        method = "cpu_utilization_tdp_model"

    telemetry = RunTelemetry(
        label=label,
        wall_sec=round(wall_sec, 4),
        cpu_sec=round(cpu_sec, 4),
        active_cpu_fraction=round(active_frac, 4),
        peak_rss_gb=round(peak_rss_gb, 4),
        gpu_watts_direct=round(gpu_w, 2) if gpu_w is not None else None,
        measurement_method=method,
    )
    return result, telemetry


def estimate_resource_footprint(
    wall_sec: float,
    compute_region: str = "CA-ON",
    hardware: HardwarePowerProfile | None = None,
    active_cpu_fraction: float = 0.65,
    active_gpu_fraction: float = 0.0,
    ram_gb: float = 2.0,
    gpu_watts_direct: float | None = None,
    lifecycle_multiplier: float = 1.0,
) -> dict[str, Any]:
    """Translate compute runtime & hardware telemetry into bounded planetary costs.

    Returns ``low``, ``mid``, and ``high`` uncertainty bounds for:
    - Facility electricity (Wh, including regional PUE)
    - Operational carbon (gCO2e)
    - Amortized embodied hardware carbon (gCO2e)
    - Total lifecycle carbon (gCO2e = operational + embodied)
    - Cooling & electricity water consumption (mL, via regional WUE)
    """
    if compute_region not in COMPUTE_REGIONS:
        raise ValueError(
            f"Unknown compute_region {compute_region!r}. Choose from {sorted(COMPUTE_REGIONS)}."
        )
    reg = COMPUTE_REGIONS[compute_region]
    hw = hardware or HARDWARE_PROFILES["workstation_cpu"]

    effective_sec = max(0.0, float(wall_sec)) * max(0.0, float(lifecycle_multiplier))
    hours = effective_sec / 3600.0

    # IT power draw (Watts)
    cpu_w = hw.cpu_idle_watts + np.clip(active_cpu_fraction, 0.0, 1.0) * (
        hw.cpu_tdp_watts - hw.cpu_idle_watts
    )
    ram_w = max(0.25, float(ram_gb)) * hw.ram_watts_per_gb
    if gpu_watts_direct is not None:
        gpu_w = float(gpu_watts_direct)
        p_lo_mult, p_hi_mult = 0.90, 1.15
    elif active_gpu_fraction > 0 and hw.gpu_tdp_watts > 0:
        gpu_w = hw.gpu_idle_watts + np.clip(active_gpu_fraction, 0.0, 1.0) * (
            hw.gpu_tdp_watts - hw.gpu_idle_watts
        )
        p_lo_mult, p_hi_mult = hw.power_uncertainty_low, hw.power_uncertainty_high
    else:
        gpu_w = 0.0
        p_lo_mult, p_hi_mult = hw.power_uncertainty_low, hw.power_uncertainty_high

    it_watts_mid = float(cpu_w + ram_w + gpu_w)
    pue = float(reg["pue"])

    energy_wh_mid = it_watts_mid * pue * hours
    energy_wh_low = energy_wh_mid * p_lo_mult
    energy_wh_high = energy_wh_mid * p_hi_mult

    energy_kwh_low = energy_wh_low / 1000.0
    energy_kwh_mid = energy_wh_mid / 1000.0
    energy_kwh_high = energy_wh_high / 1000.0

    # Operational grid carbon (gCO2e)
    ci_mid = float(reg["carbon_intensity_g_per_kwh"])
    ci_low, ci_high = (float(v) for v in reg["carbon_range"])
    op_carbon_g_low = energy_kwh_low * ci_low
    op_carbon_g_mid = energy_kwh_mid * ci_mid
    op_carbon_g_high = energy_kwh_high * ci_high

    # Water consumption (mL): direct cooling + indirect power-generation WUE
    wue_mid = float(reg["wue_l_per_kwh"])
    wue_low, wue_high = (float(v) for v in reg["wue_range"])
    water_ml_low = energy_kwh_low * wue_low * 1000.0
    water_ml_mid = energy_kwh_mid * wue_mid * 1000.0
    water_ml_high = energy_kwh_high * wue_high * 1000.0

    # Amortized embodied hardware carbon (gCO2e)
    gpu_embodied_kg = hw.embodied_gpu_kg_co2e if (gpu_w > 0) else 0.0
    total_embodied_g = (hw.embodied_server_kg_co2e * hw.host_share_fraction + gpu_embodied_kg) * 1000.0
    emb_carbon_g_mid = total_embodied_g * (hours / hw.hardware_lifetime_hours)
    emb_carbon_g_low = emb_carbon_g_mid * 0.65
    emb_carbon_g_high = emb_carbon_g_mid * 1.50

    tot_carbon_g_low = op_carbon_g_low + emb_carbon_g_low
    tot_carbon_g_mid = op_carbon_g_mid + emb_carbon_g_mid
    tot_carbon_g_high = op_carbon_g_high + emb_carbon_g_high

    embodied_share = (
        (emb_carbon_g_mid / tot_carbon_g_mid) if tot_carbon_g_mid > 0 else 0.0
    )

    return {
        "compute_region": compute_region,
        "effective_sec": round(effective_sec, 4),
        "it_watts_mid": round(it_watts_mid, 2),
        "pue": pue,
        "energy_wh_low": energy_wh_low,
        "energy_wh_mid": energy_wh_mid,
        "energy_wh_high": energy_wh_high,
        "op_carbon_g_low": op_carbon_g_low,
        "op_carbon_g_mid": op_carbon_g_mid,
        "op_carbon_g_high": op_carbon_g_high,
        "emb_carbon_g_low": emb_carbon_g_low,
        "emb_carbon_g_mid": emb_carbon_g_mid,
        "emb_carbon_g_high": emb_carbon_g_high,
        "total_carbon_g_low": tot_carbon_g_low,
        "total_carbon_g_mid": tot_carbon_g_mid,
        "total_carbon_g_high": tot_carbon_g_high,
        "embodied_carbon_share": round(embodied_share, 4),
        "water_ml_low": water_ml_low,
        "water_ml_mid": water_ml_mid,
        "water_ml_high": water_ml_high,
    }


def compute_pareto_efficiency_table(
    model_metrics_df: pd.DataFrame,
    compute_region: str = "CA-ON",
    hardware: HardwarePowerProfile | None = None,
    tuning_multipliers: dict[str, float] | None = None,
    baseline_model_name: str = "DummyBaseline",
) -> pd.DataFrame:
    """Audit all benchmarked models for planetary footprint, Pareto optimality, and EIE.

    Computes:
    - Incremental ecological skill ``delta_skill_rmse = 1 - RMSE / RMSE_baseline``
      and ``delta_r2 = max(0, R2 - R2_baseline)``.
    - Bounded energy (Wh), operational + embodied carbon (gCO2e), and water (mL)
      accounting for training, inference, and realistic hyperparameter tuning runs.
    - **Ecological Information Efficiency (EIE):** ``delta_skill_rmse`` per Wh,
      per gCO2e, and per mL water.
    - Exact **Pareto Frontier** flag (maximizing ``oof_r2`` while minimizing
      ``energy_wh_mid``) and **strictly Pareto-dominated** identification.
    - Marginal energy/carbon/water cost per +0.01 (+1%) incremental skill along
      the Pareto frontier.
    """
    df = model_metrics_df.copy().reset_index(drop=True)
    hw = hardware or HARDWARE_PROFILES["workstation_cpu"]

    # Realistic research tuning-run multipliers (transparent & user-overridable)
    default_tune: dict[str, float] = {
        "DummyBaseline": 1.0,
        "RidgeLinear": 2.0,
        "DecisionTree": 4.0,
        "RandomForest": 6.0,
        "LightGBM": 8.0,
        "PyTorchMLP": 10.0,
        "PyTorchPatchCNN": 10.0,
    }
    if tuning_multipliers:
        default_tune.update(tuning_multipliers)

    # Locate null baseline RMSE / R2 for incremental ecological information gain
    base_rows = df[df["model"] == baseline_model_name]
    if len(base_rows) > 0:
        base_rmse = float(base_rows["oof_rmse"].iloc[0])
        base_r2 = max(0.0, float(base_rows["oof_r2"].iloc[0]))
    else:
        base_rmse = float(df["oof_rmse"].max())
        base_r2 = 0.0

    rows: list[dict[str, Any]] = []
    for rec in df.to_dict(orient="records"):
        m_name = str(rec["model"])
        train_sec = float(rec.get("total_train_sec", 0.0))
        infer_sec = float(rec.get("total_infer_sec", 0.0))
        oof_r2 = float(rec["oof_r2"])
        oof_rmse = float(rec["oof_rmse"])
        tune_mult = float(default_tune.get(m_name, 5.0))
        is_gpu = str(rec.get("device", "cpu")).startswith("cuda")

        # Estimate single full-CV run footprint (1x) and research-lifecycle footprint (with tuning)
        fp_1x = estimate_resource_footprint(
            wall_sec=train_sec + infer_sec,
            compute_region=compute_region,
            hardware=hw,
            active_cpu_fraction=0.35 if m_name in {"DummyBaseline", "RidgeLinear"} else 0.75,
            active_gpu_fraction=0.75 if is_gpu else 0.0,
            ram_gb=2.5 if "CNN" in m_name else 1.2,
            lifecycle_multiplier=1.0,
        )
        fp_life = estimate_resource_footprint(
            wall_sec=train_sec,
            compute_region=compute_region,
            hardware=hw,
            active_cpu_fraction=0.35 if m_name in {"DummyBaseline", "RidgeLinear"} else 0.75,
            active_gpu_fraction=0.75 if is_gpu else 0.0,
            ram_gb=2.5 if "CNN" in m_name else 1.2,
            lifecycle_multiplier=tune_mult,
        )

        delta_r2 = max(0.0, oof_r2 - base_r2)
        delta_skill_rmse = max(0.0, 1.0 - (oof_rmse / max(base_rmse, 1e-9)))

        e_wh = max(fp_1x["energy_wh_mid"], 1e-9)
        c_g = max(fp_1x["total_carbon_g_mid"], 1e-9)
        w_ml = max(fp_1x["water_ml_mid"], 1e-9)

        rows.append(
            {
                "model": m_name,
                "oof_r2": round(oof_r2, 4),
                "oof_rmse": round(oof_rmse, 4),
                "delta_r2": round(delta_r2, 4),
                "delta_skill_rmse": round(delta_skill_rmse, 4),
                "train_sec": round(train_sec, 4),
                "infer_sec": round(infer_sec, 4),
                "train_gflops": rec.get("total_train_gflops", np.nan),
                "energy_wh_low": fp_1x["energy_wh_low"],
                "energy_wh_mid": fp_1x["energy_wh_mid"],
                "energy_wh_high": fp_1x["energy_wh_high"],
                "op_carbon_g_mid": fp_1x["op_carbon_g_mid"],
                "emb_carbon_g_mid": fp_1x["emb_carbon_g_mid"],
                "total_carbon_g_low": fp_1x["total_carbon_g_low"],
                "total_carbon_g_mid": fp_1x["total_carbon_g_mid"],
                "total_carbon_g_high": fp_1x["total_carbon_g_high"],
                "embodied_carbon_share": fp_1x["embodied_carbon_share"],
                "water_ml_low": fp_1x["water_ml_low"],
                "water_ml_mid": fp_1x["water_ml_mid"],
                "water_ml_high": fp_1x["water_ml_high"],
                "tuning_multiplier": tune_mult,
                "lifecycle_energy_wh_mid": fp_life["energy_wh_mid"] + fp_1x["energy_wh_mid"] * (infer_sec / max(train_sec + infer_sec, 1e-9)),
                "lifecycle_carbon_g_mid": fp_life["total_carbon_g_mid"],
                "lifecycle_water_ml_mid": fp_life["water_ml_mid"],
                "eie_skill_per_wh": delta_skill_rmse / e_wh,
                "eie_skill_per_g_co2e": delta_skill_rmse / c_g,
                "eie_skill_per_ml_water": delta_skill_rmse / w_ml,
            }
        )

    out = pd.DataFrame(rows)

    # Exact 2D Pareto frontier: maximize oof_r2, minimize energy_wh_mid
    is_pareto = np.ones(len(out), dtype=bool)
    r2s = out["oof_r2"].to_numpy()
    energies = out["energy_wh_mid"].to_numpy()
    for i in range(len(out)):
        for j in range(len(out)):
            if i == j:
                continue
            if (r2s[j] >= r2s[i] and energies[j] <= energies[i]) and (
                r2s[j] > r2s[i] or energies[j] < energies[i]
            ):
                is_pareto[i] = False
                break
    out["is_pareto_efficient"] = is_pareto
    out["pareto_dominated"] = ~is_pareto

    # Marginal cost along Pareto-efficient models (sorted by increasing energy)
    out["marginal_wh_per_1pct_r2"] = np.nan
    pareto_idx = out[out["is_pareto_efficient"]].sort_values("energy_wh_mid").index.tolist()
    for prev_i, cur_i in itertools.pairwise(pareto_idx):
        d_r2_pts = (out.loc[cur_i, "oof_r2"] - out.loc[prev_i, "oof_r2"]) * 100.0
        d_wh = out.loc[cur_i, "energy_wh_mid"] - out.loc[prev_i, "energy_wh_mid"]
        if d_r2_pts > 1e-6:
            out.loc[cur_i, "marginal_wh_per_1pct_r2"] = d_wh / d_r2_pts

    return out


def compare_compute_regions(
    model_metrics_df: pd.DataFrame,
    regions: tuple[str, ...] = ("CA-QC", "CA-ON", "BR", "US-NW", "EU-AVG", "CLOUD-US-EAST", "GLOBAL-AVG"),
    hardware: HardwarePowerProfile | None = None,
) -> pd.DataFrame:
    """Compare total carbon, embodied share, and water across global electricity grids."""
    frames = []
    for reg in regions:
        tbl = compute_pareto_efficiency_table(
            model_metrics_df, compute_region=reg, hardware=hardware
        )
        tbl["compute_region"] = reg
        tbl["region_label"] = COMPUTE_REGIONS[reg]["label"]
        frames.append(tbl)
    return pd.concat(frames, ignore_index=True)


def project_monitoring_scale(
    audit_df: pd.DataFrame,
    study_area_ha: float,
    scales_ha: dict[str, float] | None = None,
    refreshes_per_year: int = 4,
    retrains_per_year: int = 1,
) -> pd.DataFrame:
    """Project annual planetary compute footprint from 1 study area to provincial/global scales.

    Scales training and inference separately (landscape inference scales linearly
    with monitored area; retraining scales sub-linearly with regional ecozone count).
    """
    if scales_ha is None:
        scales_ha = {
            "Local Corridor (~30k ha)": study_area_ha,
            "Regional Watershed (~500k ha)": 500_000.0,
            "Ontario Managed Forests (~45M ha)": 45_000_000.0,
            "Canada Boreal + Temperate (~350M ha)": 350_000_000.0,
        }

    records: list[dict[str, Any]] = []
    for scale_label, target_ha in scales_ha.items():
        area_ratio = max(1.0, target_ha / max(study_area_ha, 1.0))
        # Ecozone retraining models grow ~sqrt(area_ratio) across distinct forest biomes
        ecozone_models = max(1.0, area_ratio**0.5)
        for row in audit_df.to_dict(orient="records"):
            tot_sec = max(row["train_sec"] + row["infer_sec"], 1e-9)
            train_frac = row["train_sec"] / tot_sec
            infer_frac = row["infer_sec"] / tot_sec

            annual_mult = (
                train_frac * ecozone_models * retrains_per_year * row["tuning_multiplier"]
                + infer_frac * area_ratio * refreshes_per_year
            )
            records.append(
                {
                    "scale": scale_label,
                    "area_ha": target_ha,
                    "model": row["model"],
                    "oof_r2": row["oof_r2"],
                    "is_pareto_efficient": row["is_pareto_efficient"],
                    "annual_energy_kwh": (row["energy_wh_mid"] * annual_mult) / 1000.0,
                    "annual_carbon_kg_co2e": (row["total_carbon_g_mid"] * annual_mult) / 1000.0,
                    "annual_water_liters": (row["water_ml_mid"] * annual_mult) / 1000.0,
                }
            )
    return pd.DataFrame(records)


def select_model_under_resource_caps(
    audit_df: pd.DataFrame,
    max_energy_wh: float | None = None,
    max_carbon_g: float | None = None,
    max_water_ml: float | None = None,
    use_lifecycle: bool = False,
) -> dict[str, Any]:
    """Solve max Ecological Skill(m) s.t. E(m)<=E_max, W(m)<=W_max, C(m)<=C_max."""
    e_col = "lifecycle_energy_wh_mid" if use_lifecycle else "energy_wh_mid"
    c_col = "lifecycle_carbon_g_mid" if use_lifecycle else "total_carbon_g_mid"
    w_col = "lifecycle_water_ml_mid" if use_lifecycle else "water_ml_mid"

    feasible = audit_df.copy()
    if max_energy_wh is not None:
        feasible = feasible[feasible[e_col] <= float(max_energy_wh)]
    if max_carbon_g is not None:
        feasible = feasible[feasible[c_col] <= float(max_carbon_g)]
    if max_water_ml is not None:
        feasible = feasible[feasible[w_col] <= float(max_water_ml)]

    if len(feasible) == 0:
        return {
            "status": "infeasible",
            "selected_model": None,
            "reason": "No model satisfies all specified energy, carbon, and water caps.",
        }

    best = feasible.sort_values(["oof_r2", e_col], ascending=[False, True]).iloc[0]
    return {
        "status": "feasible",
        "selected_model": str(best["model"]),
        "oof_r2": float(best["oof_r2"]),
        "oof_rmse": float(best["oof_rmse"]),
        "energy_wh": float(best[e_col]),
        "carbon_g_co2e": float(best[c_col]),
        "water_ml": float(best[w_col]),
        "is_pareto_efficient": bool(best["is_pareto_efficient"]),
        "n_feasible_models": len(feasible),
        "feasible_models": feasible["model"].tolist(),
    }


def save_footprint_artifacts(
    study_id: str,
    audit_df: pd.DataFrame,
    regional_df: pd.DataFrame,
    scale_df: pd.DataFrame,
    summary_payload: dict[str, Any],
    output_dir: str | Path,
) -> dict[str, Path]:
    """Persist Phase 4 Sustainable AI resource audit tables and JSON tags."""
    out_dir = Path(output_dir) / study_id
    out_dir.mkdir(parents=True, exist_ok=True)

    table_path = out_dir / "model_footprint_table.csv"
    regional_path = out_dir / "model_footprint_by_region.csv"
    scale_path = out_dir / "monitoring_scale_projections.csv"
    summary_path = out_dir / "sustainable_ai_audit.json"

    audit_df.to_csv(table_path, index=False)
    regional_df.to_csv(regional_path, index=False)
    scale_df.to_csv(scale_path, index=False)
    summary_path.write_text(json.dumps(summary_payload, indent=2, default=str), encoding="utf-8")

    return {
        "footprint_table": table_path,
        "regional_comparison": regional_path,
        "scale_projections": scale_path,
        "audit_summary": summary_path,
    }


def hardware_profile_to_dict(hw: HardwarePowerProfile) -> dict[str, Any]:
    """Serialize a hardware power profile for provenance JSON exports."""
    return asdict(hw)
