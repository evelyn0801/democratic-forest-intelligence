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
import math
import os
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil

from dfi.config import COMPUTE_REGIONS
from dfi.utils import log_experiment, write_json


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
    #: Independent cross-check from the CodeCarbon tracker (None when not requested/available)
    codecarbon_energy_kwh: float | None = None
    codecarbon_emissions_kg: float | None = None


#: ISO-3166 alpha-3 country used by CodeCarbon's offline grid factors for each compute region
COMPUTE_REGION_ISO3: dict[str, str | None] = {
    "CA-ON": "CAN",
    "CA-QC": "CAN",
    "US-NW": "USA",
    "CLOUD-US-EAST": "USA",
    "BR": "BRA",
    "EU-AVG": None,
    "GLOBAL-AVG": None,
}


def _start_codecarbon(country_iso3: str | None) -> Any | None:
    """Start a CodeCarbon tracker if the optional package is installed (else ``None``)."""
    try:
        import inspect

        if country_iso3:
            from codecarbon import OfflineEmissionsTracker as tracker_cls

            kwargs: dict[str, Any] = {"country_iso_code": country_iso3, "log_level": "error"}
        else:
            from codecarbon import EmissionsTracker as tracker_cls

            kwargs = {"log_level": "error"}
        # Never write emissions.csv into the user's folder. Newer CodeCarbon releases replace
        # the deprecated ``save_to_file`` flag with ``output_methods`` (which defaults to CSV),
        # so request logger-only output there; any stray file lands in a temp directory.
        import tempfile

        kwargs["output_dir"] = tempfile.mkdtemp(prefix="dfi_codecarbon_")
        params = inspect.signature(tracker_cls.__init__).parameters
        if "output_methods" in params:
            from codecarbon import OutputMethod

            kwargs["output_methods"] = [OutputMethod.LOGGER]
        else:
            kwargs["save_to_file"] = False
        tracker = tracker_cls(**kwargs)
        tracker.start()
        return tracker
    except Exception:  # noqa: BLE001 - optional instrumentation must never break a run
        return None


def _stop_codecarbon(tracker: Any | None) -> tuple[float | None, float | None]:
    if tracker is None:
        return None, None
    try:
        emissions_kg = tracker.stop()
        data = getattr(tracker, "final_emissions_data", None)
        energy_kwh = getattr(data, "energy_consumed", None)
        return (
            float(energy_kwh) if energy_kwh is not None else None,
            float(emissions_kg) if emissions_kg is not None else None,
        )
    except Exception:  # noqa: BLE001
        return None, None


def _read_gpu_power_watts() -> float | None:
    """Read instantaneous NVIDIA GPU power draw (W) via pynvml if available."""
    try:
        import pynvml  # type: ignore[import-not-found]

        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            mw = pynvml.nvmlDeviceGetPowerUsage(handle)
        finally:
            pynvml.nvmlShutdown()
        return float(mw) / 1000.0
    except Exception:  # noqa: BLE001
        return None


class _TelemetrySampler(threading.Thread):
    """Background sampler capturing *true* peak RSS and time-averaged GPU power.

    Before/after snapshots miss transient memory peaks during model fitting and
    reduce GPU metering to two instantaneous readings. This daemon thread polls
    every ``interval_sec`` until stopped.
    """

    def __init__(self, proc: psutil.Process, interval_sec: float = 0.05) -> None:
        super().__init__(daemon=True)
        self._proc = proc
        self._interval = max(0.01, float(interval_sec))
        self._stop_event = threading.Event()
        self.peak_rss_bytes = 0
        self.gpu_samples: list[float] = []
        self._gpu_available = _read_gpu_power_watts() is not None

    def _sample(self) -> None:
        try:
            self.peak_rss_bytes = max(self.peak_rss_bytes, int(self._proc.memory_info().rss))
        except (psutil.Error, OSError):
            pass
        if self._gpu_available:
            w = _read_gpu_power_watts()
            if w is not None:
                self.gpu_samples.append(w)

    def run(self) -> None:
        while not self._stop_event.is_set():
            self._sample()
            self._stop_event.wait(self._interval)
        self._sample()

    def stop(self) -> None:
        self._stop_event.set()
        self.join(timeout=2.0)


def profile_callable(
    label: str,
    fn: Callable[..., Any],
    *args: Any,
    sample_interval_sec: float = 0.05,
    use_codecarbon: bool = False,
    codecarbon_country_iso3: str | None = None,
    **kwargs: Any,
) -> tuple[Any, RunTelemetry]:
    """Execute ``fn(*args, **kwargs)`` while measuring wall time, CPU time, RAM, and GPU W.

    A background thread samples resident memory (true peak RSS during the run)
    and, when ``pynvml`` is available, GPU board power so ``gpu_watts_direct``
    is a time average rather than two instantaneous readings.

    With ``use_codecarbon=True`` (and the optional ``codecarbon`` package
    installed, ``pip install -e ".[sustainability]"``) the run is also measured
    by CodeCarbon as an independent cross-check of the TDP-based model; pass
    ``codecarbon_country_iso3`` (see :data:`COMPUTE_REGION_ISO3`) for offline
    grid factors.
    """
    proc = psutil.Process(os.getpid())
    n_cores = max(1, os.cpu_count() or 1)

    sampler = _TelemetrySampler(proc, interval_sec=sample_interval_sec)
    tracker = _start_codecarbon(codecarbon_country_iso3) if use_codecarbon else None
    cpu_before = proc.cpu_times()
    sampler.start()

    t0 = time.perf_counter()
    try:
        result = fn(*args, **kwargs)
    finally:
        wall_sec = max(time.perf_counter() - t0, 1e-6)
        sampler.stop()
        cc_kwh, cc_kg = _stop_codecarbon(tracker)
    cpu_after = proc.cpu_times()

    cpu_sec = max(
        0.0,
        (cpu_after.user - cpu_before.user) + (cpu_after.system - cpu_before.system),
    )
    active_frac = float(np.clip(cpu_sec / (wall_sec * n_cores), 0.05, 1.0))
    peak_rss_gb = max(sampler.peak_rss_bytes, int(proc.memory_info().rss)) / (1024.0**3)

    if sampler.gpu_samples:
        gpu_w: float | None = float(np.mean(sampler.gpu_samples))
        method = "nvml_gpu_sampled_plus_cpu_tdp_model"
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
        measurement_method=method + ("+codecarbon" if cc_kwh is not None else ""),
        codecarbon_energy_kwh=cc_kwh,
        codecarbon_emissions_kg=cc_kg,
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
        train_sec = _as_float(rec.get("total_train_sec"), 0.0)
        infer_sec = _as_float(rec.get("total_infer_sec"), 0.0)
        oof_r2 = _as_float(rec.get("oof_r2"), float("nan"))
        oof_rmse = _as_float(rec.get("oof_rmse"), float("nan"))
        tune_mult = float(default_tune.get(m_name, 5.0))
        is_gpu = str(rec.get("device", "cpu")).startswith(("cuda", "mps"))
        hw_kwargs: dict[str, Any] = {
            "compute_region": compute_region,
            "hardware": hw,
            "active_cpu_fraction": 0.35 if m_name in {"DummyBaseline", "RidgeLinear"} else 0.75,
            "active_gpu_fraction": 0.75 if is_gpu else 0.0,
            "ram_gb": 2.5 if "CNN" in m_name else 1.2,
        }

        # Single full-CV run footprint (1x) ...
        fp_1x = estimate_resource_footprint(
            wall_sec=train_sec + infer_sec, lifecycle_multiplier=1.0, **hw_kwargs
        )
        # ... and research-lifecycle footprint: training repeated across hyperparameter
        # tuning runs (tune_mult) + one landscape inference pass. All three lifecycle
        # quantities (energy, carbon, water) use the same consistent decomposition.
        fp_life_train = estimate_resource_footprint(
            wall_sec=train_sec, lifecycle_multiplier=tune_mult, **hw_kwargs
        )
        fp_life_infer = estimate_resource_footprint(
            wall_sec=infer_sec, lifecycle_multiplier=1.0, **hw_kwargs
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
                "lifecycle_energy_wh_mid": fp_life_train["energy_wh_mid"]
                + fp_life_infer["energy_wh_mid"],
                "lifecycle_carbon_g_mid": fp_life_train["total_carbon_g_mid"]
                + fp_life_infer["total_carbon_g_mid"],
                "lifecycle_water_ml_mid": fp_life_train["water_ml_mid"]
                + fp_life_infer["water_ml_mid"],
                "eie_skill_per_wh": delta_skill_rmse / e_wh,
                "eie_skill_per_g_co2e": delta_skill_rmse / c_g,
                "eie_skill_per_ml_water": delta_skill_rmse / w_ml,
            }
        )

    out = pd.DataFrame(rows)

    # Exact 2D Pareto frontier: maximize oof_r2, minimize energy_wh_mid
    r2s = out["oof_r2"].to_numpy(dtype=np.float64)
    energies = out["energy_wh_mid"].to_numpy(dtype=np.float64)
    is_pareto = np.isfinite(r2s) & np.isfinite(energies)
    for i in range(len(out)):
        if not is_pareto[i]:
            continue
        for j in range(len(out)):
            if i == j or not (np.isfinite(r2s[j]) and np.isfinite(energies[j])):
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


def _as_float(value: Any, default: float) -> float:
    """Convert JSON/pandas values (None, NaN, numpy scalars) to float with a fallback."""
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float(default)
    return out if math.isfinite(out) else float(default)


def attach_skill_uncertainty(audit_df: pd.DataFrame, bootstrap_df: pd.DataFrame) -> pd.DataFrame:
    """Join spatial-block bootstrap skill intervals onto the footprint audit table.

    Adds ``delta_r2_ci_low/high`` (vs. each model's bootstrap reference),
    ``credibly_better`` and ``reference_model``, plus
    ``extra_compute_justified``: ``True`` only when a model costs more energy
    than its reference *and* its skill gain is credibly above zero. When the
    interval includes zero, the extra energy, water and carbon buy no
    demonstrable ecological information, which is the evidence the
    Sustainable Forest AI study needs before recommending a heavier model.
    """
    if bootstrap_df is None or bootstrap_df.empty:
        return audit_df.copy()
    cols = ["model", "reference", "delta_r2", "delta_r2_ci_low", "delta_r2_ci_high", "p_better", "credibly_better"]
    boot = bootstrap_df[[c for c in cols if c in bootstrap_df.columns]].drop_duplicates("model", keep="last")
    boot = boot.rename(columns={"reference": "reference_model", "delta_r2": "delta_r2_vs_reference"})
    out = audit_df.merge(boot, on="model", how="left")
    energy = out.set_index("model")["energy_wh_mid"]
    ref_energy = out["reference_model"].map(energy)
    justified = (out["energy_wh_mid"] > ref_energy) & out["credibly_better"].fillna(False).astype(bool)
    not_applicable = out["reference_model"].isna() | (out["model"] == out["reference_model"])
    out["extra_compute_justified"] = justified.astype(object).where(~not_applicable, None)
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
            f"This Study Area (~{study_area_ha:,.0f} ha)": study_area_ha,
            "Regional Watershed (~500k ha)": 500_000.0,
            "Provincial / State Forest Estate (~45M ha)": 45_000_000.0,
            "National Forest Estate (~350M ha)": 350_000_000.0,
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
    write_json(summary_path, summary_payload)
    log_experiment(
        out_dir,
        "phase4_sustainable_ai_audit",
        params={k: summary_payload.get(k) for k in ("compute_region", "hardware_profile")},
        metrics={"model_cost_tags": summary_payload.get("model_cost_tags")},
        artifacts=[table_path, summary_path],
    )

    return {
        "footprint_table": table_path,
        "regional_comparison": regional_path,
        "scale_projections": scale_path,
        "audit_summary": summary_path,
    }


def hardware_profile_to_dict(hw: HardwarePowerProfile) -> dict[str, Any]:
    """Serialize a hardware power profile for provenance JSON exports."""
    return asdict(hw)


def extract_layer3_cost_tag(layer3_summary: dict[str, Any] | None) -> dict[str, Any]:
    """Read the Layer 3 computational cost tag from a ``sustainable_ai_audit.json`` payload.

    This is the single contract used by Layers 5-6 (governance simulator and the
    Democratic Forest Futures prototype) to attach the *computational cost of the
    predictions* to every scenario. It understands the schema written by
    Notebook 04 (``recommended_default_model`` + ``model_cost_tags``) as well as
    the legacy ``recommended_model`` / ``model_table`` keys.

    Returns a dict with ``model``, ``energy_wh``, ``carbon_g``, ``water_ml``,
    ``oof_r2``, the energy of the most expensive (deep) model for context
    (``max_model_energy_wh`` / ``max_model_name``), and ``source`` describing
    whether values were measured upstream or are documented fallbacks.
    """
    summary = layer3_summary if isinstance(layer3_summary, dict) else {}
    tags: dict[str, dict[str, Any]] = {}
    raw_tags = summary.get("model_cost_tags")
    if isinstance(raw_tags, dict):
        tags = {str(k): dict(v) for k, v in raw_tags.items() if isinstance(v, dict)}
    for row in summary.get("model_table", []) or []:
        if isinstance(row, dict) and row.get("model"):
            entry = tags.setdefault(str(row["model"]), {})
            if "energy_wh_mid" not in entry and "total_energy_wh" in row:
                entry["energy_wh_mid"] = row["total_energy_wh"]
            for key, val in row.items():
                entry.setdefault(key, val)

    model = summary.get("recommended_default_model") or summary.get("recommended_model")
    if not model and tags:
        # Prefer the most skillful Pareto-efficient model when no explicit recommendation exists
        eff = {k: v for k, v in tags.items() if v.get("is_pareto_efficient")} or tags
        model = max(eff, key=lambda k: _as_float(eff[k].get("oof_r2"), -1e9))

    tag = tags.get(str(model), {}) if model else {}
    measured = bool(tag)
    energies = {k: _as_float(v.get("energy_wh_mid"), float("nan")) for k, v in tags.items()}
    energies = {k: v for k, v in energies.items() if math.isfinite(v)}
    max_name = max(energies, key=energies.get) if energies else "PyTorchPatchCNN"

    return {
        "model": str(model) if model else "LightGBM",
        "energy_wh": _as_float(tag.get("energy_wh_mid"), 0.036),
        "carbon_g": _as_float(tag.get("total_carbon_g_mid"), float("nan")),
        "water_ml": _as_float(tag.get("water_ml_mid"), float("nan")),
        "oof_r2": _as_float(tag.get("oof_r2"), float("nan")),
        "max_model_name": max_name,
        "max_model_energy_wh": energies.get(max_name, 2.75),
        "source": "layer3_audit" if measured else "documented_fallback_defaults",
    }
