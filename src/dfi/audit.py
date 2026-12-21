"""Ecological, spectral, and statistical data-quality audit routines (Phase 0).

These helpers power Notebook 00 so that every study area undergoes a rigorous
scientific audit before any ML model or restoration optimizer is run.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import mannwhitneyu
from shapely.geometry import Point

from dfi.config import WORLDCOVER_CLASSES, StudyAreaConfig
from dfi.utils import log_experiment, write_json


def summarize_worldcover(
    wc_da: xr.DataArray,
    cfg: StudyAreaConfig,
    resolution_m: float = 10.0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Quantify land-cover hectares and ecological restoration eligibility.

    Explicitly separates:
    - Existing tree cover (class 10)
    - Eligible restoration candidates (shrubland, bare/sparse, and conditionally
      grassland/cropland only when configured)
    - Hard-excluded ecosystems & human infrastructure (wetlands, mangroves,
      water, snow/ice, moss/lichen, built-up) so restoration never harms intact
      non-forest ecosystems.
    """
    arr = np.asarray(wc_da.values)
    valid = arr[arr > 0]
    pixel_ha = (resolution_m * resolution_m) / 10000.0
    total_valid_ha = len(valid) * pixel_ha
    excluded_set = set(cfg.effective_excluded_classes)

    rows: list[dict[str, Any]] = []
    values, counts = np.unique(valid, return_counts=True)
    for code, count in zip(values.tolist(), counts.tolist()):
        info = WORLDCOVER_CLASSES.get(
            int(code), {"name": f"Unknown ({code})", "color": "#888888", "role": "unknown"}
        )
        area_ha = count * pixel_ha
        pct = (area_ha / total_valid_ha * 100.0) if total_valid_ha > 0 else 0.0
        if int(code) == 10:
            eligibility = "existing_forest"
        elif int(code) in excluded_set:
            eligibility = "excluded"
        else:
            eligibility = "candidate_restoration"
        rows.append(
            {
                "class_code": int(code),
                "class_name": info["name"],
                "color": info["color"],
                "area_ha": round(area_ha, 2),
                "pct_landscape": round(pct, 2),
                "eligibility": eligibility,
            }
        )

    df = pd.DataFrame(rows).sort_values("area_ha", ascending=False).reset_index(drop=True)
    by_elig = df.groupby("eligibility")["area_ha"].sum().to_dict() if len(df) else {}
    non_forest_eco_codes = {70, 80, 90, 95, 100}
    if cfg.protect_native_grasslands:
        non_forest_eco_codes.add(30)
    protected_non_forest_ha = float(
        df[df["class_code"].isin(non_forest_eco_codes)]["area_ha"].sum()
    )

    summary = {
        "total_mapped_ha": round(total_valid_ha, 2),
        "existing_forest_ha": round(float(by_elig.get("existing_forest", 0.0)), 2),
        "existing_forest_pct": round(
            float(by_elig.get("existing_forest", 0.0)) / total_valid_ha * 100.0
            if total_valid_ha > 0
            else 0.0,
            2,
        ),
        "candidate_restoration_ha": round(float(by_elig.get("candidate_restoration", 0.0)), 2),
        "excluded_total_ha": round(float(by_elig.get("excluded", 0.0)), 2),
        "protected_non_forest_ecosystems_ha": round(protected_non_forest_ha, 2),
        "effective_excluded_classes": list(cfg.effective_excluded_classes),
    }
    return df, summary


def compute_disturbance_delta(
    s2_baseline: xr.Dataset,
    s2_recent: xr.Dataset,
    worldcover_da: xr.DataArray | None = None,
    dnbr_disturbance_threshold: float = 0.10,
) -> tuple[xr.Dataset, dict[str, Any]]:
    """Compute baseline-to-recent spectral change indices (dNDVI, dNDMI, dNBR).

    Uses the standard remote-sensing disturbance convention:
    - ``dNBR = NBR_baseline - NBR_recent`` (> +0.10 indicates canopy loss / stress)
    - ``dNDMI = NDMI_baseline - NDMI_recent`` (> 0 indicates moisture decline)
    - ``dNDVI = NDVI_recent - NDVI_baseline`` (< 0 indicates greenness loss)
    """
    # Align recent grid to baseline grid if minor coordinate offsets exist
    recent_aligned = s2_recent.interp_like(s2_baseline, method="nearest")
    dnbr = s2_baseline["nbr"] - recent_aligned["nbr"]
    dndmi = s2_baseline["ndmi"] - recent_aligned["ndmi"]
    dndvi = recent_aligned["ndvi"] - s2_baseline["ndvi"]

    if worldcover_da is not None:
        wc_aligned = worldcover_da.interp(
            x=s2_baseline.coords["x"],
            y=s2_baseline.coords["y"],
            method="nearest",
        )
        forest_mask = wc_aligned == 10
    else:
        forest_mask = xr.ones_like(dnbr, dtype=bool)

    ds = xr.Dataset(
        {
            "dnbr": dnbr,
            "dndmi": dndmi,
            "dndvi": dndvi,
            "forest_mask": forest_mask,
        }
    )
    if s2_baseline.rio.crs is not None:
        ds.rio.write_crs(s2_baseline.rio.crs, inplace=True)

    f_dnbr = dnbr.values[forest_mask.values]
    f_dnbr = f_dnbr[np.isfinite(f_dnbr)]
    f_dndvi = dndvi.values[forest_mask.values]
    f_dndvi = f_dndvi[np.isfinite(f_dndvi)]

    if len(f_dnbr) > 0:
        disturbed_pct = float((f_dnbr >= dnbr_disturbance_threshold).mean() * 100.0)
        regrowth_pct = float((f_dnbr <= -dnbr_disturbance_threshold).mean() * 100.0)
        stats = {
            "n_valid_forest_pixels": len(f_dnbr),
            "dnbr_median_forest": round(float(np.median(f_dnbr)), 4),
            "dnbr_p90_forest": round(float(np.percentile(f_dnbr, 90)), 4),
            "dndvi_median_forest": round(float(np.median(f_dndvi)), 4),
            "disturbed_forest_pct": round(disturbed_pct, 2),
            "regrowth_forest_pct": round(regrowth_pct, 2),
            "dnbr_threshold": dnbr_disturbance_threshold,
        }
    else:
        stats = {"n_valid_forest_pixels": 0, "disturbed_forest_pct": None}
    return ds, stats


def quantify_gbif_road_bias(
    gbif_gdf: gpd.GeoDataFrame,
    roads_gdf: gpd.GeoDataFrame,
    cfg: StudyAreaConfig,
    n_random: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Test whether GBIF biodiversity observations are biased toward roads.

    Compares the nearest-road distance of observed GBIF records against spatially
    uniform random points in the same landscape using a one-sided Mann-Whitney U
    test. Detecting this bias prevents treating raw citizen-science observation
    counts as unbiased species-richness ground truth.
    """
    if len(gbif_gdf) == 0 or len(roads_gdf) == 0:
        return {
            "status": "skipped",
            "reason": "Requires non-empty GBIF observations and OSM road geometries.",
        }

    # Generate uniform random background points across the study area in metric UTM
    aoi_utm = gpd.GeoDataFrame(geometry=[cfg.bbox_polygon_wgs84], crs="EPSG:4326").to_crs(
        f"EPSG:{cfg.utm_epsg}"
    )
    minx, miny, maxx, maxy = aoi_utm.total_bounds
    rng = np.random.default_rng(seed)
    rx = rng.uniform(minx, maxx, size=n_random)
    ry = rng.uniform(miny, maxy, size=n_random)
    bg_gdf = gpd.GeoDataFrame(
        geometry=[Point(x, y) for x, y in zip(rx, ry)], crs=f"EPSG:{cfg.utm_epsg}"
    )

    roads_clean = roads_gdf[["geometry"]].copy()
    gbif_dist = (
        gpd.sjoin_nearest(gbif_gdf[["geometry"]], roads_clean, how="left", distance_col="dist_m")
        .groupby(level=0)["dist_m"]
        .min()
        .dropna()
        .values
    )
    bg_dist = (
        gpd.sjoin_nearest(bg_gdf, roads_clean, how="left", distance_col="dist_m")
        .groupby(level=0)["dist_m"]
        .min()
        .dropna()
        .values
    )

    if len(gbif_dist) < 10 or len(bg_dist) < 10:
        return {"status": "skipped", "reason": "Insufficient matched distances for bias test."}

    u_stat, p_val = mannwhitneyu(gbif_dist, bg_dist, alternative="less")
    gbif_med = float(np.median(gbif_dist))
    bg_med = float(np.median(bg_dist))
    ratio = gbif_med / bg_med if bg_med > 0 else np.nan

    return {
        "status": "ok",
        "gbif_median_dist_to_road_m": round(gbif_med, 1),
        "random_median_dist_to_road_m": round(bg_med, 1),
        "median_distance_ratio": round(ratio, 3),
        "mann_whitney_u": float(u_stat),
        "p_value_closer_than_random": float(p_val),
        "roadside_bias_detected": bool(p_val < 0.01 and ratio < 0.8),
        "gbif_distances_m": gbif_dist,
        "random_distances_m": bg_dist,
    }


def save_audit_summary(
    cfg: StudyAreaConfig,
    summary_payload: dict[str, Any],
    output_dir: str | Path,
) -> Path:
    """Persist structured JSON audit provenance for downstream notebooks."""
    out_dir = Path(output_dir) / cfg.id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "audit_summary.json"

    def _clean(obj: Any) -> Any:
        if isinstance(obj, np.ndarray):
            return {"count": int(obj.size), "median": float(np.nanmedian(obj))}
        if isinstance(obj, (np.floating, np.integer, np.bool_)):
            return obj.item()
        if isinstance(obj, dict):
            return {str(k): _clean(v) for k, v in obj.items() if not str(k).endswith("_distances_m")}
        if isinstance(obj, (list, tuple)):
            return [_clean(v) for v in obj]
        return obj

    full_doc = {
        "study_area": cfg.to_dict(),
        "audit": _clean(summary_payload),
    }
    write_json(out_path, full_doc)
    log_experiment(out_dir, "phase0_data_audit", params=cfg.to_dict(), artifacts=[out_path])
    return out_path
