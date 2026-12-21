"""Zero-API-key global Earth observation and ecological data loaders.

All loaders accept a :class:`dfi.config.StudyAreaConfig` and dynamically stream
only the user's study area from public STAC catalogs (Microsoft Planetary
Computer) and open environmental APIs (GBIF, OpenStreetMap Overpass, Open-Meteo).
"""

from __future__ import annotations

import json
import math
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import planetary_computer
import pystac_client
import requests
import rioxarray
import stackstac
import xarray as xr
from rasterio.enums import Resampling
from shapely.geometry import LineString, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import polygonize, unary_union

from dfi.config import ALOS_PALSAR_MOSAIC_YEARS, StudyAreaConfig

PLANETARY_COMPUTER_STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"

OVERPASS_MIRRORS: tuple[str, ...] = (
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
)

# Sentinel-2 Scene Classification Layer (SCL) values considered valid land/water
# observations: 4=Vegetation, 5=Not vegetated, 6=Water, 7=Unclassified.
# Excludes 0=No data, 1=Saturated/defective, 2=Dark/cast shadow, 3=Cloud shadow,
# 8=Cloud medium prob, 9=Cloud high prob, 10=Thin cirrus, 11=Snow/ice.
SENTINEL2_VALID_SCL: tuple[int, ...] = (4, 5, 6, 7)

# Optical bands needed for ecological indices (Blue, Green, Red, NIR, SWIR1, SWIR2)
SENTINEL2_ECOLOGY_BANDS: tuple[str, ...] = ("B02", "B03", "B04", "B08", "B11", "B12")


# Identify the toolkit to public APIs (GBIF / Overpass / Open-Meteo etiquette)
USER_AGENT = "dfi-research/0.2 (+https://github.com/evelyn0801/democratic-forest-intelligence)"
_RETRY_STATUS = frozenset({429, 500, 502, 503, 504})


def _get_json_with_retry(
    url: str,
    params: dict[str, Any],
    timeout: int,
    retries: int = 3,
    backoff_sec: float = 2.0,
) -> dict[str, Any]:
    """GET JSON from a public API, retrying transient failures (429/5xx/timeouts)."""
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            resp = requests.get(
                url, params=params, timeout=timeout, headers={"User-Agent": USER_AGENT}
            )
            if resp.status_code in _RETRY_STATUS and attempt < retries - 1:
                time.sleep(backoff_sec * (2**attempt))
                continue
            resp.raise_for_status()
            return resp.json()
        except (requests.ConnectionError, requests.Timeout) as exc:
            last_exc = exc
            if attempt < retries - 1:
                time.sleep(backoff_sec * (2**attempt))
    raise RuntimeError(f"Request to {url} failed after {retries} attempts: {last_exc}")


@dataclass
class LoadedLayer:
    """Container pairing a loaded spatial dataset with explicit provenance."""

    name: str
    data: Any
    metadata: dict[str, Any]


def open_stac_catalog(url: str = PLANETARY_COMPUTER_STAC_URL) -> pystac_client.Client:
    """Open the Microsoft Planetary Computer STAC API with automatic SAS signing."""
    return pystac_client.Client.open(url, modifier=planetary_computer.sign_inplace)


def parse_s2_processing_baseline(item: Any) -> float:
    """Parse ``s2:processing_baseline`` (e.g., ``'05.10'``) as a float."""
    raw = item.properties.get("s2:processing_baseline", "0.0")
    try:
        return float(str(raw).strip())
    except (TypeError, ValueError):
        return 0.0


def deduplicate_sentinel2_items(items: list[Any]) -> list[Any]:
    """Keep only the highest processing baseline per (MGRS tile, sensing timestamp).

    Planetary Computer hosts both original Sentinel-2 L2A acquisitions and newer
    ESA Collection-1 reprocessed products for the same sensing timestamp. Without
    deduplication, temporal composites double-count duplicate scenes.
    """
    best_by_key: dict[tuple[str, str], Any] = {}
    for item in items:
        props = item.properties
        parts = item.id.split("_")
        tile = str(props.get("s2:mgrs_tile") or (parts[4] if len(parts) > 4 else item.id))
        dt = str(props.get("datetime", ""))[:19]
        key = (tile, dt)
        current = best_by_key.get(key)
        if current is None or parse_s2_processing_baseline(item) > parse_s2_processing_baseline(
            current
        ):
            best_by_key[key] = item
    return sorted(best_by_key.values(), key=lambda it: str(it.properties.get("datetime", "")))


def select_clearest_scenes_chronological(items: list[Any], max_scenes: int) -> list[Any]:
    """Keep the ``max_scenes`` clearest scenes, returned in chronological order.

    ``stackstac.stack`` re-sorts items by date unless ``sortby_date=False``.
    Per-scene radiometric offsets (Processing Baseline >= 04.00) must be built
    in exactly the order of the stacked time axis, so we fix the order here
    (date, then item id for ties) and disable stackstac's re-sorting.
    """
    clearest = sorted(items, key=lambda it: float(it.properties.get("eo:cloud_cover", 100.0)))[
        : max(1, int(max_scenes))
    ]
    return sorted(clearest, key=lambda it: (str(it.properties.get("datetime", "")), str(it.id)))


def harmonize_sentinel2_dn(
    dn: np.ndarray | xr.DataArray,
    processing_baseline: float,
) -> np.ndarray | xr.DataArray:
    """Convert Sentinel-2 L2A digital numbers to harmonized BOA reflectance [0, 1].

    ESA Processing Baseline >= 04.00 (introduced Jan 25, 2022) adds a +1000 DN
    radiometric offset to reflectance bands. Failing to subtract 1000 before
    scaling introduces systematic bias when comparing pre-2022 vs. post-2022 imagery.
    """
    if isinstance(dn, xr.DataArray):
        arr = dn.astype("float32").where(dn > 0)
        if processing_baseline >= 4.0:
            arr = arr - 1000.0
        return (arr / 10000.0).clip(min=0.0, max=1.0)

    arr = np.asarray(dn, dtype=np.float32)
    arr = np.where(arr > 0, arr, np.nan)
    if processing_baseline >= 4.0:
        arr = arr - 1000.0
    return np.clip(arr / 10000.0, 0.0, 1.0)


def convert_alos_palsar_dn_to_db(dn: np.ndarray | xr.DataArray) -> np.ndarray | xr.DataArray:
    """Convert JAXA ALOS/ALOS-2 PALSAR uint16 DN to calibrated gamma0 (dB).

    Formula: ``gamma0_dB = 20 * log10(DN) - 83.0`` (masking nodata/fill DN <= 1).
    """
    if isinstance(dn, xr.DataArray):
        valid = dn.astype("float32").where(dn > 1)
        return 20.0 * xr.apply_ufunc(np.log10, valid, dask="parallelized") - 83.0

    arr = np.asarray(dn, dtype=np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        valid = np.where(arr > 1.0, arr, np.nan)
        return 20.0 * np.log10(valid) - 83.0


def compute_topographic_derivatives(
    elevation_m: np.ndarray,
    resolution_m: float,
) -> dict[str, np.ndarray]:
    """Compute slope, aspect, Terrain Ruggedness Index (TRI), and D8 TWI proxy.

    Parameters
    ----------
    elevation_m:
        2D array of elevation in meters on a regular metric grid.
    resolution_m:
        Grid pixel spacing in meters.
    """
    z = np.asarray(elevation_m, dtype=np.float64)
    nodata = ~np.isfinite(z)

    # Fill isolated NaNs with local median for clean derivative edges, then re-mask
    z_clean = np.where(nodata, np.nanmedian(z) if np.any(~nodata) else 0.0, z)

    dz_dy, dz_dx = np.gradient(z_clean, resolution_m)
    slope_rad = np.arctan(np.hypot(dz_dx, dz_dy))
    slope_deg = np.degrees(slope_rad)
    aspect_deg = (np.degrees(np.arctan2(-dz_dx, dz_dy)) + 360.0) % 360.0

    # Riley Terrain Ruggedness Index (RMS difference from 8 neighbors, vectorized)
    zp = np.pad(z_clean, 1, mode="edge")
    sq_diff = np.zeros_like(z_clean, dtype=np.float64)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            neighbor = zp[1 + dy : 1 + dy + z.shape[0], 1 + dx : 1 + dx + z.shape[1]]
            sq_diff += (z_clean - neighbor) ** 2
    tri = np.sqrt(sq_diff / 8.0)

    # Fast topological D8 flow accumulation for Topographic Wetness Index (TWI)
    rows, cols = z_clean.shape
    accum = np.ones((rows, cols), dtype=np.float64)
    offsets = (
        (-1, -1, math.sqrt(2.0)),
        (-1, 0, 1.0),
        (-1, 1, math.sqrt(2.0)),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (1, -1, math.sqrt(2.0)),
        (1, 0, 1.0),
        (1, 1, math.sqrt(2.0)),
    )
    # Precompute steepest-descent receiver cell for every pixel vectorized
    best_slope = np.zeros((rows, cols), dtype=np.float64)
    recv_r = np.full((rows, cols), -1, dtype=np.int32)
    recv_c = np.full((rows, cols), -1, dtype=np.int32)
    r_idx, c_idx = np.indices((rows, cols), dtype=np.int32)

    for dr, dc, dist in offsets:
        nbr = zp[1 + dr : 1 + dr + rows, 1 + dc : 1 + dc + cols]
        drop = (z_clean - nbr) / (dist * resolution_m)
        better = drop > best_slope
        # Respect raster borders so boundary cells don't wrap onto themselves
        if dr == -1:
            better[0, :] = False
        elif dr == 1:
            better[-1, :] = False
        if dc == -1:
            better[:, 0] = False
        elif dc == 1:
            better[:, -1] = False
        best_slope = np.where(better, drop, best_slope)
        recv_r = np.where(better, r_idx + dr, recv_r)
        recv_c = np.where(better, c_idx + dc, recv_c)

    order = np.argsort(z_clean.ravel())[::-1]
    rr_flat = recv_r.ravel()
    rc_flat = recv_c.ravel()
    acc_flat = accum.ravel()
    for idx in order:
        nr = rr_flat[idx]
        if nr >= 0:
            nc = rc_flat[idx]
            acc_flat[nr * cols + nc] += acc_flat[idx]

    specific_area = accum * resolution_m
    twi = np.log(specific_area / np.maximum(np.tan(slope_rad), 0.005))

    return {
        "elevation_m": np.where(nodata, np.nan, z).astype(np.float32),
        "slope_deg": np.where(nodata, np.nan, slope_deg).astype(np.float32),
        "aspect_deg": np.where(nodata, np.nan, aspect_deg).astype(np.float32),
        "tri_m": np.where(nodata, np.nan, tri).astype(np.float32),
        "twi": np.where(nodata, np.nan, twi).astype(np.float32),
    }


def load_worldcover(
    cfg: StudyAreaConfig,
    year: int = 2021,
    resolution_m: int = 10,
    catalog: pystac_client.Client | None = None,
) -> LoadedLayer:
    """Load ESA WorldCover 10 m land cover clipped and projected to ``cfg.utm_epsg``."""
    cat = catalog or open_stac_catalog()
    search = cat.search(
        collections=["esa-worldcover"],
        bbox=list(cfg.bbox),
        datetime=f"{year}-01-01/{year}-12-31",
    )
    items = list(search.items())
    if not items:
        raise RuntimeError(f"No esa-worldcover items found for bbox={cfg.bbox}, year={year}.")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stack = stackstac.stack(
            items,
            assets=["map"],
            bounds_latlon=cfg.bbox,
            epsg=cfg.utm_epsg,
            resolution=resolution_m,
            resampling=Resampling.nearest,
            fill_value=np.uint8(0),
            dtype="uint8",
            rescale=False,
        ).sel(band="map")
        mosaic = stack.where(stack > 0).max(dim="time", skipna=True).fillna(0).astype("uint8")
        mosaic = mosaic.compute()
        mosaic = xr.DataArray(
            mosaic.values,
            dims=("y", "x"),
            coords={"y": mosaic.coords["y"].values, "x": mosaic.coords["x"].values},
            name="worldcover",
        )
        mosaic.rio.write_crs(f"EPSG:{cfg.utm_epsg}", inplace=True)

    return LoadedLayer(
        name="esa_worldcover",
        data=mosaic,
        metadata={
            "collection": "esa-worldcover",
            "year": year,
            "resolution_m": resolution_m,
            "epsg": cfg.utm_epsg,
            "n_items": len(items),
            "item_ids": [it.id for it in items],
            "shape": list(mosaic.shape),
        },
    )


def load_copernicus_dem(
    cfg: StudyAreaConfig,
    resolution_m: int = 30,
    catalog: pystac_client.Client | None = None,
) -> LoadedLayer:
    """Load Copernicus DEM GLO-30 and derive slope, aspect, TRI, and TWI."""
    cat = catalog or open_stac_catalog()
    search = cat.search(collections=["cop-dem-glo-30"], bbox=list(cfg.bbox))
    items = list(search.items())
    if not items:
        raise RuntimeError(f"No cop-dem-glo-30 items found for bbox={cfg.bbox}.")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stack = stackstac.stack(
            items,
            assets=["data"],
            bounds_latlon=cfg.bbox,
            epsg=cfg.utm_epsg,
            resolution=resolution_m,
            resampling=Resampling.bilinear,
            fill_value=np.float32(np.nan),
            dtype="float32",
            rescale=False,
        ).sel(band="data")
        elev = stack.median(dim="time", skipna=True).compute()

    derivs = compute_topographic_derivatives(elev.values, resolution_m=float(resolution_m))
    ds = xr.Dataset(
        {k: (("y", "x"), v) for k, v in derivs.items()},
        coords={"y": elev.coords["y"].values, "x": elev.coords["x"].values},
    )
    ds.rio.write_crs(f"EPSG:{cfg.utm_epsg}", inplace=True)

    return LoadedLayer(
        name="copernicus_dem",
        data=ds,
        metadata={
            "collection": "cop-dem-glo-30",
            "resolution_m": resolution_m,
            "epsg": cfg.utm_epsg,
            "n_items": len(items),
            "item_ids": [it.id for it in items],
            "shape": list(elev.shape),
            "elevation_min_m": float(np.nanmin(derivs["elevation_m"])),
            "elevation_max_m": float(np.nanmax(derivs["elevation_m"])),
            "slope_mean_deg": float(np.nanmean(derivs["slope_deg"])),
        },
    )


def load_sentinel2_composite(
    cfg: StudyAreaConfig,
    year: int,
    resolution_m: int = 20,
    bands: tuple[str, ...] = SENTINEL2_ECOLOGY_BANDS,
    min_scenes: int = 3,
    max_scenes: int = 12,
    catalog: pystac_client.Client | None = None,
) -> LoadedLayer:
    """Build a cloud-masked, radiometrically harmonized Sentinel-2 median composite.

    Handles three common remote-sensing pitfalls automatically:
    1. Adaptive cloud-cover fallback when smoky/cloudy summers leave too few scenes.
    2. Deduplication of ESA Collection-1 reprocessed duplicates per timestamp.
    3. Radiometric offset harmonization across Processing Baseline < 04.00 vs. >= 04.00.
    """
    cat = catalog or open_stac_catalog()
    date_range = cfg.growing_season_range(year)

    cloud_thresholds = sorted({cfg.max_cloud_cover_pct, 25, 45, 70})
    items: list[Any] = []
    used_cloud_pct = cfg.max_cloud_cover_pct
    for threshold in cloud_thresholds:
        search = cat.search(
            collections=["sentinel-2-l2a"],
            bbox=list(cfg.bbox),
            datetime=date_range,
            query={"eo:cloud_cover": {"lt": threshold}},
        )
        raw_items = list(search.items())
        deduped = deduplicate_sentinel2_items(raw_items)
        items = deduped
        used_cloud_pct = threshold
        if len(items) >= min_scenes:
            break

    if not items:
        raise RuntimeError(
            f"No sentinel-2-l2a scenes found for bbox={cfg.bbox}, datetime={date_range}."
        )

    items = select_clearest_scenes_chronological(items, max_scenes=max_scenes)
    baselines = [parse_s2_processing_baseline(it) for it in items]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        opt = stackstac.stack(
            items,
            assets=list(bands),
            bounds_latlon=cfg.bbox,
            epsg=cfg.utm_epsg,
            resolution=resolution_m,
            resampling=Resampling.bilinear,
            fill_value=np.float32(0.0),
            dtype="float32",
            rescale=False,
            sortby_date=False,
        )
        scl = stackstac.stack(
            items,
            assets=["SCL"],
            bounds_latlon=cfg.bbox,
            epsg=cfg.utm_epsg,
            resolution=resolution_m,
            resampling=Resampling.nearest,
            fill_value=np.uint8(0),
            dtype="uint8",
            rescale=False,
            sortby_date=False,
        ).sel(band="SCL")
        if opt.sizes["time"] != len(baselines):
            raise RuntimeError(
                "Sentinel-2 stack/time mismatch: cannot align per-scene radiometric offsets."
            )

        # Harmonize PB >= 04.00 +1000 offset per timestamp
        # Positional (not label-based) alignment: duplicate timestamps across MGRS
        # tiles are common, so we attach offsets by index along the time axis.
        offset_arr = xr.DataArray(
            np.array([1000.0 if pb >= 4.0 else 0.0 for pb in baselines], dtype=np.float32),
            dims=["time"],
        )
        valid_scl = scl.isin(list(SENTINEL2_VALID_SCL))
        valid_obs = (opt.isel(band=0, drop=True) > 0) & valid_scl
        opt_valid = opt.where((opt > 0) & valid_scl)
        refl = ((opt_valid - offset_arr.variable) / 10000.0).clip(min=0.0, max=1.0)

        valid_obs_count = valid_obs.sum(dim="time").astype("uint16").compute()
        comp = refl.median(dim="time", skipna=True).compute()

    eps = 1e-6
    y_vals = comp.coords["y"].values
    x_vals = comp.coords["x"].values
    band_arrays = {band: comp.sel(band=band).values.astype(np.float32) for band in bands}
    b02 = band_arrays["B02"]
    b04 = band_arrays["B04"]
    b08 = band_arrays["B08"]
    b11 = band_arrays["B11"]
    b12 = band_arrays["B12"]

    ndvi = np.clip((b08 - b04) / (b08 + b04 + eps), -1.0, 1.0).astype(np.float32)
    ndmi = np.clip((b08 - b11) / (b08 + b11 + eps), -1.0, 1.0).astype(np.float32)
    nbr = np.clip((b08 - b12) / (b08 + b12 + eps), -1.0, 1.0).astype(np.float32)
    evi = np.clip(2.5 * (b08 - b04) / (b08 + 6.0 * b04 - 7.5 * b02 + 1.0 + eps), -1.0, 1.5).astype(
        np.float32
    )

    data_vars: dict[str, tuple[tuple[str, str], np.ndarray]] = {
        band: (("y", "x"), arr) for band, arr in band_arrays.items()
    }
    data_vars.update(
        {
            "ndvi": (("y", "x"), ndvi),
            "ndmi": (("y", "x"), ndmi),
            "nbr": (("y", "x"), nbr),
            "evi": (("y", "x"), evi),
            "valid_obs_count": (("y", "x"), valid_obs_count.values.astype(np.uint16)),
        }
    )
    ds = xr.Dataset(data_vars, coords={"y": y_vals, "x": x_vals})
    ds.rio.write_crs(f"EPSG:{cfg.utm_epsg}", inplace=True)

    return LoadedLayer(
        name=f"sentinel2_{year}",
        data=ds,
        metadata={
            "collection": "sentinel-2-l2a",
            "year": year,
            "date_range": date_range,
            "resolution_m": resolution_m,
            "epsg": cfg.utm_epsg,
            "n_scenes_used": len(items),
            "cloud_threshold_used_pct": used_cloud_pct,
            "processing_baselines": sorted({f"{pb:.2f}" for pb in baselines}),
            "pb04_offset_harmonized": any(pb >= 4.0 for pb in baselines),
            "valid_pixel_pct": float((valid_obs_count.values > 0).mean() * 100.0),
            "median_obs_per_pixel": float(np.median(valid_obs_count.values)),
        },
    )


def load_alos_palsar(
    cfg: StudyAreaConfig,
    year: int | None = None,
    resolution_m: int = 25,
    catalog: pystac_client.Client | None = None,
) -> LoadedLayer:
    """Load ALOS-2 PALSAR-2 L-band SAR (HH, HV) converted to calibrated gamma0 (dB).

    Temporal anti-leakage: when ``year`` is ``None`` the mosaic epoch defaults to
    :meth:`StudyAreaConfig.sar_mosaic_year` — the latest annual mosaic that does
    not post-date ``cfg.baseline_year``. If the requested year is missing, the
    loader searches *earlier* years first and only falls back to a later year as
    a last resort, recording ``temporal_alignment="post_baseline"`` in the
    metadata so downstream tasks can drop SAR from pre-disturbance predictors.
    """
    cat = catalog or open_stac_catalog()
    requested_year = int(year) if year is not None else cfg.sar_mosaic_year()
    candidate_years = [requested_year] + [
        y for y in sorted(ALOS_PALSAR_MOSAIC_YEARS, reverse=True) if y < requested_year
    ] + [y for y in sorted(ALOS_PALSAR_MOSAIC_YEARS) if y > requested_year]

    items: list[Any] = []
    used_year: int | None = None
    for y in candidate_years:
        search = cat.search(
            collections=["alos-palsar-mosaic"],
            bbox=list(cfg.bbox),
            datetime=f"{y}-01-01/{y}-12-31",
        )
        items = list(search.items())
        if items:
            used_year = y
            break
    if not items or used_year is None:
        raise RuntimeError(f"No alos-palsar-mosaic items found for bbox={cfg.bbox}.")

    if used_year > int(cfg.baseline_year):
        alignment = "post_baseline"
        warnings.warn(
            f"ALOS PALSAR mosaic year {used_year} post-dates baseline_year "
            f"{cfg.baseline_year}; SAR must not be used as a pre-disturbance predictor.",
            UserWarning,
            stacklevel=2,
        )
    else:
        alignment = "pre_or_at_baseline"

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stack = stackstac.stack(
            items,
            assets=["HH", "HV"],
            bounds_latlon=cfg.bbox,
            epsg=cfg.utm_epsg,
            resolution=resolution_m,
            resampling=Resampling.bilinear,
            fill_value=np.float32(0.0),
            dtype="float32",
            rescale=False,
        )
        db = convert_alos_palsar_dn_to_db(stack)
        mosaic = db.median(dim="time", skipna=True).compute()

    hh_db = mosaic.sel(band="HH").values.astype(np.float32)
    hv_db = mosaic.sel(band="HV").values.astype(np.float32)
    hv_hh_ratio_db = (hv_db - hh_db).astype(np.float32)

    ds = xr.Dataset(
        {
            "hh_db": (("y", "x"), hh_db),
            "hv_db": (("y", "x"), hv_db),
            "hv_hh_ratio_db": (("y", "x"), hv_hh_ratio_db),
        },
        coords={"y": mosaic.coords["y"].values, "x": mosaic.coords["x"].values},
    )
    ds.attrs.update(
        {
            "sar_year": int(used_year),
            "baseline_year": int(cfg.baseline_year),
            "temporal_alignment": alignment,
        }
    )
    ds.rio.write_crs(f"EPSG:{cfg.utm_epsg}", inplace=True)

    return LoadedLayer(
        name="alos_palsar_sar",
        data=ds,
        metadata={
            "collection": "alos-palsar-mosaic",
            "requested_year": requested_year,
            "year": used_year,
            "baseline_year": int(cfg.baseline_year),
            "temporal_alignment": alignment,
            "resolution_m": resolution_m,
            "epsg": cfg.utm_epsg,
            "n_items": len(items),
            "hv_median_db": float(np.nanmedian(hv_db)),
            "hh_median_db": float(np.nanmedian(hh_db)),
            "calibration": "gamma0_dB = 20*log10(DN) - 83.0 (DN > 1)",
        },
    )


def load_chloris_biomass_prior(
    cfg: StudyAreaConfig,
    year: int = 2019,
    catalog: pystac_client.Client | None = None,
) -> LoadedLayer:
    """Load coarse (~4.6 km) Chloris aboveground woody biomass as a regional prior.

    Explicitly tagged with a resolution warning so downstream notebooks never
    treat 4.6 km pixels as parcel-level ground truth.
    """
    cat = catalog or open_stac_catalog()
    search = cat.search(
        collections=["chloris-biomass"],
        bbox=list(cfg.bbox),
        datetime=f"{year}-01-01/{year}-12-31",
    )
    items = list(search.items())
    if not items:
        raise RuntimeError(f"No chloris-biomass item found for year={year}.")

    item = items[0]
    href = item.assets["biomass"].href
    da = rioxarray.open_rasterio(href, masked=True).squeeze("band", drop=True)
    # Clip in native CRS via reprojected bbox polygon. A windowed clip_box read comes
    # first so we never pull the full global ~4.6 km raster into Colab memory.
    aoi_gdf = gpd.GeoDataFrame(geometry=[cfg.bbox_polygon_wgs84], crs="EPSG:4326").to_crs(
        da.rio.crs
    )
    minx, miny, maxx, maxy = aoi_gdf.total_bounds
    pad = 2.0 * max(abs(float(r)) for r in da.rio.resolution())
    window = da.rio.clip_box(minx - pad, miny - pad, maxx + pad, maxy + pad)
    clipped = window.rio.clip(aoi_gdf.geometry, all_touched=True, drop=True)
    # Pixel area in hectares from native sinusoidal pixel size (~4633m x 4633m)
    res_x, res_y = (abs(float(r)) for r in clipped.rio.resolution())
    pixel_ha = (res_x * res_y) / 10000.0
    vals = clipped.values.astype(np.float64)
    vals = np.where((vals >= 0) & (vals < 1e9), vals, np.nan)
    agb_mg_per_ha = vals / pixel_ha

    return LoadedLayer(
        name="chloris_biomass_prior",
        data=clipped,
        metadata={
            "collection": "chloris-biomass",
            "year": year,
            "native_resolution_m": round(res_x, 1),
            "pixel_area_ha": round(pixel_ha, 1),
            "n_pixels_intersecting": int(np.isfinite(agb_mg_per_ha).sum()),
            "regional_mean_agb_mg_per_ha": (
                float(np.nanmean(agb_mg_per_ha)) if np.any(np.isfinite(agb_mg_per_ha)) else None
            ),
            "scale_warning": (
                "Coarse ~4.6 km resolution: valid ONLY as a regional biome carbon-density "
                "prior/sanity check, never as parcel-level ML training ground truth."
            ),
        },
    )


def fetch_gbif_occurrences(
    cfg: StudyAreaConfig,
    max_records: int = 1500,
    timeout: int = 25,
) -> LoadedLayer:
    """Fetch georeferenced GBIF biodiversity occurrence records for ``cfg.bbox``."""
    west, south, east, north = cfg.bbox
    wkt = f"POLYGON(({west} {south},{east} {south},{east} {north},{west} {north},{west} {south}))"
    url = "https://api.gbif.org/v1/occurrence/search"

    records: list[dict[str, Any]] = []
    total_count = 0
    offset = 0
    page_size = min(300, max_records)

    while len(records) < max_records:
        params = {
            "geometry": wkt,
            "hasCoordinate": "true",
            "hasGeospatialIssue": "false",
            "limit": min(page_size, max_records - len(records)),
            "offset": offset,
        }
        payload = _get_json_with_retry(url, params=params, timeout=timeout)
        total_count = int(payload.get("count", 0))
        batch = payload.get("results", [])
        if not batch:
            break
        for r in batch:
            lon = r.get("decimalLongitude")
            lat = r.get("decimalLatitude")
            if lon is None or lat is None:
                continue
            records.append(
                {
                    "gbif_id": r.get("key"),
                    "kingdom": r.get("kingdom"),
                    "class": r.get("class"),
                    "species": r.get("species"),
                    "year": r.get("year"),
                    "basis_of_record": r.get("basisOfRecord"),
                    "coord_uncertainty_m": r.get("coordinateUncertaintyInMeters"),
                    "lon": float(lon),
                    "lat": float(lat),
                }
            )
        offset += len(batch)
        if payload.get("endOfRecords", False):
            break

    if records:
        df = pd.DataFrame(records)
        gdf = gpd.GeoDataFrame(
            df,
            geometry=gpd.points_from_xy(df["lon"], df["lat"]),
            crs="EPSG:4326",
        ).to_crs(f"EPSG:{cfg.utm_epsg}")
    else:
        gdf = gpd.GeoDataFrame(
            columns=["gbif_id", "kingdom", "class", "species", "year", "basis_of_record"],
            geometry=[],
            crs=f"EPSG:{cfg.utm_epsg}",
        )

    return LoadedLayer(
        name="gbif_occurrences",
        data=gdf,
        metadata={
            "source": "GBIF Occurrence API v1",
            "total_catalog_records_in_bbox": total_count,
            "sampled_records": len(gdf),
            "unique_species_in_sample": int(gdf["species"].dropna().nunique()) if len(gdf) else 0,
            "epsg": cfg.utm_epsg,
        },
    )


def _overpass_post(query: str, timeout: int = 35) -> dict[str, Any]:
    """POST an Overpass QL query with automatic public-mirror failover."""
    errors: list[str] = []
    for mirror in OVERPASS_MIRRORS:
        for attempt in range(2):
            try:
                resp = requests.post(
                    mirror,
                    data={"data": query},
                    timeout=timeout,
                    headers={"User-Agent": USER_AGENT},
                )
                if resp.status_code == 200:
                    return resp.json()
                errors.append(f"{mirror} HTTP {resp.status_code}")
            except requests.RequestException as exc:
                errors.append(f"{mirror} {exc}")
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"All Overpass mirrors failed: {'; '.join(errors)}")


def _overpass_ways_to_gdf(
    elements: list[dict[str, Any]],
    filter_fn: Any,
    as_polygon: bool = False,
) -> gpd.GeoDataFrame:
    rows: list[dict[str, Any]] = []
    geoms: list[Any] = []
    for el in elements:
        if el.get("type") != "way":
            continue
        tags = el.get("tags", {})
        if not filter_fn(tags):
            continue
        pts = [(pt["lon"], pt["lat"]) for pt in el.get("geometry", [])]
        if len(pts) < 2:
            continue
        if as_polygon and len(pts) >= 4 and pts[0] == pts[-1]:
            geom = Polygon(pts)
        else:
            geom = LineString(pts)
        rows.append({**tags, "osm_id": el.get("id"), "name": tags.get("name")})
        geoms.append(geom)
    if not geoms:
        return gpd.GeoDataFrame(columns=["osm_id", "name"], geometry=[], crs="EPSG:4326")
    return gpd.GeoDataFrame(rows, geometry=geoms, crs="EPSG:4326")


def _overpass_relation_to_geometry(element: dict[str, Any]) -> BaseGeometry | None:
    """Assemble an OSM multipolygon relation (``out geom``) into a shapely geometry.

    Many large protected areas (national/provincial parks, conservation areas)
    are mapped as ``type=multipolygon`` / ``type=boundary`` *relations* whose
    outer ring is split across many member ways. Outer member ways are noded and
    polygonized; inner member rings are subtracted.
    """

    def _ring_lines(role_ok: set[str]) -> list[LineString]:
        lines: list[LineString] = []
        for mem in element.get("members", []):
            if mem.get("type") != "way" or str(mem.get("role", "")) not in role_ok:
                continue
            pts = [(pt["lon"], pt["lat"]) for pt in (mem.get("geometry") or []) if pt]
            if len(pts) >= 2:
                lines.append(LineString(pts))
        return lines

    outer_lines = _ring_lines({"outer", ""})
    if not outer_lines:
        return None
    outer_polys = list(polygonize(unary_union(outer_lines)))
    if not outer_polys:
        return None
    geom = unary_union(outer_polys)
    inner_lines = _ring_lines({"inner"})
    if inner_lines:
        inner_polys = list(polygonize(unary_union(inner_lines)))
        if inner_polys:
            geom = geom.difference(unary_union(inner_polys))
    return None if geom.is_empty else geom


def _overpass_relations_to_gdf(
    elements: list[dict[str, Any]],
    filter_fn: Any,
) -> gpd.GeoDataFrame:
    rows: list[dict[str, Any]] = []
    geoms: list[Any] = []
    for el in elements:
        if el.get("type") != "relation":
            continue
        tags = el.get("tags", {})
        if not filter_fn(tags):
            continue
        geom = _overpass_relation_to_geometry(el)
        if geom is None:
            continue
        rows.append({**tags, "osm_id": el.get("id"), "name": tags.get("name")})
        geoms.append(geom)
    if not geoms:
        return gpd.GeoDataFrame(columns=["osm_id", "name"], geometry=[], crs="EPSG:4326")
    return gpd.GeoDataFrame(rows, geometry=geoms, crs="EPSG:4326")


def fetch_osm_infrastructure(
    cfg: StudyAreaConfig,
    cache_path: str | Path | None = None,
    timeout: int = 35,
) -> LoadedLayer:
    """Fetch OSM major/local roads, waterways, and protected areas via Overpass."""
    west, south, east, north = cfg.bbox
    bbox_s = f"{south},{west},{north},{east}"
    query = (
        f"[out:json][timeout:{timeout}];("
        f'way["highway"~"motorway|trunk|primary|secondary|tertiary|unclassified|residential"]({bbox_s});'
        f'way["waterway"~"river|stream|creek|canal"]({bbox_s});'
        f'way["boundary"="protected_area"]({bbox_s});'
        f'way["leisure"="nature_reserve"]({bbox_s});'
        f'relation["boundary"="protected_area"]({bbox_s});'
        f'relation["leisure"="nature_reserve"]({bbox_s});'
        f'relation["boundary"="national_park"]({bbox_s});'
        f");out tags geom;"
    )

    payload: dict[str, Any] | None = None
    status = "live"
    cache_file = Path(cache_path) if cache_path else None
    if cache_file and cache_file.exists():
        payload = json.loads(cache_file.read_text(encoding="utf-8"))
        status = "cached"
    else:
        try:
            payload = _overpass_post(query, timeout=timeout)
            if cache_file:
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                cache_file.write_text(json.dumps(payload), encoding="utf-8")
        except RuntimeError as exc:
            status = f"unavailable ({exc})"
            payload = {"elements": []}

    elements = payload.get("elements", [])
    roads = _overpass_ways_to_gdf(elements, lambda t: "highway" in t).to_crs(
        f"EPSG:{cfg.utm_epsg}"
    )
    waterways = _overpass_ways_to_gdf(elements, lambda t: "waterway" in t).to_crs(
        f"EPSG:{cfg.utm_epsg}"
    )
    def _is_protected(t: dict[str, Any]) -> bool:
        return (
            t.get("boundary") in {"protected_area", "national_park"}
            or t.get("leisure") == "nature_reserve"
        )

    protected_ways = _overpass_ways_to_gdf(elements, _is_protected, as_polygon=True)
    protected_rels = _overpass_relations_to_gdf(elements, _is_protected)
    protected_parts = [g for g in (protected_ways, protected_rels) if len(g) > 0]
    protected = (
        gpd.GeoDataFrame(
            pd.concat(protected_parts, ignore_index=True), geometry="geometry", crs="EPSG:4326"
        )
        if protected_parts
        else protected_ways
    ).to_crs(f"EPSG:{cfg.utm_epsg}")

    return LoadedLayer(
        name="osm_infrastructure",
        data={"roads": roads, "waterways": waterways, "protected_areas": protected},
        metadata={
            "source": "OpenStreetMap Overpass API",
            "status": status,
            "n_roads": len(roads),
            "n_waterways": len(waterways),
            "n_protected_ways": len(protected_ways),
            "n_protected_relations": len(protected_rels),
            "n_protected_features": len(protected),
            "epsg": cfg.utm_epsg,
        },
    )


def fetch_open_meteo_climate(
    cfg: StudyAreaConfig,
    start_year: int | None = None,
    end_year: int | None = None,
    timeout: int = 25,
) -> LoadedLayer:
    """Fetch daily historical climate & FAO reference evapotranspiration (Open-Meteo)."""
    sy = start_year or (cfg.baseline_year - 1)
    ey = end_year or cfg.recent_year
    # The ERA5-based archive lags real time by several days; never request future dates.
    latest_available = (pd.Timestamp.now(tz="UTC").normalize() - pd.Timedelta(days=7)).date()
    end_date = min(pd.Timestamp(f"{ey:04d}-12-31").date(), latest_available)
    if end_date < pd.Timestamp(f"{sy:04d}-01-01").date():
        raise ValueError(f"Climate window {sy}-{ey} lies entirely in the future.")
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": round(cfg.centroid_lat, 4),
        "longitude": round(cfg.centroid_lon, 4),
        "start_date": f"{sy:04d}-01-01",
        "end_date": end_date.isoformat(),
        "daily": "temperature_2m_mean,precipitation_sum,et0_fao_evapotranspiration",
        "timezone": "UTC",
    }
    daily = _get_json_with_retry(url, params=params, timeout=timeout)["daily"]
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(daily["time"]),
            "temp_mean_c": pd.to_numeric(daily["temperature_2m_mean"], errors="coerce"),
            "precip_mm": pd.to_numeric(daily["precipitation_sum"], errors="coerce"),
            "et0_mm": pd.to_numeric(daily["et0_fao_evapotranspiration"], errors="coerce"),
        }
    )
    df["water_balance_mm"] = df["precip_mm"] - df["et0_mm"]
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month

    annual = (
        df.groupby("year")
        .agg(
            temp_mean_c=("temp_mean_c", "mean"),
            precip_total_mm=("precip_mm", "sum"),
            et0_total_mm=("et0_mm", "sum"),
            water_balance_mm=("water_balance_mm", "sum"),
            n_days=("date", "count"),
        )
        .reset_index()
    )
    annual["complete_year"] = annual["n_days"] >= 365
    # Annual totals are only comparable across complete years (a partial final year
    # would bias precipitation/ET0 sums downward).
    complete = annual[annual["complete_year"]] if annual["complete_year"].any() else annual

    return LoadedLayer(
        name="open_meteo_climate",
        data={"daily": df, "annual": annual},
        metadata={
            "source": "Open-Meteo Historical Weather API (ERA5 reanalysis)",
            "centroid_lat": round(cfg.centroid_lat, 4),
            "centroid_lon": round(cfg.centroid_lon, 4),
            "years": [sy, ey],
            "end_date": end_date.isoformat(),
            "partial_final_year": end_date.year == ey and end_date.month < 12,
            "n_complete_years": int(annual["complete_year"].sum()),
            "mean_annual_temp_c": round(float(complete["temp_mean_c"].mean()), 2),
            "mean_annual_precip_mm": round(float(complete["precip_total_mm"].mean()), 1),
            "mean_annual_water_balance_mm": round(float(complete["water_balance_mm"].mean()), 1),
        },
    )


def load_sovereignty_mask(cfg: StudyAreaConfig) -> gpd.GeoDataFrame | None:
    """Load an optional user-supplied sovereignty/consent exclusion mask."""
    if not cfg.sovereignty_mask_geojson:
        return None
    gdf = gpd.read_file(cfg.sovereignty_mask_geojson)
    return gdf.to_crs(f"EPSG:{cfg.utm_epsg}")
