"""Unit tests for universal study-area configuration, sensor math, and audits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import geopandas as gpd
import numpy as np
import pytest
import xarray as xr
from shapely.geometry import LineString, Point

from dfi.audit import compute_disturbance_delta, quantify_gbif_road_bias, summarize_worldcover
from dfi.config import StudyAreaConfig, list_presets, load_preset
from dfi.data import (
    compute_topographic_derivatives,
    convert_alos_palsar_dn_to_db,
    deduplicate_sentinel2_items,
    harmonize_sentinel2_dn,
)


def test_presets_load_and_compute_metric_utm() -> None:
    presets = list_presets()
    assert {
        "ottawa_gatineau_corridor",
        "waterloo_grand_river",
        "cascadia_mckenzie_fire",
        "atlantic_forest_serra_do_mar",
    }.issubset(set(presets))

    ottawa = load_preset("ottawa_gatineau_corridor")
    assert ottawa.utm_epsg == 32618
    assert ottawa.hemisphere == "north"
    assert 200.0 < ottawa.approx_area_km2 < 500.0

    brazil = load_preset("atlantic_forest_serra_do_mar")
    assert brazil.utm_epsg == 32723
    assert brazil.hemisphere == "south"
    assert brazil.growing_season_range(2023) == "2023-01-01/2023-03-31"


def test_southern_hemisphere_wraparound_and_colab_guard() -> None:
    cfg = StudyAreaConfig.from_bbox(
        study_id="valdivian_test",
        name="Valdivian Temperate Rainforest",
        bbox=(-73.40, -40.20, -73.20, -40.05),
        growing_season_months=(11, 3),
        compute_region="GLOBAL-AVG",
    )
    assert cfg.hemisphere == "south"
    assert cfg.utm_epsg == 32718
    assert cfg.growing_season_range(2023) == "2022-11-01/2023-03-31"

    with pytest.raises(ValueError, match="Colab guard"):
        StudyAreaConfig.from_bbox(
            study_id="too_big",
            name="Whole Country",
            bbox=(-90.0, 40.0, -70.0, 50.0),
        )


def test_ecological_exclusion_toggles() -> None:
    cfg_strict = load_preset(
        "ottawa_gatineau_corridor",
        protect_native_grasslands=True,
        allow_cropland_restoration=False,
    )
    assert 90 in cfg_strict.effective_excluded_classes  # wetland
    assert 95 in cfg_strict.effective_excluded_classes  # mangrove
    assert 30 in cfg_strict.effective_excluded_classes  # native grassland
    assert 40 in cfg_strict.effective_excluded_classes  # cropland

    cfg_agro = load_preset(
        "ottawa_gatineau_corridor",
        protect_native_grasslands=False,
        allow_cropland_restoration=True,
    )
    assert 90 in cfg_agro.effective_excluded_classes
    assert 30 not in cfg_agro.effective_excluded_classes
    assert 40 not in cfg_agro.effective_excluded_classes


def test_sentinel2_harmonization_and_deduplication() -> None:
    # Physical reflectance 0.25 -> DN 2500 under PB 02.12, DN 3500 under PB 05.10
    r_old = harmonize_sentinel2_dn(np.array([2500, 0], dtype=np.float32), processing_baseline=2.12)
    r_new = harmonize_sentinel2_dn(np.array([3500, 0], dtype=np.float32), processing_baseline=5.10)
    assert np.isclose(r_old[0], 0.25, atol=1e-5)
    assert np.isclose(r_new[0], 0.25, atol=1e-5)
    assert np.isnan(r_old[1]) and np.isnan(r_new[1])

    @dataclass
    class FakeItem:
        id: str
        properties: dict[str, Any]

    items = [
        FakeItem(
            "S2A_MSIL2A_20230905T155821_R097_T18TVR_20230906T021612",
            {"datetime": "2023-09-05T15:58:21Z", "s2:mgrs_tile": "18TVR", "s2:processing_baseline": "05.09"},
        ),
        FakeItem(
            "S2A_MSIL2A_20230905T155821_R097_T18TVR_20241104T145057",
            {"datetime": "2023-09-05T15:58:21Z", "s2:mgrs_tile": "18TVR", "s2:processing_baseline": "05.10"},
        ),
    ]
    deduped = deduplicate_sentinel2_items(items)
    assert len(deduped) == 1
    assert deduped[0].properties["s2:processing_baseline"] == "05.10"


def test_alos_palsar_calibration() -> None:
    # DN=10000 -> 20*log10(10000) - 83 = 80 - 83 = -3.0 dB; DN<=1 -> NaN
    out = convert_alos_palsar_dn_to_db(np.array([10000, 1, 0], dtype=np.uint16))
    assert np.isclose(out[0], -3.0, atol=1e-4)
    assert np.isnan(out[1]) and np.isnan(out[2])


def test_topographic_derivatives_v_valley() -> None:
    # Synthetic V-shaped valley along x-axis: center column should have highest TWI
    x = np.abs(np.arange(21) - 10) * 10.0  # 10 m rise per 30 m pixel -> atan(1/3) ~ 18.43 deg
    elev = np.tile(x, (21, 1))
    d = compute_topographic_derivatives(elev, resolution_m=30.0)
    assert np.isclose(d["slope_deg"][10, 5], np.degrees(np.arctan(10.0 / 30.0)), atol=0.5)
    assert d["twi"][10, 10] > d["twi"][10, 2]


def test_worldcover_summary_and_disturbance_delta() -> None:
    cfg = load_preset("ottawa_gatineau_corridor")
    arr = np.array(
        [
            [10, 10, 20, 30],
            [10, 90, 80, 50],
            [40, 60, 10, 10],
        ],
        dtype=np.uint8,
    )
    da = xr.DataArray(arr, dims=("y", "x"), coords={"y": [0, 1, 2], "x": [0, 1, 2, 3]})
    df, summary = summarize_worldcover(da, cfg, resolution_m=10.0)
    assert np.isclose(
        summary["existing_forest_ha"]
        + summary["candidate_restoration_ha"]
        + summary["excluded_total_ha"],
        summary["total_mapped_ha"],
    )
    # 90 (wetland), 80 (water), 30 (protected grassland) -> 3 pixels * 0.01 ha = 0.03 ha
    assert np.isclose(summary["protected_non_forest_ecosystems_ha"], 0.03)
    assert len(df) == 8

    # Disturbance check: NBR drops from 0.6 to 0.3 on 2 of 5 forest pixels -> dNBR = +0.30
    nbr_base = xr.DataArray(np.full((3, 4), 0.6, dtype=np.float32), dims=("y", "x"), coords=da.coords)
    nbr_rec = xr.DataArray(np.full((3, 4), 0.6, dtype=np.float32), dims=("y", "x"), coords=da.coords)
    nbr_rec.values[0, 0] = 0.3
    nbr_rec.values[0, 1] = 0.3
    base_ds = xr.Dataset({"nbr": nbr_base, "ndmi": nbr_base, "ndvi": nbr_base})
    rec_ds = xr.Dataset({"nbr": nbr_rec, "ndmi": nbr_rec, "ndvi": nbr_rec})
    _, stats = compute_disturbance_delta(base_ds, rec_ds, worldcover_da=da)
    assert stats["n_valid_forest_pixels"] == 5
    assert np.isclose(stats["disturbed_forest_pct"], 40.0)


def test_gbif_road_bias_detection() -> None:
    cfg = load_preset("ottawa_gatineau_corridor")
    aoi_utm = gpd.GeoDataFrame(geometry=[cfg.bbox_polygon_wgs84], crs="EPSG:4326").to_crs(
        f"EPSG:{cfg.utm_epsg}"
    )
    minx, miny, maxx, maxy = aoi_utm.total_bounds
    midx = 0.5 * (minx + maxx)
    roads = gpd.GeoDataFrame(
        geometry=[LineString([(midx, miny), (midx, maxy)])], crs=f"EPSG:{cfg.utm_epsg}"
    )
    rng = np.random.default_rng(0)
    # Observations tightly clustered within 50 m of road
    pts = [
        Point(midx + rng.normal(0, 25), rng.uniform(miny, maxy))
        for _ in range(150)
    ]
    gbif = gpd.GeoDataFrame(geometry=pts, crs=f"EPSG:{cfg.utm_epsg}")
    res = quantify_gbif_road_bias(gbif, roads, cfg, n_random=300, seed=0)
    assert res["status"] == "ok"
    assert res["roadside_bias_detected"] is True
    assert res["median_distance_ratio"] < 0.2
