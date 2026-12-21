"""Landscape ecology, spatial feature engineering, and graph connectivity (Phase 1).

Transforms Phase 0 multi-sensor rasters and vectors into an analysis-ready
metric hexagonal planning-unit dataset with:
- Exact forest interior core (>100 m edge buffer) and seed-source distance metrics
- Ecologically differentiated restoration pathways (preventing wetland/alvar harm)
- Resistance-surface Probability of Connectivity (PC) and exact marginal dPC
  decomposition (intra, flux, and connector/bridge) for both existing forest
  patches and candidate restoration units
- Spatial block assignments and Moran's I autocorrelation diagnostics for Phase 2 ML
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio.features
import xarray as xr
from affine import Affine
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
from shapely.geometry import Polygon

from dfi.config import StudyAreaConfig
from dfi.local_layers import open_habitat_coverage
from dfi.utils import log_experiment, write_json

# Landscape movement resistance weights by ESA WorldCover class (1 = lowest cost).
# Higher values represent greater movement friction for forest-dependent species.
DEFAULT_RESISTANCE_WEIGHTS: dict[int, float] = {
    10: 1.0,   # Tree cover (preferred habitat)
    20: 2.5,   # Shrubland
    30: 5.0,   # Grassland / old-field
    40: 10.0,  # Cropland
    50: 50.0,  # Built-up / urban barrier
    60: 8.0,   # Bare / sparse vegetation
    70: 30.0,  # Snow and ice
    80: 25.0,  # Permanent water
    90: 3.0,   # Herbaceous wetland (semi-permeable corridor)
    95: 1.5,   # Mangroves
    100: 4.0,  # Moss / lichen
}

PATHWAY_COLORS: dict[str, str] = {
    "intact_core_forest": "#1b5e20",
    "degraded_forest_recovery": "#66bb6a",
    "riparian_buffer_restoration": "#0288d1",
    "assisted_natural_regeneration": "#fbc02d",
    "active_corridor_reconnection": "#f57c00",
    "policy_gated_open_or_crop": "#ce93d8",
    "excluded_non_forest_ecosystem": "#78909c",
    "protected_open_habitat": "#a1887f",
    "sovereignty_boundary": "#6d4c41",
}


@dataclass(frozen=True)
class ConnectivityResult:
    """Outputs of resistance-surface Probability of Connectivity (PC) analysis."""

    baseline_pc: float
    dispersal_median_m: float
    total_landscape_area_ha: float
    n_patches: int
    patches_gdf: gpd.GeoDataFrame
    unit_delta_pc: pd.DataFrame


def build_planning_grid(
    cfg: StudyAreaConfig,
    cell_size_m: float | None = None,
    geometry_type: str = "hex",
) -> gpd.GeoDataFrame:
    """Create a uniform metric planning grid (hexagons or squares) in ``cfg.utm_epsg``.

    Hexagonal cells are sized so that each hexagon's area equals ``cell_size_m**2``
    (e.g., ``250 m -> 6.25 ha``), ensuring isotropic 6-neighbor adjacency with
    consistent planning-unit areas anywhere on Earth.
    """
    size = float(cell_size_m or cfg.grid_cell_size_m)
    aoi_utm = gpd.GeoDataFrame(geometry=[cfg.bbox_polygon_wgs84], crs="EPSG:4326").to_crs(
        f"EPSG:{cfg.utm_epsg}"
    )
    aoi_geom = aoi_utm.geometry.iloc[0]
    minx, miny, maxx, maxy = aoi_geom.bounds

    geoms: list[Polygon] = []
    rows: list[dict[str, Any]] = []
    unit_id = 0

    if geometry_type == "hex":
        target_area = size * size
        # Area of regular hexagon = (3 * sqrt(3) / 2) * R^2
        radius = math.sqrt((2.0 * target_area) / (3.0 * math.sqrt(3.0)))
        dx = 1.5 * radius
        dy = math.sqrt(3.0) * radius
        angles = [math.radians(60 * k) for k in range(6)]
        cos_a = [math.cos(a) for a in angles]
        sin_a = [math.sin(a) for a in angles]

        n_cols = math.ceil((maxx - minx) / dx) + 2
        n_rows = math.ceil((maxy - miny) / dy) + 2
        for col in range(n_cols):
            cx = minx + col * dx
            y_offset = 0.5 * dy if (col % 2 == 1) else 0.0
            for row in range(n_rows):
                cy = miny + row * dy + y_offset
                poly = Polygon([(cx + radius * c, cy + radius * s) for c, s in zip(cos_a, sin_a)])
                if not poly.intersects(aoi_geom):
                    continue
                unit_id += 1
                geoms.append(poly)
                rows.append(
                    {
                        "unit_id": unit_id,
                        "grid_row": row,
                        "grid_col": col,
                        "centroid_x": cx,
                        "centroid_y": cy,
                        "area_ha": poly.area / 10000.0,
                    }
                )
    elif geometry_type == "square":
        xs = np.arange(minx, maxx, size)
        ys = np.arange(miny, maxy, size)
        for col, x0 in enumerate(xs):
            for row, y0 in enumerate(ys):
                poly = Polygon(
                    [(x0, y0), (x0 + size, y0), (x0 + size, y0 + size), (x0, y0 + size)]
                )
                if not poly.intersects(aoi_geom):
                    continue
                unit_id += 1
                geoms.append(poly)
                rows.append(
                    {
                        "unit_id": unit_id,
                        "grid_row": row,
                        "grid_col": col,
                        "centroid_x": x0 + 0.5 * size,
                        "centroid_y": y0 + 0.5 * size,
                        "area_ha": poly.area / 10000.0,
                    }
                )
    else:
        raise ValueError(f"geometry_type must be 'hex' or 'square', got {geometry_type!r}")

    return gpd.GeoDataFrame(rows, geometry=geoms, crs=f"EPSG:{cfg.utm_epsg}")


def _grid_transform_from_coords(x: np.ndarray, y: np.ndarray) -> Affine:
    """Compute pixel-edge Affine transform from regular 1D x/y coordinate centers."""
    dx = float(np.median(np.diff(x)))
    dy = float(np.median(np.diff(y)))
    # Handle ascending or descending y coordinates cleanly
    x0 = float(x[0]) - 0.5 * dx
    y0 = float(y[0]) - 0.5 * dy
    return Affine(dx, 0.0, x0, 0.0, dy, y0)


def _rasterize_unit_ids(
    grid_gdf: gpd.GeoDataFrame,
    x_coords: np.ndarray,
    y_coords: np.ndarray,
) -> np.ndarray:
    """Rasterize integer ``unit_id`` polygons onto a target raster's exact grid."""
    transform = _grid_transform_from_coords(x_coords, y_coords)
    shapes = zip(grid_gdf.geometry, grid_gdf["unit_id"].astype(np.int32))
    return rasterio.features.rasterize(
        shapes=shapes,
        out_shape=(len(y_coords), len(x_coords)),
        transform=transform,
        fill=0,
        dtype="int32",
        all_touched=False,
    )


def _zonal_continuous_stats(
    unit_raster: np.ndarray,
    values: np.ndarray,
    unit_ids: np.ndarray,
    stats: tuple[str, ...] = ("mean",),
) -> dict[str, np.ndarray]:
    """Fast vectorized zonal reductions for a continuous 2D array."""
    mask = (unit_raster > 0) & np.isfinite(values)
    uid = unit_raster[mask]
    val = values[mask].astype(np.float64)

    out: dict[str, np.ndarray] = {}
    if len(uid) == 0:
        for s in stats:
            out[s] = np.full(len(unit_ids), np.nan, dtype=np.float64)
        return out

    df = pd.DataFrame({"uid": uid, "val": val})
    grp = df.groupby("uid")["val"]
    idx = pd.Index(unit_ids, name="uid")
    for s in stats:
        if s == "mean":
            series = grp.mean()
        elif s == "std":
            series = grp.std()
        elif s == "median":
            series = grp.median()
        elif s == "p90":
            series = grp.quantile(0.90)
        elif s == "min":
            series = grp.min()
        else:
            raise ValueError(f"Unsupported stat {s!r}")
        out[s] = series.reindex(idx).to_numpy(dtype=np.float64)
    return out


def compute_forest_structure_rasters(
    wc_arr: np.ndarray,
    resolution_m: float = 10.0,
    interior_edge_buffer_m: float = 100.0,
) -> dict[str, np.ndarray]:
    """Compute exact 10 m interior core forest, edge transitions, and seed distances.

    Parameters
    ----------
    wc_arr:
        2D integer ESA WorldCover raster.
    resolution_m:
        Pixel spacing in meters (10 m for ESA WorldCover).
    interior_edge_buffer_m:
        Minimum distance inside forest canopy required for interior core habitat
        (default 100 m, standard for forest-interior breeding birds).
    """
    is_forest = wc_arr == 10
    # Distance inside forest to nearest non-forest edge (0 outside forest)
    dist_inside_forest_m = ndimage.distance_transform_edt(is_forest) * resolution_m
    is_interior_core = dist_inside_forest_m >= interior_edge_buffer_m

    # Distance outside forest to nearest forest seed source (0 inside forest)
    dist_to_forest_m = ndimage.distance_transform_edt(~is_forest) * resolution_m

    # Count pixel boundary transitions between forest and non-forest (4-neighborhood)
    edge_count = np.zeros(wc_arr.shape, dtype=np.uint8)
    diff_h = is_forest[:, :-1] != is_forest[:, 1:]
    edge_count[:, :-1] += diff_h.astype(np.uint8)
    edge_count[:, 1:] += diff_h.astype(np.uint8)
    diff_v = is_forest[:-1, :] != is_forest[1:, :]
    edge_count[:-1, :] += diff_v.astype(np.uint8)
    edge_count[1:, :] += diff_v.astype(np.uint8)
    # Each boundary segment counted on both sides -> divide by 2 and multiply by pixel length
    edge_length_m = 0.5 * edge_count.astype(np.float32) * resolution_m

    return {
        "is_forest": is_forest,
        "is_interior_core": is_interior_core,
        "dist_to_forest_m": dist_to_forest_m.astype(np.float32),
        "edge_length_m": edge_length_m,
    }


def extract_unit_features(
    grid_gdf: gpd.GeoDataFrame,
    cfg: StudyAreaConfig,
    worldcover_da: xr.DataArray,
    dem_ds: xr.Dataset,
    s2_baseline_ds: xr.Dataset,
    s2_recent_ds: xr.Dataset,
    s2_delta_ds: xr.Dataset,
    sar_ds: xr.Dataset,
    roads_gdf: gpd.GeoDataFrame | None = None,
    waterways_gdf: gpd.GeoDataFrame | None = None,
    protected_gdf: gpd.GeoDataFrame | None = None,
    gbif_gdf: gpd.GeoDataFrame | None = None,
    sovereignty_gdf: gpd.GeoDataFrame | None = None,
    interior_edge_buffer_m: float = 100.0,
) -> gpd.GeoDataFrame:
    """Aggregate all Phase 0 multi-sensor layers onto the hexagonal planning grid."""
    gdf = grid_gdf.copy()
    unit_ids = gdf["unit_id"].to_numpy()
    max_uid = int(unit_ids.max())

    # 1. ESA WorldCover 10 m + Interior Core + Edge Density + Seed-Source Distance
    wc_vals = np.asarray(worldcover_da.values, dtype=np.uint8)
    wc_res = abs(float(np.median(np.diff(worldcover_da.coords["x"].values))))
    wc_uid = _rasterize_unit_ids(
        gdf, worldcover_da.coords["x"].values, worldcover_da.coords["y"].values
    )
    valid_wc = (wc_uid > 0) & (wc_vals > 0)
    total_px = np.bincount(wc_uid[valid_wc], minlength=max_uid + 1)[unit_ids].astype(np.float64)
    safe_tot = np.where(total_px > 0, total_px, np.nan)

    class_groups = {
        "forest_frac": (10,),
        "shrub_frac": (20,),
        "grass_frac": (30,),
        "crop_frac": (40,),
        "built_frac": (50,),
        "bare_frac": (60,),
        "water_frac": (80,),
        "wetland_frac": (70, 90, 95, 100),
    }
    class_fracs_list: list[np.ndarray] = []
    for col, codes in class_groups.items():
        m = valid_wc & np.isin(wc_vals, list(codes))
        cnt = np.bincount(wc_uid[m], minlength=max_uid + 1)[unit_ids]
        frac = np.where(np.isfinite(safe_tot), cnt / safe_tot, 0.0)
        gdf[col] = np.round(frac, 4)
        class_fracs_list.append(frac)

    # Shannon land-cover diversity H' = -sum(p * ln(p))
    frac_mat = np.vstack(class_fracs_list)
    with np.errstate(divide="ignore", invalid="ignore"):
        shannon = -np.nansum(np.where(frac_mat > 0, frac_mat * np.log(frac_mat), 0.0), axis=0)
    gdf["shannon_lc_diversity"] = np.round(shannon, 4)

    struct = compute_forest_structure_rasters(
        wc_vals, resolution_m=wc_res, interior_edge_buffer_m=interior_edge_buffer_m
    )
    core_cnt = np.bincount(wc_uid[valid_wc & struct["is_interior_core"]], minlength=max_uid + 1)[
        unit_ids
    ]
    gdf["interior_forest_frac"] = np.round(
        np.where(np.isfinite(safe_tot), core_cnt / safe_tot, 0.0), 4
    )
    gdf["forest_area_ha"] = np.round(gdf["forest_frac"] * gdf["area_ha"], 4)

    edge_sum_m = np.bincount(
        wc_uid[valid_wc], weights=struct["edge_length_m"][valid_wc], minlength=max_uid + 1
    )[unit_ids]
    gdf["forest_edge_m_per_ha"] = np.round(edge_sum_m / np.maximum(gdf["area_ha"].to_numpy(), 0.01), 2)

    non_forest_mask = valid_wc & (~struct["is_forest"])
    nf_cnt = np.bincount(wc_uid[non_forest_mask], minlength=max_uid + 1)[unit_ids]
    nf_dist_sum = np.bincount(
        wc_uid[non_forest_mask],
        weights=struct["dist_to_forest_m"][non_forest_mask],
        minlength=max_uid + 1,
    )[unit_ids]
    gdf["mean_dist_to_forest_m"] = np.round(
        np.where(nf_cnt > 0, nf_dist_sum / np.maximum(nf_cnt, 1), 0.0), 1
    )

    # 2. Copernicus DEM 30 m (elevation, slope, TRI, D8 TWI)
    dem_uid = _rasterize_unit_ids(gdf, dem_ds.coords["x"].values, dem_ds.coords["y"].values)
    elev_s = _zonal_continuous_stats(dem_uid, dem_ds["elevation_m"].values, unit_ids, ("mean", "std"))
    slope_s = _zonal_continuous_stats(dem_uid, dem_ds["slope_deg"].values, unit_ids, ("mean", "p90"))
    tri_s = _zonal_continuous_stats(dem_uid, dem_ds["tri_m"].values, unit_ids, ("mean",))
    twi_s = _zonal_continuous_stats(dem_uid, dem_ds["twi"].values, unit_ids, ("mean", "p90"))
    gdf["elev_mean_m"] = np.round(elev_s["mean"], 2)
    gdf["elev_std_m"] = np.round(np.nan_to_num(elev_s["std"], nan=0.0), 2)
    gdf["slope_mean_deg"] = np.round(slope_s["mean"], 2)
    gdf["slope_p90_deg"] = np.round(slope_s["p90"], 2)
    gdf["tri_mean_m"] = np.round(tri_s["mean"], 2)
    gdf["twi_mean"] = np.round(twi_s["mean"], 3)
    gdf["twi_p90"] = np.round(twi_s["p90"], 3)

    # 3. Harmonized Sentinel-2 Baseline, Recent, and Disturbance Delta (20 m)
    s2_uid = _rasterize_unit_ids(
        gdf, s2_baseline_ds.coords["x"].values, s2_baseline_ds.coords["y"].values
    )
    for prefix, ds in [("base", s2_baseline_ds), ("recent", s2_recent_ds)]:
        ds_aligned = ds if prefix == "base" else ds.interp_like(s2_baseline_ds, method="nearest")
        for band in ("ndvi", "ndmi", "nbr", "evi"):
            st = _zonal_continuous_stats(s2_uid, ds_aligned[band].values, unit_ids, ("mean",))
            gdf[f"{band}_{prefix}"] = np.round(st["mean"], 4)

    dnbr_vals = s2_delta_ds["dnbr"].values
    dnbr_s = _zonal_continuous_stats(s2_uid, dnbr_vals, unit_ids, ("mean", "p90"))
    dndmi_s = _zonal_continuous_stats(s2_uid, s2_delta_ds["dndmi"].values, unit_ids, ("mean",))
    dndvi_s = _zonal_continuous_stats(s2_uid, s2_delta_ds["dndvi"].values, unit_ids, ("mean",))
    gdf["dnbr_mean"] = np.round(dnbr_s["mean"], 4)
    gdf["dnbr_p90"] = np.round(dnbr_s["p90"], 4)
    gdf["dndmi_mean"] = np.round(dndmi_s["mean"], 4)
    gdf["dndvi_mean"] = np.round(dndvi_s["mean"], 4)

    disturbed_mask = (s2_uid > 0) & np.isfinite(dnbr_vals) & (dnbr_vals >= 0.10)
    s2_valid_mask = (s2_uid > 0) & np.isfinite(dnbr_vals)
    s2_tot = np.bincount(s2_uid[s2_valid_mask], minlength=max_uid + 1)[unit_ids]
    s2_dist = np.bincount(s2_uid[disturbed_mask], minlength=max_uid + 1)[unit_ids]
    gdf["disturbed_pixel_frac"] = np.round(
        np.where(s2_tot > 0, s2_dist / np.maximum(s2_tot, 1), 0.0), 4
    )

    min_obs_arr = np.minimum(
        s2_baseline_ds["valid_obs_count"].values,
        s2_recent_ds["valid_obs_count"].interp_like(s2_baseline_ds["valid_obs_count"], method="nearest").values,
    )
    obs_s = _zonal_continuous_stats(s2_uid, min_obs_arr.astype(np.float32), unit_ids, ("median",))
    gdf["s2_median_valid_obs"] = np.round(np.nan_to_num(obs_s["median"], nan=0.0), 1)

    # 4. ALOS-2 PALSAR-2 L-band SAR (25 m)
    sar_uid = _rasterize_unit_ids(gdf, sar_ds.coords["x"].values, sar_ds.coords["y"].values)
    hv_s = _zonal_continuous_stats(sar_uid, sar_ds["hv_db"].values, unit_ids, ("mean", "std"))
    hh_s = _zonal_continuous_stats(sar_uid, sar_ds["hh_db"].values, unit_ids, ("mean",))
    rat_s = _zonal_continuous_stats(sar_uid, sar_ds["hv_hh_ratio_db"].values, unit_ids, ("mean",))
    gdf["sar_hv_mean_db"] = np.round(hv_s["mean"], 3)
    gdf["sar_hv_std_db"] = np.round(np.nan_to_num(hv_s["std"], nan=0.0), 3)
    gdf["sar_hh_mean_db"] = np.round(hh_s["mean"], 3)
    gdf["sar_hv_hh_ratio_db"] = np.round(rat_s["mean"], 3)

    # 4b. Study-area boundary edge effect. Rasters stop at the bounding box, so forest
    # beyond it is invisible: interior-core fraction is inflated and seed-source distance
    # overstated for units near the boundary, and connectivity ignores patches outside
    # (the classic landscape-metric boundary problem). Flag rather than silently trust them.
    aoi_boundary = (
        gpd.GeoDataFrame(geometry=[cfg.bbox_polygon_wgs84], crs="EPSG:4326")
        .to_crs(gdf.crs)
        .geometry.iloc[0]
        .boundary
    )
    dist_boundary = gdf.geometry.centroid.distance(aoi_boundary).to_numpy(dtype=np.float64)
    cell_half_width = 0.5 * np.sqrt(gdf["area_ha"].to_numpy(dtype=np.float64) * 10_000.0)
    gdf["dist_to_aoi_boundary_m"] = np.round(dist_boundary, 1)
    gdf["aoi_edge_effect"] = dist_boundary < (float(interior_edge_buffer_m) + cell_half_width)

    # 5. Vector distances (Roads, Waterways, Protected Areas, GBIF bias metadata, Sovereignty)
    centroids = gpd.GeoDataFrame(
        {"unit_id": gdf["unit_id"]},
        geometry=gdf.geometry.centroid,
        crs=gdf.crs,
    )

    def _nearest_dist_m(target: gpd.GeoDataFrame | None) -> np.ndarray:
        if target is None or len(target) == 0:
            return np.full(len(gdf), np.nan, dtype=np.float64)
        joined = gpd.sjoin_nearest(
            centroids, target[["geometry"]].to_crs(gdf.crs), how="left", distance_col="dist_m"
        )
        return (
            joined.groupby("unit_id")["dist_m"]
            .min()
            .reindex(unit_ids)
            .to_numpy(dtype=np.float64)
        )

    gdf["dist_to_road_m"] = np.round(_nearest_dist_m(roads_gdf), 1)
    gdf["dist_to_waterway_m"] = np.round(_nearest_dist_m(waterways_gdf), 1)
    gdf["dist_to_protected_m"] = np.round(_nearest_dist_m(protected_gdf), 1)

    if protected_gdf is not None and len(protected_gdf) > 0:
        prot_hit = gpd.sjoin(
            gdf[["unit_id", "geometry"]],
            protected_gdf[["geometry"]].to_crs(gdf.crs),
            predicate="intersects",
            how="inner",
        )["unit_id"].unique()
        gdf["is_protected_area"] = gdf["unit_id"].isin(prot_hit)
    else:
        gdf["is_protected_area"] = False

    if sovereignty_gdf is not None and len(sovereignty_gdf) > 0:
        sov_hit = gpd.sjoin(
            gdf[["unit_id", "geometry"]],
            sovereignty_gdf[["geometry"]].to_crs(gdf.crs),
            predicate="intersects",
            how="inner",
        )["unit_id"].unique()
        gdf["sovereignty_excluded"] = gdf["unit_id"].isin(sov_hit)
    else:
        gdf["sovereignty_excluded"] = False

    # GBIF counts kept strictly as observer-biased metadata (never raw biodiversity target)
    if gbif_gdf is not None and len(gbif_gdf) > 0:
        g_proj = gbif_gdf[["species", "geometry"]].to_crs(gdf.crs)
        joined_g = gpd.sjoin(g_proj, gdf[["unit_id", "geometry"]], predicate="within", how="inner")
        obs_cnt = joined_g.groupby("unit_id").size().reindex(unit_ids, fill_value=0)
        sp_cnt = (
            joined_g.groupby("unit_id")["species"].nunique().reindex(unit_ids, fill_value=0)
        )
        gdf["gbif_obs_count_biased"] = obs_cnt.to_numpy(dtype=np.int32)
        gdf["gbif_species_count_biased"] = sp_cnt.to_numpy(dtype=np.int32)
    else:
        gdf["gbif_obs_count_biased"] = 0
        gdf["gbif_species_count_biased"] = 0

    return gdf


def classify_restoration_pathways(
    units_gdf: gpd.GeoDataFrame,
    cfg: StudyAreaConfig,
    riparian_buffer_m: float = 150.0,
    anr_seed_distance_m: float = 150.0,
    disturbance_frac_threshold: float = 0.15,
) -> gpd.GeoDataFrame:
    """Assign each planning unit an ecologically differentiated restoration pathway.

    Replaces naive binary "plant trees everywhere" logic with nine transparent
    categories respecting non-forest ecosystems, mapped open habitats
    (``cfg.protected_open_habitat_layers``), riparian hydrology, seed-source
    proximity, disturbance state, policy toggles, and sovereignty masks.
    """
    gdf = units_gdf.copy()
    open_cov = open_habitat_coverage(gdf, cfg)
    gdf["open_habitat_frac"] = np.round(open_cov, 4)
    min_frac = float(cfg.open_habitat_min_frac)
    if not 0.0 < min_frac <= 1.0:
        # Re-checked here because notebooks may set the attribute after construction;
        # a threshold of 0 would otherwise protect every unit, mapped or not.
        raise ValueError(f"open_habitat_min_frac must be in (0, 1], got {min_frac}.")
    open_protected = (open_cov > 0.0) & (open_cov >= min_frac)
    valid_twi = gdf["twi_mean"].dropna()
    if len(valid_twi) > 0 and float(valid_twi.std()) > 1e-6:
        twi_high = max(float(np.nanpercentile(valid_twi, 85)), 8.0)
    else:
        twi_high = float("inf")

    # Riparian buffer eligibility: near mapped waterways or high topographic wetness
    near_waterway = gdf["dist_to_waterway_m"].fillna(1e9) <= riparian_buffer_m
    is_riparian = near_waterway | (gdf["twi_mean"].fillna(-1.0) >= twi_high)

    pathways: list[str] = []
    restorable_ha: list[float] = []

    for i, row in enumerate(gdf.itertuples(index=False)):
        wet_or_water = row.wetland_frac + row.water_frac
        built = row.built_frac
        forest = row.forest_frac
        interior = row.interior_forest_frac
        disturbed = row.disturbed_pixel_frac
        dnbr = row.dnbr_mean if np.isfinite(row.dnbr_mean) else 0.0
        dist_f = row.mean_dist_to_forest_m if np.isfinite(row.mean_dist_to_forest_m) else 999.0
        riparian_flag = bool(
            (np.isfinite(row.dist_to_waterway_m) and row.dist_to_waterway_m <= riparian_buffer_m)
            or (np.isfinite(row.twi_mean) and row.twi_mean >= twi_high)
        )
        open_any = row.shrub_frac + row.bare_frac + row.grass_frac + row.crop_frac
        open_allowed = row.shrub_frac + row.bare_frac
        if not cfg.protect_native_grasslands:
            open_allowed += row.grass_frac
        if cfg.allow_cropland_restoration:
            open_allowed += row.crop_frac

        if row.sovereignty_excluded:
            p = "sovereignty_boundary"
            r_frac = 0.0
        elif open_protected[i]:
            # Mapped open habitat (alvar, barren, prairie, open-habitat species at risk):
            # planting trees here would destroy the habitat, so it is never a candidate.
            p = "protected_open_habitat"
            r_frac = 0.0
        elif wet_or_water >= 0.35 or built >= 0.40:
            p = "excluded_non_forest_ecosystem"
            r_frac = 0.0
        elif forest >= 0.65 and disturbed < disturbance_frac_threshold and dnbr < 0.06 and interior >= 0.10:
            p = "intact_core_forest"
            r_frac = 0.0
        elif forest >= 0.30 and (disturbed >= disturbance_frac_threshold or dnbr >= 0.06):
            p = "degraded_forest_recovery"
            # Target disturbed canopy + minor gaps for enrichment / invasive control
            r_frac = float(np.clip(max(disturbed * forest, open_allowed), 0.10, 1.0 - built - wet_or_water))
        elif riparian_flag and forest < 0.60 and open_any >= 0.15:
            # Riparian buffers allow narrow ecological buffering even along agricultural creeks
            # (capped at 35% of unit when policy restricts full-field conversion)
            p = "riparian_buffer_restoration"
            r_frac = float(min(open_any, max(open_allowed, 0.35)))
        elif forest >= 0.65:
            # High-cover edge/fragmented forest without severe disturbance -> protect/buffer
            p = "intact_core_forest"
            r_frac = 0.0
        elif open_allowed >= 0.15 and dist_f <= anr_seed_distance_m:
            p = "assisted_natural_regeneration"
            r_frac = float(open_allowed)
        elif open_allowed >= 0.15:
            p = "active_corridor_reconnection"
            r_frac = float(open_allowed)
        elif open_any >= 0.15:
            p = "policy_gated_open_or_crop"
            r_frac = 0.0
        else:
            p = "excluded_non_forest_ecosystem"
            r_frac = 0.0

        pathways.append(p)
        restorable_ha.append(round(max(0.0, r_frac) * row.area_ha, 4))

    gdf["restoration_pathway"] = pathways
    gdf["restorable_area_ha"] = restorable_ha
    gdf["is_restoration_candidate"] = gdf["restoration_pathway"].isin(
        [
            "degraded_forest_recovery",
            "riparian_buffer_restoration",
            "assisted_natural_regeneration",
            "active_corridor_reconnection",
        ]
    )
    gdf["is_riparian_zone"] = is_riparian
    return gdf


def _find_edge_neighbors(
    cx: np.ndarray,
    cy: np.ndarray,
    radius_factor: float = 1.15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find exact edge-sharing grid neighbors via KD-tree on unit centroids.

    Avoids floating-point polygon ``touches`` failures on trigonometric hexagon
    vertices while returning all 6 equidistant hex neighbors (or 4 Rook square
    neighbors) in O(N log N) time.
    """
    n = len(cx)
    if n < 2:
        empty_i = np.array([], dtype=np.int32)
        return empty_i, empty_i, np.array([], dtype=np.float64)

    coords = np.column_stack([cx, cy])
    tree = cKDTree(coords)
    # Query 2nd nearest neighbor (1st is self at distance 0) to detect grid spacing
    nn_dists, _ = tree.query(coords, k=2)
    min_spacing = float(np.median(nn_dists[:, 1]))
    pairs = tree.query_pairs(r=radius_factor * min_spacing, output_type="ndarray")
    if len(pairs) == 0:
        empty_i = np.array([], dtype=np.int32)
        return empty_i, empty_i, np.array([], dtype=np.float64)

    # Undirected -> symmetric directed edges (i->j and j->i)
    i_idx = np.concatenate([pairs[:, 0], pairs[:, 1]]).astype(np.int32)
    j_idx = np.concatenate([pairs[:, 1], pairs[:, 0]]).astype(np.int32)
    dists = np.hypot(cx[i_idx] - cx[j_idx], cy[i_idx] - cy[j_idx])
    return i_idx, j_idx, dists


def _build_grid_adjacency_graph(
    units_gdf: gpd.GeoDataFrame,
    resistance_weights: dict[int, float] = DEFAULT_RESISTANCE_WEIGHTS,
) -> tuple[csr_matrix, np.ndarray]:
    """Build a resistance-weighted adjacency graph across all planning units."""
    # Compute unit-level effective movement resistance as area-weighted mean
    res = (
        units_gdf["forest_frac"] * resistance_weights[10]
        + units_gdf["shrub_frac"] * resistance_weights[20]
        + units_gdf["grass_frac"] * resistance_weights[30]
        + units_gdf["crop_frac"] * resistance_weights[40]
        + units_gdf["built_frac"] * resistance_weights[50]
        + units_gdf["bare_frac"] * resistance_weights[60]
        + units_gdf["water_frac"] * resistance_weights[80]
        + units_gdf["wetland_frac"] * resistance_weights[90]
    ).to_numpy(dtype=np.float64)
    res = np.clip(np.nan_to_num(res, nan=10.0), 1.0, 50.0)

    n = len(units_gdf)
    cx = units_gdf["centroid_x"].to_numpy(dtype=np.float64)
    cy = units_gdf["centroid_y"].to_numpy(dtype=np.float64)
    i_idx, j_idx, euclid = _find_edge_neighbors(cx, cy, radius_factor=1.15)
    eff_cost = euclid * 0.5 * (res[i_idx] + res[j_idx])

    graph = csr_matrix((eff_cost, (i_idx, j_idx)), shape=(n, n))
    return graph, res


def compute_landscape_connectivity(
    units_gdf: gpd.GeoDataFrame,
    dispersal_median_m: float = 1000.0,
    patch_forest_threshold: float = 0.50,
    min_patch_area_ha: float = 10.0,
    max_patches: int = 80,
    resistance_weights: dict[int, float] = DEFAULT_RESISTANCE_WEIGHTS,
) -> ConnectivityResult:
    """Compute resistance-surface Probability of Connectivity (PC) and exact dPC.

    Follows Saura & Pascual-Hortal (2007):
    - Identifies contiguous existing forest patches (``forest_frac >= patch_forest_threshold``).
    - Computes resistance-weighted effective least-cost distance between every
      patch and every planning unit via Dijkstra on the hexagonal adjacency graph.
    - Decomposes existing patch importance into ``dPC_intra``, ``dPC_flux``, and
      ``dPC_connector``.
    - Computes exact marginal connectivity gain ``delta_pc_total = delta_pc_intra
      + delta_pc_flux + delta_pc_connector`` for restoring each candidate planning
      unit, explicitly capturing corridor-reconnection bridges between fragmented
      patches.
    """
    gdf = units_gdf.reset_index(drop=True)
    n_units = len(gdf)
    total_area_ha = float(gdf["area_ha"].sum())
    alpha = -math.log(0.5) / float(dispersal_median_m)

    graph, unit_resistance = _build_grid_adjacency_graph(gdf, resistance_weights=resistance_weights)

    # 1. Identify contiguous forest patches from forested units
    is_habitat = (gdf["forest_frac"].to_numpy() >= patch_forest_threshold) & (
        ~gdf["sovereignty_excluded"].to_numpy()
    )
    hab_indices = np.flatnonzero(is_habitat)

    if len(hab_indices) == 0:
        empty_patches = gpd.GeoDataFrame(
            columns=["patch_id", "area_ha", "dpc_total_pct", "dpc_intra_pct", "dpc_flux_pct", "dpc_connector_pct"],
            geometry=[],
            crs=gdf.crs,
        )
        zeros = pd.DataFrame(
            {
                "unit_id": gdf["unit_id"].to_numpy(),
                "delta_pc_intra": np.zeros(n_units),
                "delta_pc_flux": np.zeros(n_units),
                "delta_pc_connector": np.zeros(n_units),
                "delta_pc_total": np.zeros(n_units),
                "nearest_patch_cost_m": np.full(n_units, np.nan),
            }
        )
        return ConnectivityResult(0.0, dispersal_median_m, total_area_ha, 0, empty_patches, zeros)

    # Connected components restricted to habitat units
    hab_sub = graph[hab_indices][:, hab_indices]
    n_comp, comp_labels = connected_components(hab_sub, directed=False)

    patch_records: list[dict[str, Any]] = []
    patch_unit_lists: list[np.ndarray] = []
    forest_areas = gdf["forest_area_ha"].to_numpy(dtype=np.float64)

    for comp_id in range(n_comp):
        members = hab_indices[comp_labels == comp_id]
        p_area = float(forest_areas[members].sum())
        if p_area >= min_patch_area_ha:
            patch_records.append({"comp_id": comp_id, "area_ha": p_area, "n_units": len(members)})
            patch_unit_lists.append(members)

    # If all patches are tiny (e.g., heavily deforested area), keep top components anyway
    if not patch_records:
        for comp_id in range(n_comp):
            members = hab_indices[comp_labels == comp_id]
            patch_records.append(
                {"comp_id": comp_id, "area_ha": float(forest_areas[members].sum()), "n_units": len(members)}
            )
            patch_unit_lists.append(members)

    # Keep top max_patches by habitat area to guarantee crisp O(P^2) performance in Colab
    order = np.argsort([-r["area_ha"] for r in patch_records])[:max_patches]
    patch_records = [patch_records[k] for k in order]
    patch_unit_lists = [patch_unit_lists[k] for k in order]
    n_patches = len(patch_records)
    patch_areas = np.array([r["area_ha"] for r in patch_records], dtype=np.float64)

    # 2. Multi-source Dijkstra from each patch to ALL units in the landscape!
    # dist_patch_to_unit[p, u] = effective resistance distance from patch p to unit u
    dist_patch_to_unit = np.full((n_patches, n_units), np.inf, dtype=np.float64)
    for p_idx, members in enumerate(patch_unit_lists):
        # min_only=True computes shortest distance from ANY member cell of patch p to every unit
        dist_patch_to_unit[p_idx, :] = dijkstra(
            graph, directed=False, indices=members, min_only=True
        )

    # Patch-to-patch effective distance matrix (min distance between patch p and patch q)
    dist_pp = np.full((n_patches, n_patches), np.inf, dtype=np.float64)
    for p_idx in range(n_patches):
        for q_idx, q_members in enumerate(patch_unit_lists):
            if p_idx == q_idx:
                dist_pp[p_idx, q_idx] = 0.0
            else:
                dist_pp[p_idx, q_idx] = float(np.min(dist_patch_to_unit[p_idx, q_members]))
    dist_pp = np.minimum(dist_pp, dist_pp.T)

    # Direct dispersal probabilities p_ij and maximum product-probability paths p*_ij
    # Note: because -ln(p_ij) = alpha * d_ij, Dijkstra on effective cost ALREADY equals
    # the maximum-product path across the full landscape graph!
    p_star_pp = np.exp(-alpha * dist_pp)
    np.fill_diagonal(p_star_pp, 1.0)

    pc_num_mat = np.outer(patch_areas, patch_areas) * p_star_pp
    baseline_pc = float(pc_num_mat.sum() / (total_area_ha ** 2))

    # 3. Exact existing patch removal importance dPC = dPC_intra + dPC_flux + dPC_connector
    # Build direct-link patch network by pruning indirect edges mediated by an
    # intermediate stepping-stone patch (d_pr + d_rq <= 1.05 * d_pq) within 6*d50.
    dpc_intra = np.zeros(n_patches)
    dpc_flux = np.zeros(n_patches)
    dpc_connector = np.zeros(n_patches)
    dpc_total = np.zeros(n_patches)

    cutoff = 6.0 * float(dispersal_median_m)
    adj_pp = np.where((dist_pp > 0) & (dist_pp <= cutoff), dist_pp, 0.0)
    if n_patches >= 3:
        pruned = adj_pp.copy()
        for p in range(n_patches):
            for q in range(p + 1, n_patches):
                dpq = adj_pp[p, q]
                if dpq <= 0:
                    continue
                # Check if any intermediate patch r lies along the p->q corridor
                via_r = dist_pp[p, :] + dist_pp[:, q]
                via_r[p] = np.inf
                via_r[q] = np.inf
                if np.min(via_r) <= 1.05 * dpq:
                    pruned[p, q] = 0.0
                    pruned[q, p] = 0.0
        adj_pp = pruned

    full_patch_sp = dijkstra(csr_matrix(adj_pp), directed=False)
    p_full = np.exp(-alpha * full_patch_sp)
    np.fill_diagonal(p_full, 1.0)
    pc_full_graph = float((np.outer(patch_areas, patch_areas) * p_full).sum() / (total_area_ha**2))

    for k in range(n_patches):
        if pc_full_graph <= 0:
            continue
        keep_mask = np.arange(n_patches) != k
        if keep_mask.any():
            sub_adj = adj_pp[np.ix_(keep_mask, keep_mask)]
            sub_areas = patch_areas[keep_mask]
            sub_sp = dijkstra(csr_matrix(sub_adj), directed=False)
            p_sub = np.exp(-alpha * sub_sp)
            np.fill_diagonal(p_sub, 1.0)
            pc_without_k = float((np.outer(sub_areas, sub_areas) * p_sub).sum() / (total_area_ha**2))
        else:
            pc_without_k = 0.0

        tot_k = max(0.0, pc_full_graph - pc_without_k)
        intra_k_g = (patch_areas[k] ** 2) / (total_area_ha**2)
        flux_k_g = (
            2.0 * patch_areas[k] * (np.sum(patch_areas * p_full[k, :]) - patch_areas[k])
        ) / (total_area_ha**2)
        conn_k_g = max(0.0, tot_k - intra_k_g - flux_k_g)

        denom = max(pc_full_graph, 1e-12)
        dpc_intra[k] = 100.0 * intra_k_g / denom
        dpc_flux[k] = 100.0 * flux_k_g / denom
        dpc_connector[k] = 100.0 * conn_k_g / denom
        dpc_total[k] = 100.0 * tot_k / denom

    # Dissolve unit geometries into patch polygons
    patch_geoms = [gdf.iloc[members].geometry.union_all() for members in patch_unit_lists]
    patches_gdf = gpd.GeoDataFrame(
        {
            "patch_id": np.arange(1, n_patches + 1),
            "area_ha": np.round(patch_areas, 2),
            "n_units": [r["n_units"] for r in patch_records],
            "dpc_total_pct": np.round(dpc_total, 4),
            "dpc_intra_pct": np.round(dpc_intra, 4),
            "dpc_flux_pct": np.round(dpc_flux, 4),
            "dpc_connector_pct": np.round(dpc_connector, 4),
        },
        geometry=patch_geoms,
        crs=gdf.crs,
    )

    # 4. Exact marginal connectivity gain delta_PC for restoring EVERY candidate unit u!
    # Restoring unit u lowers its local resistance from R_u to 1.0 (forest) and adds
    # new habitat area a_u = restorable_area_ha[u].
    # Stepping through restored unit u saves local traversal resistance proportional to
    # (R_u - 1.0) * cell_width, increasing path probability through u between patches i and j!
    rest_areas = gdf["restorable_area_ha"].to_numpy(dtype=np.float64)
    is_cand = gdf["is_restoration_candidate"].to_numpy(dtype=bool)
    cell_width_m = math.sqrt(float(gdf["area_ha"].median()) * 10000.0)

    # Effective resistance reduction when unit u converts from open matrix (R_u) to forest (1.0)
    res_saving_m = np.maximum(0.0, (unit_resistance - 1.0) * cell_width_m)

    # Vectorized calculation over candidate units
    delta_intra = np.zeros(n_units, dtype=np.float64)
    delta_flux = np.zeros(n_units, dtype=np.float64)
    delta_conn = np.zeros(n_units, dtype=np.float64)
    nearest_cost = np.min(dist_patch_to_unit, axis=0)

    area_outer = np.outer(patch_areas, patch_areas)
    np.fill_diagonal(area_outer, 0.0)
    inv_al2 = 1.0 / (total_area_ha ** 2)

    cand_indices = np.flatnonzero(is_cand & (rest_areas > 0))
    for u in cand_indices:
        a_u = rest_areas[u]
        d_pu = dist_patch_to_unit[:, u]
        # Path from patch p into restored unit u benefits by half the local cell resistance drop
        d_pu_restored = np.maximum(0.0, d_pu - 0.5 * res_saving_m[u])
        p_pu = np.exp(-alpha * d_pu_restored)

        # Intra + Flux gain of adding habitat a_u
        delta_intra[u] = (a_u * a_u) * inv_al2
        delta_flux[u] = (2.0 * a_u * float(np.dot(patch_areas, p_pu))) * inv_al2

        # Bridge/Connector gain: pairs (i, j) whose path through restored unit u beats p*_ij
        # Through-u distance = d_iu_restored + d_ju_restored (saved full cell resistance!)
        p_via_u = np.outer(p_pu, p_pu)
        gain_mat = np.maximum(0.0, p_via_u - p_star_pp)
        delta_conn[u] = float((area_outer * gain_mat).sum()) * inv_al2

    delta_total = delta_intra + delta_flux + delta_conn
    # Express marginal gains as basis points (x10,000) or % of baseline PC for interpretability
    unit_delta_df = pd.DataFrame(
        {
            "unit_id": gdf["unit_id"].to_numpy(),
            "delta_pc_intra": delta_intra,
            "delta_pc_flux": delta_flux,
            "delta_pc_connector": delta_conn,
            "delta_pc_total": delta_total,
            "delta_pc_rel_pct": (100.0 * delta_total / max(baseline_pc, 1e-12)),
            "nearest_patch_cost_m": np.round(nearest_cost, 1),
        }
    )

    return ConnectivityResult(
        baseline_pc=baseline_pc,
        dispersal_median_m=dispersal_median_m,
        total_landscape_area_ha=total_area_ha,
        n_patches=n_patches,
        patches_gdf=patches_gdf,
        unit_delta_pc=unit_delta_df,
    )


def assign_spatial_blocks(
    units_gdf: gpd.GeoDataFrame,
    block_size_m: float = 3000.0,
    n_folds: int = 5,
) -> gpd.GeoDataFrame:
    """Assign deterministic geographic block IDs and spatial CV folds.

    Ensures Phase 2–3 ML models evaluate generalization across spatially
    separated landscape blocks rather than leaking adjacent pixels across folds.
    """
    gdf = units_gdf.copy()
    x0 = float(gdf["centroid_x"].min())
    y0 = float(gdf["centroid_y"].min())
    bx = np.floor((gdf["centroid_x"].to_numpy() - x0) / block_size_m).astype(np.int32)
    by = np.floor((gdf["centroid_y"].to_numpy() - y0) / block_size_m).astype(np.int32)
    max_bx = int(bx.max()) + 1
    block_id = by * max_bx + bx
    # Deterministic spatial checkerboard-style fold assignment balancing geography
    spatial_fold = (bx + 2 * by) % n_folds

    gdf["spatial_block_id"] = block_id
    gdf["spatial_cv_fold"] = spatial_fold
    return gdf


def morans_i_correlogram(
    units_gdf: gpd.GeoDataFrame,
    column: str,
    distances_m: np.ndarray | None = None,
    max_units: int = 2500,
    seed: int = 42,
) -> pd.DataFrame:
    """Distance-band Moran's I correlogram for any landscape size or grid resolution.

    Distance bands default to multiples of the planning-unit spacing up to half
    the landscape extent. Large landscapes are randomly subsampled to
    ``max_units`` so the pairwise computation stays fast in free Colab.
    """
    sub = units_gdf[["centroid_x", "centroid_y", column]].dropna()
    if len(sub) > max_units:
        sub = sub.sample(n=max_units, random_state=seed)
    xy = sub[["centroid_x", "centroid_y"]].to_numpy(dtype=np.float64)
    vals = sub[column].to_numpy(dtype=np.float64)
    if len(vals) < 20 or float(np.var(vals)) <= 0:
        return pd.DataFrame(columns=["distance_m", "morans_i", "n_pairs"])

    tree = cKDTree(xy)
    spacing = float(np.median(tree.query(xy, k=2)[0][:, 1]))
    extent = float(max(np.ptp(xy[:, 0]), np.ptp(xy[:, 1])))
    if distances_m is None:
        upper = max(2.0 * spacing, 0.5 * extent)
        distances_m = np.unique(np.geomspace(max(spacing * 1.2, 1.0), upper, num=14).round(0))

    z = vals - vals.mean()
    denom = float(np.dot(z, z)) / len(z)
    rows: list[dict[str, float]] = []
    lower = 0.0
    for upper_d in distances_m:
        pairs = tree.query_pairs(r=float(upper_d), output_type="ndarray")
        if len(pairs):
            d = np.hypot(*(xy[pairs[:, 0]] - xy[pairs[:, 1]]).T)
            pairs = pairs[d > lower]
        n_pairs = len(pairs)
        if n_pairs:
            moran = float(np.mean(z[pairs[:, 0]] * z[pairs[:, 1]]) / denom)
            rows.append({"distance_m": float(upper_d), "morans_i": moran, "n_pairs": n_pairs})
        lower = float(upper_d)
    return pd.DataFrame(rows)


def recommend_spatial_cv_design(
    units_gdf: gpd.GeoDataFrame,
    columns: tuple[str, ...] = ("forest_frac", "ndvi_base", "elev_mean_m"),
    n_folds: int = 5,
    autocorr_threshold: float = 0.10,
    min_blocks_per_fold: int = 3,
) -> dict[str, Any]:
    """Data-driven spatial block size and buffer for *any* study area (Roberts et al. 2017).

    A fixed 3 km block is too small for smooth, large landscapes (leakage) and
    too large for small custom bounding boxes (too few blocks to form balanced
    folds). This estimates the spatial autocorrelation range of key predictors
    (the first distance band at which Moran's I drops below
    ``autocorr_threshold``), uses it as the block size, and then caps the block
    so each fold still receives at least ``min_blocks_per_fold`` blocks. The
    recommended CV buffer is half the block size, at least two planning units.

    Returns a dict with ``block_size_m``, ``buffer_m``, ``autocorr_range_m``,
    ``n_blocks_expected``, a fold count the landscape can support (``n_folds``)
    and the per-column ranges, so the choice is auditable. When
    ``block_capped_for_fold_balance`` is True the landscape is smaller than its
    own autocorrelation range: report spatial-CV skill as optimistic.
    """
    xy = units_gdf[["centroid_x", "centroid_y"]].to_numpy(dtype=np.float64)
    spacing = float(np.median(cKDTree(xy).query(xy, k=2)[0][:, 1])) if len(xy) > 2 else 250.0
    area_m2 = float(np.ptp(xy[:, 0]) * np.ptp(xy[:, 1])) if len(xy) > 2 else spacing**2

    ranges: dict[str, float] = {}
    for col in columns:
        if col not in units_gdf.columns:
            continue
        cg = morans_i_correlogram(units_gdf, col)
        if cg.empty:
            continue
        below = cg[cg["morans_i"] < autocorr_threshold]
        ranges[col] = float(below["distance_m"].iloc[0]) if len(below) else float(cg["distance_m"].max())

    autocorr_range = float(np.median(list(ranges.values()))) if ranges else 3000.0
    max_block = float(np.sqrt(area_m2 / max(1, n_folds * min_blocks_per_fold)))
    block = float(np.clip(autocorr_range, 4.0 * spacing, max(4.0 * spacing, max_block)))
    block = float(np.round(block / 50.0) * 50.0)
    buffer_m = float(max(2.0 * spacing, 0.5 * block))
    n_blocks = int(max(1.0, np.ceil(np.ptp(xy[:, 0]) / block) * np.ceil(np.ptp(xy[:, 1]) / block)))
    return {
        "block_size_m": block,
        "buffer_m": round(buffer_m, 0),
        "autocorr_range_m": round(autocorr_range, 0),
        "autocorr_range_by_column_m": {k: round(v, 0) for k, v in ranges.items()},
        "block_capped_for_fold_balance": bool(autocorr_range > max_block),
        "n_blocks_expected": n_blocks,
        "n_folds_requested": int(n_folds),
        # Small landscapes cannot support many spatially separated folds
        "n_folds": int(min(n_folds, max(2, n_blocks // min_blocks_per_fold))),
        "unit_spacing_m": round(spacing, 1),
    }


def compute_morans_i(
    units_gdf: gpd.GeoDataFrame,
    column: str,
    n_permutations: int = 0,
    seed: int = 42,
) -> dict[str, float]:
    """Global Moran's I with optional permutation inference (edge-sharing neighbours).

    Moran's I describes spatial dependence; on its own it is not evidence. With
    ``n_permutations > 0`` the values are randomly reassigned to units
    ``n_permutations`` times (conditional randomization) to obtain a pseudo
    p-value ``(1 + #{I_perm >= I_obs}) / (1 + n_permutations)`` and a z-score,
    so claims such as "the residuals remain spatially autocorrelated" are
    tested rather than asserted.
    """
    vals = units_gdf[column].to_numpy(dtype=np.float64)
    valid = np.isfinite(vals)
    if valid.sum() < 10:
        return {"column": column, "morans_i": float("nan"), "expected_i": float("nan")}

    sub = units_gdf.loc[valid, ["centroid_x", "centroid_y"]].reset_index(drop=True)
    y = vals[valid]
    y_dev = y - y.mean()
    denom = float(np.dot(y_dev, y_dev))
    if denom <= 0:
        return {"column": column, "morans_i": 0.0, "expected_i": -1.0 / (len(y) - 1)}

    cx = sub["centroid_x"].to_numpy(dtype=np.float64)
    cy = sub["centroid_y"].to_numpy(dtype=np.float64)
    i_idx, j_idx, _ = _find_edge_neighbors(cx, cy, radius_factor=1.15)
    w_sum = float(len(i_idx))
    if w_sum == 0:
        return {"column": column, "morans_i": float("nan"), "expected_i": -1.0 / (len(y) - 1)}

    n = float(len(y))
    scale = n / (w_sum * denom)
    morans_i = scale * float(np.sum(y_dev[i_idx] * y_dev[j_idx]))
    out: dict[str, float] = {
        "column": column,
        "morans_i": round(morans_i, 4),
        "expected_i": round(-1.0 / (n - 1.0), 4),
        "n_valid_units": int(n),
    }
    if n_permutations > 0:
        rng = np.random.default_rng(seed)
        perm_i = np.empty(int(n_permutations), dtype=np.float64)
        for k in range(int(n_permutations)):
            z = rng.permutation(y_dev)
            perm_i[k] = scale * float(np.sum(z[i_idx] * z[j_idx]))
        sd = float(perm_i.std(ddof=1))
        out.update(
            {
                "n_permutations": int(n_permutations),
                "z_score": round((morans_i - float(perm_i.mean())) / sd, 3) if sd > 0 else float("nan"),
                "p_value_positive": round(
                    (1.0 + float(np.sum(perm_i >= morans_i))) / (1.0 + n_permutations), 4
                ),
            }
        )
    return out


def save_ecology_baseline(
    cfg: StudyAreaConfig,
    units_gdf: gpd.GeoDataFrame,
    patches_gdf: gpd.GeoDataFrame,
    summary_payload: dict[str, Any],
    output_dir: str | Path,
) -> dict[str, Path]:
    """Export Phase 1 planning units, forest patches, baseline summary, and effective config.

    The configuration actually used to build the grid (cell size, grassland and
    cropland policy toggles, local layers) is written back to
    ``study_area_config.yaml`` so Notebooks 02-07 read the same settings, even
    when Phase 1 was run from a preset without a Phase 0 cache.
    """
    out_dir = Path(output_dir) / cfg.id
    out_dir.mkdir(parents=True, exist_ok=True)

    config_path = cfg.to_yaml(out_dir / "study_area_config.yaml")
    units_path = out_dir / "planning_units.parquet"
    patches_path = out_dir / "forest_patches.parquet"
    summary_path = out_dir / "ecology_baseline_summary.json"

    units_gdf.to_parquet(units_path)
    if len(patches_gdf) > 0:
        patches_gdf.to_parquet(patches_path)
    write_json(summary_path, summary_payload)
    log_experiment(
        out_dir,
        "phase1_spatial_features",
        params={"config": cfg.to_dict(), "spatial_cv": summary_payload.get("spatial_cv")},
        metrics={k: summary_payload.get(k) for k in ("n_units", "n_candidate_units", "total_restorable_ha")},
        artifacts=[units_path, summary_path, config_path],
    )

    return {
        "planning_units": units_path,
        "forest_patches": patches_path,
        "summary": summary_path,
        "study_area_config": config_path,
    }
