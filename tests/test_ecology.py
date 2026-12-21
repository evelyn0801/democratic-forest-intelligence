"""Unit tests for Phase 1 landscape ecology, pathways, connectivity, and Moran's I."""

from __future__ import annotations

import geopandas as gpd
import numpy as np
from shapely.geometry import Polygon

from dfi.config import StudyAreaConfig, load_preset
from dfi.ecology import (
    assign_spatial_blocks,
    build_planning_grid,
    classify_restoration_pathways,
    compute_forest_structure_rasters,
    compute_landscape_connectivity,
    compute_morans_i,
)


def _synthetic_square_landscape(rows: int = 5, cols: int = 7, size_m: float = 250.0) -> gpd.GeoDataFrame:
    """Create a synthetic metric grid for controlled connectivity & autocorrelation tests."""
    records = []
    geoms = []
    uid = 0
    for r in range(rows):
        for c in range(cols):
            uid += 1
            x0, y0 = c * size_m, r * size_m
            geoms.append(
                Polygon([(x0, y0), (x0 + size_m, y0), (x0 + size_m, y0 + size_m), (x0, y0 + size_m)])
            )
            records.append(
                {
                    "unit_id": uid,
                    "grid_row": r,
                    "grid_col": c,
                    "centroid_x": x0 + 0.5 * size_m,
                    "centroid_y": y0 + 0.5 * size_m,
                    "area_ha": (size_m * size_m) / 10000.0,
                    "forest_frac": 0.0,
                    "shrub_frac": 0.0,
                    "grass_frac": 0.0,
                    "crop_frac": 0.0,
                    "built_frac": 0.0,
                    "bare_frac": 0.0,
                    "water_frac": 0.0,
                    "wetland_frac": 0.0,
                    "interior_forest_frac": 0.0,
                    "forest_area_ha": 0.0,
                    "disturbed_pixel_frac": 0.0,
                    "dnbr_mean": 0.0,
                    "mean_dist_to_forest_m": 500.0,
                    "dist_to_waterway_m": 1000.0,
                    "twi_mean": 5.0,
                    "sovereignty_excluded": False,
                }
            )
    return gpd.GeoDataFrame(records, geometry=geoms, crs="EPSG:32618")


def test_hex_planning_grid_exact_area_and_coverage() -> None:
    cfg = StudyAreaConfig.from_bbox(
        study_id="small_test",
        name="Small Test Area",
        bbox=(-75.95, 45.40, -75.90, 45.44),
        grid_cell_size_m=250,
    )
    hex_grid = build_planning_grid(cfg, cell_size_m=250, geometry_type="hex")
    assert len(hex_grid) > 100
    # Every regular hexagon is sized to match 250m x 250m = 6.25 ha
    assert np.allclose(hex_grid["area_ha"].to_numpy(), 6.25, atol=1e-3)
    assert hex_grid.crs.to_epsg() == cfg.utm_epsg

    # Verify interior hexagons have exactly 6 edge-sharing neighbors via KD-tree
    from dfi.ecology import _find_edge_neighbors

    i_idx, _, _ = _find_edge_neighbors(
        hex_grid["centroid_x"].to_numpy(), hex_grid["centroid_y"].to_numpy()
    )
    deg = np.bincount(i_idx, minlength=len(hex_grid))
    assert int(np.median(deg)) == 6
    assert int(np.max(deg)) == 6


def test_forest_interior_core_and_seed_distance() -> None:
    # 50x50 10 m grid (500 m x 500 m) with a 30x30 forest block (300 m x 300 m) in center
    wc = np.full((50, 50), 40, dtype=np.uint8)
    wc[10:40, 10:40] = 10
    struct = compute_forest_structure_rasters(wc, resolution_m=10.0, interior_edge_buffer_m=100.0)
    # Center pixel (25, 25) is 150 m inside forest -> true interior core
    assert bool(struct["is_interior_core"][25, 25]) is True
    # Edge pixel (10, 25) is only 10 m inside forest -> NOT interior core
    assert bool(struct["is_interior_core"][10, 25]) is False
    # Non-forest pixel 50 m outside edge (5, 25) -> dist_to_forest_m == 50 m
    assert np.isclose(struct["dist_to_forest_m"][5, 25], 50.0, atol=1e-4)
    assert struct["edge_length_m"].sum() > 0


def test_restoration_pathway_ecological_guardrails() -> None:
    cfg = load_preset(
        "ottawa_gatineau_corridor",
        protect_native_grasslands=True,
        allow_cropland_restoration=False,
    )
    gdf = _synthetic_square_landscape(rows=1, cols=7)
    # Unit 1: Sovereign boundary
    gdf.loc[0, "sovereignty_excluded"] = True
    gdf.loc[0, "shrub_frac"] = 1.0
    # Unit 2: Intact wetland (MUST be excluded!)
    gdf.loc[1, "wetland_frac"] = 0.60
    gdf.loc[1, "shrub_frac"] = 0.40
    # Unit 3: Intact core forest
    gdf.loc[2, "forest_frac"] = 0.90
    gdf.loc[2, "interior_forest_frac"] = 0.50
    # Unit 4: Disturbed forest (e.g., windthrow/EAB)
    gdf.loc[3, "forest_frac"] = 0.70
    gdf.loc[3, "disturbed_pixel_frac"] = 0.35
    gdf.loc[3, "dnbr_mean"] = 0.14
    # Unit 5: Riparian creek corridor in farmland
    gdf.loc[4, "crop_frac"] = 0.80
    gdf.loc[4, "dist_to_waterway_m"] = 50.0
    # Unit 6: Shrubland close to forest seed source -> ANR
    gdf.loc[5, "shrub_frac"] = 0.80
    gdf.loc[5, "mean_dist_to_forest_m"] = 60.0
    # Unit 7: Protected grassland under strict policy -> policy_gated
    gdf.loc[6, "grass_frac"] = 0.90

    out = classify_restoration_pathways(gdf, cfg)
    assert list(out["restoration_pathway"]) == [
        "sovereignty_boundary",
        "excluded_non_forest_ecosystem",
        "intact_core_forest",
        "degraded_forest_recovery",
        "riparian_buffer_restoration",
        "assisted_natural_regeneration",
        "policy_gated_open_or_crop",
    ]
    assert out.loc[0, "restorable_area_ha"] == 0.0
    assert out.loc[1, "restorable_area_ha"] == 0.0
    assert bool(out.loc[1, "is_restoration_candidate"]) is False
    assert bool(out.loc[3, "is_restoration_candidate"]) is True
    assert bool(out.loc[5, "is_restoration_candidate"]) is True


def test_delta_pc_identifies_corridor_bridge_between_two_forests() -> None:
    """Classic Forest A --- [Gap] --- Forest B test: bridge cell must beat isolated corner."""
    cfg = load_preset(
        "ottawa_gatineau_corridor",
        protect_native_grasslands=False,
        allow_cropland_restoration=True,
    )
    gdf = _synthetic_square_landscape(rows=5, cols=7, size_m=250.0)
    # Default matrix: high-resistance cropland
    gdf["crop_frac"] = 1.0

    # Forest Patch A on left (rows 1..3, cols 0..1)
    patch_a = (gdf["grid_row"].isin([1, 2, 3])) & (gdf["grid_col"].isin([0, 1]))
    # Forest Patch B on right (rows 1..3, cols 5..6)
    patch_b = (gdf["grid_row"].isin([1, 2, 3])) & (gdf["grid_col"].isin([5, 6]))
    gdf.loc[patch_a | patch_b, "forest_frac"] = 1.0
    gdf.loc[patch_a | patch_b, "crop_frac"] = 0.0
    gdf["forest_area_ha"] = gdf["forest_frac"] * gdf["area_ha"]

    gdf = classify_restoration_pathways(gdf, cfg)
    conn = compute_landscape_connectivity(
        gdf,
        dispersal_median_m=1500.0,
        patch_forest_threshold=0.50,
        min_patch_area_ha=10.0,
    )
    assert conn.n_patches == 2
    assert conn.baseline_pc > 0.0

    merged = gdf.merge(conn.unit_delta_pc, on="unit_id")
    # Center corridor bridge cell (row=2, col=3) vs distant edge cell (row=0, col=3)
    bridge = merged[(merged["grid_row"] == 2) & (merged["grid_col"] == 3)].iloc[0]
    far_edge = merged[(merged["grid_row"] == 0) & (merged["grid_col"] == 3)].iloc[0]

    assert bridge["delta_pc_connector"] > 0.0
    assert bridge["delta_pc_connector"] > far_edge["delta_pc_connector"]
    assert bridge["delta_pc_total"] > far_edge["delta_pc_total"]


def test_spatial_blocks_and_morans_i() -> None:
    gdf = _synthetic_square_landscape(rows=8, cols=8, size_m=250.0)
    # Strongly clustered left-vs-right forest pattern -> high positive Moran's I
    gdf["clustered_val"] = (gdf["grid_col"] >= 4).astype(float)
    # Checkerboard alternating pattern -> strongly negative Moran's I
    gdf["checker_val"] = ((gdf["grid_row"] + gdf["grid_col"]) % 2).astype(float)

    m_pos = compute_morans_i(gdf, "clustered_val")
    m_neg = compute_morans_i(gdf, "checker_val")
    assert m_pos["morans_i"] > 0.6
    assert m_neg["morans_i"] < -0.6

    blocked = assign_spatial_blocks(gdf, block_size_m=500.0, n_folds=4)
    assert blocked["spatial_cv_fold"].nunique() == 4
    assert blocked["spatial_block_id"].nunique() >= 12


def test_spatial_cv_design_adapts_to_landscape_size_and_smoothness() -> None:
    import pandas as pd

    from dfi.ecology import recommend_spatial_cv_design

    rng = np.random.default_rng(0)

    def _grid(n: int, smooth_m: float) -> pd.DataFrame:
        xs, ys = np.meshgrid(np.arange(n) * 250.0, np.arange(n) * 250.0)
        x, y = xs.ravel(), ys.ravel()
        f = np.sin(x / smooth_m) + np.cos(y / smooth_m) + rng.normal(0, 0.2, len(x))
        return pd.DataFrame({"centroid_x": x, "centroid_y": y, "forest_frac": f})

    rough = recommend_spatial_cv_design(_grid(40, 400.0), columns=("forest_frac",))
    smooth = recommend_spatial_cv_design(_grid(40, 3000.0), columns=("forest_frac",))
    tiny = recommend_spatial_cv_design(_grid(12, 400.0), columns=("forest_frac",))

    assert smooth["autocorr_range_m"] > rough["autocorr_range_m"]
    assert smooth["block_size_m"] >= rough["block_size_m"]
    assert all(d["block_size_m"] >= 4 * 250.0 for d in (rough, smooth, tiny))
    assert all(d["buffer_m"] >= 500.0 for d in (rough, smooth, tiny))
    assert tiny["n_folds"] < 5  # a ~3 km box cannot support 5 separated folds


def test_phase1_save_persists_effective_config(tmp_path) -> None:
    from dfi.config import StudyAreaConfig
    from dfi.ecology import save_ecology_baseline

    cfg = load_preset("waterloo_grand_river", grid_cell_size_m=500, protect_native_grasslands=False)
    units = _synthetic_square_landscape(rows=2, cols=2)
    paths = save_ecology_baseline(cfg, units, units.iloc[0:0], {"n_units": 4}, tmp_path)
    assert StudyAreaConfig.from_yaml(paths["study_area_config"]) == cfg


def test_morans_i_permutation_test_distinguishes_structure_from_noise() -> None:
    import pandas as pd

    rng = np.random.default_rng(0)
    xs, ys = np.meshgrid(np.arange(20) * 250.0, np.arange(20) * 250.0)
    x, y = xs.ravel(), ys.ravel()
    df = pd.DataFrame(
        {"centroid_x": x, "centroid_y": y, "smooth": np.sin(x / 1500) + np.cos(y / 1500), "noise": rng.normal(size=400)}
    )
    smooth = compute_morans_i(df, "smooth", n_permutations=199)
    noise = compute_morans_i(df, "noise", n_permutations=199)
    assert smooth["p_value_positive"] <= 0.01 and smooth["z_score"] > 5
    assert noise["p_value_positive"] > 0.01


def test_mapped_open_habitat_is_protected_from_tree_planting() -> None:
    import pytest

    cfg = load_preset(
        "ottawa_gatineau_corridor",
        optional_local_layers={"alvar": "alvar.gpkg"},
        protected_open_habitat_layers=("alvar",),
    )
    gdf = _synthetic_square_landscape(rows=1, cols=3)
    # All three units are shrubland next to a seed source (would be ANR candidates)
    gdf["shrub_frac"] = 0.80
    gdf["mean_dist_to_forest_m"] = 60.0
    gdf["local_alvar_frac"] = [0.0, 0.05, 0.40]

    out = classify_restoration_pathways(gdf, cfg)
    assert list(out["restoration_pathway"]) == [
        "assisted_natural_regeneration",
        "assisted_natural_regeneration",  # below the 10% default threshold
        "protected_open_habitat",
    ]
    assert out.loc[2, "restorable_area_ha"] == 0.0
    assert bool(out.loc[2, "is_restoration_candidate"]) is False
    assert out["open_habitat_frac"].tolist() == [0.0, 0.05, 0.4]

    # A configured layer that was never attached is an error, not silent non-protection
    with pytest.raises(KeyError):
        classify_restoration_pathways(gdf.drop(columns=["local_alvar_frac"]), cfg)


def test_open_habitat_config_normalization_and_validation() -> None:
    import pytest

    from dfi.config import StudyAreaConfig

    cfg = StudyAreaConfig.from_bbox(
        study_id="t", name="t", bbox=(-76.0, 45.3, -75.9, 45.4), protected_open_habitat_layers="alvar"
    )
    assert cfg.protected_open_habitat_layers == ("alvar",)
    assert cfg.to_dict()["protected_open_habitat_layers"] == ["alvar"]
    assert StudyAreaConfig.from_dict(cfg.to_dict()).protected_open_habitat_layers == ("alvar",)
    with pytest.raises(ValueError):
        StudyAreaConfig.from_bbox(
            study_id="t", name="t", bbox=(-76.0, 45.3, -75.9, 45.4), open_habitat_min_frac=0.0
        )


def test_open_habitat_threshold_set_after_construction_is_still_checked() -> None:
    import pytest

    cfg = load_preset("ottawa_gatineau_corridor")
    gdf = _synthetic_square_landscape(rows=1, cols=2)
    gdf["shrub_frac"] = 0.80
    gdf["mean_dist_to_forest_m"] = 60.0
    cfg.open_habitat_min_frac = 0.0  # as a notebook cell could do, bypassing __post_init__
    with pytest.raises(ValueError):
        classify_restoration_pathways(gdf, cfg)
