"""Unit tests for Phase 6 Socioeconomic & Political-Economy Governance Simulator."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
from shapely.geometry import Polygon, box

from dfi.config import StudyAreaConfig
from dfi.governance import (
    DEFAULT_REGIME_SPECS,
    GovernanceParams,
    apply_sovereignty_consent_mask,
    compute_spatial_gini,
    enrich_candidates_socioeconomic,
    evaluate_ocap_care_readiness,
    present_value_factor,
    run_governance_suite,
    run_sovereignty_impact_analysis,
    save_governance_artifacts,
    solve_governance_regime,
)
from dfi.optimize import ResourceConstraints, build_candidate_optimization_table


def _make_synthetic_landscape(n_side: int = 8) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Build a synthetic 2D landscape with urban edge, riparian corridor, and carbon gradient."""
    rng = np.random.default_rng(42)
    rows = []
    uid = 0
    for r in range(n_side):
        for c in range(n_side):
            cx = 420_000.0 + c * 400.0
            cy = 5_025_000.0 + r * 400.0
            geom = box(cx - 180.0, cy - 180.0, cx + 180.0, cy + 180.0)
            is_urban = c <= 1 and r <= 3
            is_riparian = abs(c - 4) <= 1
            is_prot = c >= 6 and r >= 5
            is_cand = not is_urban and (r + c) % 3 != 0
            pathway = (
                "assisted_natural_regeneration"
                if (c >= 5 and r <= 3)
                else ("riparian_buffer_restoration" if is_riparian else "degraded_forest_recovery")
            )
            cur_hv = -19.0 + 0.5 * c + rng.normal(0.0, 0.4)
            pot_mid = -11.5 + rng.normal(0.0, 0.4)
            rows.append(
                {
                    "unit_id": uid,
                    "grid_row": r,
                    "grid_col": c,
                    "centroid_x": cx,
                    "centroid_y": cy,
                    "area_ha": 6.25,
                    "geometry": geom,
                    "forest_frac": 0.12 if c <= 3 else 0.55,
                    "built_frac": 0.35 if is_urban else 0.01,
                    "crop_frac": 0.60 if (2 <= c <= 5 and r <= 4) else 0.05,
                    "shannon_lc_diversity": float(rng.uniform(0.4, 1.3)),
                    "mean_dist_to_forest_m": 250.0 if c <= 3 else 80.0,
                    "tri_mean_m": float(rng.uniform(1.0, 6.0)),
                    "twi_mean": 10.5 if is_riparian else 6.5,
                    "disturbed_pixel_frac": 0.25 if pathway == "degraded_forest_recovery" else 0.05,
                    "dnbr_mean": 0.12 if pathway == "degraded_forest_recovery" else 0.02,
                    "sar_hv_mean_db": cur_hv,
                    "site_potential_hv_db": pot_mid,
                    "site_potential_ci_low_db": pot_mid - 2.0,
                    "site_potential_ci_high_db": pot_mid + 2.0,
                    "dist_to_road_m": 80.0 + 90.0 * c,
                    "dist_to_waterway_m": 40.0 if is_riparian else 600.0,
                    "dist_to_protected_m": 0.0 if is_prot else float(abs(6 - c) * 450.0),
                    "is_protected_area": is_prot,
                    "sovereignty_excluded": False,
                    "is_riparian_zone": is_riparian,
                    "restoration_pathway": pathway,
                    "restorable_area_ha": 2.4 if is_cand else 0.0,
                    "is_restoration_candidate": is_cand,
                    "delta_pc_rel_pct": float(0.08 if is_riparian else rng.uniform(0.005, 0.03)),
                    "spatial_block_id": int((r // 2) * 4 + (c // 2)),
                }
            )
            uid += 1

    units = gpd.GeoDataFrame(rows, crs="EPSG:32618")
    cands = build_candidate_optimization_table(units, regional_forest_agb_mg_per_ha=120.0)
    return units, cands


def test_present_value_and_spatial_gini() -> None:
    assert present_value_factor(0.0, 30) == 1.0
    p2 = present_value_factor(0.02, 30)
    p5 = present_value_factor(0.055, 30)
    p8 = present_value_factor(0.08, 30)
    assert p2 > p5 > p8 > 0.3

    zones = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    areas = np.ones(8) * 2.0
    # Equal proportional coverage across all 4 zones -> Gini == 0
    g_eq, z_eq = compute_spatial_gini(zones, areas, np.array([1, 0, 1, 0, 1, 0, 1, 0], dtype=bool))
    assert abs(g_eq) < 1e-9
    assert z_eq == 100.0

    # Concentrated in 1 of 4 zones -> high Gini == 0.75
    g_conc, z_conc = compute_spatial_gini(zones, areas, np.array([1, 1, 0, 0, 0, 0, 0, 0], dtype=bool))
    assert abs(g_conc - 0.75) < 1e-9
    assert z_conc == 25.0

    # Zero selection handled cleanly
    g_zero, z_zero = compute_spatial_gini(zones, areas, np.zeros(8, dtype=bool))
    assert g_zero == 1.0 and z_zero == 0.0


def test_market_allocation_unviable_at_low_price_and_viable_at_high_price() -> None:
    units, cands = _make_synthetic_landscape()
    enriched = enrich_candidates_socioeconomic(cands, units)
    cons = ResourceConstraints(max_budget=250_000.0, max_area_ha=60.0, max_labor_days=1_000.0)
    market_spec = DEFAULT_REGIME_SPECS[0]

    # Very low carbon price -> market truthfully reports unviable rather than forcing negative NPV
    res_low = solve_governance_regime(
        enriched,
        market_spec,
        cons,
        params=GovernanceParams(carbon_price_per_tco2e=10.0),
    )
    assert res_low.status == "market_unviable_at_price"
    assert res_low.n_units_selected == 0
    assert res_low.public_cost == 0.0

    # High carbon price -> profitable private capital deployment with zero public fiscal cost
    res_hi = solve_governance_regime(
        enriched,
        market_spec,
        cons,
        params=GovernanceParams(carbon_price_per_tco2e=180.0),
    )
    assert res_hi.n_units_selected > 0
    assert res_hi.npv_market_mid > 0.0
    assert res_hi.public_cost == 0.0
    assert res_hi.effective_total_cost <= cons.max_budget + 1e-3


def test_full_six_regime_suite_and_artifact_export(tmp_path: Path) -> None:
    units, cands = _make_synthetic_landscape()
    cfg = StudyAreaConfig.from_bbox(
        study_id="synthetic_test_forest",
        name="Synthetic Test Forest",
        bbox=(-76.0, 45.3, -75.8, 45.45),
        compute_region="CA-ON",
    )
    cons = ResourceConstraints(max_budget=220_000.0, max_area_ha=50.0, max_labor_days=900.0)
    params = GovernanceParams(carbon_price_per_tco2e=110.0)

    suite = run_governance_suite(
        candidates_gdf=cands,
        cfg=cfg,
        planning_units_gdf=units,
        constraints=cons,
        params=params,
        run_sensitivity=True,
        run_sovereignty_test=True,
    )

    assert len(suite["regime_results"]) == 6
    for res in suite["regime_results"].values():
        assert res.effective_total_cost <= cons.max_budget + 1e-2
        assert res.total_area_ha <= cons.max_area_ha + 1e-2
        assert res.total_labor_days <= cons.max_labor_days + 1e-2
        assert 0.0 <= res.spatial_gini_share <= 1.0
        assert res.npv_market_cqr_low <= res.npv_market_mid + 1e-2

    # Jaccard matrix is 6x6 symmetric with 1.0 diagonal
    jac = suite["jaccard_df"]
    assert jac.shape == (6, 6)
    assert np.allclose(np.diag(jac.to_numpy()), 1.0)

    paths = save_governance_artifacts(suite, tmp_path)
    for key in (
        "comparison_csv",
        "jaccard_csv",
        "sensitivity_csv",
        "sovereignty_csv",
        "ocap_care_csv",
        "allocations_parquet",
        "summary_json",
    ):
        assert paths[key].exists()


def test_sovereignty_geojson_hard_exclusion_and_ocap_care_audit(tmp_path: Path) -> None:
    units, cands = _make_synthetic_landscape()
    enriched = enrich_candidates_socioeconomic(cands, units)

    # Create a Nation-supplied polygon in WGS84 covering the northern half of the synthetic grid
    north_poly_utm = Polygon(
        [
            (419_000.0, 5_026_800.0),
            (425_000.0, 5_026_800.0),
            (425_000.0, 5_029_000.0),
            (419_000.0, 5_029_000.0),
        ]
    )
    mask_wgs84 = gpd.GeoDataFrame({"name": ["Test Sovereign Territory"]}, geometry=[north_poly_utm], crs="EPSG:32618").to_crs(epsg=4326)
    mask_path = tmp_path / "sovereignty_mask.geojson"
    mask_wgs84.to_file(mask_path, driver="GeoJSON")

    cfg = StudyAreaConfig.from_bbox(
        study_id="synthetic_sovereignty_test",
        name="Synthetic Sovereignty Forest",
        bbox=(-76.0, 45.3, -75.8, 45.45),
        compute_region="CA-ON",
        sovereignty_mask_geojson=str(mask_path),
    )

    masked, meta = apply_sovereignty_consent_mask(enriched, cfg)
    assert meta["is_illustrative_boundary"] is False
    assert meta["mode"] == "nation_supplied_geojson"
    assert meta["n_excluded_units"] > 0
    assert int(masked["sovereignty_consent_excluded"].sum()) == meta["n_excluded_units"]

    cons = ResourceConstraints(max_budget=200_000.0, max_area_ha=40.0, max_labor_days=800.0)
    base_suite = run_governance_suite(
        cands, cfg, units, cons, GovernanceParams(carbon_price_per_tco2e=120.0),
        run_sensitivity=False, run_sovereignty_test=False,
    )
    impact_df, impact_meta = run_sovereignty_impact_analysis(
        enriched,
        baseline_results=base_suite["regime_results"],
        constraints=cons,
        cfg=cfg,
        params=GovernanceParams(carbon_price_per_tco2e=120.0),
        eco_maxima=base_suite["eco_maxima"],
    )
    assert impact_meta["is_illustrative_boundary"] is False
    assert len(impact_df) == 6

    ocap_df = evaluate_ocap_care_readiness(cfg, has_nation_sovereignty_mask=True)
    assert len(ocap_df) == 8
    assert set(ocap_df["framework"]) == {"OCAP(R)", "CARE"}
