"""Unit tests for Phase 5 multi-objective restoration optimization (MILP, NSGA-II, UQ)."""

from __future__ import annotations

import geopandas as gpd
import numpy as np
from shapely.geometry import box

from dfi.optimize import (
    ResourceConstraints,
    build_candidate_optimization_table,
    compute_epsilon_constraint_frontier,
    compute_nsga2_4obj_frontier,
    evaluate_uncertainty_robustness,
    run_scenarios_a_through_e,
)


def _synthetic_candidates_with_tradeoffs(n: int = 40) -> gpd.GeoDataFrame:
    """Create 40 candidate units + 5 excluded units where 4 ecological objectives conflict."""
    rng = np.random.default_rng(123)
    pathways = [
        "assisted_natural_regeneration",
        "degraded_forest_recovery",
        "riparian_buffer_restoration",
        "active_corridor_reconnection",
    ]
    rows = []
    geoms = []
    for i in range(n + 5):
        geoms.append(box(i * 250, 0, (i + 1) * 250, 250))
        is_excluded = i >= n
        is_sov = i == n + 4
        # Partition candidates into 4 specialized quadrants so objectives genuinely conflict
        q = i % 4
        rows.append(
            {
                "unit_id": i + 1,
                "area_ha": 6.25,
                "restorable_area_ha": 0.0 if is_excluded else float(rng.uniform(2.0, 5.5)),
                "is_restoration_candidate": not is_excluded,
                "sovereignty_excluded": is_sov,
                "restoration_pathway": "excluded_non_forest_ecosystem" if is_excluded else pathways[q],
                # Quadrant 0: strong carbon structural deficit
                "sar_hv_mean_db": -22.0 if q == 0 else -15.0,
                "site_potential_hv_db": -10.0 if q == 0 else -13.0,
                "site_potential_ci_low_db": -13.0 if q == 0 else -14.5,
                "site_potential_ci_high_db": -8.0 if q == 0 else -11.5,
                # Quadrant 1: strong biodiversity (near protected area + high TRI + quiet)
                "mean_dist_to_forest_m": 20.0 if q == 1 else 350.0,
                "dist_to_protected_m": 50.0 if q == 1 else 4000.0,
                "tri_mean_m": 15.0 if q == 1 else 1.0,
                "shannon_lc_diversity": 1.4 if q == 1 else 0.2,
                "built_frac": 0.0,
                "dist_to_road_m": 1200.0 if q == 1 else 50.0,
                # Quadrant 2: strong graph connectivity bridge
                "delta_pc_rel_pct": float(rng.uniform(0.08, 0.20)) if q == 2 else float(rng.uniform(0.0, 0.01)),
                # Quadrant 3: strong riparian + disturbance resilience
                "dist_to_waterway_m": 20.0 if q == 3 else 1500.0,
                "twi_mean": 12.0 if q == 3 else 4.0,
                "disturbed_pixel_frac": 0.35 if q == 3 else 0.0,
                "dnbr_mean": 0.14 if q == 3 else 0.0,
            }
        )
    return gpd.GeoDataFrame(rows, geometry=geoms, crs="EPSG:32618")


def test_candidate_table_excludes_protected_and_orders_uq_bounds() -> None:
    raw = _synthetic_candidates_with_tradeoffs(n=40)
    cands = build_candidate_optimization_table(raw, regional_forest_agb_mg_per_ha=120.0)
    assert len(cands) == 40
    assert (~cands["sovereignty_excluded"].astype(bool)).all()
    assert (cands["b_carbon_tco2e_low"] <= cands["b_carbon_tco2e"]).all()
    assert (cands["b_carbon_tco2e"] <= cands["b_carbon_tco2e_high"]).all()
    assert (cands["unit_cost"] > 0).all()


def test_scenarios_a_to_e_respect_constraints_and_expose_tradeoffs() -> None:
    cands = build_candidate_optimization_table(_synthetic_candidates_with_tradeoffs(n=40))
    constraints = ResourceConstraints(max_budget=180_000.0, max_area_ha=50.0, max_labor_days=750.0)

    sols, summary_df, jaccard_df = run_scenarios_a_through_e(cands, constraints)
    assert len(summary_df) == 6  # A-E plus G (conservation-first)
    assert jaccard_df.shape == (6, 6)

    for s in sols.values():
        assert s.status == "optimal"
        assert s.total_cost <= constraints.max_budget + 1e-6
        assert s.total_area_ha <= constraints.max_area_ha + 1e-6
        assert s.total_labor_days <= constraints.max_labor_days + 1e-6

    # Anchor scenarios must win on their own objective and genuinely differ spatially!
    assert sols["scenario_a_carbon"].carbon_tco2e_mid > sols["scenario_b_biodiversity"].carbon_tco2e_mid
    assert sols["scenario_b_biodiversity"].biodiversity_ha_eq > sols["scenario_a_carbon"].biodiversity_ha_eq
    assert sols["scenario_c_connectivity"].connectivity_dpc > sols["scenario_a_carbon"].connectivity_dpc
    assert sols["scenario_d_resilience"].resilience_ha_eq > sols["scenario_a_carbon"].resilience_ha_eq
    # Jaccard overlap between Carbon-First and Connectivity-First should show genuine conflict (< 0.8)
    assert jaccard_df.loc["scenario_a_carbon", "scenario_c_connectivity"] < 0.8

    # Minimax Balanced Scenario E must improve the worst-case objective % over extreme anchors
    by_s = summary_df.set_index("scenario_id")
    pct_cols = ["carbon_pct_of_max", "biodiversity_pct_of_max", "connectivity_pct_of_max", "resilience_pct_of_max"]
    worst_e = float(by_s.loc["scenario_e_balanced", pct_cols].min())
    worst_a = float(by_s.loc["scenario_a_carbon", pct_cols].min())
    assert worst_e > worst_a


def test_epsilon_constraint_frontier_and_nsga2_and_uq_robustness() -> None:
    cands = build_candidate_optimization_table(_synthetic_candidates_with_tradeoffs(n=36))
    constraints = ResourceConstraints(max_budget=160_000.0, max_area_ha=45.0, max_labor_days=700.0)

    p2d = compute_epsilon_constraint_frontier(
        cands, constraints, primary_obj="carbon", secondary_obj="biodiversity", n_points=8
    )
    assert len(p2d) >= 5
    # Secondary objective increases along frontier while primary trades off (non-increasing)
    assert p2d["biodiversity"].iloc[-1] > p2d["biodiversity"].iloc[0]
    assert p2d["carbon"].iloc[0] >= p2d["carbon"].iloc[-1]

    nsga_df, nsga_masks = compute_nsga2_4obj_frontier(cands, constraints, pop_size=24, n_gen=20, seed=42)
    assert len(nsga_df) >= 5
    assert nsga_masks.shape == (len(nsga_df), len(cands))
    assert (nsga_df["cost"] <= constraints.max_budget + 1e-6).all()
    assert (nsga_df["area_ha"] <= constraints.max_area_ha + 1e-6).all()

    rob_df = evaluate_uncertainty_robustness(cands, constraints, n_draws=12, seed=42)
    assert len(rob_df) == len(cands)
    assert ((rob_df["selection_prob_uq"] >= 0.0) & (rob_df["selection_prob_uq"] <= 1.0)).all()
    assert set(rob_df["robustness_tier"]).issubset(
        {"robust_no_regret", "uncertain_sensitive", "rarely_selected"}
    )


def test_stakeholder_feedback_becomes_constraints() -> None:
    import pytest

    from dfi.optimize import FEEDBACK_SCHEMA, apply_stakeholder_feedback

    cands = build_candidate_optimization_table(_synthetic_candidates_with_tradeoffs(n=40))
    excluded = cands["unit_id"].iloc[:5].astype(int).tolist()
    feedback = {
        "schema": FEEDBACK_SCHEMA,
        "proposal_name": "Watershed Coalition",
        "objective_weights": {"carbon": 1, "biodiversity": 3, "connectivity": 3, "resilience": 1},
        "resource_constraints": {"max_budget": 90_000.0, "max_area_ha": 30.0, "max_labor_days": 600.0},
        "carbon_mode": "cqr_lower_bound",
        "excluded_unit_ids": excluded,
    }
    out, cons, weights, prov = apply_stakeholder_feedback(cands, feedback)
    assert len(out) == len(cands) - 5
    assert not out["unit_id"].isin(excluded).any()
    assert (out["b_carbon_tco2e"] == out["b_carbon_tco2e_low"]).all()
    assert cons.max_budget == 90_000.0 and cons.max_area_ha == 30.0
    assert abs(sum(weights.values()) - 1.0) < 1e-9 and weights["biodiversity"] == 0.375
    assert prov["n_units_excluded_by_feedback"] == 5

    solutions, _, _ = run_scenarios_a_through_e(out, cons)
    for sol in solutions.values():
        assert sol.total_cost <= 90_000.0 + 1e-6
        assert not set(sol.selected_unit_ids) & set(excluded)

    with pytest.raises(ValueError):
        apply_stakeholder_feedback(cands, {"schema": "unknown"})


def test_resource_caps_scale_with_any_landscape() -> None:
    import pandas as pd

    from dfi.optimize import ResourceConstraints, calibrate_mature_forest_agb

    small = pd.DataFrame({"restorable_area_ha": [2.0] * 40, "unit_cost": [8000.0] * 40, "unit_labor_days": [28.0] * 40})
    large = pd.DataFrame({"restorable_area_ha": [5.0] * 4000, "unit_cost": [20000.0] * 4000, "unit_labor_days": [70.0] * 4000})
    c_small = ResourceConstraints.scaled_to_landscape(small, area_share=0.25)
    c_large = ResourceConstraints.scaled_to_landscape(large, area_share=0.25)
    assert c_small.max_area_ha == 20.0 and c_large.max_area_ha == 5000.0
    assert c_small.max_budget == 80_000.0 and c_large.max_labor_days == 70_000.0

    # Caps bind on a real candidate table, so trade-offs between scenarios stay visible
    cands = build_candidate_optimization_table(_synthetic_candidates_with_tradeoffs(n=40))
    caps = ResourceConstraints.scaled_to_landscape(cands, area_share=0.3)
    sols, _, _ = run_scenarios_a_through_e(cands, caps)
    assert all(0 < s.n_units_selected < len(cands) for s in sols.values())

    tropical = {"audit": {"chloris_biomass_prior": {"regional_mean_agb_mg_per_ha": 190.0},
                          "worldcover": {"existing_forest_pct": 80.0}}}
    agb, basis = calibrate_mature_forest_agb(tropical)
    assert agb > 300.0 and basis.startswith("chloris")  # no longer capped at temperate 220
    assert calibrate_mature_forest_agb(None)[0] == 110.0


def test_extra_resource_caps_and_community_scenario_f() -> None:
    from dfi.optimize import COMMUNITY_OBJECTIVE_COL, ResourceConstraints

    raw = _synthetic_candidates_with_tradeoffs(n=40)
    # A community-supplied priority layer (attached via dfi.local_layers in practice)
    raw["local_community_priorities_priority"] = np.where(raw["unit_id"] % 5 == 0, 5.0, 1.0)
    cands = build_candidate_optimization_table(
        raw, community_priority_col="local_community_priorities_priority"
    )
    assert {"unit_water_m3", "unit_seedlings", COMMUNITY_OBJECTIVE_COL}.issubset(cands.columns)

    caps = ResourceConstraints(
        max_budget=180_000.0,
        max_area_ha=50.0,
        max_labor_days=750.0,
        extra_caps={"water_m3": 250.0, "seedlings": 30_000.0},
    )
    solutions, summary, jaccard = run_scenarios_a_through_e(cands, caps)
    assert "scenario_f_community" in solutions and jaccard.shape == (7, 7)
    assert (summary["water_m3_used"] <= 250.0 + 1e-6).all()
    assert (summary["seedlings_used"] <= 30_000.0 + 1e-6).all()
    f = solutions["scenario_f_community"]
    assert all(f.community_priority_ha_eq >= s.community_priority_ha_eq - 1e-9 for s in solutions.values())

    # Without a community layer there is no Scenario F (dfi never invents community priorities)
    plain, _, _ = run_scenarios_a_through_e(build_candidate_optimization_table(raw), caps)
    assert "scenario_f_community" not in plain
