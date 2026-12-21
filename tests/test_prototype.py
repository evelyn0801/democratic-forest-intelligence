"""Unit tests for Phase 7 Democratic Forest Futures Prototype & Closed Feedback Loop."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box

from dfi.config import StudyAreaConfig
from dfi.governance import (
    GovernanceParams,
    run_governance_suite,
    save_governance_artifacts,
)
from dfi.optimize import ResourceConstraints, build_candidate_optimization_table
from dfi.prototype import (
    DeliberationSession,
    StakeholderPreferences,
    build_equity_livelihood_figure,
    build_pareto_context_figure,
    build_proposal_folium_map,
    build_tradeoff_profile_figure,
    build_uncertainty_npv_figure,
    discover_processed_studies,
    load_study_bundle,
    reoptimize_from_stakeholder_preferences,
)


def _make_synthetic_landscape(n_side: int = 8) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    rng = np.random.default_rng(7)
    rows = []
    uid = 0
    for r in range(n_side):
        for c in range(n_side):
            cx = 420_000.0 + c * 400.0
            cy = 5_025_000.0 + r * 400.0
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
                    "geometry": box(cx - 180.0, cy - 180.0, cx + 180.0, cy + 180.0),
                    "forest_frac": 0.12 if c <= 3 else 0.55,
                    "built_frac": 0.35 if is_urban else 0.01,
                    "crop_frac": 0.60 if (2 <= c <= 5 and r <= 4) else 0.05,
                    "grass_frac": 0.55 if (c == 3 and r >= 5) else 0.15,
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


def _build_temp_study_dir(tmp_path: Path) -> Path:
    units, cands = _make_synthetic_landscape(n_side=8)
    cfg = StudyAreaConfig.from_bbox(
        study_id="proto_test_forest",
        name="Prototype Test Forest",
        bbox=(-76.0, 45.3, -75.8, 45.45),
        compute_region="CA-ON",
    )
    sdir = tmp_path / "processed" / cfg.id
    sdir.mkdir(parents=True, exist_ok=True)
    cfg.to_yaml(sdir / "study_area_config.yaml")

    cons = ResourceConstraints(max_budget=220_000.0, max_area_ha=50.0, max_labor_days=900.0)
    suite = run_governance_suite(
        candidates_gdf=cands,
        cfg=cfg,
        planning_units_gdf=units,
        constraints=cons,
        params=GovernanceParams(carbon_price_per_tco2e=110.0),
        run_sensitivity=False,
        run_sovereignty_test=False,
    )
    save_governance_artifacts(suite, sdir)
    # Minimal Layer 3 audit JSON
    (sdir / "sustainable_ai_audit.json").write_text(
        json.dumps(
            {
                "recommended_model": "LightGBM",
                "model_table": [
                    {"model": "LightGBM", "total_energy_wh": 0.036},
                    {"model": "PyTorchPatchCNN", "total_energy_wh": 2.75},
                ],
            }
        ),
        encoding="utf-8",
    )
    return sdir


def test_discover_and_load_bundle(tmp_path: Path) -> None:
    sdir = _build_temp_study_dir(tmp_path)
    found = discover_processed_studies(tmp_path / "processed")
    assert found == ["proto_test_forest"]

    bundle = load_study_bundle(sdir)
    assert bundle.cfg.id == "proto_test_forest"
    assert len(bundle.candidates) > 0
    assert len(bundle.governance_df) == 6
    assert len(bundle.ocap_care_df) == 8
    assert len(bundle.eco_maxima) == 4


def test_closed_feedback_loop_modes_fpic_and_cqr_conservatism(tmp_path: Path) -> None:
    sdir = _build_temp_study_dir(tmp_path)
    bundle = load_study_bundle(sdir)

    # 1. Weighted preferences with upstream FPIC boundary
    prefs_fpic = StakeholderPreferences(
        proposal_name="FPIC Weighted",
        regime_id="4_commons_governance",
        optimization_strategy="weighted_preferences",
        w_carbon=0.1,
        w_biodiversity=0.4,
        w_connectivity=0.3,
        w_resilience=0.2,
        max_budget=220_000.0,
        max_area_ha=50.0,
        max_labor_days=900.0,
        apply_fpic_sovereignty_mask=True,
    )
    prop_fpic = reoptimize_from_stakeholder_preferences(bundle, prefs_fpic)
    assert prop_fpic.n_fpic_excluded > 0
    # Zero overlap between selected units and upstream FPIC excluded units
    assert not np.any(prop_fpic.selected_mask_full & prop_fpic.fpic_excluded_mask_full)
    assert prop_fpic.result.effective_total_cost <= 220_000.0 + 1e-2
    assert prop_fpic.result.total_area_ha <= 50.0 + 1e-2
    assert "Under these explicit assumptions" in prop_fpic.assumptions_statement
    assert "NOT a technocratic mandate" in prop_fpic.assumptions_statement

    # 2. Minimax balanced with 90% CQR conservative lower-bound carbon
    prefs_minimax = StakeholderPreferences(
        proposal_name="Risk-Averse Minimax",
        regime_id="6_participatory_democratic",
        optimization_strategy="minimax_balanced",
        max_budget=220_000.0,
        max_area_ha=50.0,
        max_labor_days=900.0,
        use_cqr_conservative_carbon=True,
        compute_region="CLOUD-US-EAST",
    )
    prop_mm = reoptimize_from_stakeholder_preferences(bundle, prefs_minimax)
    assert prop_mm.result.n_units_selected > 0
    assert prop_mm.result.carbon_tco2e_low <= prop_mm.result.carbon_tco2e_mid
    assert prop_mm.compute_tag["compute_region"] == "CLOUD-US-EAST"
    assert prop_mm.compute_tag["solve_energy_wh"] > 0.0
    assert prop_mm.compute_tag["solve_water_ml"] > 0.0
    assert prop_mm.compute_tag["solve_carbon_mg"] > 0.0


def test_deliberation_session_visuals_and_briefing_export(tmp_path: Path) -> None:
    sdir = _build_temp_study_dir(tmp_path)
    bundle = load_study_bundle(sdir)
    session = DeliberationSession(bundle)

    p1 = session.evaluate_and_record(
        StakeholderPreferences(
            proposal_name="Market Pitch",
            regime_id="1_market_allocation",
            optimization_strategy="regime_default",
            carbon_price_per_tco2e=150.0,
            max_budget=220_000.0,
            max_area_ha=50.0,
            max_labor_days=900.0,
        ),
        bookmark=True,
    )
    p2 = session.evaluate_and_record(
        StakeholderPreferences(
            proposal_name="Assembly Balance",
            regime_id="6_participatory_democratic",
            optimization_strategy="minimax_balanced",
            max_budget=220_000.0,
            max_area_ha=50.0,
            max_labor_days=900.0,
        ),
        bookmark=True,
    )
    assert session.ledger.n_reoptimizations == 2
    assert session.ledger.cumulative_energy_wh > 0.0

    comp = session.comparison_table()
    assert len(comp) == 2
    jac = session.proposal_jaccard_matrix()
    assert jac.shape == (2, 2)
    assert np.allclose(np.diag(jac.to_numpy()), 1.0)

    md = session.export_briefing_markdown()
    assert "Democratic Forest Futures — Deliberation Briefing" in md
    assert "Market Pitch" in md and "Assembly Balance" in md

    parsed = json.loads(session.export_briefing_json())
    assert parsed["study_id"] == "proto_test_forest"
    assert len(parsed["proposals"]) == 2
    assert parsed["layer3_session_ledger"]["n_reoptimizations"] == 2

    # Verify all 4 Plotly visual builders + Folium map builder run cleanly
    f1 = build_tradeoff_profile_figure(p2, bundle.governance_df)
    f2 = build_pareto_context_figure(p2, pd.DataFrame(), pd.DataFrame())
    f3 = build_uncertainty_npv_figure(p2, bundle.governance_df)
    f4 = build_equity_livelihood_figure(p1, bundle.governance_df)
    assert all(len(f.data) >= 1 for f in (f1, f2, f3, f4))

    fmap = build_proposal_folium_map(bundle, p2, compare_regime_id="1_market_allocation")
    html = fmap._repr_html_()
    assert "leaflet" in html.lower()
    # Vectorized rendering: one GeoJSON object per layer, not one per hexagon
    import folium

    n_geojson = sum(isinstance(ch, folium.GeoJson) for ch in _walk_children(fmap))
    assert 1 <= n_geojson <= 6


def _walk_children(element):  # type: ignore[no-untyped-def]
    for child in element._children.values():
        yield child
        yield from _walk_children(child)


def test_layer3_ledger_reads_notebook04_schema(tmp_path: Path) -> None:
    sdir = _build_temp_study_dir(tmp_path)
    (sdir / "sustainable_ai_audit.json").write_text(
        json.dumps(
            {
                "recommended_default_model": "RidgeLinear",
                "model_cost_tags": {
                    "RidgeLinear": {"energy_wh_mid": 0.0021, "oof_r2": 0.41},
                    "PyTorchPatchCNN": {"energy_wh_mid": 3.7, "oof_r2": 0.43},
                },
            }
        ),
        encoding="utf-8",
    )
    ledger = DeliberationSession(load_study_bundle(sdir)).ledger
    assert ledger.upstream_model_name == "RidgeLinear"
    assert ledger.upstream_train_energy_wh == 0.0021
    assert ledger.upstream_cnn_energy_wh == 3.7
    assert ledger.upstream_cost_source == "layer3_audit"


def test_feedback_export_closes_the_loop_into_phase5(tmp_path: Path) -> None:
    from dfi.optimize import apply_stakeholder_feedback, run_scenarios_a_through_e
    from dfi.prototype import FEEDBACK_FILENAME, load_feedback_constraints

    sdir = _build_temp_study_dir(tmp_path)
    bundle = load_study_bundle(sdir)
    session = DeliberationSession(bundle)
    prop = session.evaluate_and_record(
        StakeholderPreferences(
            proposal_name="Assembly",
            regime_id="6_participatory_democratic",
            optimization_strategy="minimax_balanced",
            max_budget=180_000.0,
            max_area_ha=40.0,
            max_labor_days=800.0,
            use_cqr_conservative_carbon=True,
            apply_fpic_sovereignty_mask=True,
        )
    )
    path = session.save_feedback_constraints()
    assert path == sdir / FEEDBACK_FILENAME
    feedback = load_feedback_constraints(sdir)
    assert feedback is not None
    assert feedback["carbon_mode"] == "cqr_lower_bound"
    assert len(feedback["excluded_unit_ids"]) == prop.n_fpic_excluded

    filtered, cons, _weights, _ = apply_stakeholder_feedback(bundle.candidates, feedback)
    assert len(filtered) == len(bundle.candidates) - prop.n_fpic_excluded
    assert cons.max_budget == 180_000.0
    solutions, _, _ = run_scenarios_a_through_e(filtered, cons)
    excluded = set(feedback["excluded_unit_ids"])
    assert all(not (set(s.selected_unit_ids) & excluded) for s in solutions.values())


def test_streamlit_app_syntax_is_valid() -> None:
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    assert app_path.exists()
    ast.parse(app_path.read_text(encoding="utf-8"))


def test_interface_resource_ranges_scale_to_landscape(tmp_path: Path) -> None:
    from dfi.prototype import landscape_resource_ranges

    bundle = load_study_bundle(_build_temp_study_dir(tmp_path))
    res = landscape_resource_ranges(bundle)
    total_ha = float(bundle.candidates["restorable_area_ha"].sum())
    assert res["ranges"]["max_area_ha"]["max"] >= total_ha * 0.99
    for key, val in res["defaults"].items():
        rng = res["ranges"][key]
        assert rng["min"] <= val <= rng["max"]


def test_participatory_evaluation_is_anonymous_and_reverse_scored(tmp_path: Path) -> None:
    import pytest

    from dfi.prototype import EVALUATION_FILENAME, summarize_participatory_evaluations

    bundle = load_study_bundle(_build_temp_study_dir(tmp_path))
    session = DeliberationSession(bundle)
    session.record_participant_evaluation({"transparency": 5, "authority": 1}, participant_role="resident")
    session.record_participant_evaluation({"transparency": 2, "authority": 5}, participant_role="resident")
    with pytest.raises(ValueError):
        session.record_participant_evaluation({"transparency": 9})
    with pytest.raises(KeyError):
        session.record_participant_evaluation({"email": 3})

    records = session.load_participant_evaluations()
    assert (bundle.study_dir / EVALUATION_FILENAME).exists() and len(records) == 2
    assert all(set(r) >= {"participant_role", "responses"} and "name" not in r for r in records)
    summary = summarize_participatory_evaluations(records).set_index("item")
    # "authority" is reverse-scored: answers 1 and 5 become 5 and 1 -> mean 3
    assert summary.loc["authority", "mean_score"] == 3.0
    assert summary.loc["transparency", "favorable_share"] == 0.5


def test_extra_caps_bind_in_closed_loop(tmp_path: Path) -> None:
    bundle = load_study_bundle(_build_temp_study_dir(tmp_path))
    prop = reoptimize_from_stakeholder_preferences(
        bundle,
        StakeholderPreferences(
            optimization_strategy="minimax_balanced",
            max_budget=220_000.0,
            max_area_ha=50.0,
            max_labor_days=900.0,
            extra_caps={"water_m3": 150.0},
        ),
    )
    used = float(bundle.candidates.loc[prop.selected_mask_full, "unit_water_m3"].sum())
    assert used <= 150.0 + 1e-6
    assert "water_m3 <= 150" in prop.assumptions_statement


def test_interface_carries_phase5_extra_caps_and_community_flag(tmp_path: Path) -> None:
    from dfi.prototype import landscape_resource_ranges

    sdir = _build_temp_study_dir(tmp_path)
    (sdir / "restoration_optimizer_summary.json").write_text(
        json.dumps({"constraints": {"max_area_ha": 40.0, "extra_caps": {"water_m3": 120.0}}}),
        encoding="utf-8",
    )
    res = landscape_resource_ranges(load_study_bundle(sdir))
    assert res["extra_caps"] == {"water_m3": 120.0}
    assert res["landscape_totals"]["water_m3"] > 0.0
    assert res["has_community_layer"] is False  # no community layer supplied -> no slider
