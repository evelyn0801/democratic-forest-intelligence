"""Tests for the conservation-first preset: ecology-led weights, habitat layer, regime roles."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from test_optimize import _synthetic_candidates_with_tradeoffs

from dfi.evidence import governance_findings, scenario_findings
from dfi.governance import DEFAULT_REGIME_SPECS, REGIME_ROLES
from dfi.optimize import (
    CONSERVATION_FIRST_WEIGHTS,
    FEEDBACK_SCHEMA,
    HABITAT_OBJECTIVE_COL,
    ResourceConstraints,
    _priority_scale,
    apply_stakeholder_feedback,
    build_candidate_optimization_table,
    run_scenarios_a_through_e,
)
from dfi.prototype import StakeholderPreferences

CAPS = ResourceConstraints(max_budget=180_000.0, max_area_ha=50.0, max_labor_days=750.0)


def test_conservation_first_weights_put_ecology_ahead_of_carbon() -> None:
    w = CONSERVATION_FIRST_WEIGHTS
    assert set(w) == {"carbon", "biodiversity", "connectivity", "resilience"}
    assert abs(sum(w.values()) - 1.0) < 1e-12
    assert w["biodiversity"] > w["connectivity"] >= w["resilience"] > w["carbon"]
    assert w["biodiversity"] + w["connectivity"] + w["resilience"] > 0.8


def test_scenario_g_is_solved_and_favours_ecology_over_carbon_first() -> None:
    cands = build_candidate_optimization_table(_synthetic_candidates_with_tradeoffs(n=40))
    sols, summary, jaccard = run_scenarios_a_through_e(cands, CAPS)
    assert "scenario_g_conservation_first" in sols and jaccard.shape == (6, 6)
    g, a = sols["scenario_g_conservation_first"], sols["scenario_a_carbon"]
    assert g.n_units_selected > 0 and g.total_cost <= CAPS.max_budget + 1e-6
    assert g.biodiversity_ha_eq > a.biodiversity_ha_eq
    assert g.carbon_tco2e_mid < a.carbon_tco2e_mid
    row = summary.set_index("scenario_id").loc["scenario_g_conservation_first"]
    assert row["biodiversity_pct_of_max"] > row["carbon_pct_of_max"]


def test_priority_scale_keeps_sparse_layers_and_shares() -> None:
    sparse = np.zeros(100)
    sparse[:2] = 1.0  # 2% of units covered: a percentile scaler would flatten this to 0.5
    out = _priority_scale(sparse)
    assert out[:2].tolist() == [1.0, 1.0] and float(out[2:].max()) == 0.0
    assert np.allclose(_priority_scale(np.array([0.0, 0.3, 0.6])), [0.0, 0.3, 0.6])
    assert np.allclose(_priority_scale(np.array([1.0, 5.0, np.nan, -2.0])), [0.2, 1.0, 0.0, 0.0])
    assert np.allclose(_priority_scale(np.zeros(4)), 0.0)


def test_habitat_layer_steers_biodiversity_and_every_scenario_reports_it() -> None:
    raw = _synthetic_candidates_with_tradeoffs(n=40)
    # Known species-at-risk habitat on the carbon quadrant (q == 0), where the proxy is weakest
    raw["local_species_at_risk_frac"] = np.where((raw["unit_id"] - 1) % 4 == 0, 0.9, 0.0)
    plain = build_candidate_optimization_table(raw)
    hab = build_candidate_optimization_table(raw, habitat_priority_col="local_species_at_risk_frac")
    assert HABITAT_OBJECTIVE_COL in hab.columns and HABITAT_OBJECTIVE_COL not in plain.columns
    on = hab["local_species_at_risk_frac"] > 0
    assert (hab.loc[on, "bio_quality_score"] > plain.loc[on, "bio_quality_score"]).all()
    assert np.allclose(hab["bio_proxy_score"], plain["bio_quality_score"])

    sols_plain, _, _ = run_scenarios_a_through_e(plain, CAPS)
    sols_hab, summary, _ = run_scenarios_a_through_e(hab, CAPS)
    assert "habitat_priority_ha_eq" in summary.columns

    def picked(sol) -> int:
        return int(np.sum(sol.selected_mask & on.to_numpy()))

    assert picked(sols_hab["scenario_b_biodiversity"]) > picked(sols_plain["scenario_b_biodiversity"])
    assert sols_hab["scenario_g_conservation_first"].habitat_priority_ha_eq > 0


def test_habitat_layer_validation() -> None:
    raw = _synthetic_candidates_with_tradeoffs(n=12)
    with pytest.raises(KeyError):
        build_candidate_optimization_table(raw, habitat_priority_col="missing_col")
    raw["hab"] = 1.0
    with pytest.raises(ValueError):
        build_candidate_optimization_table(raw, habitat_priority_col="hab", habitat_priority_share=1.5)


def test_defaults_and_feedback_fall_back_to_conservation_first() -> None:
    assert StakeholderPreferences().normalized_weights() == pytest.approx(CONSERVATION_FIRST_WEIGHTS)
    zero = StakeholderPreferences(w_carbon=0, w_biodiversity=0, w_connectivity=0, w_resilience=0)
    assert zero.normalized_weights() == CONSERVATION_FIRST_WEIGHTS

    cands = build_candidate_optimization_table(_synthetic_candidates_with_tradeoffs(n=12))
    _, _, w, _ = apply_stakeholder_feedback(cands, {"schema": FEEDBACK_SCHEMA})
    assert w == pytest.approx(CONSERVATION_FIRST_WEIGHTS)


def test_market_regimes_are_labelled_comparison_only() -> None:
    roles = {s.regime_id: s.analytical_role for s in DEFAULT_REGIME_SPECS}
    assert roles["1_market_allocation"] == roles["2_regulated_capitalism"] == "comparison"
    assert sum(r == "ecology_led" for r in roles.values()) == 4
    assert set(roles.values()) <= set(REGIME_ROLES)

    comp = pd.DataFrame(
        {
            "regime_id": ["1_market_allocation", "6_participatory_democratic"],
            "short_label": ["Market", "Participatory Plan"],
            "analytical_role": ["comparison", "ecology_led"],
            "n_units_selected": [5, 8],
            "min_ecological_pct": [20.0, 70.0],
            "carbon_pct_of_max": [95.0, 60.0],
        }
    )
    text = " ".join(governance_findings(comp))
    assert "Market: profit-driven comparison regimes" in text
    assert "Most carbon: Market (comparison)" in text
    assert "Highest balanced ecological floor: Participatory Plan (70.0)" in text


def test_scenario_findings_describe_conservation_first_default() -> None:
    keys = ["scenario_a_carbon", "scenario_g_conservation_first"]
    scen = pd.DataFrame(
        [{"scenario_id": k, "n_units": 4, "status": "optimal", "carbon_pct_of_max": 60.0,
          "biodiversity_pct_of_max": 88.0, "connectivity_pct_of_max": 81.0, "resilience_pct_of_max": 79.0,
          "habitat_priority_ha_eq": 3.0} for k in keys]
    )
    text = " ".join(scenario_findings(scen, pd.DataFrame()))
    assert "conservation-first default (G" in text and "biodiversity 88.0%" in text
    assert "habitat layer contributes half" in text


def test_regime_display_label_marks_comparison_regimes() -> None:
    from dfi.governance import regime_display_label

    labels = {s.regime_id: regime_display_label(s) for s in DEFAULT_REGIME_SPECS}
    assert labels["1_market_allocation"].endswith("(comparison)")
    assert labels["2_regulated_capitalism"].endswith("(comparison)")
    assert not labels["6_participatory_democratic"].endswith("(comparison)")
