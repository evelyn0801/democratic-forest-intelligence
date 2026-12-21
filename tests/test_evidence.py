"""Tests for data-driven findings: interpretations must come from this study area's results."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from dfi.evidence import (
    ecology_findings,
    footprint_findings,
    governance_findings,
    ml_findings,
    render_findings_markdown,
    research_ladder_findings,
    scenario_findings,
)
from dfi.utils import write_json


def _classical_bench() -> dict:
    return {
        "primary_task": "agb_mg_per_ha",
        "leakage_audit": [
            {"model": "RidgeLinear", "random_r2": 0.71, "buffered_spatial_r2": 0.52, "r2_leakage_inflation": 0.19},
            {"model": "LightGBM", "random_r2": 0.80, "buffered_spatial_r2": 0.58, "r2_leakage_inflation": 0.22},
        ],
        "skill_bootstrap": [
            {"model": "RidgeLinear", "reference": "RidgeLinear", "credibly_better": False},
            {"model": "LightGBM", "reference": "RidgeLinear", "credibly_better": True},
            {"model": "RandomForest", "reference": "RidgeLinear", "credibly_better": False},
        ],
        "residual_morans_test": {"morans_i": 0.21, "p_value_positive": 0.005},
    }


def test_ml_findings_report_actual_numbers_and_inconclusive_cases() -> None:
    deep = {
        "skill_bootstrap_vs_classical": [
            {"model": "PyTorchPatchCNN", "reference": "LightGBM", "delta_r2": -0.01, "delta_r2_ci_low": -0.04,
             "delta_r2_ci_high": 0.02, "credibly_better": False, "credibly_worse": False},
        ],
        "uq_calibration": {"PyTorchMLP": {"target_coverage": 0.9, "raw_mc_dropout_coverage": 0.61,
                                          "conformalized_spatial_coverage": 0.89}},
    }
    text = " ".join(ml_findings(_classical_bench(), deep))
    assert "LightGBM (R² = 0.580)" in text
    assert "0.220 from spatial leakage" in text
    assert "credible skill gain" in text and "LightGBM" in text and "RandomForest" not in text.split("gain")[1].split(".")[0]
    assert "significant (Moran" in text
    assert "not distinguishable from LightGBM" in text
    assert "61.0%" in text and "89.0%" in text


def test_ml_findings_say_none_when_no_credible_gain() -> None:
    bench = _classical_bench()
    for row in bench["skill_bootstrap"]:
        row["credibly_better"] = False
    bench["residual_morans_test"] = {"morans_i": 0.01, "p_value_positive": 0.4}
    text = " ".join(ml_findings(bench))
    assert "(95% paired spatial-block bootstrap interval above zero): none" in text
    assert "not significant" in text


def test_footprint_findings_use_pareto_and_justification_flags() -> None:
    df = pd.DataFrame(
        {
            "model": ["DummyBaseline", "RidgeLinear", "LightGBM", "PyTorchPatchCNN"],
            "is_pareto_efficient": [True, True, True, False],
            "eie_skill_per_wh": [0.0, 400.0, 100.0, 0.1],
            "extra_compute_justified": [None, None, True, False],
            "embodied_carbon_share": [0.5, 0.6, 0.7, 0.4],
        }
    )
    text = " ".join(footprint_findings(df))
    assert "Pareto-efficient models (skill vs. energy): RidgeLinear, LightGBM" in text
    assert "Pareto-dominated: PyTorchPatchCNN" in text
    assert "4,000×" in text
    assert "justified by a credible skill gain: LightGBM; not justified: PyTorchPatchCNN" in text


def test_scenario_findings_report_overlap_range_and_balanced_floor() -> None:
    keys = ["scenario_a_carbon", "scenario_b_biodiversity", "scenario_c_connectivity", "scenario_d_resilience", "scenario_e_balanced"]
    mat = np.full((5, 5), 0.2)
    np.fill_diagonal(mat, 1.0)
    jac = pd.DataFrame(mat, index=keys, columns=keys)
    jac.loc["scenario_a_carbon", "scenario_b_biodiversity"] = jac.loc["scenario_b_biodiversity", "scenario_a_carbon"] = 0.05
    scen = pd.DataFrame(
        [{"scenario_id": k, "carbon_pct_of_max": 80.0, "biodiversity_pct_of_max": 77.5,
          "connectivity_pct_of_max": 90.0, "resilience_pct_of_max": 85.0} for k in keys]
    )
    text = " ".join(scenario_findings(scen, jac))
    assert "between 5% and 20%" in text and "substantially different" in text
    assert "at least 77.5%" in text


def test_governance_findings_identify_leaders_and_market_viability() -> None:
    comp = pd.DataFrame(
        {
            "short_label": ["Market", "Commons", "Participatory Plan"],
            "min_ecological_pct": [40.0, 70.0, 75.0],
            "carbon_pct_of_max": [90.0, 60.0, 70.0],
            "connectivity_pct_of_max": [20.0, 80.0, 75.0],
            "spatial_gini_share": [0.6, 0.2, 0.3],
            "locally_retained_income": [1.0, 5.0, 4.0],
            "public_cost": [0.0, 10.0, 20.0],
        }
    )
    sweep = pd.DataFrame(
        {
            "short_label": ["Market"] * 3,
            "discount_rate": [0.08] * 3,
            "carbon_price_per_tco2e": [25.0, 80.0, 180.0],
            "n_units_selected": [0, 4, 9],
            "connectivity_pct_of_max": [0.0, 12.0, 21.0],
        }
    )
    text = " ".join(governance_findings(comp, sweep, None))
    assert "Highest balanced ecological floor: Participatory Plan" in text
    assert "Most carbon: Market" in text
    assert "lowest Gini): Commons" in text
    assert "No single regime leads every criterion" in text
    assert "first restores land at $80/tCO₂e" in text


def test_research_ladder_reads_saved_outputs_and_flags_missing_evaluations(tmp_path: Path) -> None:
    write_json(tmp_path / "ml_classical_benchmark.json", _classical_bench())
    write_json(tmp_path / "ecology_baseline_summary.json", {"n_candidate_units": 12, "total_restorable_ha": 34.5})
    ladder = research_ladder_findings(tmp_path)
    assert any("LightGBM" in s for s in ladder["1. Can AI understand forests?"])
    assert any("12 candidate units" in s for s in ladder["2. Can AI identify restoration opportunities?"])
    assert "requires participatory testing" in ladder["6. Can AI support democratic decisions without replacing them?"][0]
    md = render_findings_markdown("Research ladder", ladder)
    assert md.startswith("### Research ladder") and "not pre-written" in md


def test_ecology_findings_summarize_interior_policy_guilds_and_autocorrelation() -> None:
    summary = {
        "total_forest_ha": 1000.0,
        "total_interior_core_ha": 250.0,
        "n_candidate_units": 40,
        "total_restorable_ha": 120.0,
        "policy_sensitivity": [{"restorable_ha": 120.0}, {"restorable_ha": 310.5}],
        "guild_rank_correlations": {
            "amphibian_300m_vs_bird_1000m": {"spearman_rho": 0.8},
            "amphibian_300m_vs_mammal_3000m": {"spearman_rho": 0.35},
        },
        "morans_i": [
            {"column": "forest_frac", "morans_i": 0.7, "p_value_positive": 0.005},
            {"column": "dnbr_mean", "morans_i": 0.02, "p_value_positive": 0.31},
        ],
    }
    text = " ".join(ecology_findings(summary))
    assert "(25%) is interior forest" in text
    assert "between 120.0 and 310.5 ha" in text
    assert "amphibian_300m vs. mammal_3000m" in text
    assert "p < 0.05): forest_frac (" in text and "spatial block CV is required" in text


def test_governance_findings_exclude_regimes_that_restore_nothing() -> None:
    comp = pd.DataFrame(
        {
            "short_label": ["Market", "Commons"],
            "n_units_selected": [0, 12],
            "spatial_gini_share": [0.0, 0.3],
            "public_cost": [0.0, 50.0],
            "carbon_pct_of_max": [0.0, 60.0],
        }
    )
    text = " ".join(governance_findings(comp))
    assert "Restores no land under these assumptions: Market" in text
    assert "lowest Gini): Commons" in text and "Lowest public cost: Commons" in text


def test_scenario_findings_flag_non_optimal_solves() -> None:
    scen = pd.DataFrame(
        [{"scenario_id": "scenario_e_balanced", "status": "time_limit_feasible", "carbon_pct_of_max": 70.0,
          "biodiversity_pct_of_max": 70.0, "connectivity_pct_of_max": 70.0, "resilience_pct_of_max": 70.0}]
    )
    text = " ".join(scenario_findings(scen, pd.DataFrame()))
    assert "Not proven optimal" in text and "time_limit_feasible" in text


def test_overlap_statements_ignore_empty_footprints() -> None:
    comp = pd.DataFrame(
        {
            "regime_id": ["market", "commons", "public"],
            "short_label": ["Market", "Commons", "Public Infra"],
            "n_units_selected": [0, 10, 12],
            "carbon_pct_of_max": [0.0, 60.0, 70.0],
        }
    )
    jac = pd.DataFrame(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.4], [0.0, 0.4, 1.0]],
        index=["market", "commons", "public"],
        columns=["market", "commons", "public"],
    )
    text = " ".join(governance_findings(comp, None, jac))
    assert "share 40–40% of units" in text

    keys = ["scenario_a_carbon", "scenario_b_biodiversity", "scenario_c_connectivity"]
    sjac = pd.DataFrame([[1.0, 0.0, 0.0], [0.0, 1.0, 0.3], [0.0, 0.3, 1.0]], index=keys, columns=keys)
    scen = pd.DataFrame({"scenario_id": keys, "n_units": [0, 5, 6], "status": ["optimal"] * 3})
    stext = " ".join(scenario_findings(scen, sjac))
    assert "between 30% and 30%" in stext


def test_findings_survive_null_results_from_json(tmp_path: Path) -> None:
    """NaN is saved as JSON null: findings must say 'not testable', never crash or invent a winner."""
    nan = float("nan")
    write_json(
        tmp_path / "ml_classical_benchmark.json",
        {
            "primary_task": "agb",
            "leakage_audit": [{"model": "RidgeLinear", "random_r2": nan, "buffered_spatial_r2": nan}],
            "residual_morans_test": {"morans_i": nan, "p_value_positive": nan},
        },
    )
    write_json(
        tmp_path / "ml_deep_benchmark.json",
        {"uq_calibration": {"PyTorchMLP": {"target_coverage": 0.9, "raw_mc_dropout_coverage": nan}}},
    )
    write_json(
        tmp_path / "ecology_baseline_summary.json",
        {"total_forest_ha": 10.0, "total_interior_core_ha": None, "morans_i": [{"column": "x", "morans_i": nan}],
         "guild_rank_correlations": {"a_vs_b": {"spearman_rho": nan}}},
    )
    ladder = research_ladder_findings(tmp_path)
    text = " ".join(ladder["1. Can AI understand forests?"])
    assert "could not be tested" in text and "best classical model" not in text
    assert not any("Moran" in s or "agree least" in s for s in ladder["2. Can AI identify restoration opportunities?"])


def test_market_viability_reported_even_when_no_regime_restores_land() -> None:
    comp = pd.DataFrame({"regime_id": ["market"], "short_label": ["Market"], "n_units_selected": [0]})
    sweep = pd.DataFrame(
        {"short_label": ["Market", "Market"], "discount_rate": [0.08, 0.08],
         "carbon_price_per_tco2e": [25.0, 180.0], "n_units_selected": [0, 0], "connectivity_pct_of_max": [0.0, 0.0]}
    )
    text = " ".join(governance_findings(comp, sweep, None))
    assert "Restores no land under these assumptions: Market" in text
    assert "never restores land in the tested price range" in text
