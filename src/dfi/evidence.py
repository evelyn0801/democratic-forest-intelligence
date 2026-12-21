"""Evidence-based findings generated from *this* study area's results.

Interpretation sections must never carry conclusions from a previous run or a
different landscape. The thesis principle is explicit: commitments generate
questions; the data answer them. Each function here reads saved Phase 2-6
outputs and returns plain-language statements with the actual numbers (and,
where available, their uncertainty), so every notebook and the Phase 7
research-ladder synthesis report what the user's own study area shows. Each
statement is phrased conditionally ("under these assumptions") and says so
when the evidence is inconclusive.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _num(x: Any) -> float:
    """Float or NaN: saved results store NaN as JSON ``null``, so never assume a number."""
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def _fmt(x: Any, nd: int = 3) -> str:
    v = _num(x)
    return f"{v:.{nd}f}" if np.isfinite(v) else "n/a"


def ecology_findings(summary: dict[str, Any]) -> list[str]:
    """Findings for Phase 1: interior forest, policy sensitivity, guild agreement, autocorrelation."""
    out: list[str] = []
    forest = _num(summary.get("total_forest_ha"))
    core = _num(summary.get("total_interior_core_ha"))
    if np.isfinite(forest) and forest > 0 and np.isfinite(core):
        out.append(
            f"{forest:,.0f} ha of tree cover, of which {core:,.0f} ha ({100 * core / forest:.0f}%) is "
            "interior forest (>100 m from an edge)."
        )
    if summary.get("n_candidate_units") is not None:
        out.append(
            f"{summary['n_candidate_units']} candidate units ({_fmt(summary.get('total_restorable_ha'), 1)} ha "
            "restorable) after hard exclusion of wetlands, water, built-up land and (by default) protected grasslands."
        )
    pol = pd.DataFrame(summary.get("policy_sensitivity", []))
    if len(pol) > 1 and "restorable_ha" in pol:
        out.append(
            f"Land-use policy toggles move restorable area between {pol['restorable_ha'].min():,.1f} and "
            f"{pol['restorable_ha'].max():,.1f} ha: that choice is a democratic control, not preprocessing."
        )
    corr = summary.get("guild_rank_correlations") or {}
    if corr:
        rhos = {k: _num((v or {}).get("spearman_rho")) for k, v in corr.items()}
        rhos = {k: r for k, r in rhos.items() if np.isfinite(r)}
    if corr and rhos:
        k_min = min(rhos, key=rhos.__getitem__)
        out.append(
            f"Connectivity priorities agree least for {k_min.replace('_vs_', ' vs. ')} "
            f"(Spearman ρ = {_fmt(rhos[k_min])}); lower ρ means the chosen species guild changes which units matter."
        )
    mor = pd.DataFrame(summary.get("morans_i", []))
    if not mor.empty and "morans_i" in mor:
        mor["morans_i"] = pd.to_numeric(mor["morans_i"], errors="coerce")
        mor = mor.dropna(subset=["morans_i"])
    if not mor.empty and "morans_i" in mor:
        if "p_value_positive" in mor:
            sig = mor[pd.to_numeric(mor["p_value_positive"], errors="coerce") < 0.05]["column"].tolist()
            out.append(
                f"Significant positive spatial autocorrelation (permutation p < 0.05): {', '.join(sig) or 'none'} "
                f"(Moran's I range {_fmt(mor['morans_i'].min())}–{_fmt(mor['morans_i'].max())})"
                + ("; spatial block CV is required." if sig else ".")
            )
        else:
            out.append(f"Moran's I ranges {_fmt(mor['morans_i'].min())}–{_fmt(mor['morans_i'].max())}.")
    return out


def ml_findings(classical_bench: dict[str, Any], deep_bench: dict[str, Any] | None = None) -> list[str]:
    """Findings for Phases 2-3: honest skill, leakage inflation, credible gains, calibration."""
    out: list[str] = []
    task = classical_bench.get("primary_task", "the primary task")
    leak = pd.DataFrame(classical_bench.get("leakage_audit", []))
    if not leak.empty and "buffered_spatial_r2" in leak:
        leak["buffered_spatial_r2"] = pd.to_numeric(leak["buffered_spatial_r2"], errors="coerce")
        leak = leak.dropna(subset=["buffered_spatial_r2"])
    if not leak.empty and "buffered_spatial_r2" in leak:
        best = leak.sort_values("buffered_spatial_r2", ascending=False).iloc[0]
        out.append(
            f"For `{task}`, the best classical model under buffered spatial CV is {best['model']} "
            f"(R² = {_fmt(best['buffered_spatial_r2'])}); random K-fold would have reported "
            f"{_fmt(best['random_r2'])}, an apparent gain of {_fmt(best['r2_leakage_inflation'])} "
            "from spatial leakage."
        )
    boot = pd.DataFrame(classical_bench.get("skill_bootstrap", []))
    if not boot.empty:
        others = boot[boot["model"] != boot["reference"]]
        better = others[others["credibly_better"]]["model"].tolist()
        ref = boot["reference"].iloc[0]
        out.append(
            f"Against the {ref} reference, models with a credible skill gain (95% paired "
            f"spatial-block bootstrap interval above zero): {', '.join(better) if better else 'none'}."
        )
    test = classical_bench.get("residual_morans_test") or {}
    p_resid = _num(test.get("p_value_positive"))
    if "p_value_positive" in test and not np.isfinite(p_resid):
        out.append("Residual spatial autocorrelation could not be tested (Moran's I undefined for these residuals).")
    elif "p_value_positive" in test:
        verdict = "significant" if p_resid < 0.05 else "not significant"
        out.append(
            f"Residual spatial autocorrelation is {verdict} (Moran's I = {_fmt(test['morans_i'])}, "
            f"permutation p = {_fmt(test['p_value_positive'], 4)})"
            + ("; unobserved spatial drivers remain." if verdict == "significant" else ".")
        )
    if deep_bench:
        dboot = pd.DataFrame(deep_bench.get("skill_bootstrap_vs_classical", []))
        if not dboot.empty:
            dboot = dboot[dboot["model"] != dboot["reference"]]
        for _, row in dboot.iterrows():
            verdict = (
                "credibly better than"
                if row["credibly_better"]
                else ("credibly worse than" if row.get("credibly_worse") else "not distinguishable from")
            )
            out.append(
                f"{row['model']} is {verdict} {row['reference']} "
                f"(ΔR² = {_fmt(row['delta_r2'])}, 95% CI [{_fmt(row['delta_r2_ci_low'])}, "
                f"{_fmt(row['delta_r2_ci_high'])}])."
            )
        for model, cal in (deep_bench.get("uq_calibration") or {}).items():
            if not np.isfinite(_num((cal or {}).get("raw_mc_dropout_coverage"))):
                continue
            out.append(
                f"{model}: raw MC Dropout covers {_fmt(100 * _num(cal.get('raw_mc_dropout_coverage')), 1)}% "
                f"vs. {_fmt(100 * _num(cal.get('target_coverage')), 0)}% target; spatial conformal "
                f"calibration gives {_fmt(100 * _num(cal.get('conformalized_spatial_coverage')), 1)}%."
            )
    return out


def footprint_findings(audit_df: pd.DataFrame) -> list[str]:
    """Findings for Phase 4: Pareto set, efficiency spread, justified compute, embodied share."""
    out: list[str] = []
    if audit_df is None or audit_df.empty:
        return out
    df = audit_df[audit_df["model"] != "DummyBaseline"].copy()
    pareto = df[df["is_pareto_efficient"].astype(bool)]["model"].tolist()
    dominated = df[~df["is_pareto_efficient"].astype(bool)]["model"].tolist()
    out.append(
        f"Pareto-efficient models (skill vs. energy): {', '.join(pareto) or 'none'}; "
        f"Pareto-dominated: {', '.join(dominated) or 'none'}."
    )
    eie = df[["model", "eie_skill_per_wh"]].copy()
    eie["eie_skill_per_wh"] = pd.to_numeric(eie["eie_skill_per_wh"], errors="coerce").replace([np.inf, -np.inf], np.nan)
    eie = eie.dropna()
    eie = eie[eie["eie_skill_per_wh"] > 0]
    if len(eie) >= 2:
        hi = eie.loc[eie["eie_skill_per_wh"].idxmax()]
        lo = eie.loc[eie["eie_skill_per_wh"].idxmin()]
        out.append(
            f"Ecological information per Wh spans {float(hi['eie_skill_per_wh']) / float(lo['eie_skill_per_wh']):,.0f}× "
            f"between {hi['model']} (most efficient) and {lo['model']} (least efficient)."
        )
    if "extra_compute_justified" in df:
        flag = df["extra_compute_justified"]
        just = df[flag.eq(True)]["model"].tolist()
        unjust = df[flag.eq(False)]["model"].tolist()
        out.append(
            "Extra compute justified by a credible skill gain: "
            f"{', '.join(just) or 'none'}; not justified: {', '.join(unjust) or 'none'}."
        )
    if "embodied_carbon_share" in df and df["embodied_carbon_share"].notna().any():
        out.append(
            f"Embodied hardware carbon is {_fmt(100 * df['embodied_carbon_share'].median(), 0)}% of total "
            "carbon for the median model on this grid."
        )
    return out


_SCENARIO_OBJECTIVES = ("carbon", "biodiversity", "connectivity", "resilience")


def scenario_findings(scenarios_df: pd.DataFrame, jaccard_df: pd.DataFrame) -> list[str]:
    """Findings for Phase 5: spatial conflict among single-objective scenarios, balanced floor."""
    out: list[str] = []
    if scenarios_df is None or scenarios_df.empty:
        return out
    empty: set[str] = set()
    if "n_units" in scenarios_df:
        empty = set(scenarios_df.loc[pd.to_numeric(scenarios_df["n_units"], errors="coerce").fillna(0) <= 0, "scenario_id"])
    anchors = [
        s
        for s in ("scenario_a_carbon", "scenario_b_biodiversity", "scenario_c_connectivity", "scenario_d_resilience")
        if s in jaccard_df.index and s not in empty
    ]
    if len(anchors) >= 2:
        sub = jaccard_df.loc[anchors, anchors].to_numpy(dtype=float)
        off = sub[~np.eye(len(anchors), dtype=bool)]
        out.append(
            f"Single-objective scenarios A–D share between {_fmt(100 * off.min(), 0)}% and "
            f"{_fmt(100 * off.max(), 0)}% of their selected units (Jaccard): "
            + ("they choose substantially different land." if off.max() < 0.5 else "they overlap considerably.")
        )
    if "status" in scenarios_df:
        flagged = scenarios_df[~scenarios_df["status"].astype(str).isin(["optimal"])]
        if len(flagged):
            out.append(
                "Not proven optimal (read with caution): "
                + ", ".join(f"{r.scenario_id} ({r.status})" for r in flagged.itertuples())
                + "."
            )
    sc = scenarios_df.set_index("scenario_id")
    pcts = (
        [_num(sc.loc["scenario_e_balanced"].get(f"{k}_pct_of_max")) for k in _SCENARIO_OBJECTIVES]
        if "scenario_e_balanced" in sc.index and "scenario_e_balanced" not in empty
        else []
    )
    if pcts and all(np.isfinite(pcts)):
        out.append(
            f"The balanced minimax scenario (E) reaches at least {min(pcts):.1f}% of every single-objective "
            f"maximum (carbon {pcts[0]:.1f}%, biodiversity {pcts[1]:.1f}%, connectivity {pcts[2]:.1f}%, "
            f"resilience {pcts[3]:.1f}%)."
        )
    if "scenario_g_conservation_first" in sc.index and "scenario_g_conservation_first" not in empty:
        g = [_num(sc.loc["scenario_g_conservation_first"].get(f"{k}_pct_of_max")) for k in _SCENARIO_OBJECTIVES]
        if all(np.isfinite(g)):
            out.append(
                f"The conservation-first default (G: biodiversity 35%, connectivity 25%, resilience 25%, "
                f"carbon 15%) reaches biodiversity {g[1]:.1f}%, connectivity {g[2]:.1f}%, resilience "
                f"{g[3]:.1f}% and carbon {g[0]:.1f}% of each single-objective maximum; it is the suggested "
                "starting point for deliberation, not a final decision."
            )
    if "habitat_priority_ha_eq" in scenarios_df and pd.to_numeric(
        scenarios_df["habitat_priority_ha_eq"], errors="coerce"
    ).fillna(0).gt(0).any():
        out.append(
            "A supplied habitat layer contributes half of the biodiversity objective in every scenario; "
            "compare habitat_priority_ha_eq across scenarios to see how much known habitat each one restores."
        )
    if "scenario_f_community" in sc.index:
        out.append("Scenario F reflects the community-supplied priority layer; compare its map with A–E directly.")
    return out


_REGIME_CRITERIA: dict[str, tuple[str, bool, str]] = {
    "min_ecological_pct": ("min_ecological_pct", True, "highest balanced ecological floor"),
    "carbon_pct_of_max": ("carbon_pct_of_max", True, "most carbon"),
    "connectivity_pct_of_max": ("connectivity_pct_of_max", True, "most connectivity"),
    "spatial_gini_share": ("spatial_gini_share", False, "most even spatial distribution (lowest Gini)"),
    "locally_retained_income": ("locally_retained_income", True, "most locally retained wages"),
    "public_cost": ("public_cost", False, "lowest public cost"),
}


def governance_findings(
    comparison_df: pd.DataFrame,
    sweep_df: pd.DataFrame | None = None,
    jaccard_df: pd.DataFrame | None = None,
) -> list[str]:
    """Findings for Phase 6: which hypothesis leads which criterion, market viability, map overlap."""
    out: list[str] = []
    if comparison_df is None or comparison_df.empty:
        return out
    idle_ids: set[str] = set()
    if {"n_units_selected", "regime_id"} <= set(comparison_df.columns):
        sel = pd.to_numeric(comparison_df["n_units_selected"], errors="coerce").fillna(0)
        idle_ids = set(comparison_df.loc[sel <= 0, "regime_id"].astype(str))
    df = comparison_df.set_index("short_label")
    if "n_units_selected" in df:
        idle = df[pd.to_numeric(df["n_units_selected"], errors="coerce").fillna(0) <= 0]
        if len(idle):
            out.append(
                f"Restores no land under these assumptions: {', '.join(map(str, idle.index))} "
                "(excluded from the comparisons below, where zero cost and zero inequality would be misleading)."
            )
        df = df.drop(index=idle.index)
    comparison_names: set[str] = set()
    if "analytical_role" in df:
        comparison_names = {str(k) for k, v in df["analytical_role"].items() if str(v) == "comparison"}
        if comparison_names:
            out.append(
                f"{', '.join(sorted(comparison_names))}: profit-driven comparison regimes, reported for "
                "contrast rather than as recommendations; they are marked \"(comparison)\" below."
            )
    leaders: dict[str, list[str]] = {}
    for col, higher, label in _REGIME_CRITERIA.values():
        if col not in df:
            continue
        vals = pd.to_numeric(df[col], errors="coerce")
        if vals.notna().sum() == 0:
            continue
        winner = vals.idxmax() if higher else vals.idxmin()
        leaders.setdefault(str(winner), []).append(label)
        tag = " (comparison)" if str(winner) in comparison_names else ""
        out.append(f"{label[0].upper()}{label[1:]}: {winner}{tag} ({_fmt(vals[winner], 3 if 'gini' in col else 1)}).")
    if len(leaders) > 1:
        out.append("No single regime leads every criterion under these assumptions.")
    elif len(leaders) == 1:
        out.append(f"Under these assumptions, {next(iter(leaders))} leads every reported criterion; test this with the sensitivity sweep before generalizing.")
    if sweep_df is not None and not sweep_df.empty and "carbon_price_per_tco2e" in sweep_df:
        mk = sweep_df[sweep_df["short_label"] == "Market"]
        for rate, grp in mk.groupby("discount_rate"):
            viable = grp[grp["n_units_selected"] > 0]["carbon_price_per_tco2e"]
            conn = grp["connectivity_pct_of_max"]
            out.append(
                f"Market allocation at r = {float(rate):.1%}: "
                + (f"first restores land at ${viable.min():.0f}/tCO₂e" if len(viable) else "never restores land in the tested price range")
                + f"; connectivity ranges {conn.min():.1f}–{conn.max():.1f}% of maximum across tested prices."
            )
    if jaccard_df is not None and not jaccard_df.empty:
        keep = [k for k in jaccard_df.index if str(k) not in idle_ids]
        m = jaccard_df.loc[keep, keep].to_numpy(dtype=float)
        off = m[~np.eye(len(m), dtype=bool)]
        if len(off):
            out.append(
                f"Regime footprints share {_fmt(100 * off.min(), 0)}–{_fmt(100 * off.max(), 0)}% of units "
                "(Jaccard): who governs changes which hectares are restored by that much."
            )
    return out


def _read_json(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def research_ladder_findings(study_dir: str | Path) -> dict[str, list[str]]:
    """Assemble the six research-ladder questions' evidence from a study area's saved outputs."""
    sdir = Path(study_dir)
    ladder: dict[str, list[str]] = {}
    cb = _read_json(sdir / "ml_classical_benchmark.json")
    db = _read_json(sdir / "ml_deep_benchmark.json")
    if cb:
        ladder["1. Can AI understand forests?"] = ml_findings(cb, db)
    eco = _read_json(sdir / "ecology_baseline_summary.json")
    if eco:
        ladder["2. Can AI identify restoration opportunities?"] = ecology_findings(eco)
    audit = _read_json(sdir / "sustainable_ai_audit.json")
    if audit and audit.get("model_cost_tags"):
        tags = pd.DataFrame.from_dict(audit["model_cost_tags"], orient="index").reset_index(names="model")
        unc = pd.DataFrame(audit.get("skill_uncertainty", []))
        if not unc.empty and "extra_compute_justified" in unc:
            tags = tags.merge(unc[["model", "extra_compute_justified"]], on="model", how="left")
        ladder["3. What does the AI itself cost environmentally?"] = footprint_findings(tags)
    opt = _read_json(sdir / "restoration_optimizer_summary.json")
    if opt:
        ladder["4. Can restoration be optimized under constraints?"] = scenario_findings(
            pd.DataFrame(opt.get("scenarios_a_to_e", [])), pd.DataFrame(opt.get("jaccard_overlap", {}))
        )
    gov = _read_json(sdir / "governance_simulation_summary.json")
    if gov:
        sweep_path = sdir / "governance_sensitivity_sweep.csv"
        ladder["5. Who decides what 'optimal' means?"] = governance_findings(
            pd.DataFrame(gov.get("regimes", [])),
            pd.read_csv(sweep_path) if sweep_path.exists() else None,
            pd.DataFrame(gov.get("jaccard_overlap", {})),
        )
    evals = sdir / "participatory_evaluations.jsonl"
    n_eval = sum(1 for line in evals.read_text(encoding="utf-8").splitlines() if line.strip()) if evals.exists() else 0
    ladder["6. Can AI support democratic decisions without replacing them?"] = [
        f"{n_eval} participatory evaluation response(s) recorded for this study area"
        + ("; see the Participatory Evaluation summary." if n_eval else "; this question requires participatory testing (with ethics approval) to answer.")
    ]
    return ladder


def render_findings_markdown(title: str, findings: list[str] | dict[str, list[str]]) -> str:
    """Render findings as Markdown (for ``IPython.display.Markdown`` or reports)."""
    lines = [f"### {title}", "", "_Generated from this study area's saved results — not pre-written._", ""]
    if isinstance(findings, dict):
        for question, items in findings.items():
            lines.append(f"**{question}**")
            lines.extend(f"- {s}" for s in (items or ["No results saved yet for this phase."]))
            lines.append("")
    else:
        lines.extend(f"- {s}" for s in (findings or ["No results available yet."]))
    return "\n".join(lines)
