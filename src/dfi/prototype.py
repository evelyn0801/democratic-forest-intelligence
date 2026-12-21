"""Democratic Forest Futures Interactive Prototype Engine (Layer 6 / Artifact 4).

Integrates all six operational layers into a single, UI-agnostic Python engine
powering BOTH public Google Colab Notebook 07 (``ipywidgets`` + ``plotly`` +
``folium``) and the standalone Streamlit web prototype (``app.py``):

- Layer 1: Ecological Data & Universal StudyAreaConfig
- Layer 2: ML Predictions (90% CQR intervals) & Live Sub-Second HiGHS MILP
- Layer 3: AI Resource Accounting (live SessionComputeLedger cost tags)
- Layer 4: Socioeconomic Analysis (cost, public/private split, living wages, Gini)
- Layer 5: Competing Governance Regimes & Non-Reductive Sovereignty / OCAP(R)/CARE
- Layer 6: Closed Feedback Loop, Deliberation Sessions & Explicit Assumptions Ledger

Core Framing Principle:
    AI is an ecological instrument, not an autonomous authority. Never declare
    "the optimal forest." Always present outputs as:
    "Under these assumptions, this strategy produces these predicted outcomes."
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import folium
import geopandas as gpd
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.optimize import Bounds, LinearConstraint, milp

from dfi.config import COMPUTE_REGIONS, StudyAreaConfig
from dfi.footprint import extract_layer3_cost_tag
from dfi.governance import (
    DEFAULT_REGIME_SPECS,
    GovernanceParams,
    RegimeResult,
    RegimeSpec,
    _compute_regime_unit_economics,
    _evaluate_regime_solution,
    _solve_milp_binary,
    apply_sovereignty_consent_mask,
    compute_unconstrained_ecological_maxima,
    enrich_candidates_socioeconomic,
    evaluate_ocap_care_readiness,
    solve_governance_regime,
)
from dfi.optimize import (
    COMMUNITY_OBJECTIVE_COL,
    CONSERVATION_FIRST_WEIGHTS,
    FEEDBACK_SCHEMA,
    OBJECTIVE_COLS,
    RESOURCE_COLUMNS,
    ResourceConstraints,
    append_extra_cap_rows,
)
from dfi.utils import milp_solution_status, to_jsonable, write_json

REGIME_BY_ID: dict[str, RegimeSpec] = {s.regime_id: s for s in DEFAULT_REGIME_SPECS}

#: File written into ``data/processed/<study_id>/`` to close the feedback loop (read by Notebook 05)
FEEDBACK_FILENAME = "stakeholder_feedback.json"


@dataclass
class StudyDataBundle:
    """All cached Layers 1-5 artifacts required to run Layer 6 deliberation."""

    study_dir: Path
    cfg: StudyAreaConfig
    candidates: gpd.GeoDataFrame
    scenarios_df: pd.DataFrame
    pareto_4d_df: pd.DataFrame
    governance_df: pd.DataFrame
    ocap_care_df: pd.DataFrame
    layer3_summary: dict[str, Any]
    eco_maxima: dict[str, float]


@dataclass(frozen=True)
class StakeholderPreferences:
    """Interactive stakeholder deliberation parameters feeding the closed loop."""

    proposal_name: str = "Community Balanced Proposal"
    regime_id: str = "6_participatory_democratic"
    optimization_strategy: str = "weighted_preferences"  # weighted_preferences | minimax_balanced | regime_default
    # Ecology-led defaults (CONSERVATION_FIRST_WEIGHTS): change them in deliberation
    w_carbon: float = CONSERVATION_FIRST_WEIGHTS["carbon"]
    w_biodiversity: float = CONSERVATION_FIRST_WEIGHTS["biodiversity"]
    w_connectivity: float = CONSERVATION_FIRST_WEIGHTS["connectivity"]
    w_resilience: float = CONSERVATION_FIRST_WEIGHTS["resilience"]
    max_budget: float = 1_000_000.0
    max_area_ha: float = 300.0
    max_labor_days: float = 4_500.0
    carbon_price_per_tco2e: float = 80.0
    min_canopy_deficit_share: float = 0.25
    max_zone_area_share: float = 0.22
    use_cqr_conservative_carbon: bool = False
    apply_fpic_sovereignty_mask: bool = False
    exclude_grassland_dominant_units: bool = False
    compute_region: str | None = None
    #: Weight on community-defined priorities (only used when a community layer is attached)
    w_community: float = 0.0
    #: Extra finite resource caps, e.g. ``{"water_m3": 2500.0, "seedlings": 400_000}``
    extra_caps: dict[str, float] = field(default_factory=dict)

    def normalized_weights(self) -> dict[str, float]:
        raw = {
            "carbon": max(0.0, float(self.w_carbon)),
            "biodiversity": max(0.0, float(self.w_biodiversity)),
            "connectivity": max(0.0, float(self.w_connectivity)),
            "resilience": max(0.0, float(self.w_resilience)),
        }
        if float(self.w_community) > 0:
            raw["community"] = float(self.w_community)
        total = sum(raw.values())
        if total <= 1e-12:
            return dict(CONSERVATION_FIRST_WEIGHTS)
        return {k: v / total for k, v in raw.items()}


@dataclass
class SessionComputeLedger:
    """Layer 3 live computational cost tag for interactive deliberation sessions."""

    compute_region: str = "CA-ON"
    assumed_cpu_watts: float = 45.0
    upstream_model_name: str = "LightGBM"
    upstream_train_energy_wh: float = 0.036
    upstream_cnn_energy_wh: float = 2.75
    upstream_cost_source: str = "documented_fallback_defaults"
    n_reoptimizations: int = 0
    total_solve_sec: float = 0.0
    cumulative_energy_wh: float = 0.0
    cumulative_water_ml: float = 0.0
    cumulative_carbon_mg: float = 0.0
    history: list[dict[str, Any]] = field(default_factory=list)

    def record_solve(
        self,
        solve_sec: float,
        proposal_name: str,
        compute_region: str | None = None,
    ) -> dict[str, Any]:
        region = compute_region if compute_region in COMPUTE_REGIONS else self.compute_region
        prof = COMPUTE_REGIONS[region]
        pue = float(prof["pue"])
        # Energy (Wh) = W * (sec / 3600) * PUE
        energy_wh = self.assumed_cpu_watts * (max(float(solve_sec), 0.001) / 3600.0) * pue
        # 1 Wh * (L / kWh) = 1 mL H2O; 1 Wh * (gCO2e / kWh) = 1 mg CO2e
        water_ml = energy_wh * float(prof["wue_l_per_kwh"])
        carbon_mg = energy_wh * float(prof["carbon_intensity_g_per_kwh"])

        self.n_reoptimizations += 1
        self.total_solve_sec += float(solve_sec)
        self.cumulative_energy_wh += energy_wh
        self.cumulative_water_ml += water_ml
        self.cumulative_carbon_mg += carbon_mg

        entry = {
            "step": self.n_reoptimizations,
            "proposal_name": proposal_name,
            "compute_region": region,
            "solve_sec": round(float(solve_sec), 4),
            "solve_energy_wh": round(energy_wh, 5),
            "solve_water_ml": round(water_ml, 5),
            "solve_carbon_mg": round(carbon_mg, 4),
            "cumulative_energy_wh": round(self.cumulative_energy_wh, 5),
            "cumulative_water_ml": round(self.cumulative_water_ml, 5),
            "cumulative_carbon_mg": round(self.cumulative_carbon_mg, 4),
            "upstream_model": self.upstream_model_name,
            "equivalent_cnn_passes": round(
                self.cumulative_energy_wh / max(self.upstream_cnn_energy_wh, 1e-6), 4
            ),
        }
        self.history.append(entry)
        return entry


@dataclass
class DeliberationProposal:
    """Output of one closed-loop stakeholder re-optimization pass."""

    prefs: StakeholderPreferences
    regime_spec: RegimeSpec
    result: RegimeResult
    selected_mask_full: np.ndarray
    fpic_excluded_mask_full: np.ndarray
    grassland_excluded_mask_full: np.ndarray
    n_eligible_after_filters: int
    n_fpic_excluded: int
    n_grassland_excluded: int
    fpic_meta: dict[str, Any]
    jaccard_vs_regimes: dict[str, float]
    assumptions_statement: str
    compute_tag: dict[str, Any]


def load_feedback_constraints(study_dir: str | Path) -> dict[str, Any] | None:
    """Load ``stakeholder_feedback.json`` from a study folder (``None`` if absent)."""
    path = Path(study_dir) / FEEDBACK_FILENAME
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def discover_processed_studies(processed_root: str | Path) -> list[str]:
    """List all study-area IDs under ``data/processed/`` with cached candidates."""
    root = Path(processed_root)
    if not root.exists():
        return []
    found = []
    for sub in sorted(root.iterdir()):
        if not sub.is_dir():
            continue
        has_cfg = (sub / "study_area_config.yaml").exists()
        has_cands = (sub / "governance_allocations.parquet").exists() or (
            sub / "optimization_candidates.parquet"
        ).exists()
        if has_cfg and has_cands:
            found.append(sub.name)
    return found


def load_study_bundle(study_dir: str | Path) -> StudyDataBundle:
    """Load all Layers 1-5 artifacts for one study area into a unified bundle."""
    sdir = Path(study_dir)
    cfg = StudyAreaConfig.from_yaml(sdir / "study_area_config.yaml")

    gov_geo = sdir / "governance_allocations.parquet"
    opt_geo = sdir / "optimization_candidates.parquet"
    units_geo = sdir / "planning_units.parquet"

    if gov_geo.exists():
        cands = gpd.read_parquet(gov_geo)
    elif opt_geo.exists():
        cands_raw = gpd.read_parquet(opt_geo)
        units = gpd.read_parquet(units_geo) if units_geo.exists() else None
        cands = enrich_candidates_socioeconomic(cands_raw, units)
    else:
        raise FileNotFoundError(
            f"No optimization/governance candidate Parquet found in {sdir}. "
            "Run Notebooks 05 and 06 first."
        )

    scenarios_df = (
        pd.read_csv(sdir / "scenarios_a_to_e.csv")
        if (sdir / "scenarios_a_to_e.csv").exists()
        else pd.DataFrame()
    )
    pareto_4d_df = (
        pd.read_csv(sdir / "pareto_4d_nsga2.csv")
        if (sdir / "pareto_4d_nsga2.csv").exists()
        else pd.DataFrame()
    )
    governance_df = (
        pd.read_csv(sdir / "governance_regime_comparison.csv")
        if (sdir / "governance_regime_comparison.csv").exists()
        else pd.DataFrame()
    )
    ocap_path = sdir / "governance_ocap_care_audit.csv"
    if ocap_path.exists():
        ocap_care_df = pd.read_csv(ocap_path)
    else:
        has_mask = bool(cfg.sovereignty_mask_geojson and Path(cfg.sovereignty_mask_geojson).exists())
        ocap_care_df = evaluate_ocap_care_readiness(cfg, has_nation_sovereignty_mask=has_mask)

    l3_path = sdir / "sustainable_ai_audit.json"
    layer3_summary = json.loads(l3_path.read_text(encoding="utf-8")) if l3_path.exists() else {}

    gov_sum_path = sdir / "governance_simulation_summary.json"
    if gov_sum_path.exists():
        gov_sum = json.loads(gov_sum_path.read_text(encoding="utf-8"))
        eco_maxima = {
            k: float(v) for k, v in gov_sum.get("ecological_reference_maxima", {}).items()
        }
    else:
        eco_maxima = {}
    if len(eco_maxima) < 4:
        eco_maxima = compute_unconstrained_ecological_maxima(cands, ResourceConstraints())

    return StudyDataBundle(
        study_dir=sdir,
        cfg=cfg,
        candidates=cands,
        scenarios_df=scenarios_df,
        pareto_4d_df=pareto_4d_df,
        governance_df=governance_df,
        ocap_care_df=ocap_care_df,
        layer3_summary=layer3_summary,
        eco_maxima=eco_maxima,
    )


def landscape_resource_ranges(
    bundle: StudyDataBundle,
    default_area_share: float = 0.25,
) -> dict[str, dict[str, float]]:
    """Landscape-scaled default caps and slider ranges for any study area.

    Defaults reuse the caps Phase 5 saved for this study area when available,
    otherwise :meth:`ResourceConstraints.scaled_to_landscape`. Slider ranges
    run from ~2% to 100% of the eligible restorable area (and the matching
    budget/labor), so the interface is meaningful whether the landscape has
    80 ha or 80,000 ha of restoration candidates.

    Returns ``{"defaults": {...}, "ranges": {key: {"min", "max", "step"}},
    "extra_caps": {...}, "landscape_totals": {...}, "has_community_layer": bool}``.
    ``extra_caps`` carries any water / planting-stock limits Phase 5 used, and
    ``landscape_totals`` the total water and seedlings needed to restore every
    candidate (upper bounds for interface inputs).
    """
    cands = bundle.candidates
    full = ResourceConstraints.scaled_to_landscape(cands, area_share=1.0)
    auto = ResourceConstraints.scaled_to_landscape(cands, area_share=default_area_share)
    saved: dict[str, Any] = {}
    opt_summary = bundle.study_dir / "restoration_optimizer_summary.json"
    if opt_summary.exists():
        try:
            saved = json.loads(opt_summary.read_text(encoding="utf-8")).get("constraints", {}) or {}
        except (json.JSONDecodeError, OSError):
            saved = {}

    out_defaults: dict[str, float] = {}
    out_ranges: dict[str, dict[str, float]] = {}
    for key in ("max_budget", "max_area_ha", "max_labor_days"):
        upper = float(getattr(full, key))
        default = float(saved.get(key, getattr(auto, key)))
        step = float(10 ** max(0, int(np.floor(np.log10(max(upper, 1.0)))) - 2))
        lo = max(step, round(0.02 * upper / step) * step)
        hi = max(upper, default)
        out_defaults[key] = float(np.clip(default, lo, hi))
        out_ranges[key] = {"min": lo, "max": hi, "step": step}
    totals = {
        name: float(pd.to_numeric(cands[col], errors="coerce").fillna(0.0).sum())
        for name, col in RESOURCE_COLUMNS.items()
        if col in cands.columns
    }
    return {
        "defaults": out_defaults,
        "ranges": out_ranges,
        "extra_caps": {str(k): float(v) for k, v in (saved.get("extra_caps") or {}).items()},
        "landscape_totals": totals,
        "has_community_layer": COMMUNITY_OBJECTIVE_COL in cands.columns,
    }


def create_session_ledger(bundle: StudyDataBundle) -> SessionComputeLedger:
    """Initialize a Layer 3 SessionComputeLedger anchored to Phase 4 audit metrics."""
    tag = extract_layer3_cost_tag(bundle.layer3_summary)
    return SessionComputeLedger(
        compute_region=bundle.cfg.compute_region,
        upstream_model_name=tag["model"],
        upstream_train_energy_wh=float(tag["energy_wh"]),
        upstream_cnn_energy_wh=float(tag["max_model_energy_wh"]),
        upstream_cost_source=str(tag["source"]),
    )


def build_assumptions_statement(
    bundle: StudyDataBundle,
    prefs: StakeholderPreferences,
    spec: RegimeSpec,
    result: RegimeResult,
    n_fpic_excluded: int,
    n_grassland_excluded: int,
    fpic_meta: dict[str, Any],
) -> str:
    """Render the mandatory explicit assumptions statement (never 'the optimal forest')."""
    w = prefs.normalized_weights()
    carbon_mode = (
        "90% CQR conservative lower carbon bound (risk-averse)"
        if prefs.use_cqr_conservative_carbon
        else "LightGBM 90% CQR median carbon prediction"
    )
    strat_desc = {
        "weighted_preferences": (
            f"stakeholder-weighted priorities (Carbon {w['carbon']:.0%}, "
            f"Biodiversity {w['biodiversity']:.0%}, Connectivity {w['connectivity']:.0%}, "
            f"Resilience {w['resilience']:.0%}"
            + (f", Community-defined {w['community']:.0%}" if "community" in w else "")
            + ")"
        ),
        "minimax_balanced": "exact Augmented Minimax Chebyshev parity across all 4 ecological objectives",
        "regime_default": f"canonical institutional objective of {spec.label}",
    }.get(prefs.optimization_strategy, prefs.optimization_strategy)

    fpic_clause = (
        f"upstream FPIC boundary excluding {n_fpic_excluded} units "
        f"({'illustrative sensitivity test' if fpic_meta.get('is_illustrative_boundary') else 'Nation-supplied GeoJSON'})"
        if prefs.apply_fpic_sovereignty_mask
        else "no upstream FPIC exclusion polygon active (territorial context & OCAP(R)/CARE audit remain binding prerequisites)"
    )
    grass_clause = (
        f"; strict grassland precaution excluding {n_grassland_excluded} grassland-dominant units"
        if prefs.exclude_grassland_dominant_units
        else ""
    )

    if prefs.optimization_strategy in {"weighted_preferences", "minimax_balanced"}:
        equity_clause = (
            f"canopy-deficit equity floor >= {prefs.min_canopy_deficit_share:.0%}, "
            f"spatial zone cap <= {prefs.max_zone_area_share:.0%}"
        )
    elif spec.enforceable_equity_guardrail:
        equity_clause = (
            f"institutional equity guardrails (spatial zone cap <= {prefs.max_zone_area_share:.0%}"
            + (
                f", canopy-deficit floor >= {prefs.min_canopy_deficit_share:.0%}"
                if spec.regime_id == "6_participatory_democratic"
                else ""
            )
            + ")"
        )
    else:
        equity_clause = f"no binding canopy-equity or spatial dispersion floor (per {spec.short_label} rules)"

    return (
        f"Under these explicit assumptions — landscape '{bundle.cfg.name}', governance institution "
        f"'{spec.label}' (discount rate {spec.discount_rate:.1%}, daily wage ${spec.daily_wage:.0f}, "
        f"{spec.public_funding_share:.0%} public financing, {spec.local_retention_share:.0%} local wage retention), "
        f"resource caps (Budget <= ${prefs.max_budget:,.0f}, Area <= {prefs.max_area_ha:,.0f} ha, "
        f"Labor <= {prefs.max_labor_days:,.0f} days"
        + "".join(f", {k} <= {v:,.0f}" for k, v in prefs.extra_caps.items())
        + f"), carbon price ${prefs.carbon_price_per_tco2e:.0f}/tCO2e, "
        f"{strat_desc}, {carbon_mode}, {equity_clause}, {fpic_clause}{grass_clause} — "
        f"this strategy produces {result.n_units_selected} selected restoration units ({result.total_area_ha:.1f} ha), "
        f"predicted 30-yr carbon of {result.carbon_tco2e_mid:,.0f} tCO2e "
        f"(90% CQR interval: [{result.carbon_tco2e_low:,.0f}, {result.carbon_tco2e_high:,.0f}]), "
        f"ecological achievement ({result.carbon_pct_of_max:.1f}% Carbon / {result.biodiversity_pct_of_max:.1f}% Bio / "
        f"{result.connectivity_pct_of_max:.1f}% Conn / {result.resilience_pct_of_max:.1f}% Resil), "
        f"Spatial Gini {result.spatial_gini_share:.3f}, and ${result.locally_retained_income:,.0f} in locally retained wages. "
        f"This is a conditional scenario for democratic deliberation, NOT a technocratic mandate."
    )


def _solve_custom_minimax(
    cands: gpd.GeoDataFrame,
    eff_cost: np.ndarray,
    eff_labor: np.ndarray,
    constraints: ResourceConstraints,
    eco_maxima: dict[str, float],
    weights: dict[str, float],
    min_canopy_deficit_share: float,
    max_zone_area_share: float,
    carbon_col: str,
) -> tuple[np.ndarray, str]:
    """Augmented Minimax Chebyshev MILP with stakeholder tie-break & equity floors."""
    n = len(cands)
    areas = cands["restorable_area_ha"].to_numpy(dtype=np.float64)
    deficit = cands["is_canopy_deficit_community"].to_numpy(dtype=np.float64)
    zones = cands["neighborhood_zone"].to_numpy()
    unique_zones = np.unique(zones)

    n_vars = n + 1
    integrality = np.ones(n_vars, dtype=np.int8)
    integrality[-1] = 0
    lb_v = np.zeros(n_vars, dtype=np.float64)
    ub_v = np.ones(n_vars, dtype=np.float64)

    obj_col_map = {**OBJECTIVE_COLS, "carbon": carbon_col}
    c_obj = np.zeros(n_vars, dtype=np.float64)
    c_obj[-1] = -1.0
    for obj_key, col in obj_col_map.items():
        vals = cands[col].to_numpy(dtype=np.float64)
        c_obj[:n] -= 0.04 * weights[obj_key] * (vals / eco_maxima[obj_key])

    def _build_rows(inc_eq: bool, inc_zone: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        a_rows: list[np.ndarray] = []
        lbs: list[float] = []
        ubs: list[float] = []

        for vec, cap in [
            (eff_cost, constraints.max_budget),
            (areas, constraints.max_area_ha),
            (eff_labor, constraints.max_labor_days),
        ]:
            row = np.zeros(n_vars, dtype=np.float64)
            row[:n] = vec
            a_rows.append(row)
            lbs.append(-np.inf)
            ubs.append(float(cap))

        row_card = np.zeros(n_vars, dtype=np.float64)
        row_card[:n] = 1.0
        a_rows.append(row_card)
        lbs.append(float(constraints.min_units))
        ubs.append(float(n))
        append_extra_cap_rows(a_rows, lbs, ubs, cands, constraints, n_aux_vars=1)

        for obj_key, col in obj_col_map.items():
            row = np.zeros(n_vars, dtype=np.float64)
            row[:n] = cands[col].to_numpy(dtype=np.float64) / eco_maxima[obj_key]
            row[-1] = -1.0
            a_rows.append(row)
            lbs.append(0.0)
            ubs.append(np.inf)

        if inc_eq and min_canopy_deficit_share > 0.01 and np.any(deficit > 0.5):
            denom_ha = max(min(float(constraints.max_area_ha), float(areas.sum())), 1e-9)
            max_feas = min(1.0, float((areas * deficit).sum()) / denom_ha)
            eff_floor = min(float(min_canopy_deficit_share), 0.85 * max_feas)
            if eff_floor > 0.01:
                row_eq = np.zeros(n_vars, dtype=np.float64)
                row_eq[:n] = areas * (deficit - eff_floor)
                a_rows.append(row_eq)
                lbs.append(0.0)
                ubs.append(np.inf)

        if inc_zone and max_zone_area_share < 0.99 and len(unique_zones) >= 4:
            zone_cap = max(
                float(max_zone_area_share * constraints.max_area_ha),
                float(np.max(areas)) * 1.05,
            )
            for z in unique_zones:
                zm = zones == z
                if float(areas[zm].sum()) > zone_cap:
                    row_z = np.zeros(n_vars, dtype=np.float64)
                    row_z[:n] = np.where(zm, areas, 0.0)
                    a_rows.append(row_z)
                    lbs.append(-np.inf)
                    ubs.append(zone_cap)

        return np.vstack(a_rows), np.array(lbs), np.array(ubs)

    for inc_eq, inc_zone, tag in [
        (True, True, ""),
        (True, False, "_relaxed_zone_cap"),
        (False, False, "_relaxed_equity"),
    ]:
        a_mat, lb_arr, ub_arr = _build_rows(inc_eq, inc_zone)
        res = milp(
            c=c_obj,
            integrality=integrality,
            bounds=Bounds(lb=lb_v, ub=ub_v),
            constraints=[LinearConstraint(a_mat, lb=lb_arr, ub=ub_arr)],
            options={"mip_rel_gap": 0.005, "time_limit": 6.0},
        )
        status = milp_solution_status(res)
        if status is not None:
            return np.round(res.x[:n]).astype(bool), f"{status}{tag}"
    return np.zeros(n, dtype=bool), "infeasible"


def reoptimize_from_stakeholder_preferences(
    bundle: StudyDataBundle,
    prefs: StakeholderPreferences,
    ledger: SessionComputeLedger | None = None,
) -> DeliberationProposal:
    """Closed Feedback Loop: re-optimize restoration live from stakeholder choices.

    Applies upstream jurisdictional FPIC & grassland guardrails, regime-specific
    financial/wage mechanics, optional 90% CQR lower-bound risk aversion, and
    exact HiGHS MILP solving in <1 second, attaching an explicit assumptions
    statement and Layer 3 compute cost tag.
    """
    t0 = time.perf_counter()
    if prefs.regime_id not in REGIME_BY_ID:
        raise KeyError(
            f"Unknown regime_id {prefs.regime_id!r}. Choose from {sorted(REGIME_BY_ID)}."
        )
    spec = REGIME_BY_ID[prefs.regime_id]
    full_cands = bundle.candidates.reset_index(drop=True)
    n_full = len(full_cands)

    # 1. Upstream Non-Reductive FPIC / Sovereignty Jurisdictional Boundary
    if prefs.apply_fpic_sovereignty_mask:
        masked_df, fpic_meta = apply_sovereignty_consent_mask(
            full_cands,
            bundle.cfg,
            illustrative_corridor_test=True,
        )
        fpic_excl = masked_df["sovereignty_consent_excluded"].to_numpy(dtype=bool)
    else:
        fpic_excl = np.zeros(n_full, dtype=bool)
        fpic_meta = {
            "mode": "inactive_for_scenario",
            "is_illustrative_boundary": False,
            "n_excluded_units": 0,
            "excluded_area_ha": 0.0,
            "territorial_context": bundle.cfg.territorial_context,
        }

    # 2. Optional strict grassland ecological precaution filter
    if prefs.exclude_grassland_dominant_units and "grass_frac" in full_cands.columns:
        grass_excl = (full_cands["grass_frac"].fillna(0.0).to_numpy(dtype=np.float64) >= 0.50) & (
            ~fpic_excl
        )
    else:
        grass_excl = np.zeros(n_full, dtype=bool)

    active_idx = np.where(~(fpic_excl | grass_excl))[0]
    if len(active_idx) == 0:
        raise ValueError("All candidate units were excluded by active upstream guardrails.")

    sub_cands = full_cands.iloc[active_idx].reset_index(drop=True)
    constraints = ResourceConstraints(
        max_budget=float(prefs.max_budget),
        max_area_ha=float(prefs.max_area_ha),
        max_labor_days=float(prefs.max_labor_days),
        extra_caps=dict(prefs.extra_caps),
    )
    gov_params = GovernanceParams(
        carbon_price_per_tco2e=float(prefs.carbon_price_per_tco2e),
        participatory_canopy_deficit_floor=float(prefs.min_canopy_deficit_share),
        commons_max_zone_area_share=float(prefs.max_zone_area_share),
        participatory_max_zone_area_share=float(prefs.max_zone_area_share),
    )
    carbon_col = "b_carbon_tco2e_low" if prefs.use_cqr_conservative_carbon else "b_carbon_tco2e"
    eff_cost, eff_labor, pvf_arr, pv_rev_mid, pv_rev_low = _compute_regime_unit_economics(
        sub_cands, spec, gov_params
    )
    pvf = float(pvf_arr[0])
    weights = prefs.normalized_weights()

    # 3. Solve MILP according to stakeholder strategy
    if prefs.optimization_strategy == "regime_default":
        solve_df = sub_cands.copy()
        if prefs.use_cqr_conservative_carbon:
            # Conservative CQR feedback loop: optimize using 90% lower carbon bound
            solve_df["b_carbon_tco2e"] = solve_df["b_carbon_tco2e_low"]
        raw_res = solve_governance_regime(
            solve_df,
            spec,
            constraints,
            params=gov_params,
            eco_maxima=bundle.eco_maxima,
        )
        sub_mask = raw_res.selected_mask
        status = raw_res.status
    elif prefs.optimization_strategy == "minimax_balanced":
        sub_mask, status = _solve_custom_minimax(
            cands=sub_cands,
            eff_cost=eff_cost,
            eff_labor=eff_labor,
            constraints=constraints,
            eco_maxima=bundle.eco_maxima,
            weights=weights,
            min_canopy_deficit_share=prefs.min_canopy_deficit_share,
            max_zone_area_share=prefs.max_zone_area_share,
            carbon_col=carbon_col,
        )
    elif prefs.optimization_strategy == "weighted_preferences":
        n_sub = len(sub_cands)
        areas = sub_cands["restorable_area_ha"].to_numpy(dtype=np.float64)
        deficit = sub_cands["is_canopy_deficit_community"].to_numpy(dtype=np.float64)
        zones = sub_cands["neighborhood_zone"].to_numpy()
        unique_zones = np.unique(zones)

        score = (
            weights["carbon"] * (sub_cands[carbon_col].to_numpy(dtype=np.float64) / bundle.eco_maxima["carbon"])
            + weights["biodiversity"]
            * (sub_cands["b_biodiversity_ha_eq"].to_numpy(dtype=np.float64) / bundle.eco_maxima["biodiversity"])
            + weights["connectivity"]
            * (sub_cands["b_connectivity_dpc"].to_numpy(dtype=np.float64) / bundle.eco_maxima["connectivity"])
            + weights["resilience"]
            * (sub_cands["b_resilience_ha_eq"].to_numpy(dtype=np.float64) / bundle.eco_maxima["resilience"])
        )
        if weights.get("community", 0.0) > 0:
            if COMMUNITY_OBJECTIVE_COL not in sub_cands.columns:
                raise ValueError(
                    "w_community > 0 requires a community-supplied priority layer "
                    "(attach it in Notebook 01 and rebuild candidates in Notebook 05)."
                )
            comm = sub_cands[COMMUNITY_OBJECTIVE_COL].to_numpy(dtype=np.float64)
            # Scale-free: community total relative to a 20% landscape share, like other regimes
            score = score + weights["community"] * comm / max(0.2 * float(np.maximum(comm, 0).sum()), 1e-9)

        # If Market Allocation is chosen with weighted preferences, honor its NPV viability screen
        ub_vars = None
        min_u = float(constraints.min_units)
        if spec.requires_positive_npv:
            rev_check = pv_rev_low if prefs.use_cqr_conservative_carbon else pv_rev_mid
            pos_mask = (rev_check - eff_cost) > 0.0
            if not np.any(pos_mask):
                sub_mask = np.zeros(n_sub, dtype=bool)
                status = "market_unviable_at_price"
                ub_vars = np.zeros(n_sub, dtype=np.float64)
            else:
                ub_vars = pos_mask.astype(np.float64)
                min_u = 0.0

        if ub_vars is None or np.any(ub_vars > 0.5):
            base_a = [eff_cost, areas, eff_labor, np.ones(n_sub, dtype=np.float64)]
            base_lb = [-np.inf, -np.inf, -np.inf, min_u]
            base_ub = [
                float(constraints.max_budget),
                float(constraints.max_area_ha),
                float(constraints.max_labor_days),
                float(n_sub),
            ]
            append_extra_cap_rows(base_a, base_lb, base_ub, sub_cands, constraints)

            a_rows = list(base_a)
            lbs = list(base_lb)
            ubs = list(base_ub)

            if prefs.min_canopy_deficit_share > 0.01 and np.any(deficit > 0.5):
                denom_ha = max(min(float(constraints.max_area_ha), float(areas.sum())), 1e-9)
                max_feas = min(1.0, float((areas * deficit).sum()) / denom_ha)
                eff_floor = min(float(prefs.min_canopy_deficit_share), 0.85 * max_feas)
                if eff_floor > 0.01:
                    a_rows.append(areas * (deficit - eff_floor))
                    lbs.append(0.0)
                    ubs.append(np.inf)

            if prefs.max_zone_area_share < 0.99 and len(unique_zones) >= 4:
                zone_cap = max(
                    float(prefs.max_zone_area_share * constraints.max_area_ha),
                    float(np.max(areas)) * 1.05,
                )
                for z in unique_zones:
                    zm = zones == z
                    if float(areas[zm].sum()) > zone_cap:
                        a_rows.append(np.where(zm, areas, 0.0))
                        lbs.append(-np.inf)
                        ubs.append(zone_cap)

            sub_mask, status = _solve_milp_binary(-score, a_rows, lbs, ubs, ub_vars=ub_vars)
            if not np.any(sub_mask) and not spec.requires_positive_npv:
                sub_mask, status = _solve_milp_binary(-score, base_a, base_lb, base_ub, ub_vars=ub_vars)
                if np.any(sub_mask):
                    status = "optimal_relaxed_equity"
    else:
        raise ValueError(f"Unknown optimization_strategy: {prefs.optimization_strategy!r}")

    solve_sec = time.perf_counter() - t0
    # Evaluate on true biophysical columns (always reporting full [low, mid, high] CQR intervals!)
    result = _evaluate_regime_solution(
        cands=sub_cands,
        spec=spec,
        mask=sub_mask,
        status=status,
        eff_cost=eff_cost,
        eff_labor=eff_labor,
        pvf=pvf,
        pv_rev_mid=pv_rev_mid,
        pv_rev_low=pv_rev_low,
        eco_maxima=bundle.eco_maxima,
        params=gov_params,
        solve_sec=solve_sec,
    )

    full_mask = np.zeros(n_full, dtype=bool)
    full_mask[active_idx[sub_mask]] = True

    # Jaccard spatial overlap vs. canonical 6 governance regimes (when cached in bundle)
    jac_vs: dict[str, float] = {}
    for reg_spec in DEFAULT_REGIME_SPECS:
        col = f"sel_{reg_spec.regime_id}"
        if col in full_cands.columns:
            ref_m = full_cands[col].fillna(False).to_numpy(dtype=bool)
            union = int(np.sum(full_mask | ref_m))
            jac_vs[reg_spec.short_label] = round(
                float(np.sum(full_mask & ref_m)) / union if union > 0 else 0.0, 3
            )

    active_ledger = ledger if ledger is not None else create_session_ledger(bundle)
    compute_tag = active_ledger.record_solve(
        solve_sec=solve_sec,
        proposal_name=prefs.proposal_name,
        compute_region=prefs.compute_region,
    )

    statement = build_assumptions_statement(
        bundle=bundle,
        prefs=prefs,
        spec=spec,
        result=result,
        n_fpic_excluded=int(fpic_excl.sum()),
        n_grassland_excluded=int(grass_excl.sum()),
        fpic_meta=fpic_meta,
    )

    return DeliberationProposal(
        prefs=prefs,
        regime_spec=spec,
        result=result,
        selected_mask_full=full_mask,
        fpic_excluded_mask_full=fpic_excl,
        grassland_excluded_mask_full=grass_excl,
        n_eligible_after_filters=len(active_idx),
        n_fpic_excluded=int(fpic_excl.sum()),
        n_grassland_excluded=int(grass_excl.sum()),
        fpic_meta=fpic_meta,
        jaccard_vs_regimes=jac_vs,
        assumptions_statement=statement,
        compute_tag=compute_tag,
    )


#: File (JSON Lines) collecting anonymous participatory-evaluation responses per study area
EVALUATION_FILENAME = "participatory_evaluations.jsonl"

#: Phase VI participatory-testing instrument: 5-point Likert items (1 = strongly disagree,
#: 5 = strongly agree). Items marked ``reverse`` are worded so that agreement signals a
#: problem (technocratic bias); they are reverse-scored in the summary.
PARTICIPATORY_EVALUATION_ITEMS: tuple[dict[str, Any], ...] = (
    {"id": "transparency", "text": "I can see which assumptions produced each scenario.", "reverse": False},
    {"id": "uncertainty", "text": "I understand how uncertain the predictions are.", "reverse": False},
    {"id": "tradeoffs", "text": "The prototype made the trade-offs between priorities clear.", "reverse": False},
    {"id": "own_values", "text": "I could express the priorities that matter to my community.", "reverse": False},
    {"id": "authority", "text": "The tool seemed to tell us what the right answer is.", "reverse": True},
    {"id": "hidden_values", "text": "Important values were missing or hidden inside the model.", "reverse": True},
    {"id": "compute_cost", "text": "I understood what computing resources the analysis required.", "reverse": False},
    {"id": "trust", "text": "I would trust this tool to inform (not make) a public decision.", "reverse": False},
)


def summarize_participatory_evaluations(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Aggregate Likert responses per item (and per participant role) for the thesis report.

    Reports n, mean, and the share of favorable answers after reverse-scoring
    the technocratic-bias items, so higher always means *better* for democratic
    deliberation.
    """
    rows: list[dict[str, Any]] = []
    for rec in records:
        for item in PARTICIPATORY_EVALUATION_ITEMS:
            val = (rec.get("responses") or {}).get(item["id"])
            if val is None:
                continue
            score = float(val)
            if item["reverse"]:
                score = 6.0 - score
            rows.append({"item": item["id"], "role": rec.get("participant_role", "unspecified"), "score": score})
    if not rows:
        return pd.DataFrame(columns=["item", "role", "n", "mean_score", "favorable_share"])
    df = pd.DataFrame(rows)
    out = (
        df.groupby(["item", "role"])["score"]
        .agg(n="count", mean_score="mean", favorable_share=lambda x: float((x >= 4).mean()))
        .reset_index()
    )
    out["mean_score"] = out["mean_score"].round(2)
    out["favorable_share"] = out["favorable_share"].round(3)
    return out


class DeliberationSession:
    """Tracks bookmarked stakeholder proposals for side-by-side democratic deliberation."""

    def __init__(self, bundle: StudyDataBundle) -> None:
        self.bundle = bundle
        self.ledger = create_session_ledger(bundle)
        self.proposals: list[DeliberationProposal] = []

    def evaluate_and_record(
        self,
        prefs: StakeholderPreferences,
        bookmark: bool = True,
    ) -> DeliberationProposal:
        prop = reoptimize_from_stakeholder_preferences(self.bundle, prefs, ledger=self.ledger)
        if bookmark:
            # Replace existing proposal with same name or append new
            self.proposals = [p for p in self.proposals if p.prefs.proposal_name != prefs.proposal_name]
            self.proposals.append(prop)
        return prop

    def clear_proposals(self) -> None:
        self.proposals.clear()

    def comparison_table(self) -> pd.DataFrame:
        if not self.proposals:
            return pd.DataFrame()
        rows = []
        for p in self.proposals:
            r = p.result
            rows.append(
                {
                    "Proposal": p.prefs.proposal_name,
                    "Governance": p.regime_spec.short_label,
                    "Strategy": p.prefs.optimization_strategy,
                    "CQR Conservative": p.prefs.use_cqr_conservative_carbon,
                    "FPIC Active": p.prefs.apply_fpic_sovereignty_mask,
                    "Units": r.n_units_selected,
                    "Area (ha)": r.total_area_ha,
                    "Carbon Mid (tCO2e)": r.carbon_tco2e_mid,
                    "Carbon 90% CQR Low": r.carbon_tco2e_low,
                    "Carbon %": r.carbon_pct_of_max,
                    "Bio %": r.biodiversity_pct_of_max,
                    "Conn %": r.connectivity_pct_of_max,
                    "Resil %": r.resilience_pct_of_max,
                    "Min Eco Floor %": r.min_ecological_pct,
                    "Total Cost": r.effective_total_cost,
                    "Public Cost": r.public_cost,
                    "NPV Mid": r.npv_market_mid,
                    "NPV CQR Low": r.npv_market_cqr_low,
                    "Spatial Gini": r.spatial_gini_share,
                    "Canopy-Deficit %": r.canopy_deficit_area_share_pct,
                    "FTE Job-Yrs": r.fte_job_years,
                    "Retained Local Wages": r.locally_retained_income,
                    "Solve (s)": r.solve_sec,
                    "Compute (mWh)": round(p.compute_tag["solve_energy_wh"] * 1000.0, 3),
                }
            )
        return pd.DataFrame(rows)

    def proposal_jaccard_matrix(self) -> pd.DataFrame:
        if not self.proposals:
            return pd.DataFrame()
        names = [p.prefs.proposal_name for p in self.proposals]
        m = len(names)
        mat = np.zeros((m, m), dtype=np.float64)
        for i in range(m):
            mi = self.proposals[i].selected_mask_full
            for j in range(m):
                mj = self.proposals[j].selected_mask_full
                union = int(np.sum(mi | mj))
                mat[i, j] = float(np.sum(mi & mj)) / union if union > 0 else (1.0 if i == j else 0.0)
        return pd.DataFrame(np.round(mat, 3), index=names, columns=names)

    def export_briefing_markdown(self) -> str:
        """Export a transparent democratic deliberation briefing record in Markdown."""
        cfg = self.bundle.cfg
        lines = [
            f"# Democratic Forest Futures — Deliberation Briefing ({cfg.name})",
            "",
            "> **Guiding Principle:** AI is an ecological instrument, not an autonomous authority.",
            "> Every proposal below represents predicted outcomes *under explicit assumptions and 90% CQR uncertainty bounds*, never a single 'optimal' forest.",
            "",
            "## Study Area & Territorial Context",
            f"- **Study ID:** `{cfg.id}` ({cfg.biome}, UTM EPSG:{cfg.utm_epsg})",
            f"- **Territorial Context:** {cfg.territorial_context}",
            (
                f"- **Upstream Predictive Engine (Layer 2 & 3):** `{self.ledger.upstream_model_name}` "
                f"(Grid: `{self.ledger.compute_region}`, cumulative interactive deliberation compute: "
                f"{self.ledger.n_reoptimizations} re-optimizations, {self.ledger.cumulative_energy_wh:.4f} Wh, "
                f"{self.ledger.cumulative_water_ml:.4f} mL water, {self.ledger.cumulative_carbon_mg:.3f} mg CO2e)."
            ),
            "",
            "## Bookmarked Stakeholder Proposals",
            "",
        ]
        if not self.proposals:
            lines.append("_No proposals bookmarked yet._")
        else:
            comp = self.comparison_table()
            cols = [
                "Proposal",
                "Governance",
                "Area (ha)",
                "Carbon %",
                "Bio %",
                "Conn %",
                "Resil %",
                "Min Eco Floor %",
                "Spatial Gini",
                "Canopy-Deficit %",
                "Retained Local Wages",
            ]
            # Manual GFM table without requiring tabulate optional dependency
            header = "| " + " | ".join(cols) + " |"
            sep = "| " + " | ".join(["---"] * len(cols)) + " |"
            lines.extend([header, sep])
            for _, row in comp[cols].iterrows():
                vals = [
                    f"${row[c]:,.0f}" if c == "Retained Local Wages" else str(row[c])
                    for c in cols
                ]
                lines.append("| " + " | ".join(vals) + " |")
            lines.append("")
            lines.append("## Explicit Assumptions & Uncertainty Ledger")
            lines.append("")
            for p in self.proposals:
                lines.append(f"### {p.prefs.proposal_name}")
                lines.append(p.assumptions_statement)
                lines.append("")

        return "\n".join(lines)

    def export_feedback_constraints(self, proposal_name: str | None = None) -> dict[str, Any]:
        """Export a deliberated proposal as constraints for the next optimization pass.

        Implements step 4 of the thesis feedback-loop architecture: stakeholder
        preferences define *new constraints* (resource caps, upstream exclusions,
        risk posture, objective weights) that Notebook 05 re-ingests via
        :func:`dfi.optimize.apply_stakeholder_feedback`. Defaults to the most
        recently bookmarked proposal.
        """
        if not self.proposals:
            raise ValueError("Bookmark at least one proposal before exporting feedback.")
        if proposal_name is None:
            prop = self.proposals[-1]
        else:
            matches = [p for p in self.proposals if p.prefs.proposal_name == proposal_name]
            if not matches:
                raise KeyError(f"No bookmarked proposal named {proposal_name!r}.")
            prop = matches[-1]

        cands = self.bundle.candidates.reset_index(drop=True)
        unit_ids = cands["unit_id"].to_numpy()
        fpic_ids = unit_ids[prop.fpic_excluded_mask_full].astype(int).tolist()
        grass_ids = unit_ids[prop.grassland_excluded_mask_full].astype(int).tolist()
        prefs = prop.prefs
        return to_jsonable(
            {
                "schema": FEEDBACK_SCHEMA,
                "study_id": self.bundle.cfg.id,
                "created_utc": pd.Timestamp.now(tz="UTC").isoformat(),
                "proposal_name": prefs.proposal_name,
                "regime_id": prefs.regime_id,
                "optimization_strategy": prefs.optimization_strategy,
                "objective_weights": prefs.normalized_weights(),
                "resource_constraints": {
                    "max_budget": prefs.max_budget,
                    "max_area_ha": prefs.max_area_ha,
                    "max_labor_days": prefs.max_labor_days,
                    "extra_caps": dict(prefs.extra_caps),
                },
                "carbon_price_per_tco2e": prefs.carbon_price_per_tco2e,
                "carbon_mode": (
                    "cqr_lower_bound" if prefs.use_cqr_conservative_carbon else "median"
                ),
                "equity": {
                    "min_canopy_deficit_share": prefs.min_canopy_deficit_share,
                    "max_zone_area_share": prefs.max_zone_area_share,
                },
                "excluded_unit_ids": sorted(set(fpic_ids) | set(grass_ids)),
                "exclusion_reasons": {
                    "fpic_sovereignty": len(fpic_ids),
                    "grassland_precaution": len(grass_ids),
                    "fpic_mode": prop.fpic_meta.get("mode"),
                    "fpic_is_illustrative": bool(prop.fpic_meta.get("is_illustrative_boundary")),
                },
                "deliberated_selected_unit_ids": prop.result.selected_unit_ids,
                "assumptions_statement": prop.assumptions_statement,
                "compute_tag": prop.compute_tag,
            }
        )

    def save_feedback_constraints(
        self, proposal_name: str | None = None, path: str | Path | None = None
    ) -> Path:
        """Write :meth:`export_feedback_constraints` to ``<study_dir>/stakeholder_feedback.json``."""
        target = Path(path) if path else self.bundle.study_dir / FEEDBACK_FILENAME
        return write_json(target, self.export_feedback_constraints(proposal_name))

    def record_participant_evaluation(
        self,
        responses: dict[str, int],
        participant_role: str = "unspecified",
        comments: str = "",
        proposal_name: str | None = None,
    ) -> dict[str, Any]:
        """Store one anonymous participatory-testing response (Phase VI).

        ``responses`` maps :data:`PARTICIPATORY_EVALUATION_ITEMS` ids to 1-5
        Likert scores. No names or contact details are collected; the role is a
        self-described category (e.g., "resident", "conservation authority",
        "union member"). Records are appended to
        ``<study_dir>/participatory_evaluations.jsonl``. Human-participant
        research requires research-ethics-board approval before use.
        """
        valid_ids = {item["id"] for item in PARTICIPATORY_EVALUATION_ITEMS}
        unknown = set(responses) - valid_ids
        if unknown:
            raise KeyError(f"Unknown evaluation items: {sorted(unknown)}")
        for key, val in responses.items():
            if int(val) != val or not 1 <= int(val) <= 5:
                raise ValueError(f"Item {key!r} must be an integer Likert score 1-5, got {val!r}.")
        record = to_jsonable(
            {
                "study_id": self.bundle.cfg.id,
                "timestamp_utc": pd.Timestamp.now(tz="UTC").isoformat(),
                "participant_role": str(participant_role).strip() or "unspecified",
                "proposal_name": proposal_name,
                "responses": {k: int(v) for k, v in responses.items()},
                "comments": str(comments).strip(),
                "n_proposals_viewed": len(self.proposals),
            }
        )
        path = self.bundle.study_dir / EVALUATION_FILENAME
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
        return record

    def load_participant_evaluations(self) -> list[dict[str, Any]]:
        """Read all participatory-evaluation records for this study area."""
        path = self.bundle.study_dir / EVALUATION_FILENAME
        if not path.exists():
            return []
        return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]

    def export_briefing_json(self) -> str:
        payload = {
            "study_id": self.bundle.cfg.id,
            "study_name": self.bundle.cfg.name,
            "territorial_context": self.bundle.cfg.territorial_context,
            "layer3_session_ledger": {
                "compute_region": self.ledger.compute_region,
                "upstream_model_name": self.ledger.upstream_model_name,
                "n_reoptimizations": self.ledger.n_reoptimizations,
                "total_solve_sec": round(self.ledger.total_solve_sec, 4),
                "cumulative_energy_wh": round(self.ledger.cumulative_energy_wh, 5),
                "cumulative_water_ml": round(self.ledger.cumulative_water_ml, 5),
                "cumulative_carbon_mg": round(self.ledger.cumulative_carbon_mg, 4),
            },
            "proposals": [
                {
                    "preferences": asdict(p.prefs),
                    "assumptions_statement": p.assumptions_statement,
                    "compute_tag": p.compute_tag,
                    "jaccard_vs_regimes": p.jaccard_vs_regimes,
                    "metrics": {
                        k: v
                        for k, v in asdict(p.result).items()
                        if k not in {"selected_mask", "selected_unit_ids"}
                    },
                    "selected_unit_ids": p.result.selected_unit_ids,
                }
                for p in self.proposals
            ],
        }
        return json.dumps(to_jsonable(payload), indent=2, allow_nan=False)


# ---------------------------------------------------------------------------
# Shared Interactive Visualization Builders (Colab Notebook 07 + Streamlit)
# ---------------------------------------------------------------------------


def build_tradeoff_profile_figure(
    proposal: DeliberationProposal,
    governance_df: pd.DataFrame | None = None,
) -> go.Figure:
    """Plotly grouped/radar trade-off comparison of the active proposal vs. regimes."""
    dims = ["Carbon", "Biodiversity", "Connectivity", "Resilience", "Min Eco Floor"]
    r = proposal.result
    prop_vals = [
        r.carbon_pct_of_max,
        r.biodiversity_pct_of_max,
        r.connectivity_pct_of_max,
        r.resilience_pct_of_max,
        r.min_ecological_pct,
    ]
    fig = go.Figure()
    if governance_df is not None and not governance_df.empty:
        palette = {
            "Market": "#dc2626",
            "Regulated Market": "#ea580c",
            "Public Infra": "#2563eb",
            "Commons": "#16a34a",
            "Cooperative": "#0d9488",
            "Participatory Plan": "#7c3aed",
        }
        for _, row in governance_df.iterrows():
            lbl = str(row["short_label"])
            fig.add_trace(
                go.Bar(
                    name=lbl,
                    x=dims,
                    y=[
                        float(row["carbon_pct_of_max"]),
                        float(row["biodiversity_pct_of_max"]),
                        float(row["connectivity_pct_of_max"]),
                        float(row["resilience_pct_of_max"]),
                        float(row["min_ecological_pct"]),
                    ],
                    marker_color=palette.get(lbl, "#94a3b8"),
                    opacity=0.35,
                )
            )
    fig.add_trace(
        go.Scatter(
            name=f"ACTIVE: {proposal.prefs.proposal_name}",
            x=dims,
            y=prop_vals,
            mode="lines+markers+text",
            text=[f"{v:.1f}%" for v in prop_vals],
            textposition="top center",
            line={"color": "#111827", "width": 3.5},
            marker={"size": 11, "color": "#f59e0b", "line": {"color": "#111827", "width": 2}},
        )
    )
    fig.update_layout(
        title="4D Ecological Trade-Off Profile (% of Single-Objective Maximum)",
        barmode="group",
        yaxis={"title": "% of Maximum", "range": [0, 112]},
        legend={"orientation": "h", "y": -0.22},
        height=430,
        margin={"l": 50, "r": 20, "t": 55, "b": 85},
    )
    return fig


def build_pareto_context_figure(
    proposal: DeliberationProposal,
    pareto_4d_df: pd.DataFrame | None = None,
    scenarios_df: pd.DataFrame | None = None,
) -> go.Figure:
    """Place the active stakeholder proposal onto Phase 5's 4D NSGA-II Pareto frontier."""
    fig = go.Figure()
    if pareto_4d_df is not None and not pareto_4d_df.empty:
        fig.add_trace(
            go.Scatter(
                x=pareto_4d_df["carbon_tco2e_mid"],
                y=pareto_4d_df["biodiversity_ha_eq"],
                mode="markers",
                name="4D NSGA-II Pareto Frontier",
                marker={
                    "size": 8,
                    "color": pareto_4d_df["connectivity_dpc"],
                    "colorscale": "Viridis",
                    "showscale": True,
                    "colorbar": {"title": "Connectivity dPC"},
                    "opacity": 0.72,
                },
                customdata=np.column_stack(
                    [
                        pareto_4d_df["connectivity_dpc"],
                        pareto_4d_df["resilience_ha_eq"],
                        pareto_4d_df["cost"],
                    ]
                ),
                hovertemplate=(
                    "NSGA-II Portfolio<br>Carbon: %{x:,.0f} tCO2e<br>"
                    "Bio: %{y:.1f} ha-eq<br>Conn: %{customdata[0]:.2f} dPC<br>"
                    "Resil: %{customdata[1]:.1f} ha-eq<br>Cost: $%{customdata[2]:,.0f}<extra></extra>"
                ),
            )
        )
    if scenarios_df is not None and not scenarios_df.empty:
        fig.add_trace(
            go.Scatter(
                x=scenarios_df["carbon_tco2e_mid"],
                y=scenarios_df["biodiversity_ha_eq"],
                mode="markers+text",
                name="Canonical Scenarios A-E",
                text=[s.split("—")[0].strip() for s in scenarios_df["label"]],
                textposition="bottom center",
                marker={"size": 11, "symbol": "diamond", "color": "#1d4ed8", "line": {"color": "white", "width": 1.5}},
            )
        )
    r = proposal.result
    fig.add_trace(
        go.Scatter(
            x=[r.carbon_tco2e_mid],
            y=[r.biodiversity_ha_eq],
            error_x={
                "type": "data",
                "symmetric": False,
                "array": [max(0.0, r.carbon_tco2e_high - r.carbon_tco2e_mid)],
                "arrayminus": [max(0.0, r.carbon_tco2e_mid - r.carbon_tco2e_low)],
                "color": "#dc2626",
                "thickness": 2.2,
            },
            mode="markers",
            name=f"ACTIVE: {proposal.prefs.proposal_name} (w/ 90% CQR)",
            marker={"size": 17, "symbol": "star", "color": "#f59e0b", "line": {"color": "#111827", "width": 2}},
            hovertemplate=(
                f"{proposal.prefs.proposal_name}<br>"
                f"Carbon: {r.carbon_tco2e_mid:,.0f} [{r.carbon_tco2e_low:,.0f}–{r.carbon_tco2e_high:,.0f}] tCO2e<br>"
                f"Bio: {r.biodiversity_ha_eq:.1f} ha-eq | Conn: {r.connectivity_dpc:.2f} dPC<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        title="Active Proposal on the 4D Pareto Frontier (with 90% CQR Carbon Uncertainty)",
        xaxis_title="30-yr Carbon Sequestration (tCO2e)",
        yaxis_title="Biodiversity Habitat-Equivalents (ha-eq)",
        legend={"orientation": "h", "y": -0.22},
        height=430,
        margin={"l": 55, "r": 25, "t": 55, "b": 85},
    )
    return fig


def build_uncertainty_npv_figure(
    proposal: DeliberationProposal,
    governance_df: pd.DataFrame | None = None,
) -> go.Figure:
    """Compare Expected Mid NPV vs. 90% CQR Downside NPV across regimes + active proposal."""
    labels = []
    mid_vals = []
    low_vals = []
    if governance_df is not None and not governance_df.empty:
        labels.extend(governance_df["short_label"].tolist())
        mid_vals.extend((governance_df["npv_market_mid"] / 1e3).tolist())
        low_vals.extend((governance_df["npv_market_cqr_low"] / 1e3).tolist())
    labels.append(f"ACTIVE: {proposal.prefs.proposal_name}")
    mid_vals.append(proposal.result.npv_market_mid / 1e3)
    low_vals.append(proposal.result.npv_market_cqr_low / 1e3)

    fig = go.Figure(
        data=[
            go.Bar(name="Expected Mid Carbon NPV ($k)", x=labels, y=mid_vals, marker_color="#0ea5e9"),
            go.Bar(name="90% CQR Lower-Bound NPV ($k)", x=labels, y=low_vals, marker_color="#dc2626"),
        ]
    )
    fig.add_hline(y=0.0, line_width=1.5, line_color="#111827")
    fig.update_layout(
        title="Financial NPV & 90% CQR Predictive Uncertainty Downside Risk",
        barmode="group",
        yaxis_title="Carbon-Credit NPV ($ Thousands)",
        legend={"orientation": "h", "y": -0.25},
        height=400,
        margin={"l": 55, "r": 20, "t": 55, "b": 95},
    )
    return fig


def build_equity_livelihood_figure(
    proposal: DeliberationProposal,
    governance_df: pd.DataFrame | None = None,
) -> go.Figure:
    """Spatial Equity (Gini, fairer on right) vs. Locally Retained Living-Wage Income."""
    fig = go.Figure()
    if governance_df is not None and not governance_df.empty:
        fig.add_trace(
            go.Scatter(
                x=governance_df["spatial_gini_share"],
                y=governance_df["locally_retained_income"] / 1e3,
                mode="markers+text",
                name="Canonical Governance Regimes",
                text=governance_df["short_label"],
                textposition="top center",
                marker={
                    "size": np.clip(governance_df["total_area_ha"].to_numpy() * 0.08 + 10.0, 12, 32),
                    "color": "#64748b",
                    "opacity": 0.72,
                    "line": {"color": "#111827", "width": 1},
                },
            )
        )
    r = proposal.result
    fig.add_trace(
        go.Scatter(
            x=[r.spatial_gini_share],
            y=[r.locally_retained_income / 1e3],
            mode="markers+text",
            name=f"ACTIVE: {proposal.prefs.proposal_name}",
            text=[proposal.prefs.proposal_name],
            textposition="bottom center",
            marker={"size": 18, "symbol": "star", "color": "#f59e0b", "line": {"color": "#111827", "width": 2}},
        )
    )
    fig.update_layout(
        title="Distributional Equity (Spatial Gini) vs. Locally Retained Living-Wage Income",
        xaxis={"title": "Need-Normalized Spatial Gini (Right = More Equitable)", "autorange": "reversed"},
        yaxis_title="Locally Retained Wage Income ($ Thousands)",
        legend={"orientation": "h", "y": -0.22},
        height=400,
        margin={"l": 55, "r": 20, "t": 55, "b": 85},
    )
    return fig


def _add_vector_layer(
    fmap: folium.Map,
    gdf_wgs: gpd.GeoDataFrame,
    layer_name: str,
    fill_color: str,
    *,
    line_color: str | None = None,
    fill_opacity: float = 0.55,
    weight: float = 0.8,
    show: bool = True,
    tooltip_fields: dict[str, str] | None = None,
) -> None:
    """Add one vectorized GeoJSON layer (a single feature collection per layer).

    Rendering one GeoJSON object per layer (instead of one per hexagon) keeps
    the map responsive for landscapes with thousands of planning units.
    """
    fields = {k: v for k, v in (tooltip_fields or {}).items() if k in gdf_wgs.columns}
    keep = list(fields) + ["geometry"]
    sub = gdf_wgs[keep].copy()
    for col in fields:
        if pd.api.types.is_float_dtype(sub[col]):
            sub[col] = sub[col].round(3)
        elif not pd.api.types.is_numeric_dtype(sub[col]):
            sub[col] = sub[col].astype(str)
    fg = folium.FeatureGroup(name=f"{layer_name} ({len(sub)} units)", show=show)
    if len(sub) > 0:
        style = {
            "fillColor": fill_color,
            "color": line_color or fill_color,
            "weight": weight,
            "fillOpacity": fill_opacity,
        }
        folium.GeoJson(
            sub.to_json(),
            name=layer_name,
            style_function=lambda _f, st=style: st,
            tooltip=(
                folium.GeoJsonTooltip(fields=list(fields), aliases=list(fields.values()))
                if fields
                else None
            ),
        ).add_to(fg)
    fg.add_to(fmap)


def build_proposal_folium_map(
    bundle: StudyDataBundle,
    proposal: DeliberationProposal,
    compare_regime_id: str | None = "1_market_allocation",
) -> folium.Map:
    """Build an interactive Folium spatial map comparing the active proposal vs. a baseline."""
    cands_wgs = bundle.candidates.to_crs(epsg=4326).reset_index(drop=True)
    center = [float(bundle.cfg.centroid_lat), float(bundle.cfg.centroid_lon)]
    m = folium.Map(location=center, zoom_start=11, tiles="OpenStreetMap", control_scale=True)

    active_m = proposal.selected_mask_full
    fpic_m = proposal.fpic_excluded_mask_full

    unit_tooltip = {
        "unit_id": "Unit",
        "restoration_pathway": "Pathway",
        "b_carbon_tco2e": "Carbon mid (tCO2e)",
        "b_carbon_tco2e_low": "Carbon 90% low",
        "b_carbon_tco2e_high": "Carbon 90% high",
        "b_connectivity_dpc": "Connectivity dPC",
        "robustness_tier": "Robustness",
    }

    # Optional FPIC excluded boundary layer
    if np.any(fpic_m):
        tag = (
            " (Illustrative Sensitivity Test)"
            if proposal.fpic_meta.get("is_illustrative_boundary")
            else " (Nation GeoJSON)"
        )
        _add_vector_layer(
            m,
            cands_wgs.loc[fpic_m],
            f"Upstream FPIC Excluded Zone{tag}",
            "#6b7280",
            line_color="#374151",
            fill_opacity=0.40,
            weight=0.6,
            tooltip_fields={"unit_id": "Unit (excluded upstream: no consent)"},
        )

    # Canopy-deficit backdrop
    if "is_canopy_deficit_community" in cands_wgs.columns:
        _add_vector_layer(
            m,
            cands_wgs[cands_wgs["is_canopy_deficit_community"].fillna(False).astype(bool)],
            "Canopy-Deficit Communities (<30% 1km Canopy)",
            "#facc15",
            line_color="#ca8a04",
            fill_opacity=0.30,
            weight=0.5,
            show=False,
            tooltip_fields={
                "unit_id": "Unit",
                "local_forest_1km": "1 km canopy share",
                "dist_to_urban_m": "Distance to built-up (m)",
            },
        )

    # Spatial diff vs. optional reference governance regime
    comp_col = f"sel_{compare_regime_id}" if compare_regime_id else None
    has_comp = bool(comp_col and comp_col in cands_wgs.columns)
    comp_label = (
        REGIME_BY_ID[compare_regime_id].short_label
        if (compare_regime_id in REGIME_BY_ID)
        else "Comparison"
    )

    if has_comp:
        comp_m = cands_wgs[comp_col].fillna(False).to_numpy(dtype=bool)
        layers = [
            ("Shared Consensus (Active + Reference)", active_m & comp_m, "#16a34a"),
            (f"Only Active Proposal ({proposal.prefs.proposal_name})", active_m & (~comp_m), "#7c3aed"),
            (f"Only {comp_label} Baseline", (~active_m) & comp_m, "#dc2626"),
        ]
    else:
        layers = [(f"Active Proposal ({proposal.prefs.proposal_name})", active_m, "#7c3aed")]

    for layer_name, lmask, hex_col in layers:
        _add_vector_layer(
            m,
            cands_wgs.loc[lmask],
            layer_name,
            hex_col,
            fill_opacity=0.58,
            weight=0.9,
            tooltip_fields=unit_tooltip,
        )

    folium.LayerControl(collapsed=False).add_to(m)
    return m
