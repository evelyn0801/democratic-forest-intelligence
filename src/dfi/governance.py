"""Socioeconomic & Political-Economy Governance Simulator (Layers 4 & 5 / Artifacts 3-4).

Models six competing forest governance regimes strictly as falsifiable
institutional hypotheses rather than ideological dogma:
1. Market Allocation (private NPV carbon finance, high discount rate)
2. Regulated Capitalism (market finance + binding riparian/biodiversity/wage floors)
3. Public Infrastructure (public stewardship, low social discount rate, watershed focus)
4. Commons Governance (polycentric community stewardship, spatial equity dispersion)
5. Cooperative Governance (worker/community-owned living-wage restoration co-ops)
6. Participatory Democratic Planning (constrained Minimax parity + canopy equity floor)

Also implements non-reductive Indigenous Sovereignty & Governance guardrails:
- Hard upstream FPIC / sovereignty consent exclusion masks (jurisdictional boundary
  conditions, never reduced to a numeric trade-off weight).
- Structured First Nations OCAP(R) & CARE data-sovereignty readiness audit.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.spatial import cKDTree

from dfi.config import StudyAreaConfig
from dfi.footprint import extract_layer3_cost_tag
from dfi.optimize import (
    OBJECTIVE_COLS,
    ResourceConstraints,
    append_extra_cap_rows,
    solve_weighted_milp_scenario,
)
from dfi.utils import log_experiment, milp_solution_status, write_json


@dataclass(frozen=True)
class GovernanceParams:
    """Explicit, user-editable socioeconomic and policy parameters."""

    carbon_price_per_tco2e: float = 80.0
    social_cost_of_carbon_per_tco2e: float = 185.0
    biodiversity_public_value_per_ha_eq: float = 2_500.0
    resilience_public_value_per_ha_eq: float = 3_000.0
    time_horizon_years: int = 30
    base_daily_wage: float = 210.0
    labor_cost_share: float = 0.45
    fte_days_per_year: float = 220.0
    canopy_deficit_threshold: float = 0.30
    urban_proximity_threshold_m: float = 2_000.0
    regulated_riparian_area_floor: float = 0.50
    regulated_biodiversity_floor_frac: float = 0.55
    participatory_canopy_deficit_floor: float = 0.30
    commons_max_zone_area_share: float = 0.18
    participatory_max_zone_area_share: float = 0.20


@dataclass(frozen=True)
class RegimeSpec:
    """Transparent institutional parameters defining one governance hypothesis."""

    regime_id: str
    label: str
    short_label: str
    institutional_summary: str
    optimization_mode: str
    discount_rate: float
    daily_wage: float
    overhead_multiplier: float
    labor_intensity_multiplier: float
    private_land_friction_pct: float
    public_funding_share: float
    local_retention_share: float
    requires_positive_npv: bool
    decision_authority: str
    ai_transparency_standard: str
    uncertainty_disclosure: str
    enforceable_ecological_floor: bool
    enforceable_equity_guardrail: bool
    strengths_hypothesis: str
    vulnerabilities_hypothesis: str
    #: "ecology_led" regimes are candidates for recommendation; "comparison" regimes
    #: (profit-driven allocation) are modelled for contrast, never as recommendations.
    analytical_role: str = "ecology_led"


#: Regime roles and their plain-language meaning, written into every comparison table
REGIME_ROLES: dict[str, str] = {
    "ecology_led": "Candidate: ecological objectives drive selection",
    "comparison": "Comparison only: profit-driven allocation, modelled for contrast, not recommended",
}

def regime_display_label(spec: RegimeSpec) -> str:
    """Regime label for menus and legends, marking comparison-only regimes."""
    return f"{spec.label} (comparison)" if spec.analytical_role == "comparison" else spec.label


DEFAULT_REGIME_SPECS: tuple[RegimeSpec, ...] = (
    RegimeSpec(
        regime_id="1_market_allocation",
        label="1. Market Allocation",
        short_label="Market",
        institutional_summary=(
            "Private carbon-offset capital maximizing Net Present Value (NPV) of "
            "monetized 30-yr carbon credits at an 8% private discount rate, plus "
            "15% private MRV/registry brokerage overhead; selects only NPV-positive units."
        ),
        optimization_mode="market_npv",
        discount_rate=0.08,
        daily_wage=190.0,
        overhead_multiplier=1.15,
        labor_intensity_multiplier=0.95,
        private_land_friction_pct=0.0,
        public_funding_share=0.0,
        local_retention_share=0.45,
        requires_positive_npv=True,
        decision_authority="Private investors & carbon-project developers",
        ai_transparency_standard="Proprietary MRV black-box",
        uncertainty_disclosure="Point-estimate credits (buffer pool only)",
        enforceable_ecological_floor=False,
        enforceable_equity_guardrail=False,
        strengths_hypothesis=(
            "Zero direct public fiscal cost; rapid capital allocation and high "
            "carbon-per-dollar efficiency when carbon prices are high."
        ),
        vulnerabilities_hypothesis=(
            "Ignores unpriced connectivity, watershed resilience, and neighborhood "
            "canopy equity; severe under-investment at low carbon prices; downside "
            "NPV insolvency risk under CQR carbon uncertainty."
        ),
        analytical_role="comparison",
    ),
    RegimeSpec(
        regime_id="2_regulated_capitalism",
        label="2. Regulated Capitalism",
        short_label="Regulated Market",
        institutional_summary=(
            "Private carbon investment bound by enforceable public ecological floors "
            "(>=50% riparian/watershed area, >=55% biodiversity benchmark) and a living-wage "
            "standard ($250/day), with 30% public compliance co-financing and 5.5% "
            "policy-derisked discount rate."
        ),
        optimization_mode="regulated_npv",
        discount_rate=0.055,
        daily_wage=250.0,
        overhead_multiplier=1.18,
        labor_intensity_multiplier=1.00,
        private_land_friction_pct=0.0,
        public_funding_share=0.30,
        local_retention_share=0.58,
        requires_positive_npv=False,
        decision_authority="Private developers under binding public regulation",
        ai_transparency_standard="Publicly audited MRV compliance reporting",
        uncertainty_disclosure="Conservative credit discounting + regulatory audit",
        enforceable_ecological_floor=True,
        enforceable_equity_guardrail=False,
        strengths_hypothesis=(
            "Internalizes major riparian and biodiversity externalities while "
            "mobilizing 70% private capital and enforcing living wages."
        ),
        vulnerabilities_hypothesis=(
            "Highest combined MRV + regulatory compliance overhead (+18%); still "
            "prioritizes carbon-monetizable parcels over low-canopy neighborhood equity; "
            "vulnerable to regulatory capture if floors are weakened."
        ),
        analytical_role="comparison",
    ),
    RegimeSpec(
        regime_id="3_public_infrastructure",
        label="3. Public Infrastructure",
        short_label="Public Infra",
        institutional_summary=(
            "Municipal, provincial, or conservation-authority stewardship treating "
            "forests and monitoring AI as public ecological infrastructure. Uses a 2.0% "
            "social discount rate, prioritizes watershed resilience, protected-area buffers, "
            "and biodiversity, funded 100% publicly with union wages ($280/day)."
        ),
        optimization_mode="public_infrastructure",
        discount_rate=0.02,
        daily_wage=280.0,
        overhead_multiplier=1.10,
        labor_intensity_multiplier=1.05,
        private_land_friction_pct=0.15,
        public_funding_share=1.00,
        local_retention_share=0.78,
        requires_positive_npv=False,
        decision_authority="Elected public agencies & conservation authorities",
        ai_transparency_standard="Open-source public analytical infrastructure",
        uncertainty_disclosure="Full public CQR interval & model-card reporting",
        enforceable_ecological_floor=True,
        enforceable_equity_guardrail=False,
        strengths_hypothesis=(
            "Strongest watershed/riparian resilience, protected-area buffer permanence, "
            "high-wage public jobs, and transparent open-source AI auditing."
        ),
        vulnerabilities_hypothesis=(
            "100% public taxpayer burden; higher acquisition/easement friction (+15%) on "
            "private agricultural land; lower raw carbon per public dollar; risk of "
            "top-down technocratic centralization without local deliberation."
        ),
    ),
    RegimeSpec(
        regime_id="4_commons_governance",
        label="4. Commons Governance",
        short_label="Commons",
        institutional_summary=(
            "Ostrom-style polycentric stewardship via community land trusts and watershed "
            "associations. Blends public grants (55%) with civic co-stewardship (-15% cash "
            "cost via volunteer/in-kind labor, +20% total stewardship days), prioritizing "
            "neighborhood canopy access, biodiversity, connectivity, and anti-concentration "
            "spatial dispersion (<=18% of area cap in any single neighborhood zone)."
        ),
        optimization_mode="commons_equity",
        discount_rate=0.025,
        daily_wage=220.0,
        overhead_multiplier=0.85,
        labor_intensity_multiplier=1.20,
        private_land_friction_pct=0.05,
        public_funding_share=0.55,
        local_retention_share=0.82,
        requires_positive_npv=False,
        decision_authority="Community land trusts & polycentric watershed assemblies",
        ai_transparency_standard="Open-source civic data commons",
        uncertainty_disclosure="Community-accessible uncertainty maps & walk-throughs",
        enforceable_ecological_floor=False,
        enforceable_equity_guardrail=True,
        strengths_hypothesis=(
            "Lowest spatial inequality (Gini), highest community access in canopy-deficit "
            "neighborhoods, strong connectivity, and high total hectares restored per dollar "
            "through shared civic stewardship."
        ),
        vulnerabilities_hypothesis=(
            "Volunteer fatigue and uneven civic capacity across neighborhoods; lower raw "
            "carbon sequestration than carbon-focused regimes; relies on secure land-trust "
            "tenure and steady baseline grant funding."
        ),
    ),
    RegimeSpec(
        regime_id="5_cooperative_governance",
        label="5. Cooperative Governance",
        short_label="Cooperative",
        institutional_summary=(
            "Worker- and community-owned ecological restoration cooperatives (native "
            "nurseries, silviculture & watershed guilds). Pays living worker-owner wages "
            "($270/day) with 88% local income retention, blended public-contract/credit-union "
            "capital (40% public), balancing all 4 ecological objectives alongside regional "
            "green-job creation."
        ),
        optimization_mode="cooperative_livelihood",
        discount_rate=0.035,
        daily_wage=270.0,
        overhead_multiplier=1.04,
        labor_intensity_multiplier=1.15,
        private_land_friction_pct=0.05,
        public_funding_share=0.40,
        local_retention_share=0.88,
        requires_positive_npv=False,
        decision_authority="One-member-one-vote worker & community co-op boards",
        ai_transparency_standard="Shared open-source cooperative tooling",
        uncertainty_disclosure="Member-shared operational & ecological risk ledger",
        enforceable_ecological_floor=True,
        enforceable_equity_guardrail=False,
        strengths_hypothesis=(
            "Highest locally retained living-wage income and permanent ecological "
            "workforce capacity; strong multi-objective restoration balance with minimal "
            "external financial leakage."
        ),
        vulnerabilities_hypothesis=(
            "Higher per-hectare wage and training costs reduce raw hectares restored "
            "under a tight dollar cap; requires upfront cooperative capitalization and "
            "multi-year restoration procurement contracts."
        ),
    ),
    RegimeSpec(
        regime_id="6_participatory_democratic",
        label="6. Participatory Democratic Planning",
        short_label="Participatory Plan",
        institutional_summary=(
            "Explicit democratic ecological planning (citizens' assemblies + participatory "
            "budgeting within biophysical limits). Solves an exact Augmented Minimax "
            "Chebyshev parity problem across all 4 ecological objectives subject to an "
            "enforceable canopy-deficit equity floor (>=30% area in low-canopy communities), "
            "spatial dispersion cap (<=20% per zone), living wages ($265/day), and full "
            "open-source public AI transparency."
        ),
        optimization_mode="participatory_minimax",
        discount_rate=0.02,
        daily_wage=265.0,
        overhead_multiplier=1.05,
        labor_intensity_multiplier=1.05,
        private_land_friction_pct=0.08,
        public_funding_share=0.75,
        local_retention_share=0.84,
        requires_positive_npv=False,
        decision_authority="Participatory regional assembly + binding ecological caps",
        ai_transparency_standard="Open-source public AI + explicit assumptions ledger",
        uncertainty_disclosure="Mandatory CQR intervals & scenario trade-off briefing",
        enforceable_ecological_floor=True,
        enforceable_equity_guardrail=True,
        strengths_hypothesis=(
            "Highest simultaneous balanced floor across all 4 ecological objectives, "
            "binding neighborhood canopy equity, living wages, and institutional "
            "accountability with transparent uncertainty reporting."
        ),
        vulnerabilities_hypothesis=(
            "Requires sustained democratic institutional capacity and civic deliberation "
            "overhead; intentionally sacrifices single-objective extremes (e.g., max raw "
            "carbon); depends on 75% public fiscal commitment."
        ),
    ),
)


@dataclass
class RegimeResult:
    """Comprehensive evaluation of one governance regime across all 6 thesis criteria."""

    regime_id: str
    label: str
    short_label: str
    status: str
    selected_unit_ids: list[int]
    selected_mask: np.ndarray
    n_units_selected: int
    total_area_ha: float
    # 1. Ecological Outcomes (4D + uncertainty)
    carbon_tco2e_low: float
    carbon_tco2e_mid: float
    carbon_tco2e_high: float
    carbon_pct_of_max: float
    biodiversity_ha_eq: float
    biodiversity_pct_of_max: float
    connectivity_dpc: float
    connectivity_pct_of_max: float
    resilience_ha_eq: float
    resilience_pct_of_max: float
    min_ecological_pct: float
    mean_ecological_pct: float
    # 2. Resource Efficiency & Finance
    effective_total_cost: float
    cost_per_ha: float
    cost_per_tco2e: float
    public_cost: float
    private_or_community_cost: float
    discount_rate: float
    pv_factor_30yr: float
    pv_carbon_revenue_mid: float
    npv_market_mid: float
    npv_market_cqr_low: float
    social_benefit_pv_mid: float
    social_benefit_cost_ratio: float
    # 3. Distributional Equity
    spatial_gini_share: float
    zones_served_pct: float
    canopy_deficit_area_ha: float
    canopy_deficit_area_share_pct: float
    mean_dist_to_urban_m: float
    community_access_ha_eq: float
    # 4. Employment & Local Political Economy
    total_labor_days: float
    fte_job_years: float
    daily_wage: float
    total_wage_bill: float
    local_retention_pct: float
    locally_retained_income: float
    # 5. Accountability & Participation (structural indicators, not magic scores)
    decision_authority: str
    ai_transparency_standard: str
    uncertainty_disclosure: str
    enforceable_ecological_floor: bool
    enforceable_equity_guardrail: bool
    # 6. Resilience & Downside Risk
    carbon_downside_risk_pct: float
    riparian_area_share_pct: float
    pathway_breakdown: dict[str, int]
    solve_sec: float
    analytical_role: str = "ecology_led"


def present_value_factor(discount_rate: float, horizon_years: int = 30) -> float:
    """Uniform-accrual 30-year present-value factor PVF(r, T)."""
    r = float(discount_rate)
    t = int(horizon_years)
    if t <= 0:
        raise ValueError("horizon_years must be positive.")
    if abs(r) < 1e-12:
        return 1.0
    return float((1.0 - (1.0 + r) ** (-t)) / (t * r))


def compute_spatial_gini(
    zone_ids: np.ndarray,
    eligible_areas: np.ndarray,
    selected_mask: np.ndarray,
) -> tuple[float, float]:
    """Compute need-normalized spatial Gini across candidate-bearing zones.

    Normalizes each zone's restored area by its eligible restorable area so
    already-forested zones with tiny candidate area are not penalized.

    Returns ``(gini_share, zones_served_pct)``.
    """
    zones = np.asarray(zone_ids)
    elig = np.asarray(eligible_areas, dtype=np.float64)
    sel = np.asarray(selected_mask, dtype=bool)
    unique_zones = np.unique(zones)
    if len(unique_zones) == 0:
        return 0.0, 0.0

    shares = []
    served = 0
    for z in unique_zones:
        zm = zones == z
        z_elig = float(elig[zm].sum())
        if z_elig <= 1e-9:
            continue
        z_rest = float(elig[zm & sel].sum())
        shares.append(z_rest / z_elig)
        if z_rest > 0.0:
            served += 1

    arr = np.asarray(shares, dtype=np.float64)
    m = len(arr)
    if m == 0:
        return 0.0, 0.0
    zones_served_pct = 100.0 * served / m
    total = float(arr.sum())
    if total <= 1e-12:
        return 1.0, 0.0
    # Exact O(M log M) Gini formula for non-negative values
    arr_sorted = np.sort(arr)
    idx = np.arange(1, m + 1, dtype=np.float64)
    gini = float((2.0 * np.sum(idx * arr_sorted)) / (m * total) - (m + 1.0) / m)
    return float(np.clip(gini, 0.0, 1.0)), round(zones_served_pct, 1)


def enrich_candidates_socioeconomic(
    candidates_gdf: gpd.GeoDataFrame,
    planning_units_gdf: gpd.GeoDataFrame | None = None,
    params: GovernanceParams | None = None,
) -> gpd.GeoDataFrame:
    """Attach universal remote-sensing socioeconomic & equity context to candidates.

    Works on ANY forest landscape worldwide using only open ESA WorldCover,
    OSM, and Phase 1-5 derived columns (overridable when local cadastral or
    census layers are provided).
    """
    p = params or GovernanceParams()
    cands = candidates_gdf.copy().reset_index(drop=True)
    ref = planning_units_gdf if planning_units_gdf is not None else cands

    c_xy = np.column_stack(
        [
            cands["centroid_x"].to_numpy(dtype=np.float64),
            cands["centroid_y"].to_numpy(dtype=np.float64),
        ]
    )
    r_xy = np.column_stack(
        [
            ref["centroid_x"].to_numpy(dtype=np.float64),
            ref["centroid_y"].to_numpy(dtype=np.float64),
        ]
    )

    # 1. Distance to nearest built-up / populated settlement planning unit
    built_ref = (
        ref["built_frac"].fillna(0.0).to_numpy(dtype=np.float64)
        if "built_frac" in ref.columns
        else np.zeros(len(ref), dtype=np.float64)
    )
    urban_mask = built_ref >= 0.15
    if not np.any(urban_mask):
        urban_mask = built_ref >= 0.05
    if not np.any(urban_mask) and np.max(built_ref) > 0:
        urban_mask = built_ref >= float(np.quantile(built_ref, 0.90))

    if np.any(urban_mask):
        urban_tree = cKDTree(r_xy[urban_mask])
        dist_urban, _ = urban_tree.query(c_xy, k=1)
    else:
        # Deeply remote forest with zero built-up pixels: fall back to road proximity
        dist_urban = (
            cands["dist_to_road_m"].fillna(1500.0).to_numpy(dtype=np.float64)
            if "dist_to_road_m" in cands.columns
            else np.full(len(cands), 1500.0, dtype=np.float64)
        )
    cands["dist_to_urban_m"] = np.round(np.asarray(dist_urban, dtype=np.float64), 1)

    # 2. Local 1-km neighborhood canopy cover & canopy deficit (3-30-300 equity lens)
    ref_tree = cKDTree(r_xy)
    nbrs = ref_tree.query_ball_point(c_xy, r=1000.0)
    forest_ref = (
        ref["forest_frac"].fillna(0.0).to_numpy(dtype=np.float64)
        if "forest_frac" in ref.columns
        else np.full(len(ref), 0.35, dtype=np.float64)
    )
    local_forest = np.array(
        [float(forest_ref[idx].mean()) if len(idx) > 0 else 0.35 for idx in nbrs],
        dtype=np.float64,
    )
    cands["local_forest_1km"] = np.round(local_forest, 4)
    cands["local_canopy_deficit"] = np.round(np.clip(1.0 - local_forest, 0.0, 1.0), 4)

    deficit_mask = (local_forest < p.canopy_deficit_threshold) & (
        cands["dist_to_urban_m"].to_numpy() <= p.urban_proximity_threshold_m
    )
    if int(deficit_mask.sum()) < max(3, int(0.05 * len(cands))):
        # Graceful adaptation for heavily forested or deeply rural landscapes:
        # identify the bottom-30% canopy neighborhoods closest to settlements/roads.
        q_canopy = float(np.quantile(local_forest, 0.35))
        q_dist = float(np.quantile(cands["dist_to_urban_m"].to_numpy(), 0.65))
        deficit_mask = (local_forest <= q_canopy) & (cands["dist_to_urban_m"].to_numpy() <= q_dist)
        if not np.any(deficit_mask):
            deficit_mask = local_forest <= q_canopy
    cands["is_canopy_deficit_community"] = deficit_mask.astype(bool)

    # 3. Community access & watershed beneficiary indicators
    dist_road = (
        cands["dist_to_road_m"].fillna(250.0).to_numpy(dtype=np.float64)
        if "dist_to_road_m" in cands.columns
        else np.full(len(cands), 250.0)
    )
    dist_water = (
        cands["dist_to_waterway_m"].fillna(500.0).to_numpy(dtype=np.float64)
        if "dist_to_waterway_m" in cands.columns
        else np.full(len(cands), 500.0)
    )
    is_rip = (
        cands["is_riparian_zone"].fillna(False).to_numpy(dtype=np.float64)
        if "is_riparian_zone" in cands.columns
        else (dist_water <= 200.0).astype(np.float64)
    )
    dist_prot = (
        cands["dist_to_protected_m"].fillna(3000.0).to_numpy(dtype=np.float64)
        if "dist_to_protected_m" in cands.columns
        else np.full(len(cands), 3000.0)
    )
    is_prot = (
        cands["is_protected_area"].fillna(False).to_numpy(dtype=bool)
        if "is_protected_area" in cands.columns
        else np.zeros(len(cands), dtype=bool)
    )
    crop = (
        cands["crop_frac"].fillna(0.0).to_numpy(dtype=np.float64)
        if "crop_frac" in cands.columns
        else np.zeros(len(cands), dtype=np.float64)
    )

    urban_prox = np.exp(-cands["dist_to_urban_m"].to_numpy() / 1500.0)
    road_access = np.exp(-dist_road / 500.0)
    cands["community_access_score"] = np.round(
        0.45 * urban_prox + 0.35 * cands["local_canopy_deficit"].to_numpy() + 0.20 * road_access,
        4,
    )
    cands["community_access_ha_eq"] = np.round(
        cands["restorable_area_ha"].to_numpy(dtype=np.float64)
        * cands["community_access_score"].to_numpy(dtype=np.float64),
        4,
    )

    cands["watershed_beneficiary_score"] = np.round(
        0.40 * np.exp(-dist_water / 250.0)
        + 0.30 * np.exp(-cands["dist_to_urban_m"].to_numpy() / 2500.0)
        + 0.30 * is_rip,
        4,
    )
    cands["protected_buffer_score"] = np.round(np.exp(-dist_prot / 1500.0), 4)

    # 4. Transparent structural tenure proxy (explicitly labeled as remote-sensing proxy)
    tenure = np.where(
        is_prot | (dist_prot <= 1000.0),
        "public_or_protected_buffer",
        np.where(
            crop >= 0.25,
            "private_rural_agricultural",
            np.where(
                cands["dist_to_urban_m"].to_numpy() <= 1500.0,
                "peri_urban_community_edge",
                "mixed_rural_woodlot",
            ),
        ),
    )
    cands["tenure_proxy"] = tenure

    # 5. Neighborhood zone ID for spatial distributional equity Gini
    if "spatial_block_id" in cands.columns and cands["spatial_block_id"].nunique() >= 4:
        cands["neighborhood_zone"] = cands["spatial_block_id"].astype(int)
    else:
        # Build 3x3 quantile grid fallback for small custom datasets
        qx = pd.qcut(cands["centroid_x"].rank(method="first"), q=3, labels=False)
        qy = pd.qcut(cands["centroid_y"].rank(method="first"), q=3, labels=False)
        cands["neighborhood_zone"] = (qy.astype(int) * 3 + qx.astype(int)).astype(int)

    return cands


def _compute_regime_unit_economics(
    cands: gpd.GeoDataFrame,
    spec: RegimeSpec,
    params: GovernanceParams,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return effective cost, labor days, PV factor, PV carbon rev (mid & low)."""
    base_cost = cands["unit_cost"].to_numpy(dtype=np.float64)
    base_labor = cands["unit_labor_days"].to_numpy(dtype=np.float64)
    crop = (
        cands["crop_frac"].fillna(0.0).to_numpy(dtype=np.float64)
        if "crop_frac" in cands.columns
        else np.zeros(len(cands), dtype=np.float64)
    )
    is_prot = (
        cands["is_protected_area"].fillna(False).to_numpy(dtype=bool)
        if "is_protected_area" in cands.columns
        else np.zeros(len(cands), dtype=bool)
    )

    wage_mult = (1.0 - params.labor_cost_share) + params.labor_cost_share * (
        spec.daily_wage / params.base_daily_wage
    )
    land_friction = 1.0 + spec.private_land_friction_pct * ((crop >= 0.25) & (~is_prot)).astype(
        np.float64
    )
    eff_cost = base_cost * wage_mult * spec.overhead_multiplier * land_friction
    eff_labor = base_labor * spec.labor_intensity_multiplier

    pvf = present_value_factor(spec.discount_rate, params.time_horizon_years)
    pv_rev_mid = cands["b_carbon_tco2e"].to_numpy(dtype=np.float64) * params.carbon_price_per_tco2e * pvf
    pv_rev_low = (
        cands["b_carbon_tco2e_low"].to_numpy(dtype=np.float64) * params.carbon_price_per_tco2e * pvf
    )
    return eff_cost, eff_labor, np.full(len(cands), pvf), pv_rev_mid, pv_rev_low


def compute_unconstrained_ecological_maxima(
    cands: gpd.GeoDataFrame,
    constraints: ResourceConstraints,
) -> dict[str, float]:
    """Compute reference single-objective maxima under baseline costs for % normalization."""
    maxima: dict[str, float] = {}
    for obj_key in OBJECTIVE_COLS:
        sol = solve_weighted_milp_scenario(
            cands,
            constraints,
            weights={obj_key: 1.0},
            scenario_id=f"ref_max_{obj_key}",
            label=f"Reference Max {obj_key}",
        )
        if obj_key == "carbon":
            maxima[obj_key] = max(sol.carbon_tco2e_mid, 1e-6)
        elif obj_key == "biodiversity":
            maxima[obj_key] = max(sol.biodiversity_ha_eq, 1e-6)
        elif obj_key == "connectivity":
            maxima[obj_key] = max(sol.connectivity_dpc, 1e-6)
        elif obj_key == "resilience":
            maxima[obj_key] = max(sol.resilience_ha_eq, 1e-6)
    return maxima


def _solve_milp_binary(
    c_obj: np.ndarray,
    a_rows: list[np.ndarray],
    lb: list[float],
    ub: list[float],
    ub_vars: np.ndarray | None = None,
    time_limit: float = 6.0,
) -> tuple[np.ndarray, str]:
    n = len(c_obj)
    var_ub = ub_vars if ub_vars is not None else np.ones(n, dtype=np.float64)
    res = milp(
        c=c_obj,
        integrality=np.ones(n, dtype=np.int8),
        bounds=Bounds(lb=np.zeros(n, dtype=np.float64), ub=var_ub),
        constraints=[LinearConstraint(np.vstack(a_rows), lb=np.array(lb), ub=np.array(ub))],
        options={"mip_rel_gap": 0.005, "time_limit": time_limit},
    )
    status = milp_solution_status(res)
    if status is None:
        return np.zeros(n, dtype=bool), f"infeasible_status_{res.status}"
    return np.round(res.x).astype(bool), status


def _solve_participatory_minimax(
    cands: gpd.GeoDataFrame,
    eff_cost: np.ndarray,
    eff_labor: np.ndarray,
    constraints: ResourceConstraints,
    eco_maxima: dict[str, float],
    params: GovernanceParams,
    max_zone_area_share: float,
) -> tuple[np.ndarray, str]:
    """Exact Augmented Minimax Chebyshev MILP + canopy-equity & zone dispersion floors."""
    n = len(cands)
    areas = cands["restorable_area_ha"].to_numpy(dtype=np.float64)
    deficit = cands["is_canopy_deficit_community"].to_numpy(dtype=np.float64)
    zones = cands["neighborhood_zone"].to_numpy()
    unique_zones = np.unique(zones)

    # Variables: [x_0, ..., x_{n-1}, tau]
    n_vars = n + 1
    integrality = np.ones(n_vars, dtype=np.int8)
    integrality[-1] = 0
    lb_v = np.zeros(n_vars, dtype=np.float64)
    ub_v = np.ones(n_vars, dtype=np.float64)

    # Objective: maximize tau + 0.01 * sum_k (B_k(x) / B_k*)
    c_obj = np.zeros(n_vars, dtype=np.float64)
    c_obj[-1] = -1.0
    for obj_key, col in OBJECTIVE_COLS.items():
        vals = cands[col].to_numpy(dtype=np.float64)
        c_obj[:n] -= 0.01 * (vals / eco_maxima[obj_key])

    def _build_rows(include_equity: bool, include_zone_cap: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        a_rows: list[np.ndarray] = []
        lbs: list[float] = []
        ubs: list[float] = []

        # Base resource caps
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

        # Cardinality
        row_card = np.zeros(n_vars, dtype=np.float64)
        row_card[:n] = 1.0
        a_rows.append(row_card)
        lbs.append(float(constraints.min_units))
        ubs.append(float(constraints.max_units) if constraints.max_units is not None else float(n))
        append_extra_cap_rows(a_rows, lbs, ubs, cands, constraints, n_aux_vars=1)

        # Minimax objective parity: (B_k(x) / B_k*) - tau >= 0
        for obj_key, col in OBJECTIVE_COLS.items():
            row = np.zeros(n_vars, dtype=np.float64)
            row[:n] = cands[col].to_numpy(dtype=np.float64) / eco_maxima[obj_key]
            row[-1] = -1.0
            a_rows.append(row)
            lbs.append(0.0)
            ubs.append(np.inf)

        # Enforceable canopy-deficit equity floor: sum a_i (deficit_i - floor) x_i >= 0
        if include_equity and np.any(deficit > 0.5):
            # Cap required floor against actually available deficit area relative to area budget
            denom_ha = max(min(float(constraints.max_area_ha), float(areas.sum())), 1e-9)
            max_feasible_share = min(1.0, float((areas * deficit).sum()) / denom_ha)
            eff_floor = min(params.participatory_canopy_deficit_floor, 0.85 * max_feasible_share)
            if eff_floor > 0.01:
                row_eq = np.zeros(n_vars, dtype=np.float64)
                row_eq[:n] = areas * (deficit - eff_floor)
                a_rows.append(row_eq)
                lbs.append(0.0)
                ubs.append(np.inf)

        # Anti-concentration spatial dispersion cap per neighborhood zone
        if include_zone_cap and len(unique_zones) >= 4:
            zone_cap_ha = max(
                float(max_zone_area_share * constraints.max_area_ha),
                float(np.max(areas)) * 1.05,
            )
            for z in unique_zones:
                zm = zones == z
                if float(areas[zm].sum()) > zone_cap_ha:
                    row_z = np.zeros(n_vars, dtype=np.float64)
                    row_z[:n] = np.where(zm, areas, 0.0)
                    a_rows.append(row_z)
                    lbs.append(-np.inf)
                    ubs.append(zone_cap_ha)

        return np.vstack(a_rows), np.array(lbs), np.array(ubs)

    for inc_eq, inc_zone, label_tag in [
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
            options={"mip_rel_gap": 0.005, "time_limit": 8.0},
        )
        status = milp_solution_status(res)
        if status is not None:
            return np.round(res.x[:n]).astype(bool), f"{status}{label_tag}"

    return np.zeros(n, dtype=bool), "infeasible"


def solve_governance_regime(
    cands: gpd.GeoDataFrame,
    spec: RegimeSpec,
    constraints: ResourceConstraints,
    params: GovernanceParams | None = None,
    eco_maxima: dict[str, float] | None = None,
) -> RegimeResult:
    """Solve and evaluate a single governance regime hypothesis on ``cands``."""
    t0 = time.perf_counter()
    p = params or GovernanceParams()
    if "local_canopy_deficit" not in cands.columns or "neighborhood_zone" not in cands.columns:
        cands = enrich_candidates_socioeconomic(cands, params=p)

    maxima = eco_maxima or compute_unconstrained_ecological_maxima(cands, constraints)
    n = len(cands)
    areas = cands["restorable_area_ha"].to_numpy(dtype=np.float64)
    eff_cost, eff_labor, pvf_arr, pv_rev_mid, pv_rev_low = _compute_regime_unit_economics(
        cands, spec, p
    )
    pvf = float(pvf_arr[0])

    # Normalized ecological/social helper vectors in [0, 1]
    n_carb = cands["b_carbon_tco2e"].to_numpy(dtype=np.float64) / maxima["carbon"]
    n_bio = cands["b_biodiversity_ha_eq"].to_numpy(dtype=np.float64) / maxima["biodiversity"]
    n_conn = cands["b_connectivity_dpc"].to_numpy(dtype=np.float64) / maxima["connectivity"]
    n_res = cands["b_resilience_ha_eq"].to_numpy(dtype=np.float64) / maxima["resilience"]

    is_rip = (
        cands["is_riparian_zone"].fillna(False).to_numpy(dtype=np.float64)
        if "is_riparian_zone" in cands.columns
        else np.zeros(n, dtype=np.float64)
    )
    zones = cands["neighborhood_zone"].to_numpy()
    unique_zones = np.unique(zones)

    base_a = [eff_cost, areas, eff_labor, np.ones(n, dtype=np.float64)]
    base_lb = [-np.inf, -np.inf, -np.inf, float(constraints.min_units)]
    base_ub = [
        float(constraints.max_budget),
        float(constraints.max_area_ha),
        float(constraints.max_labor_days),
        float(constraints.max_units) if constraints.max_units is not None else float(n),
    ]
    # Extra finite resources (water, planting stock, ...) bind every regime identically
    append_extra_cap_rows(base_a, base_lb, base_ub, cands, constraints)

    if spec.optimization_mode == "market_npv":
        unit_npv = pv_rev_mid - eff_cost
        pos_mask = unit_npv > 0.0
        if not np.any(pos_mask):
            mask = np.zeros(n, dtype=bool)
            status = "market_unviable_at_price"
        else:
            # Allow 0..n units among NPV-positive parcels (never force negative-NPV selection)
            a_m = list(base_a)
            lb_m = list(base_lb)
            lb_m[3] = 0.0  # cardinality row: allow selecting zero NPV-positive units
            ub_m = list(base_ub)
            mask, status = _solve_milp_binary(
                c_obj=-np.maximum(unit_npv, 0.0),
                a_rows=a_m,
                lb=lb_m,
                ub=ub_m,
                ub_vars=pos_mask.astype(np.float64),
            )

    elif spec.optimization_mode == "regulated_npv":
        # Private investor maximizes net private return (carbon PV + regulated bio credit
        # minus private share of cost) subject to enforceable riparian & biodiversity floors.
        priv_cost = (1.0 - spec.public_funding_share) * eff_cost
        reg_bio_credit = 0.25 * p.biodiversity_public_value_per_ha_eq * pvf * cands[
            "b_biodiversity_ha_eq"
        ].to_numpy(dtype=np.float64)
        priv_net = pv_rev_mid + reg_bio_credit - priv_cost
        # Shift objective positive for MILP while preserving strict profitability preference
        score = priv_net + 0.05 * np.maximum(pv_rev_mid, 1.0)

        a_r = list(base_a)
        lb_r = list(base_lb)
        ub_r = list(base_ub)

        # Enforceable riparian area floor
        if np.any(is_rip > 0.5):
            denom_ha = max(min(float(constraints.max_area_ha), float(areas.sum())), 1e-9)
            max_rip_share = min(1.0, float((areas * is_rip).sum()) / denom_ha)
            eff_rip_floor = min(p.regulated_riparian_area_floor, 0.85 * max_rip_share)
            if eff_rip_floor > 0.01:
                a_r.append(areas * (is_rip - eff_rip_floor))
                lb_r.append(0.0)
                ub_r.append(np.inf)

        # Enforceable biodiversity floor (capped dynamically to achievable under regime costs)
        bio_vals = cands["b_biodiversity_ha_eq"].to_numpy(dtype=np.float64)
        bio_cap_mask, _ = _solve_milp_binary(-bio_vals, base_a, base_lb, base_ub)
        bio_achievable = float(bio_vals[bio_cap_mask].sum())
        bio_floor = min(p.regulated_biodiversity_floor_frac * maxima["biodiversity"], 0.85 * bio_achievable)
        if bio_floor > 0.0:
            a_r.append(bio_vals)
            lb_r.append(bio_floor)
            ub_r.append(np.inf)

        mask, status = _solve_milp_binary(-score, a_r, lb_r, ub_r)
        if not np.any(mask):
            # Fallback relaxing bio floor slightly if riparian + bio clashed on tiny synthetic grid
            mask, status = _solve_milp_binary(-score, base_a, base_lb, base_ub)
            if np.any(mask):
                status = "optimal_relaxed_floor"

    elif spec.optimization_mode == "public_infrastructure":
        # Public agency optimizes watershed resilience, biodiversity, connectivity, protected buffer
        ws_vals = areas * cands["watershed_beneficiary_score"].to_numpy(dtype=np.float64)
        prot_vals = areas * cands["protected_buffer_score"].to_numpy(dtype=np.float64)
        score = (
            0.32 * n_res
            + 0.28 * n_bio
            + 0.22 * n_conn
            + 0.08 * n_carb
            + 0.06 * ws_vals / max(float(ws_vals.sum()) * 0.20, 1e-6)
            + 0.04 * prot_vals / max(float(prot_vals.sum()) * 0.20, 1e-6)
        )
        mask, status = _solve_milp_binary(-score, base_a, base_lb, base_ub)

    elif spec.optimization_mode == "commons_equity":
        # Polycentric commons: community canopy access + biodiversity + connectivity + dispersion cap
        acc_norm = cands["community_access_ha_eq"].to_numpy(dtype=np.float64) / max(
            float(cands["community_access_ha_eq"].sum()) * 0.20, 1e-6
        )
        score = 0.35 * acc_norm + 0.30 * n_bio + 0.25 * n_conn + 0.10 * n_res
        a_c = list(base_a)
        lb_c = list(base_lb)
        ub_c = list(base_ub)
        if len(unique_zones) >= 4:
            zone_cap = max(
                float(p.commons_max_zone_area_share * constraints.max_area_ha),
                float(np.max(areas)) * 1.05,
            )
            for z in unique_zones:
                zm = zones == z
                if float(areas[zm].sum()) > zone_cap:
                    a_c.append(np.where(zm, areas, 0.0))
                    lb_c.append(-np.inf)
                    ub_c.append(zone_cap)
        mask, status = _solve_milp_binary(-score, a_c, lb_c, ub_c)
        if not np.any(mask):
            mask, status = _solve_milp_binary(-score, base_a, base_lb, base_ub)

    elif spec.optimization_mode == "cooperative_livelihood":
        # Worker-owned co-op: balanced 4D ecology + living-wage local livelihood multiplier
        local_wage_income = eff_labor * spec.daily_wage * spec.local_retention_share
        wage_norm = local_wage_income / max(float(local_wage_income.sum()) * 0.20, 1e-6)
        score = 0.20 * n_carb + 0.22 * n_bio + 0.20 * n_conn + 0.18 * n_res + 0.20 * wage_norm
        mask, status = _solve_milp_binary(-score, base_a, base_lb, base_ub)

    elif spec.optimization_mode == "participatory_minimax":
        mask, status = _solve_participatory_minimax(
            cands=cands,
            eff_cost=eff_cost,
            eff_labor=eff_labor,
            constraints=constraints,
            eco_maxima=maxima,
            params=p,
            max_zone_area_share=p.participatory_max_zone_area_share,
        )
    else:
        raise ValueError(f"Unknown optimization_mode: {spec.optimization_mode!r}")

    solve_sec = time.perf_counter() - t0
    return _evaluate_regime_solution(
        cands=cands,
        spec=spec,
        mask=mask,
        status=status,
        eff_cost=eff_cost,
        eff_labor=eff_labor,
        pvf=pvf,
        pv_rev_mid=pv_rev_mid,
        pv_rev_low=pv_rev_low,
        eco_maxima=maxima,
        params=p,
        solve_sec=solve_sec,
    )


def _evaluate_regime_solution(
    cands: gpd.GeoDataFrame,
    spec: RegimeSpec,
    mask: np.ndarray,
    status: str,
    eff_cost: np.ndarray,
    eff_labor: np.ndarray,
    pvf: float,
    pv_rev_mid: np.ndarray,
    pv_rev_low: np.ndarray,
    eco_maxima: dict[str, float],
    params: GovernanceParams,
    solve_sec: float,
) -> RegimeResult:
    sel = cands.loc[mask]
    n_sel = int(mask.sum())
    area_ha = float(sel["restorable_area_ha"].sum()) if n_sel else 0.0
    total_cost = float(eff_cost[mask].sum()) if n_sel else 0.0
    total_labor = float(eff_labor[mask].sum()) if n_sel else 0.0

    c_low = float(sel["b_carbon_tco2e_low"].sum()) if n_sel else 0.0
    c_mid = float(sel["b_carbon_tco2e"].sum()) if n_sel else 0.0
    c_high = float(sel["b_carbon_tco2e_high"].sum()) if n_sel else 0.0
    bio = float(sel["b_biodiversity_ha_eq"].sum()) if n_sel else 0.0
    conn = float(sel["b_connectivity_dpc"].sum()) if n_sel else 0.0
    resil = float(sel["b_resilience_ha_eq"].sum()) if n_sel else 0.0

    c_pct = round(100.0 * c_mid / eco_maxima["carbon"], 1)
    b_pct = round(100.0 * bio / eco_maxima["biodiversity"], 1)
    k_pct = round(100.0 * conn / eco_maxima["connectivity"], 1)
    r_pct = round(100.0 * resil / eco_maxima["resilience"], 1)
    min_eco = round(min(c_pct, b_pct, k_pct, r_pct), 1)
    mean_eco = round(0.25 * (c_pct + b_pct + k_pct + r_pct), 1)

    pv_rev_m = float(pv_rev_mid[mask].sum()) if n_sel else 0.0
    pv_rev_l = float(pv_rev_low[mask].sum()) if n_sel else 0.0
    npv_m = pv_rev_m - total_cost
    npv_l = pv_rev_l - total_cost

    # Social benefit PV uses a uniform 2% social discount rate across all regimes for fair comparison
    social_pvf = present_value_factor(0.02, params.time_horizon_years)
    social_ben = (
        c_mid * params.social_cost_of_carbon_per_tco2e * social_pvf
        + bio * params.biodiversity_public_value_per_ha_eq
        + resil * params.resilience_public_value_per_ha_eq
    )
    social_bcr = social_ben / total_cost if total_cost > 1e-6 else 0.0

    gini, zones_served = compute_spatial_gini(
        cands["neighborhood_zone"].to_numpy(),
        cands["restorable_area_ha"].to_numpy(dtype=np.float64),
        mask,
    )

    deficit_mask = cands["is_canopy_deficit_community"].to_numpy(dtype=bool) & mask
    deficit_area = float(cands.loc[deficit_mask, "restorable_area_ha"].sum()) if n_sel else 0.0
    deficit_share = 100.0 * deficit_area / area_ha if area_ha > 1e-6 else 0.0
    mean_dist_u = float(sel["dist_to_urban_m"].mean()) if n_sel else float("nan")
    comm_acc_ha = float(sel["community_access_ha_eq"].sum()) if n_sel else 0.0

    is_rip_sel = (
        sel["is_riparian_zone"].fillna(False).to_numpy(dtype=bool)
        if (n_sel and "is_riparian_zone" in sel.columns)
        else np.zeros(n_sel, dtype=bool)
    )
    rip_area = float(sel.loc[is_rip_sel, "restorable_area_ha"].sum()) if n_sel else 0.0
    rip_share = 100.0 * rip_area / area_ha if area_ha > 1e-6 else 0.0

    wage_bill = total_labor * spec.daily_wage
    retained_income = wage_bill * spec.local_retention_share
    downside_pct = 100.0 * (c_mid - c_low) / c_mid if c_mid > 1e-6 else 0.0

    return RegimeResult(
        regime_id=spec.regime_id,
        label=spec.label,
        short_label=spec.short_label,
        status=status,
        selected_unit_ids=[int(u) for u in sel["unit_id"].tolist()] if n_sel else [],
        selected_mask=mask,
        n_units_selected=n_sel,
        total_area_ha=round(area_ha, 2),
        carbon_tco2e_low=round(c_low, 1),
        carbon_tco2e_mid=round(c_mid, 1),
        carbon_tco2e_high=round(c_high, 1),
        carbon_pct_of_max=c_pct,
        biodiversity_ha_eq=round(bio, 2),
        biodiversity_pct_of_max=b_pct,
        connectivity_dpc=round(conn, 4),
        connectivity_pct_of_max=k_pct,
        resilience_ha_eq=round(resil, 2),
        resilience_pct_of_max=r_pct,
        min_ecological_pct=min_eco,
        mean_ecological_pct=mean_eco,
        effective_total_cost=round(total_cost, 2),
        cost_per_ha=round(total_cost / area_ha, 2) if area_ha > 1e-6 else 0.0,
        cost_per_tco2e=round(total_cost / c_mid, 2) if c_mid > 1e-6 else 0.0,
        public_cost=round(total_cost * spec.public_funding_share, 2),
        private_or_community_cost=round(total_cost * (1.0 - spec.public_funding_share), 2),
        discount_rate=spec.discount_rate,
        pv_factor_30yr=round(pvf, 4),
        pv_carbon_revenue_mid=round(pv_rev_m, 2),
        npv_market_mid=round(npv_m, 2),
        npv_market_cqr_low=round(npv_l, 2),
        social_benefit_pv_mid=round(social_ben, 2),
        social_benefit_cost_ratio=round(social_bcr, 2),
        spatial_gini_share=round(gini, 4),
        zones_served_pct=round(zones_served, 1),
        canopy_deficit_area_ha=round(deficit_area, 2),
        canopy_deficit_area_share_pct=round(deficit_share, 1),
        mean_dist_to_urban_m=round(mean_dist_u, 1) if math.isfinite(mean_dist_u) else 0.0,
        community_access_ha_eq=round(comm_acc_ha, 2),
        total_labor_days=round(total_labor, 1),
        fte_job_years=round(total_labor / params.fte_days_per_year, 2),
        daily_wage=spec.daily_wage,
        total_wage_bill=round(wage_bill, 2),
        local_retention_pct=round(100.0 * spec.local_retention_share, 1),
        locally_retained_income=round(retained_income, 2),
        decision_authority=spec.decision_authority,
        ai_transparency_standard=spec.ai_transparency_standard,
        uncertainty_disclosure=spec.uncertainty_disclosure,
        enforceable_ecological_floor=spec.enforceable_ecological_floor,
        enforceable_equity_guardrail=spec.enforceable_equity_guardrail,
        carbon_downside_risk_pct=round(downside_pct, 1),
        riparian_area_share_pct=round(rip_share, 1),
        pathway_breakdown=sel["restoration_pathway"].value_counts().to_dict() if n_sel else {},
        solve_sec=round(solve_sec, 4),
        analytical_role=spec.analytical_role,
    )


def results_to_comparison_df(results: dict[str, RegimeResult]) -> pd.DataFrame:
    """Convert regime solutions into a tidy multi-criterion comparison table."""
    rows = []
    for res in results.values():
        d = asdict(res)
        d.pop("selected_unit_ids")
        d.pop("selected_mask")
        d["pathway_breakdown"] = json.dumps(d["pathway_breakdown"])
        rows.append(d)
    return pd.DataFrame(rows)


def compute_regime_jaccard_matrix(results: dict[str, RegimeResult]) -> pd.DataFrame:
    """Pairwise Jaccard spatial overlap across governance regimes."""
    keys = list(results.keys())
    mat = np.zeros((len(keys), len(keys)), dtype=np.float64)
    for i, ki in enumerate(keys):
        mi = results[ki].selected_mask
        for j, kj in enumerate(keys):
            mj = results[kj].selected_mask
            union = int(np.sum(mi | mj))
            mat[i, j] = float(np.sum(mi & mj)) / union if union > 0 else (1.0 if i == j else 0.0)
    return pd.DataFrame(np.round(mat, 3), index=keys, columns=keys)


def run_carbon_price_and_discount_sweep(
    cands: gpd.GeoDataFrame,
    constraints: ResourceConstraints,
    eco_maxima: dict[str, float],
    base_params: GovernanceParams | None = None,
    carbon_prices: tuple[float, ...] = (25.0, 45.0, 65.0, 80.0, 100.0, 120.0, 150.0, 180.0),
    discount_rates: tuple[float, ...] = (0.02, 0.055, 0.08),
) -> pd.DataFrame:
    """Test whether high carbon prices or low discount rates fix market externalities."""
    p0 = base_params or GovernanceParams()
    market_spec = DEFAULT_REGIME_SPECS[0]
    reg_spec = DEFAULT_REGIME_SPECS[1]
    rows: list[dict[str, Any]] = []

    for r in discount_rates:
        for price in carbon_prices:
            p_cur = GovernanceParams(
                **{**asdict(p0), "carbon_price_per_tco2e": float(price)}
            )
            for base_spec in (market_spec, reg_spec):
                spec_cur = RegimeSpec(**{**asdict(base_spec), "discount_rate": float(r)})
                res = solve_governance_regime(
                    cands, spec_cur, constraints, params=p_cur, eco_maxima=eco_maxima
                )
                rows.append(
                    {
                        "regime_id": res.regime_id,
                        "short_label": res.short_label,
                        "discount_rate": r,
                        "carbon_price_per_tco2e": price,
                        "status": res.status,
                        "n_units_selected": res.n_units_selected,
                        "total_area_ha": res.total_area_ha,
                        "effective_total_cost": res.effective_total_cost,
                        "carbon_tco2e_mid": res.carbon_tco2e_mid,
                        "carbon_pct_of_max": res.carbon_pct_of_max,
                        "biodiversity_pct_of_max": res.biodiversity_pct_of_max,
                        "connectivity_pct_of_max": res.connectivity_pct_of_max,
                        "resilience_pct_of_max": res.resilience_pct_of_max,
                        "min_ecological_pct": res.min_ecological_pct,
                        "spatial_gini_share": res.spatial_gini_share,
                        "canopy_deficit_area_share_pct": res.canopy_deficit_area_share_pct,
                        "npv_market_mid": res.npv_market_mid,
                        "npv_market_cqr_low": res.npv_market_cqr_low,
                    }
                )
    return pd.DataFrame(rows)


def apply_sovereignty_consent_mask(
    cands: gpd.GeoDataFrame,
    cfg: StudyAreaConfig,
    mask_geojson_path: str | Path | None = None,
    illustrative_corridor_test: bool = False,
    illustrative_fraction: float = 0.20,
) -> tuple[gpd.GeoDataFrame, dict[str, Any]]:
    """Apply an upstream jurisdictional FPIC / sovereignty boundary mask.

    Indigenous sovereignty is treated strictly as an upstream jurisdictional
    boundary condition (hard exclusion without consent), NEVER as a numeric
    slider weight inside Western utility optimization.
    """
    out = cands.copy()
    path_str = str(mask_geojson_path) if mask_geojson_path else cfg.sovereignty_mask_geojson

    if path_str and Path(path_str).exists():
        mask_gdf = gpd.read_file(path_str)
        if mask_gdf.crs is None:
            mask_gdf = mask_gdf.set_crs(epsg=4326)
        if out.crs is not None:
            mask_gdf = mask_gdf.to_crs(out.crs)
        union_geom = mask_gdf.geometry.union_all()
        excl = out.geometry.intersects(union_geom).to_numpy(dtype=bool)
        out["sovereignty_consent_excluded"] = excl
        meta = {
            "mode": "nation_supplied_geojson",
            "is_illustrative_boundary": False,
            "source_path": path_str,
            "n_excluded_units": int(excl.sum()),
            "excluded_area_ha": round(float(out.loc[excl, "restorable_area_ha"].sum()), 2),
            "territorial_context": cfg.territorial_context,
            "note": (
                "Units intersecting the provided sovereign boundary mask are hard-excluded "
                "upstream of all 6 governance regimes."
            ),
        }
        return out, meta

    if illustrative_corridor_test:
        # Explicitly synthetic sensitivity test showing mathematical impact of a
        # jurisdictional FPIC boundary along the northern watershed sector.
        y_thresh = float(np.quantile(out["centroid_y"].to_numpy(), 1.0 - illustrative_fraction))
        excl = out["centroid_y"].to_numpy() >= y_thresh
        out["sovereignty_consent_excluded"] = excl
        meta = {
            "mode": "illustrative_fpic_sensitivity_test",
            "is_illustrative_boundary": True,
            "source_path": None,
            "n_excluded_units": int(excl.sum()),
            "excluded_area_ha": round(float(out.loc[excl, "restorable_area_ha"].sum()), 2),
            "territorial_context": cfg.territorial_context,
            "note": (
                "SYNTHETIC SENSITIVITY TEST ONLY (not an actual Indigenous territorial boundary): "
                "models a hypothetical northern 20% consent-pending watershed sector to measure "
                "how upstream FPIC boundaries shift feasible allocations across all 6 regimes. "
                "For real decisions, supply an authoritative Nation-governed GeoJSON via "
                "cfg.sovereignty_mask_geojson."
            ),
        }
        return out, meta

    out["sovereignty_consent_excluded"] = False
    meta = {
        "mode": "no_external_mask_supplied",
        "is_illustrative_boundary": False,
        "source_path": None,
        "n_excluded_units": 0,
        "excluded_area_ha": 0.0,
        "territorial_context": cfg.territorial_context,
        "note": (
            "No Nation-supplied sovereignty GeoJSON was attached; territorial context is "
            "surfaced explicitly alongside the OCAP(R)/CARE data-governance audit."
        ),
    }
    return out, meta


def run_sovereignty_impact_analysis(
    cands: gpd.GeoDataFrame,
    baseline_results: dict[str, RegimeResult],
    constraints: ResourceConstraints,
    cfg: StudyAreaConfig,
    params: GovernanceParams | None = None,
    eco_maxima: dict[str, float] | None = None,
    mask_geojson_path: str | Path | None = None,
    illustrative_corridor_test: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Measure how honoring an upstream FPIC consent mask reshapes all 6 regimes."""
    masked_cands, mask_meta = apply_sovereignty_consent_mask(
        cands,
        cfg,
        mask_geojson_path=mask_geojson_path,
        illustrative_corridor_test=illustrative_corridor_test,
    )
    consented = masked_cands.loc[~masked_cands["sovereignty_consent_excluded"]].reset_index(drop=True)
    if len(consented) == 0:
        return pd.DataFrame(), mask_meta

    rows = []
    for spec in DEFAULT_REGIME_SPECS:
        base = baseline_results[spec.regime_id]
        post = solve_governance_regime(
            consented,
            spec,
            constraints,
            params=params,
            eco_maxima=eco_maxima,
        )
        # How many units from baseline fell inside the excluded consent zone?
        excl_ids = set(
            masked_cands.loc[masked_cands["sovereignty_consent_excluded"], "unit_id"].tolist()
        )
        displaced = len(set(base.selected_unit_ids) & excl_ids)
        rows.append(
            {
                "regime_id": spec.regime_id,
                "short_label": spec.short_label,
                "baseline_units": base.n_units_selected,
                "units_in_consent_zone": displaced,
                "post_fpic_units": post.n_units_selected,
                "delta_carbon_tco2e": round(post.carbon_tco2e_mid - base.carbon_tco2e_mid, 1),
                "delta_biodiversity_ha_eq": round(
                    post.biodiversity_ha_eq - base.biodiversity_ha_eq, 2
                ),
                "delta_connectivity_dpc": round(
                    post.connectivity_dpc - base.connectivity_dpc, 4
                ),
                "delta_resilience_ha_eq": round(
                    post.resilience_ha_eq - base.resilience_ha_eq, 2
                ),
                "delta_spatial_gini": round(post.spatial_gini_share - base.spatial_gini_share, 4),
                "post_fpic_min_eco_pct": post.min_ecological_pct,
                "post_fpic_status": post.status,
            }
        )
    return pd.DataFrame(rows), mask_meta


def evaluate_ocap_care_readiness(
    cfg: StudyAreaConfig,
    has_nation_sovereignty_mask: bool = False,
    uses_open_global_data: bool = True,
) -> pd.DataFrame:
    """Structured First Nations OCAP(R) & CARE data-sovereignty readiness audit."""
    records = [
        {
            "framework": "OCAP(R)",
            "principle": "Ownership",
            "status": "open_data_limitation" if uses_open_global_data else "requires_nation_protocol",
            "current_pipeline_state": (
                "Uses public global satellite/OSM layers; zero Indigenous Traditional "
                "Ecological Knowledge (TEK) is scraped or stored."
            ),
            "required_for_deployment": (
                "Formal co-ownership / data-sharing agreement with local Indigenous Nations "
                f"({cfg.territorial_context[:95]}...) before incorporating community knowledge."
            ),
        },
        {
            "framework": "OCAP(R)",
            "principle": "Control",
            "status": "addressed_architecturally" if has_nation_sovereignty_mask else "partial_guardrail",
            "current_pipeline_state": (
                "Supports hard upstream sovereignty_mask_geojson exclusion; Indigenous rights "
                "are never collapsed into a numeric optimization slider weight."
            ),
            "required_for_deployment": (
                "Nation-governed authority to approve, veto, or define binding ecological "
                "constraints across every modeling stage."
            ),
        },
        {
            "framework": "OCAP(R)",
            "principle": "Access",
            "status": "addressed_architecturally",
            "current_pipeline_state": (
                "100% open-source codebase and public Google Colab notebooks with zero paywalls "
                "or proprietary API lock-in."
            ),
            "required_for_deployment": (
                "Provide bilingual/accessible community workshops and offline-capable exports "
                "so Nations can inspect and challenge every assumption."
            ),
        },
        {
            "framework": "OCAP(R)",
            "principle": "Possession",
            "status": "partial_guardrail",
            "current_pipeline_state": (
                "All artifacts are local Parquet/CSV/GeoJSON files runnable offline or in "
                "Nation-controlled infrastructure; no telemetry phoning home."
            ),
            "required_for_deployment": (
                "Host any sensitive cultural/ecological overlays exclusively on Nation-controlled "
                "servers, never in public GitHub or cloud buckets."
            ),
        },
        {
            "framework": "CARE",
            "principle": "Collective Benefit",
            "status": "addressed_architecturally",
            "current_pipeline_state": (
                "Explicitly models distributional equity, local wage retention, and community "
                "canopy access alongside biophysical metrics."
            ),
            "required_for_deployment": (
                "Co-design restoration benefit indicators (e.g., medicinal plants, cultural "
                "corridors, youth stewardship jobs) directly with partner Nations."
            ),
        },
        {
            "framework": "CARE",
            "principle": "Authority to Control",
            "status": "addressed_architecturally" if has_nation_sovereignty_mask else "requires_nation_protocol",
            "current_pipeline_state": (
                "Explicit FPIC jurisdictional boundary mechanism built into Phase 0, 5, and 6 "
                "pipelines upstream of all solvers."
            ),
            "required_for_deployment": (
                "Replace illustrative sensitivity masks with authoritative Nation-defined "
                "governance protocols and binding co-management agreements."
            ),
        },
        {
            "framework": "CARE",
            "principle": "Responsibility",
            "status": "addressed_architecturally",
            "current_pipeline_state": (
                "Quantifies GBIF observation bias, CQR carbon uncertainty intervals, and "
                "Layer 3 compute/water/carbon footprint transparently."
            ),
            "required_for_deployment": (
                "Maintain ongoing accountability reporting showing where satellite proxies "
                "diverge from on-the-ground stewardship observations."
            ),
        },
        {
            "framework": "CARE",
            "principle": "Ethics",
            "status": "addressed_architecturally",
            "current_pipeline_state": (
                "Enforces hard grassland/wetland/sovereignty guardrails and frames outputs as "
                "'under these assumptions' rather than technocratic mandates."
            ),
            "required_for_deployment": (
                "Submit any human-participatory or Indigenous-partnered research phase to "
                "institutional REB and community ethics boards prior to fieldwork."
            ),
        },
    ]
    return pd.DataFrame(records)


def run_governance_suite(
    candidates_gdf: gpd.GeoDataFrame,
    cfg: StudyAreaConfig,
    planning_units_gdf: gpd.GeoDataFrame | None = None,
    constraints: ResourceConstraints | None = None,
    params: GovernanceParams | None = None,
    run_sensitivity: bool = True,
    run_sovereignty_test: bool = True,
    layer3_ai_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the complete Phase 6 Governance & Political-Economy Simulator."""
    cons = constraints or ResourceConstraints()
    p = params or GovernanceParams()
    enriched = enrich_candidates_socioeconomic(candidates_gdf, planning_units_gdf, params=p)
    eco_maxima = compute_unconstrained_ecological_maxima(enriched, cons)

    regime_results: dict[str, RegimeResult] = {}
    for spec in DEFAULT_REGIME_SPECS:
        res = solve_governance_regime(
            enriched,
            spec,
            cons,
            params=p,
            eco_maxima=eco_maxima,
        )
        regime_results[spec.regime_id] = res
        enriched[f"sel_{spec.regime_id}"] = res.selected_mask.astype(bool)

    sel_cols = [f"sel_{s.regime_id}" for s in DEFAULT_REGIME_SPECS]
    enriched["regime_consensus_count"] = enriched[sel_cols].sum(axis=1).astype(int)
    eco_cols = [f"sel_{s.regime_id}" for s in DEFAULT_REGIME_SPECS if s.analytical_role == "ecology_led"]
    enriched["ecology_led_consensus_count"] = enriched[eco_cols].sum(axis=1).astype(int)

    comparison_df = results_to_comparison_df(regime_results)
    jaccard_df = compute_regime_jaccard_matrix(regime_results)

    sweep_df = (
        run_carbon_price_and_discount_sweep(
            enriched, cons, eco_maxima=eco_maxima, base_params=p
        )
        if run_sensitivity
        else pd.DataFrame()
    )

    sovereignty_df, sovereignty_meta = (
        run_sovereignty_impact_analysis(
            enriched,
            baseline_results=regime_results,
            constraints=cons,
            cfg=cfg,
            params=p,
            eco_maxima=eco_maxima,
            illustrative_corridor_test=True,
        )
        if run_sovereignty_test
        else (pd.DataFrame(), {})
    )

    has_real_mask = bool(cfg.sovereignty_mask_geojson and Path(cfg.sovereignty_mask_geojson).exists())
    ocap_care_df = evaluate_ocap_care_readiness(cfg, has_nation_sovereignty_mask=has_real_mask)

    summary = {
        "study_id": cfg.id,
        "study_name": cfg.name,
        "territorial_context": cfg.territorial_context,
        "n_candidates": len(enriched),
        "total_eligible_area_ha": round(float(enriched["restorable_area_ha"].sum()), 2),
        "n_canopy_deficit_candidates": int(enriched["is_canopy_deficit_community"].sum()),
        "n_neighborhood_zones": int(enriched["neighborhood_zone"].nunique()),
        "constraints": asdict(cons),
        "governance_params": asdict(p),
        "ecological_reference_maxima": {k: round(v, 4) for k, v in eco_maxima.items()},
        "regimes": comparison_df.drop(columns=["pathway_breakdown"]).to_dict(orient="records"),
        "jaccard_overlap": jaccard_df.to_dict(),
        "regime_roles": {s.regime_id: s.analytical_role for s in DEFAULT_REGIME_SPECS},
        "regime_role_definitions": dict(REGIME_ROLES),
        "ecology_led_consensus_counts": {
            str(k): int(v)
            for k, v in enriched["ecology_led_consensus_count"].value_counts().sort_index().items()
        },
        "regime_consensus_counts": {
            str(k): int(v)
            for k, v in enriched["regime_consensus_count"].value_counts().sort_index().items()
        },
        "sovereignty_analysis": sovereignty_meta,
        "layer3_ai_cost_tag": extract_layer3_cost_tag(layer3_ai_summary),
    }

    return {
        "enriched_candidates": enriched,
        "regime_results": regime_results,
        "comparison_df": comparison_df,
        "jaccard_df": jaccard_df,
        "sensitivity_sweep_df": sweep_df,
        "sovereignty_impact_df": sovereignty_df,
        "sovereignty_meta": sovereignty_meta,
        "ocap_care_df": ocap_care_df,
        "eco_maxima": eco_maxima,
        "summary": summary,
    }


def save_governance_artifacts(
    suite_out: dict[str, Any],
    output_dir: str | Path,
) -> dict[str, Path]:
    """Export Phase 6 governance tables, spatial allocations, and JSON summary."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    p_comp = out / "governance_regime_comparison.csv"
    suite_out["comparison_df"].to_csv(p_comp, index=False)
    paths["comparison_csv"] = p_comp

    p_jac = out / "governance_regime_jaccard.csv"
    suite_out["jaccard_df"].to_csv(p_jac)
    paths["jaccard_csv"] = p_jac

    if not suite_out["sensitivity_sweep_df"].empty:
        p_sw = out / "governance_sensitivity_sweep.csv"
        suite_out["sensitivity_sweep_df"].to_csv(p_sw, index=False)
        paths["sensitivity_csv"] = p_sw

    if not suite_out["sovereignty_impact_df"].empty:
        p_sov = out / "governance_sovereignty_impact.csv"
        suite_out["sovereignty_impact_df"].to_csv(p_sov, index=False)
        paths["sovereignty_csv"] = p_sov

    p_ocap = out / "governance_ocap_care_audit.csv"
    suite_out["ocap_care_df"].to_csv(p_ocap, index=False)
    paths["ocap_care_csv"] = p_ocap

    p_geo = out / "governance_allocations.parquet"
    suite_out["enriched_candidates"].to_parquet(p_geo)
    paths["allocations_parquet"] = p_geo

    p_json = write_json(out / "governance_simulation_summary.json", suite_out["summary"])
    summary = suite_out["summary"]
    log_experiment(
        out,
        "phase6_governance_simulator",
        params={k: summary.get(k) for k in ("constraints", "governance_params", "sovereignty_analysis")},
        metrics={"regimes": summary.get("regimes")},
        artifacts=[p_comp, p_geo, p_json],
    )
    paths["summary_json"] = p_json

    return paths
