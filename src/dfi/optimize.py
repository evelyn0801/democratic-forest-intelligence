"""Multi-Objective Forest Restoration Optimizer (Layers 2 & 4 / Artifact 3).

Formulates forest restoration under finite financial, land, labor, and compute
constraints WITHOUT collapsing ecological values into a single technocratic
score:
- Four distinct, biophysically grounded objectives:
    B(x) = (B_carbon, B_biodiversity, B_connectivity, B_resilience)
- Exact Mixed-Integer Linear Programming (SciPy HiGHS) for Scenarios A-E
  (Carbon-First, Biodiversity-First, Connectivity-First, Resilience-First,
  Balanced Minimax Compromise) and exact 2D epsilon-constraint Pareto curves.
- 4-objective NSGA-II (pymoo) exploring the full 4D non-dominated trade-off
  surface for interactive exploration in Phase 7.
- Uncertainty propagation from Phase 2 Conformalized Quantile Regression (CQR)
  producing selection-stability probabilities ("no-regret" vs. contested units).
"""

from __future__ import annotations

import time
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from dfi.utils import log_experiment, milp_solution_status, write_json

OBJECTIVE_COLS: dict[str, str] = {
    "carbon": "b_carbon_tco2e",
    "biodiversity": "b_biodiversity_ha_eq",
    "connectivity": "b_connectivity_dpc",
    "resilience": "b_resilience_ha_eq",
}

OBJECTIVE_LABELS: dict[str, str] = {
    "carbon": "30-yr Carbon Sequestration (tCO2e)",
    "biodiversity": "Biodiversity Habitat-Eq (ha)",
    "connectivity": "Landscape Connectivity Gain (dPC %)",
    "resilience": "Hydrologic & Climate Resilience (ha-eq)",
}

# Realistic pathway-differentiated restoration costs (currency/ha), crew labor
# (person-days/ha), 30-year carbon realization factors, first-year establishment
# water (m3/ha, watering of planted stock) and planting stock (seedlings/ha).
# All values are transparent, documented assumptions to be overridden with local data.
DEFAULT_PATHWAY_ECONOMICS: dict[str, dict[str, float]] = {
    "assisted_natural_regeneration": {
        "cost_per_ha": 1800.0,
        "labor_days_per_ha": 6.0,
        "carbon_realization_30yr": 0.75,
        "water_m3_per_ha": 0.0,
        "seedlings_per_ha": 400.0,
    },
    "degraded_forest_recovery": {
        "cost_per_ha": 3200.0,
        "labor_days_per_ha": 12.0,
        "carbon_realization_30yr": 0.55,
        "water_m3_per_ha": 10.0,
        "seedlings_per_ha": 800.0,
    },
    "riparian_buffer_restoration": {
        "cost_per_ha": 4800.0,
        "labor_days_per_ha": 16.0,
        "carbon_realization_30yr": 0.85,
        "water_m3_per_ha": 25.0,
        "seedlings_per_ha": 1600.0,
    },
    "active_corridor_reconnection": {
        "cost_per_ha": 6500.0,
        "labor_days_per_ha": 22.0,
        "carbon_realization_30yr": 0.90,
        "water_m3_per_ha": 40.0,
        "seedlings_per_ha": 2000.0,
    },
}


#: Optional community-defined objective (only present when a community-supplied layer is attached)
COMMUNITY_OBJECTIVE_COL = "b_community_priority_ha_eq"

#: Ecology-led default priority weights: biodiversity, connectivity and resilience
#: together outweigh carbon (85% vs 15%). Used by Scenario G, as the starting point
#: for deliberation sliders, and whenever stakeholder feedback leaves weights unset.
CONSERVATION_FIRST_WEIGHTS: dict[str, float] = {
    "carbon": 0.15,
    "biodiversity": 0.35,
    "connectivity": 0.25,
    "resilience": 0.25,
}

#: Reported habitat-priority benefit (only present when a habitat layer is attached)
HABITAT_OBJECTIVE_COL = "b_habitat_priority_ha_eq"

#: Default share of the biodiversity objective taken by a supplied habitat layer
DEFAULT_HABITAT_PRIORITY_SHARE = 0.5

#: Physical resource columns that can be capped through ``ResourceConstraints.extra_caps``
RESOURCE_COLUMNS: dict[str, str] = {
    "water_m3": "unit_water_m3",
    "seedlings": "unit_seedlings",
}

# Plausible range for regional mature-forest aboveground biomass priors (Mg dry matter / ha)
MATURE_AGB_BOUNDS_MG_PER_HA: tuple[float, float] = (30.0, 450.0)


def calibrate_mature_forest_agb(
    audit_doc: dict[str, Any] | None,
    default_mg_per_ha: float = 110.0,
) -> tuple[float, str]:
    """Derive a mature-forest biomass prior for *any* study area from the Phase 0 audit.

    The ~4.6 km Chloris mean is a landscape blend of forest and non-forest, so it
    is scaled by the forest share (and a 1.4 maturity factor) and bounded to
    :data:`MATURE_AGB_BOUNDS_MG_PER_HA`. Returns ``(agb_mg_per_ha, basis)``.
    """
    audit = (audit_doc or {}).get("audit", {}) if isinstance(audit_doc, dict) else {}
    chloris = (audit.get("chloris_biomass_prior") or {}).get("regional_mean_agb_mg_per_ha")
    forest_pct = (audit.get("worldcover") or {}).get("existing_forest_pct")
    if chloris and forest_pct and float(forest_pct) > 5.0:
        lo, hi = MATURE_AGB_BOUNDS_MG_PER_HA
        val = float(np.clip(float(chloris) / (float(forest_pct) / 100.0) * 1.4, lo, hi))
        return val, "chloris_prior_scaled_by_forest_share"
    return float(default_mg_per_ha), "default_temperate_prior (no Chloris/forest audit available)"


@dataclass(frozen=True)
class ResourceConstraints:
    """Explicit finite resource limits governing restoration optimization."""

    max_budget: float = 1_000_000.0
    max_area_ha: float = 300.0
    max_labor_days: float = 4_500.0
    min_units: int = 1
    max_units: int | None = None
    #: Additional finite physical resources, keyed by ``RESOURCE_COLUMNS`` name or by any
    #: per-unit candidate column (e.g., ``{"water_m3": 2500.0, "seedlings": 400_000}``).
    extra_caps: dict[str, float] = field(default_factory=dict)

    @classmethod
    def scaled_to_landscape(
        cls,
        cands: pd.DataFrame,
        area_share: float = 0.25,
        min_units: int = 1,
    ) -> ResourceConstraints:
        """Scale default caps to *this* landscape's eligible restoration area.

        Fixed caps (e.g., 300 ha) are meaningless across study areas: in a small
        custom bounding box they never bind (no trade-offs appear), and in a
        large one they select a handful of units. Here the land cap is
        ``area_share`` of the total eligible restorable area, and budget and
        labor caps are set to what that much land costs at the landscape's
        area-weighted mean pathway cost and labor intensity, so all three
        constraints are comparably tight and trade-offs remain visible.
        """
        if not 0.0 < float(area_share) <= 1.0:
            raise ValueError("area_share must be in (0, 1].")
        area = pd.to_numeric(cands["restorable_area_ha"], errors="coerce").fillna(0.0)
        total_ha = float(area.sum())
        if total_ha <= 0:
            raise ValueError("Candidate table has no restorable area.")
        cap_ha = float(area_share) * total_ha
        if {"unit_cost", "unit_labor_days"}.issubset(cands.columns):
            cost_per_ha = float(cands["unit_cost"].sum()) / total_ha
            labor_per_ha = float(cands["unit_labor_days"].sum()) / total_ha
        else:
            econ = list(DEFAULT_PATHWAY_ECONOMICS.values())
            cost_per_ha = float(np.mean([e["cost_per_ha"] for e in econ]))
            labor_per_ha = float(np.mean([e["labor_days_per_ha"] for e in econ]))

        def _nice(x: float) -> float:
            # Round to 2 significant figures for human-readable caps
            if x <= 0:
                return 0.0
            mag = 10 ** (int(np.floor(np.log10(x))) - 1)
            return float(np.ceil(x / mag) * mag)

        return cls(
            max_budget=_nice(cap_ha * cost_per_ha),
            max_area_ha=_nice(cap_ha),
            max_labor_days=_nice(cap_ha * labor_per_ha),
            min_units=min_units,
        )


@dataclass
class ScenarioSolution:
    """Result of solving a single restoration priority scenario."""

    scenario_id: str
    label: str
    status: str
    selected_unit_ids: list[int]
    selected_mask: np.ndarray
    n_units_selected: int
    total_area_ha: float
    total_cost: float
    total_labor_days: float
    carbon_tco2e_low: float
    carbon_tco2e_mid: float
    carbon_tco2e_high: float
    biodiversity_ha_eq: float
    connectivity_dpc: float
    resilience_ha_eq: float
    pathway_breakdown: dict[str, int]
    solve_sec: float
    community_priority_ha_eq: float = 0.0
    habitat_priority_ha_eq: float = 0.0
    resource_use: dict[str, float] = field(default_factory=dict)


def _minmax_scale(arr: np.ndarray) -> np.ndarray:
    """Robust [0, 1] normalization using 2nd-98th percentiles."""
    a = np.asarray(arr, dtype=np.float64)
    finite = a[np.isfinite(a)]
    if len(finite) == 0:
        return np.zeros_like(a)
    lo, hi = float(np.percentile(finite, 2)), float(np.percentile(finite, 98))
    if hi - lo < 1e-9:
        return np.full_like(a, 0.5)
    return np.clip((np.nan_to_num(a, nan=lo) - lo) / (hi - lo), 0.0, 1.0)


def _priority_scale(arr: np.ndarray) -> np.ndarray:
    """Scale a locally supplied priority layer to [0, 1] without inventing priority.

    Values already in [0, 1] (e.g., ``local_<key>_frac`` coverage shares) are kept
    as they are; other non-negative values are divided by their maximum. Missing
    values and non-positive values mean "no stated priority" (0). Unlike
    :func:`_minmax_scale`, a sparse layer (most units 0) never collapses to a
    uniform 0.5, which would silently erase the layer's signal.
    """
    a = pd.to_numeric(pd.Series(np.asarray(arr).ravel()), errors="coerce").to_numpy(dtype=np.float64)
    a = np.where(np.isfinite(a), np.maximum(a, 0.0), 0.0)
    top = float(a.max()) if len(a) else 0.0
    if top <= 1e-12:
        return np.zeros_like(a)
    if top <= 1.0:
        return a
    return a / top


def build_candidate_optimization_table(
    units_gdf: gpd.GeoDataFrame,
    regional_forest_agb_mg_per_ha: float = 110.0,
    connectivity_col: str = "delta_pc_rel_pct",
    pathway_economics: dict[str, dict[str, float]] | None = None,
    community_priority_col: str | None = None,
    habitat_priority_col: str | None = None,
    habitat_priority_share: float = DEFAULT_HABITAT_PRIORITY_SHARE,
) -> gpd.GeoDataFrame:
    """Compute the 4 biophysical objectives, uncertainty bounds, and costs for candidates.

    ``habitat_priority_col`` optionally names a planning-unit column from a
    supplied layer of *forest-dependent* habitat (species-at-risk or critical
    habitat of forest species, a natural-heritage woodland system, rare forest
    communities), usually ``local_<key>_frac`` from
    ``dfi.local_layers``. Because it records where species actually are, it
    takes ``habitat_priority_share`` (default 50%) of the biodiversity objective,
    the rest coming from the habitat-quality proxy. It therefore shapes every
    scenario and governance regime, not only one. The habitat benefit is also
    reported separately as ``b_habitat_priority_ha_eq``. Open-habitat species
    (grassland birds, alvar or barrens specialists) need the opposite treatment:
    list those layers in ``StudyAreaConfig.protected_open_habitat_layers`` so the
    units are excluded upstream instead of prioritized for trees.

    ``community_priority_col`` optionally names a planning-unit column carrying
    *locally defined* ecological or cultural priorities (higher = higher
    priority), e.g. a layer supplied by an Indigenous Nation, a conservation
    authority, or a community assembly via ``dfi.local_layers``. It becomes a
    separate fifth objective (``b_community_priority_ha_eq``) and Scenario F;
    ``dfi`` never invents these priorities itself.

    Filters strictly to ``is_restoration_candidate == True``, ``restorable_area_ha > 0``,
    and ``sovereignty_excluded == False`` so hard ecological and sovereignty
    guardrails are never violated by the optimizer.
    """
    econ = DEFAULT_PATHWAY_ECONOMICS.copy()
    if pathway_economics:
        econ.update(pathway_economics)

    gdf = units_gdf.copy()
    cand_mask = (
        gdf["is_restoration_candidate"].fillna(False).to_numpy(dtype=bool)
        & (gdf["restorable_area_ha"].fillna(0.0).to_numpy(dtype=np.float64) > 0.0)
    )
    if "sovereignty_excluded" in gdf.columns:
        cand_mask &= ~gdf["sovereignty_excluded"].fillna(False).to_numpy(dtype=bool)

    cands = gdf.loc[cand_mask].reset_index(drop=True)
    if len(cands) == 0:
        raise ValueError("No eligible restoration candidate units found in units_gdf.")

    area_ha = cands["restorable_area_ha"].to_numpy(dtype=np.float64)
    pathways = cands["restoration_pathway"].astype(str).tolist()

    # Pathway unit economics
    cost_per_ha = np.array([econ.get(p, econ["active_corridor_reconnection"])["cost_per_ha"] for p in pathways])
    labor_per_ha = np.array([econ.get(p, econ["active_corridor_reconnection"])["labor_days_per_ha"] for p in pathways])
    carb_real = np.array([econ.get(p, econ["active_corridor_reconnection"])["carbon_realization_30yr"] for p in pathways])

    water_per_ha = np.array([econ.get(p, econ["active_corridor_reconnection"]).get("water_m3_per_ha", 0.0) for p in pathways])
    seed_per_ha = np.array([econ.get(p, econ["active_corridor_reconnection"]).get("seedlings_per_ha", 0.0) for p in pathways])

    cands["unit_cost"] = np.round(area_ha * cost_per_ha, 2)
    cands["unit_labor_days"] = np.round(area_ha * labor_per_ha, 2)
    cands["unit_water_m3"] = np.round(area_ha * water_per_ha, 2)
    cands["unit_seedlings"] = np.round(area_ha * seed_per_ha, 0)

    # 1. B_carbon (tonnes CO2e over 30 years) with CQR Low/Mid/High uncertainty bounds
    # Convert dry biomass (Mg/ha) -> tCO2e/ha via 0.47 (C frac) * (44/12) = 1.7233
    # Bounds span boreal/temperate (~40-150 Mg/ha) through dense tropical moist forest
    # (~300-450 Mg/ha) so tropical study areas are not silently capped at temperate values.
    biome_tco2e_per_ha = (
        float(np.clip(regional_forest_agb_mg_per_ha, MATURE_AGB_BOUNDS_MG_PER_HA[0], MATURE_AGB_BOUNDS_MG_PER_HA[1]))
        * 0.47
        * (44.0 / 12.0)
    )

    if {"site_potential_hv_db", "site_potential_ci_low_db", "site_potential_ci_high_db", "sar_hv_mean_db"}.issubset(
        cands.columns
    ):
        cur_hv = cands["sar_hv_mean_db"].to_numpy(dtype=np.float64)
        pot_mid = cands["site_potential_hv_db"].to_numpy(dtype=np.float64)
        pot_lo = cands["site_potential_ci_low_db"].to_numpy(dtype=np.float64)
        pot_hi = cands["site_potential_ci_high_db"].to_numpy(dtype=np.float64)

        def_mid = np.maximum(0.5, np.nan_to_num(pot_mid - cur_hv, nan=3.0))
        def_lo = np.maximum(0.25, np.nan_to_num(pot_lo - cur_hv, nan=1.5))
        def_hi = np.maximum(def_mid, np.nan_to_num(pot_hi - cur_hv, nan=5.0))
        # Normalize site deficit relative to 75th percentile so site factor centers near 1.0
        ref_def = max(float(np.percentile(def_mid, 75)), 1.0)
        sf_low = np.clip(def_lo / ref_def, 0.25, 1.60)
        sf_mid = np.clip(def_mid / ref_def, 0.35, 1.60)
        sf_high = np.clip(def_hi / ref_def, sf_mid, 1.80)
    else:
        sf_mid = np.ones(len(cands), dtype=np.float64)
        sf_low = np.full(len(cands), 0.75, dtype=np.float64)
        sf_high = np.full(len(cands), 1.25, dtype=np.float64)

    cands["b_carbon_tco2e_low"] = np.round(area_ha * biome_tco2e_per_ha * carb_real * sf_low, 2)
    cands["b_carbon_tco2e"] = np.round(area_ha * biome_tco2e_per_ha * carb_real * sf_mid, 2)
    cands["b_carbon_tco2e_high"] = np.round(area_ha * biome_tco2e_per_ha * carb_real * sf_high, 2)
    cands["carbon_ci_width_tco2e"] = np.round(
        cands["b_carbon_tco2e_high"] - cands["b_carbon_tco2e_low"], 2
    )

    # 2. B_biodiversity (biodiversity-weighted habitat-equivalent ha; strictly avoids biased GBIF!)
    dist_f = cands["mean_dist_to_forest_m"].fillna(300.0).to_numpy(dtype=np.float64)
    core_buff_score = np.exp(-dist_f / 250.0)
    dist_prot = cands["dist_to_protected_m"].fillna(5000.0).to_numpy(dtype=np.float64)
    prot_score = np.exp(-dist_prot / 2000.0)
    het_score = 0.5 * _minmax_scale(cands["tri_mean_m"].to_numpy()) + 0.5 * _minmax_scale(
        cands["shannon_lc_diversity"].to_numpy()
    )
    low_disturb = np.clip(1.0 - cands["built_frac"].fillna(0.0).to_numpy(dtype=np.float64), 0.0, 1.0)
    dist_road = cands["dist_to_road_m"].fillna(200.0).to_numpy(dtype=np.float64)
    road_quiet = _minmax_scale(np.log1p(np.maximum(dist_road, 0.0)))

    bio_quality = (
        0.30 * core_buff_score
        + 0.25 * prot_score
        + 0.25 * het_score
        + 0.10 * low_disturb
        + 0.10 * road_quiet
    )
    cands["bio_proxy_score"] = np.round(bio_quality, 4)
    if habitat_priority_col:
        if habitat_priority_col not in cands.columns:
            raise KeyError(
                f"habitat_priority_col {habitat_priority_col!r} not found; attach the habitat "
                "layer with dfi.local_layers.attach_local_layers() first."
            )
        share = float(habitat_priority_share)
        if not 0.0 <= share <= 1.0:
            raise ValueError(f"habitat_priority_share must be in [0, 1], got {share}.")
        hab = _priority_scale(cands[habitat_priority_col].to_numpy())
        cands["habitat_priority_score"] = np.round(hab, 4)
        cands[HABITAT_OBJECTIVE_COL] = np.round(area_ha * hab, 4)
        cands.attrs["habitat_priority_source_col"] = habitat_priority_col
        cands.attrs["habitat_priority_share"] = share
        bio_quality = (1.0 - share) * bio_quality + share * hab
    cands["bio_quality_score"] = np.round(bio_quality, 4)
    cands["b_biodiversity_ha_eq"] = np.round(area_ha * bio_quality, 4)

    # 3. B_connectivity (exact Phase 1 graph-theoretic marginal delta_PC %)
    if connectivity_col in cands.columns:
        conn_col_use = connectivity_col
    elif "delta_pc_rel_pct" in cands.columns:
        warnings.warn(
            f"Connectivity column {connectivity_col!r} not found; falling back to "
            "'delta_pc_rel_pct' (primary dispersal guild). Re-run Notebook 01's guild "
            "sensitivity cell to optimize for a specific wildlife guild.",
            UserWarning,
            stacklevel=2,
        )
        conn_col_use = "delta_pc_rel_pct"
    else:
        raise KeyError(
            f"No connectivity column found (requested {connectivity_col!r}); run Phase 1 first."
        )
    conn_vals = np.maximum(0.0, cands[conn_col_use].fillna(0.0).to_numpy(dtype=np.float64))
    cands["b_connectivity_dpc"] = np.round(conn_vals, 6)
    cands.attrs["connectivity_source_col"] = conn_col_use

    # 4. B_resilience (hydrologic/riparian buffering + disturbance repair + native seed resilience)
    dist_w = cands["dist_to_waterway_m"].fillna(1500.0).to_numpy(dtype=np.float64)
    riparian_score = np.exp(-dist_w / 250.0)
    twi_score = _minmax_scale(cands["twi_mean"].to_numpy())
    disturb_repair = np.clip(
        cands["disturbed_pixel_frac"].fillna(0.0).to_numpy(dtype=np.float64) * 2.5
        + np.maximum(0.0, cands["dnbr_mean"].fillna(0.0).to_numpy(dtype=np.float64)) * 3.0,
        0.0,
        1.0,
    )
    seed_resilience = np.exp(-dist_f / 200.0)

    res_quality = (
        0.35 * riparian_score
        + 0.25 * twi_score
        + 0.25 * disturb_repair
        + 0.15 * seed_resilience
    )
    cands["resilience_quality_score"] = np.round(res_quality, 4)
    cands["b_resilience_ha_eq"] = np.round(area_ha * res_quality, 4)

    # 5. Optional community-defined priorities (only from a community-supplied layer)
    if community_priority_col:
        if community_priority_col not in cands.columns:
            raise KeyError(
                f"community_priority_col {community_priority_col!r} not found; attach the "
                "community layer with dfi.local_layers.attach_local_layers() first."
            )
        cands["community_priority_score"] = np.round(_priority_scale(cands[community_priority_col].to_numpy()), 4)
        cands[COMMUNITY_OBJECTIVE_COL] = np.round(area_ha * cands["community_priority_score"], 4)
        cands.attrs["community_priority_source_col"] = community_priority_col

    return cands


def _extra_cap_vectors(
    cands: pd.DataFrame, constraints: ResourceConstraints
) -> list[tuple[str, np.ndarray, float]]:
    """Resolve ``constraints.extra_caps`` into ``(column, per-unit vector, cap)`` triples."""
    out: list[tuple[str, np.ndarray, float]] = []
    for key, cap in (constraints.extra_caps or {}).items():
        col = RESOURCE_COLUMNS.get(key, key)
        if col not in cands.columns:
            raise KeyError(f"Resource cap {key!r} needs candidate column {col!r}.")
        out.append((col, pd.to_numeric(cands[col], errors="coerce").fillna(0.0).to_numpy(np.float64), float(cap)))
    return out


def append_extra_cap_rows(
    a_rows: list[np.ndarray],
    lbs: list[float],
    ubs: list[float],
    cands: pd.DataFrame,
    constraints: ResourceConstraints,
    n_aux_vars: int = 0,
) -> None:
    """Append ``extra_caps`` rows (water, seedlings, ...) to MILP constraint lists in place.

    ``n_aux_vars`` zero-pads rows for auxiliary continuous variables (e.g., the
    Chebyshev ``t``/``tau``) placed after the binary unit decisions.
    """
    for _, vec, cap in _extra_cap_vectors(cands, constraints):
        a_rows.append(np.concatenate([vec, np.zeros(n_aux_vars)]) if n_aux_vars else vec)
        lbs.append(-np.inf)
        ubs.append(cap)


def _build_base_milp_constraints(
    cands: gpd.GeoDataFrame,
    constraints: ResourceConstraints,
) -> list[LinearConstraint]:
    """Assemble budget, area, labor, and cardinality MILP constraints."""
    n = len(cands)
    costs = cands["unit_cost"].to_numpy(dtype=np.float64)
    areas = cands["restorable_area_ha"].to_numpy(dtype=np.float64)
    labors = cands["unit_labor_days"].to_numpy(dtype=np.float64)
    ones = np.ones(n, dtype=np.float64)

    a_rows = [costs, areas, labors, ones]
    lb = [-np.inf, -np.inf, -np.inf, float(constraints.min_units)]
    ub = [
        float(constraints.max_budget),
        float(constraints.max_area_ha),
        float(constraints.max_labor_days),
        float(constraints.max_units) if constraints.max_units is not None else float(n),
    ]
    append_extra_cap_rows(a_rows, lb, ub, cands, constraints)
    return [LinearConstraint(np.vstack(a_rows), lb=np.array(lb), ub=np.array(ub))]


def _summarize_solution(
    scenario_id: str,
    label: str,
    status: str,
    x_bin: np.ndarray,
    cands: gpd.GeoDataFrame,
    solve_sec: float,
) -> ScenarioSolution:
    mask = x_bin.astype(bool)
    sel = cands.loc[mask]
    return ScenarioSolution(
        scenario_id=scenario_id,
        label=label,
        status=status,
        selected_unit_ids=[int(u) for u in sel["unit_id"].tolist()],
        selected_mask=mask,
        n_units_selected=int(mask.sum()),
        total_area_ha=round(float(sel["restorable_area_ha"].sum()), 2),
        total_cost=round(float(sel["unit_cost"].sum()), 2),
        total_labor_days=round(float(sel["unit_labor_days"].sum()), 1),
        carbon_tco2e_low=round(float(sel["b_carbon_tco2e_low"].sum()), 1),
        carbon_tco2e_mid=round(float(sel["b_carbon_tco2e"].sum()), 1),
        carbon_tco2e_high=round(float(sel["b_carbon_tco2e_high"].sum()), 1),
        biodiversity_ha_eq=round(float(sel["b_biodiversity_ha_eq"].sum()), 2),
        connectivity_dpc=round(float(sel["b_connectivity_dpc"].sum()), 4),
        resilience_ha_eq=round(float(sel["b_resilience_ha_eq"].sum()), 2),
        pathway_breakdown=sel["restoration_pathway"].value_counts().to_dict(),
        solve_sec=round(solve_sec, 4),
        community_priority_ha_eq=(
            round(float(sel[COMMUNITY_OBJECTIVE_COL].sum()), 2)
            if COMMUNITY_OBJECTIVE_COL in sel.columns
            else 0.0
        ),
        habitat_priority_ha_eq=(
            round(float(sel[HABITAT_OBJECTIVE_COL].sum()), 2)
            if HABITAT_OBJECTIVE_COL in sel.columns
            else 0.0
        ),
        resource_use={
            name: round(float(sel[col].sum()), 1)
            for name, col in RESOURCE_COLUMNS.items()
            if col in sel.columns
        },
    )


def solve_weighted_milp_scenario(
    cands: gpd.GeoDataFrame,
    constraints: ResourceConstraints,
    weights: dict[str, float],
    scenario_id: str = "custom",
    label: str = "Custom Priority",
    extra_lower_bounds: dict[str, float] | None = None,
    carbon_override: np.ndarray | None = None,
) -> ScenarioSolution:
    """Solve exact binary MILP maximizing normalized weighted ecological objectives."""
    n = len(cands)
    obj_arrays = {
        "carbon": carbon_override if carbon_override is not None else cands[OBJECTIVE_COLS["carbon"]].to_numpy(dtype=np.float64),
        "biodiversity": cands[OBJECTIVE_COLS["biodiversity"]].to_numpy(dtype=np.float64),
        "connectivity": cands[OBJECTIVE_COLS["connectivity"]].to_numpy(dtype=np.float64),
        "resilience": cands[OBJECTIVE_COLS["resilience"]].to_numpy(dtype=np.float64),
    }
    if COMMUNITY_OBJECTIVE_COL in cands.columns:
        obj_arrays["community"] = cands[COMMUNITY_OBJECTIVE_COL].to_numpy(dtype=np.float64)
    unknown = set(weights) - set(obj_arrays)
    if unknown:
        raise KeyError(f"Unknown or unavailable objectives in weights: {sorted(unknown)}")

    # Normalize each objective by its positive sum so priority weights are scale-free
    score = np.zeros(n, dtype=np.float64)
    for key, w in weights.items():
        if w == 0.0:
            continue
        arr = obj_arrays[key]
        denom = float(np.sum(np.maximum(arr, 0.0)))
        if denom > 0:
            score += float(w) * (arr / denom)

    lc_list = _build_base_milp_constraints(cands, constraints)
    if extra_lower_bounds:
        for obj_key, min_val in extra_lower_bounds.items():
            lc_list.append(LinearConstraint(obj_arrays[obj_key].reshape(1, -1), lb=[float(min_val)], ub=[np.inf]))

    t0 = time.perf_counter()
    res = milp(
        c=-score,  # scipy milp minimizes
        integrality=np.ones(n, dtype=np.int8),
        bounds=Bounds(lb=np.zeros(n), ub=np.ones(n)),
        constraints=lc_list,
        options={"mip_rel_gap": 0.005, "time_limit": 5.0},
    )
    solve_sec = time.perf_counter() - t0

    status = milp_solution_status(res)
    if status is None:
        return _summarize_solution(
            scenario_id, label, f"infeasible ({res.message})", np.zeros(n, dtype=bool), cands, solve_sec
        )
    x_bin = np.rint(res.x).astype(bool)
    return _summarize_solution(scenario_id, label, status, x_bin, cands, solve_sec)


def solve_minimax_balanced_scenario(
    cands: gpd.GeoDataFrame,
    constraints: ResourceConstraints,
    anchor_maxima: dict[str, float],
    scenario_id: str = "scenario_e_balanced",
    label: str = "Scenario E — Balanced Multi-Objective (Minimax Chebyshev)",
) -> ScenarioSolution:
    """Solve exact Chebyshev Minimax Compromise MILP minimizing worst-case regret.

    Introduces one continuous auxiliary variable ``t >= 0`` representing the
    maximum fractional shortfall ``1 - B_k(x) / B_k*`` across all 4 objectives,
    minimizing ``t - 1e-4 * sum_k (B_k(x) / B_k*)`` (augmented Chebyshev ensures
    strict Pareto efficiency even when multiple portfolios tie on worst regret!).
    """
    n = len(cands)
    keys = ["carbon", "biodiversity", "connectivity", "resilience"]
    obj_mats = [cands[OBJECTIVE_COLS[k]].to_numpy(dtype=np.float64) for k in keys]
    maxima = [max(float(anchor_maxima.get(k, 1.0)), 1e-9) for k in keys]

    # Decision vector z = [x_0, ..., x_{n-1}, t] of length n + 1
    c_vec = np.zeros(n + 1, dtype=np.float64)
    c_vec[-1] = 1.0  # minimize worst-case regret t
    for arr, m_val in zip(obj_mats, maxima):
        c_vec[:n] -= 1e-4 * (arr / m_val)  # augmented Chebyshev tie-breaker

    integrality = np.ones(n + 1, dtype=np.int8)
    integrality[-1] = 0  # t is continuous
    lb_var = np.zeros(n + 1, dtype=np.float64)
    ub_var = np.ones(n + 1, dtype=np.float64)
    ub_var[-1] = 1.0

    # Resource constraints padded with 0 for variable t
    costs = cands["unit_cost"].to_numpy(dtype=np.float64)
    areas = cands["restorable_area_ha"].to_numpy(dtype=np.float64)
    labors = cands["unit_labor_days"].to_numpy(dtype=np.float64)

    rows = [
        np.append(costs, 0.0),
        np.append(areas, 0.0),
        np.append(labors, 0.0),
        np.append(np.ones(n), 0.0),
    ]
    l_b = [-np.inf, -np.inf, -np.inf, float(constraints.min_units)]
    u_b = [
        float(constraints.max_budget),
        float(constraints.max_area_ha),
        float(constraints.max_labor_days),
        float(constraints.max_units) if constraints.max_units is not None else float(n),
    ]
    append_extra_cap_rows(rows, l_b, u_b, cands, constraints, n_aux_vars=1)

    # Chebyshev regret constraints: (B_k(x) / B_k*) + t >= 1.0 for each k
    for arr, m_val in zip(obj_mats, maxima):
        rows.append(np.append(arr / m_val, 1.0))
        l_b.append(1.0)
        u_b.append(np.inf)

    t0 = time.perf_counter()
    res = milp(
        c=c_vec,
        integrality=integrality,
        bounds=Bounds(lb=lb_var, ub=ub_var),
        constraints=LinearConstraint(np.vstack(rows), lb=np.array(l_b), ub=np.array(u_b)),
        options={"mip_rel_gap": 0.005, "time_limit": 8.0},
    )
    solve_sec = time.perf_counter() - t0

    status = milp_solution_status(res)
    if status is None:
        return _summarize_solution(
            scenario_id, label, f"infeasible ({res.message})", np.zeros(n, dtype=bool), cands, solve_sec
        )
    x_bin = np.rint(res.x[:n]).astype(bool)
    return _summarize_solution(scenario_id, label, status, x_bin, cands, solve_sec)


def run_scenarios_a_through_e(
    cands: gpd.GeoDataFrame,
    constraints: ResourceConstraints,
) -> tuple[dict[str, ScenarioSolution], pd.DataFrame, pd.DataFrame]:
    """Solve Scenarios A-E and G (plus F with a community layer) and their Jaccard overlap matrix."""
    # Small lexicographic tie-breaker (1e-4) keeps anchor solutions Pareto-efficient
    sol_a = solve_weighted_milp_scenario(
        cands, constraints,
        {"carbon": 1.0, "biodiversity": 1e-4, "connectivity": 1e-4, "resilience": 1e-4},
        scenario_id="scenario_a_carbon",
        label="Scenario A — Carbon-First",
    )
    sol_b = solve_weighted_milp_scenario(
        cands, constraints,
        {"carbon": 1e-4, "biodiversity": 1.0, "connectivity": 1e-4, "resilience": 1e-4},
        scenario_id="scenario_b_biodiversity",
        label="Scenario B — Biodiversity-First",
    )
    sol_c = solve_weighted_milp_scenario(
        cands, constraints,
        {"carbon": 1e-4, "biodiversity": 1e-4, "connectivity": 1.0, "resilience": 1e-4},
        scenario_id="scenario_c_connectivity",
        label="Scenario C — Connectivity-First",
    )
    sol_d = solve_weighted_milp_scenario(
        cands, constraints,
        {"carbon": 1e-4, "biodiversity": 1e-4, "connectivity": 1e-4, "resilience": 1.0},
        scenario_id="scenario_d_resilience",
        label="Scenario D — Resilience-First",
    )

    anchor_maxima = {
        "carbon": sol_a.carbon_tco2e_mid,
        "biodiversity": sol_b.biodiversity_ha_eq,
        "connectivity": sol_c.connectivity_dpc,
        "resilience": sol_d.resilience_ha_eq,
    }
    sol_e = solve_minimax_balanced_scenario(cands, constraints, anchor_maxima=anchor_maxima)

    # Scenario G: the ecology-led default (biodiversity, connectivity and resilience
    # together outweigh carbon). It is the recommended starting point for deliberation.
    sol_g = solve_weighted_milp_scenario(
        cands, constraints,
        dict(CONSERVATION_FIRST_WEIGHTS),
        scenario_id="scenario_g_conservation_first",
        label="Scenario G — Conservation-First (ecology-led default weights)",
    )

    solutions = {
        "scenario_a_carbon": sol_a,
        "scenario_b_biodiversity": sol_b,
        "scenario_c_connectivity": sol_c,
        "scenario_d_resilience": sol_d,
        "scenario_e_balanced": sol_e,
        "scenario_g_conservation_first": sol_g,
    }
    # Scenario F exists only when a community-supplied priority layer was attached:
    # priorities are locally defined (e.g., by an Indigenous Nation or community
    # assembly), never generated by dfi.
    if COMMUNITY_OBJECTIVE_COL in cands.columns:
        solutions["scenario_f_community"] = solve_weighted_milp_scenario(
            cands,
            constraints,
            {"community": 1.0, "carbon": 1e-4, "biodiversity": 1e-4, "connectivity": 1e-4, "resilience": 1e-4},
            scenario_id="scenario_f_community",
            label="Scenario F — Community-Defined Priorities (locally supplied layer)",
        )

    rows = []
    for s in solutions.values():
        rows.append(
            {
                "scenario_id": s.scenario_id,
                "label": s.label,
                "status": s.status,
                "n_units": s.n_units_selected,
                "area_ha": s.total_area_ha,
                "cost": s.total_cost,
                "labor_days": s.total_labor_days,
                "carbon_tco2e_low": s.carbon_tco2e_low,
                "carbon_tco2e_mid": s.carbon_tco2e_mid,
                "carbon_tco2e_high": s.carbon_tco2e_high,
                "carbon_pct_of_max": round(100.0 * s.carbon_tco2e_mid / max(anchor_maxima["carbon"], 1e-9), 1),
                "biodiversity_ha_eq": s.biodiversity_ha_eq,
                "biodiversity_pct_of_max": round(100.0 * s.biodiversity_ha_eq / max(anchor_maxima["biodiversity"], 1e-9), 1),
                "connectivity_dpc": s.connectivity_dpc,
                "connectivity_pct_of_max": round(100.0 * s.connectivity_dpc / max(anchor_maxima["connectivity"], 1e-9), 1),
                "resilience_ha_eq": s.resilience_ha_eq,
                "resilience_pct_of_max": round(100.0 * s.resilience_ha_eq / max(anchor_maxima["resilience"], 1e-9), 1),
                "community_priority_ha_eq": s.community_priority_ha_eq,
                "habitat_priority_ha_eq": s.habitat_priority_ha_eq,
                **{f"{k}_used": v for k, v in s.resource_use.items()},
                "solve_sec": s.solve_sec,
            }
        )
    summary_df = pd.DataFrame(rows)

    # Spatial Jaccard Overlap Matrix: |S_i ∩ S_j| / |S_i ∪ S_j|
    s_keys = list(solutions.keys())
    jmat = np.ones((len(s_keys), len(s_keys)), dtype=np.float64)
    for i, ki in enumerate(s_keys):
        mi = solutions[ki].selected_mask
        for j, kj in enumerate(s_keys):
            mj = solutions[kj].selected_mask
            union = int(np.logical_or(mi, mj).sum())
            inter = int(np.logical_and(mi, mj).sum())
            jmat[i, j] = round(inter / union, 3) if union > 0 else 0.0
    jaccard_df = pd.DataFrame(jmat, index=s_keys, columns=s_keys)
    return solutions, summary_df, jaccard_df


def compute_epsilon_constraint_frontier(
    cands: gpd.GeoDataFrame,
    constraints: ResourceConstraints,
    primary_obj: str = "carbon",
    secondary_obj: str = "biodiversity",
    n_points: int = 12,
) -> pd.DataFrame:
    """Trace an exact 2D Pareto frontier via the epsilon-constraint MILP method.

    Unlike weighted sums, the epsilon-constraint method discovers every
    non-dominated point even on non-convex discrete integer frontiers.
    """
    sol_prim = solve_weighted_milp_scenario(
        cands, constraints, {primary_obj: 1.0, secondary_obj: 1e-4}, scenario_id="anchor_p"
    )
    sol_sec = solve_weighted_milp_scenario(
        cands, constraints, {secondary_obj: 1.0, primary_obj: 1e-4}, scenario_id="anchor_s"
    )

    def _get_val(sol: ScenarioSolution, key: str) -> float:
        return {
            "carbon": sol.carbon_tco2e_mid,
            "biodiversity": sol.biodiversity_ha_eq,
            "connectivity": sol.connectivity_dpc,
            "resilience": sol.resilience_ha_eq,
        }[key]

    sec_lo = _get_val(sol_prim, secondary_obj)
    sec_hi = _get_val(sol_sec, secondary_obj)
    eps_grid = np.linspace(sec_lo, sec_hi * 0.999, max(3, n_points))

    rows = []
    for idx, eps in enumerate(eps_grid):
        sol = solve_weighted_milp_scenario(
            cands,
            constraints,
            {primary_obj: 1.0, secondary_obj: 1e-4},
            scenario_id=f"eps_{idx}",
            extra_lower_bounds={secondary_obj: float(eps)},
        )
        if sol.status not in {"optimal", "time_limit_feasible"}:
            continue
        rows.append(
            {
                "step": idx,
                "epsilon_min_secondary": round(float(eps), 4),
                primary_obj: _get_val(sol, primary_obj),
                secondary_obj: _get_val(sol, secondary_obj),
                "carbon_tco2e_low": sol.carbon_tco2e_low,
                "carbon_tco2e_mid": sol.carbon_tco2e_mid,
                "carbon_tco2e_high": sol.carbon_tco2e_high,
                "biodiversity_ha_eq": sol.biodiversity_ha_eq,
                "connectivity_dpc": sol.connectivity_dpc,
                "resilience_ha_eq": sol.resilience_ha_eq,
                "area_ha": sol.total_area_ha,
                "cost": sol.total_cost,
                "labor_days": sol.total_labor_days,
                "n_units": sol.n_units_selected,
                "solver_status": sol.status,
            }
        )
    return pd.DataFrame(rows)


def compute_nsga2_4obj_frontier(
    cands: gpd.GeoDataFrame,
    constraints: ResourceConstraints,
    pop_size: int = 80,
    n_gen: int = 60,
    seed: int = 42,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Explore the 4D non-dominated Pareto surface with NSGA-II (pymoo).

    Seeds the initial population with heuristic priority-sorted feasible
    portfolios so NSGA-II converges rapidly and cleanly even over 800+ binary
    decision variables in free Colab runtimes.
    """
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.core.problem import Problem
    from pymoo.operators.crossover.ux import UniformCrossover
    from pymoo.operators.mutation.bitflip import BitflipMutation
    from pymoo.optimize import minimize

    n = len(cands)
    costs = cands["unit_cost"].to_numpy(dtype=np.float64)
    areas = cands["restorable_area_ha"].to_numpy(dtype=np.float64)
    labors = cands["unit_labor_days"].to_numpy(dtype=np.float64)
    b_carb = cands["b_carbon_tco2e"].to_numpy(dtype=np.float64)
    b_bio = cands["b_biodiversity_ha_eq"].to_numpy(dtype=np.float64)
    b_conn = cands["b_connectivity_dpc"].to_numpy(dtype=np.float64)
    b_res = cands["b_resilience_ha_eq"].to_numpy(dtype=np.float64)

    obj_norm = np.vstack(
        [
            b_carb / max(b_carb.sum(), 1e-9),
            b_bio / max(b_bio.sum(), 1e-9),
            b_conn / max(b_conn.sum(), 1e-9),
            b_res / max(b_res.sum(), 1e-9),
        ]
    )

    # All finite resources as one matrix: budget, land, labor + any extra caps (water, ...)
    res_mat = np.vstack([costs, areas, labors] + [v for _, v, _ in _extra_cap_vectors(cands, constraints)])
    res_caps = np.array(
        [constraints.max_budget, constraints.max_area_ha, constraints.max_labor_days]
        + [c for _, _, c in _extra_cap_vectors(cands, constraints)],
        dtype=np.float64,
    )

    # Smart feasible seeding via random simplex weights + greedy knapsack fill
    rng = np.random.default_rng(seed)
    init_pop = np.zeros((pop_size, n), dtype=bool)
    for p_idx in range(pop_size):
        w = rng.dirichlet(np.ones(4))
        score_per_cost = (w @ obj_norm) / np.maximum(costs, 1.0)
        order = np.argsort(-score_per_cost)
        used = np.zeros(len(res_caps), dtype=np.float64)
        target_fill = rng.uniform(0.65, 1.0)
        for u in order:
            if np.all(used + res_mat[:, u] <= res_caps * target_fill):
                init_pop[p_idx, u] = True
                used += res_mat[:, u]

    class _ForestRestorationProblem(Problem):
        def __init__(self) -> None:
            super().__init__(n_var=n, n_obj=4, n_ieq_constr=len(res_caps), xl=0, xu=1, vtype=bool)

        def _evaluate(self, x: np.ndarray, out: dict[str, Any], *args: Any, **kwargs: Any) -> None:
            xb = x.astype(np.float64)
            # pymoo minimizes objectives -> negate ecological benefits
            out["F"] = np.column_stack(
                [-(xb @ b_carb), -(xb @ b_bio), -(xb @ b_conn), -(xb @ b_res)]
            )
            # Constraints g(x) <= 0 for every finite resource
            out["G"] = xb @ res_mat.T - res_caps

    algo = NSGA2(
        pop_size=pop_size,
        sampling=init_pop,
        crossover=UniformCrossover(prob=0.8),
        # prob = probability an offspring is mutated at all; prob_var = per-bit flip
        # probability (~2 expected flips per portfolio). Passing the per-bit rate as
        # ``prob`` would leave >99% of offspring unmutated on 800-variable problems.
        mutation=BitflipMutation(prob=1.0, prob_var=min(2.0 / max(n, 1), 0.05)),
        eliminate_duplicates=True,
    )
    res = minimize(_ForestRestorationProblem(), algo, ("n_gen", n_gen), seed=seed, verbose=False)

    X_opt = res.X
    if X_opt is None or len(X_opt) == 0:
        return pd.DataFrame(), np.zeros((0, n), dtype=bool)
    if X_opt.ndim == 1:
        X_opt = X_opt.reshape(1, -1)
    X_bin = X_opt.astype(bool)

    # Filter strictly feasible rows just in case
    feas = np.all(X_bin.astype(np.float64) @ res_mat.T <= res_caps + 1e-6, axis=1)
    X_bin = X_bin[feas]
    rows = []
    for k, mask in enumerate(X_bin):
        sol = _summarize_solution(f"nsga2_{k}", f"Pareto Portfolio #{k+1}", "non_dominated", mask, cands, 0.0)
        rows.append(
            {
                "portfolio_id": k,
                "n_units": sol.n_units_selected,
                "area_ha": sol.total_area_ha,
                "cost": sol.total_cost,
                "labor_days": sol.total_labor_days,
                "carbon_tco2e_low": sol.carbon_tco2e_low,
                "carbon_tco2e_mid": sol.carbon_tco2e_mid,
                "carbon_tco2e_high": sol.carbon_tco2e_high,
                "biodiversity_ha_eq": sol.biodiversity_ha_eq,
                "connectivity_dpc": sol.connectivity_dpc,
                "resilience_ha_eq": sol.resilience_ha_eq,
            }
        )
    return pd.DataFrame(rows), X_bin


def evaluate_uncertainty_robustness(
    cands: gpd.GeoDataFrame,
    constraints: ResourceConstraints,
    weights: dict[str, float] | None = None,
    n_draws: int = 30,
    seed: int = 42,
) -> pd.DataFrame:
    """Propagate Phase 2 CQR carbon uncertainty into restoration unit selection stability.

    Draws ``n_draws`` realizations of unit-level carbon sequestration uniformly
    inside each unit's 90% CQR interval ``[b_carbon_tco2e_low, b_carbon_tco2e_high]``
    and solves the exact MILP each time. Units with ``selection_prob >= 0.80``
    are robust "no-regret" sites; intermediate probabilities expose decision risk.
    ``weights`` default to the ecology-led :data:`CONSERVATION_FIRST_WEIGHTS`.
    """
    w = weights or dict(CONSERVATION_FIRST_WEIGHTS)
    rng = np.random.default_rng(seed)
    lo = cands["b_carbon_tco2e_low"].to_numpy(dtype=np.float64)
    hi = cands["b_carbon_tco2e_high"].to_numpy(dtype=np.float64)

    counts = np.zeros(len(cands), dtype=np.int32)
    for d in range(n_draws):
        carb_draw = rng.uniform(lo, hi)
        sol = solve_weighted_milp_scenario(
            cands, constraints, weights=w, scenario_id=f"mc_{d}", carbon_override=carb_draw
        )
        counts += sol.selected_mask.astype(np.int32)

    probs = counts / float(max(n_draws, 1))
    tier = np.where(
        probs >= 0.80,
        "robust_no_regret",
        np.where(probs >= 0.20, "uncertain_sensitive", "rarely_selected"),
    )
    return pd.DataFrame(
        {
            "unit_id": cands["unit_id"].to_numpy(),
            "selection_prob_uq": np.round(probs, 3),
            "robustness_tier": tier,
        }
    )


FEEDBACK_SCHEMA = "dfi.stakeholder_feedback/v1"


def apply_stakeholder_feedback(
    cands: gpd.GeoDataFrame,
    feedback: dict[str, Any],
    base_constraints: ResourceConstraints | None = None,
) -> tuple[gpd.GeoDataFrame, ResourceConstraints, dict[str, float], dict[str, Any]]:
    """Close the democratic feedback loop: turn a deliberated proposal into new constraints.

    ``feedback`` is the JSON record exported by
    :meth:`dfi.prototype.DeliberationSession.export_feedback_constraints`
    (``stakeholder_feedback.json``). Stakeholder choices become *constraints and
    inputs* for the next optimization pass, never an automated decision:

    - units excluded upstream during deliberation (FPIC/sovereignty, grassland
      precaution) are removed from the candidate set;
    - the deliberated resource caps replace the defaults;
    - risk-averse ("CQR lower bound") carbon replaces median carbon if chosen;
    - the deliberated objective weights are returned for scenario re-solving.

    Returns ``(filtered_candidates, constraints, weights, provenance)``.
    """
    if not isinstance(feedback, dict) or feedback.get("schema") != FEEDBACK_SCHEMA:
        raise ValueError(f"Unsupported stakeholder feedback payload (expected {FEEDBACK_SCHEMA}).")
    base = base_constraints or ResourceConstraints()
    caps = feedback.get("resource_constraints", {}) or {}
    constraints = ResourceConstraints(
        max_budget=float(caps.get("max_budget", base.max_budget)),
        max_area_ha=float(caps.get("max_area_ha", base.max_area_ha)),
        max_labor_days=float(caps.get("max_labor_days", base.max_labor_days)),
        min_units=base.min_units,
        max_units=base.max_units,
        extra_caps={**base.extra_caps, **(caps.get("extra_caps") or {})},
    )

    excluded = {int(u) for u in feedback.get("excluded_unit_ids", []) or []}
    keep = ~cands["unit_id"].astype(int).isin(excluded)
    out = cands.loc[keep].reset_index(drop=True).copy()
    if len(out) == 0:
        raise ValueError("Stakeholder feedback excludes every candidate unit.")

    carbon_mode = str(feedback.get("carbon_mode", "median"))
    if carbon_mode == "cqr_lower_bound" and "b_carbon_tco2e_low" in out.columns:
        out["b_carbon_tco2e_median_original"] = out["b_carbon_tco2e"]
        out["b_carbon_tco2e"] = out["b_carbon_tco2e_low"]

    raw_w = feedback.get("objective_weights", {}) or {}
    weights = {k: max(0.0, float(raw_w.get(k, CONSERVATION_FIRST_WEIGHTS[k]))) for k in OBJECTIVE_COLS}
    if float(raw_w.get("community", 0.0)) > 0 and COMMUNITY_OBJECTIVE_COL in out.columns:
        weights["community"] = float(raw_w["community"])
    total = sum(weights.values())
    weights = (
        {k: v / total for k, v in weights.items()} if total > 0 else dict(CONSERVATION_FIRST_WEIGHTS)
    )

    provenance = {
        "schema": FEEDBACK_SCHEMA,
        "proposal_name": feedback.get("proposal_name"),
        "regime_id": feedback.get("regime_id"),
        "n_units_excluded_by_feedback": int((~keep).sum()),
        "carbon_mode": carbon_mode,
        "objective_weights": weights,
        "constraints": asdict(constraints),
    }
    return out, constraints, weights, provenance


def save_optimization_artifacts(
    study_id: str,
    cands_enriched: gpd.GeoDataFrame,
    scenarios_df: pd.DataFrame,
    jaccard_df: pd.DataFrame,
    pareto_2d_df: pd.DataFrame,
    nsga2_df: pd.DataFrame,
    nsga2_masks: np.ndarray,
    constraints: ResourceConstraints,
    summary_payload: dict[str, Any],
    output_dir: str | Path,
) -> dict[str, Path]:
    """Persist Phase 5 Pareto portfolios, Scenario A-E maps, and robustness outputs."""
    out_dir = Path(output_dir) / study_id
    out_dir.mkdir(parents=True, exist_ok=True)

    cands_path = out_dir / "optimization_candidates.parquet"
    scen_path = out_dir / "scenarios_a_to_e.csv"
    jacc_path = out_dir / "scenario_jaccard_overlap.csv"
    p2d_path = out_dir / "pareto_2d_epsilon.csv"
    nsga_path = out_dir / "pareto_4d_nsga2.csv"
    masks_path = out_dir / "pareto_4d_nsga2_masks.npz"
    summary_path = out_dir / "restoration_optimizer_summary.json"

    cands_enriched.to_parquet(cands_path)
    scenarios_df.to_csv(scen_path, index=False)
    jaccard_df.to_csv(jacc_path)
    pareto_2d_df.to_csv(p2d_path, index=False)
    nsga2_df.to_csv(nsga_path, index=False)
    np.savez_compressed(
        masks_path,
        unit_ids=cands_enriched["unit_id"].to_numpy(),
        masks=nsga2_masks.astype(np.uint8),
    )
    payload = {"constraints": asdict(constraints), **summary_payload}
    write_json(summary_path, payload)
    log_experiment(
        out_dir,
        "phase5_restoration_optimizer",
        params={"constraints": asdict(constraints), **{k: summary_payload.get(k) for k in ("connectivity_guild", "regional_forest_agb_mg_per_ha", "stakeholder_feedback")}},
        metrics={"scenarios": summary_payload.get("scenarios_a_to_e")},
        artifacts=[cands_path, scen_path, summary_path],
    )

    return {
        "candidates": cands_path,
        "scenarios": scen_path,
        "jaccard": jacc_path,
        "pareto_2d": p2d_path,
        "pareto_4d": nsga_path,
        "pareto_4d_masks": masks_path,
        "summary": summary_path,
    }
