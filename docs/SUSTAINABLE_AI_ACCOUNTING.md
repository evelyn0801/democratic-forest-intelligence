# Sustainable Forest AI: Physical Resource Accounting & EIE

This document describes the Layer 3 / Artifact 2 physical compute accounting methodology implemented in `src/dfi/footprint.py` and `notebooks/04_sustainable_forest_ai_audit.ipynb`.

## 1. Physical System Boundaries

Every model family evaluated on buffered spatial splits is audited across four physical resource flows with explicit `low / mid / high` uncertainty intervals:

1. **Facility Electricity ($E_{\text{total}}$, Wh):**
   $$E_{\text{total}} = \text{PUE} \cdot \left(P_{\text{CPU}} + P_{\text{RAM}} + P_{\text{GPU}}\right) \cdot \frac{t_{\text{wall}}}{3600}$$
   - On NVIDIA GPU runtimes (e.g., Google Colab T4/L4), `pynvml` power readings are **sampled continuously** by a background thread during each profiled run and time-averaged (`±10–15%` uncertainty).
   - With the `[sustainability]` extra installed, `profile_callable(..., use_codecarbon=True)` also measures each run with **CodeCarbon** as an independent cross-check of the TDP-based model (offline grid factors via `COMPUTE_REGION_ISO3`).
   - Peak resident memory (`peak_rss_gb`) is also sampled during the run, so transient allocations inside `fit()` are captured rather than only before/after snapshots.
   - On virtualized CPUs where hardware RAPL counters are blocked, active CPU wattage is modeled transparently from process CPU utilization (`psutil`) between idle and TDP power with explicit `0.7×–1.4×` uncertainty bounds.
2. **Operational Electricity Carbon ($C_{\text{op}}$, gCO₂e):** Facility kWh multiplied by regional grid carbon intensity (`low / mid / high` gCO₂e/kWh across 7 grid profiles from `CA-QC` hydro to `CLOUD-US-EAST` and `GLOBAL-AVG`).
3. **Cooling & Grid Water ($W_{\text{op}}$, mL):** Facility kWh multiplied by regional direct + indirect Water Usage Effectiveness (`WUE`, L/kWh, following Li et al. 2023).
4. **Amortized Embodied Hardware Carbon ($C_{\text{emb}}$, gCO₂e):** Server + GPU fabrication emissions amortized over a 4-year (35,040 h) hardware lifecycle weighted by VM host share (following Gupta et al. / Luccioni et al.).

## 2. Ecological Information Efficiency (EIE) & Pareto Dominance

- **Incremental Ecological Skill:** $\Delta\text{Skill}_{\text{RMSE}}(m) = \max\!\left(0,\; 1 - \frac{\text{RMSE}(m)}{\text{RMSE}(\text{DummyBaseline})}\right)$.
- **EIE:** $\text{EIE}_{\text{energy}}(m) = \Delta\text{Skill}_{\text{RMSE}}(m) / E_{\text{total}}(m)$ (analogously per gCO₂e and per mL water).
- **Pareto Frontier:** Models maximizing Buffered Spatial $R^2$ while minimizing facility energy $E_{\text{total}}$. Any model consuming more energy for equal or lower spatial accuracy is flagged strictly **Pareto-dominated**.
- **Constrained Model Selector:** Solves $\max_m R^2(m)$ subject to user-supplied planetary compute caps $E(m) \le E_{\max}$, $C(m) \le C_{\max}$, $W(m) \le W_{\max}$.

## 3. Research-Lifecycle Accounting

`lifecycle_*` columns decompose each model's research cost consistently for energy,
carbon, and water: training time × a transparent hyperparameter-tuning multiplier
(`tuning_multiplier`, user-overridable) **plus** one landscape inference pass. Missing or
failed benchmark rows (`NaN` skill/runtime) are kept in the table but can never be
Pareto-efficient.

## 4. The Layer 3 Computational Cost Tag Contract

Notebook 04 writes `sustainable_ai_audit.json` with `recommended_default_model`
(plus the legacy alias `recommended_model` and the `recommended_model_basis`) and per-model
`model_cost_tags` (`oof_r2`, `energy_wh_mid`, `total_carbon_g_mid`, `water_ml_mid`,
`eie_skill_per_wh`, `is_pareto_efficient`). Every downstream consumer — the Phase 5
optimizer summary, the Phase 6 governance simulator, and the Phase 7 session ledger —
reads it through a single function, `dfi.footprint.extract_layer3_cost_tag()`, which
reports whether the tag was **measured** (`source="layer3_audit"`) or falls back to
documented defaults. This keeps the "computational cost tag" attached to predictions
honest end-to-end.

## 5. When Is Extra Compute Justified?

`attach_skill_uncertainty()` joins the Phase 2/3 paired spatial-block bootstrap intervals to
the footprint table. `extra_compute_justified` is `True` only when a model uses more energy
than its reference **and** its $\Delta R^2$ interval lies entirely above zero. A gain whose
interval includes zero buys no demonstrable ecological information, however much energy,
water, or carbon it costs. This is the empirical test of the thesis question "does a 3%
boost justify a massive increase in compute?".
