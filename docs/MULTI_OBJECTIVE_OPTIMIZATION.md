# Multi-Objective Forest Restoration Optimization (Artifact 3)

This document specifies the Phase 5 optimization framework in `src/dfi/optimize.py` and `notebooks/05_multi_objective_restoration_optimizer.ipynb`.

## 1. Decision Variables & Hard Ecological Guardrails

Let $x_i \in \{0, 1\}$ denote the binary restoration decision for eligible planning unit $i \in \mathcal{U}_{\text{cand}}$ with restorable area $a_i > 0$ (ha). Units classified as wetlands, mangroves, water, built-up cores, intact core forest, policy-gated land, or sovereign consent masks are strictly excluded before optimization.

## 2. Four Non-Collapsed Biophysical Objectives

$$B(x) = \left(B_{\text{carbon}}(x),\; B_{\text{biodiversity}}(x),\; B_{\text{connectivity}}(x),\; B_{\text{resilience}}(x)\right)$$

1. **$B_{\text{carbon}}(x)$ (30-year net $\text{tCO}_2\text{e}$):** Combines biome biomass density (Chloris prior) with Phase 2's abiotic site-potential structural deficit and pathway realization factors, carrying Phase 2's 90% CQR intervals `[low, mid, high]` directly through optimization.
2. **$B_{\text{biodiversity}}(x)$ (habitat-equivalent ha):** Combines core-forest buffering, protected-area proximity, topographic ruggedness (TRI), land-cover Shannon diversity, and low road/urban pressure — strictly avoiding raw observer-biased GBIF counts.
3. **$B_{\text{connectivity}}(x)$ ($\sum \Delta PC\%$):** Uses Phase 1's exact graph-theoretic resistance-surface marginal connectivity gain across selectable wildlife dispersal guilds (300 m, 1000 m, 3000 m).
4. **$B_{\text{resilience}}(x)$ (resilience-weighted ha):** Combines riparian waterway buffering, D8 Topographic Wetness Index (TWI), Sentinel-2 disturbance repair ($\Delta\text{NBR}$), and Assisted Natural Regeneration seed-source proximity.

## 3. Finite Physical & Socioeconomic Constraints

$$\sum_i c_i x_i \le C_{\max}, \qquad \sum_i a_i x_i \le L_{\max}, \qquad \sum_i \ell_i x_i \le \text{Labor}_{\max}$$

Additional finite resources can be capped through `ResourceConstraints.extra_caps` — first-year establishment water ($\sum_i w_i x_i \le W_{\max}$, `water_m3`) and planting stock (`seedlings`) — and are enforced identically by every solver. Default per-hectare water and seedling needs are documented, overridable assumptions in `DEFAULT_PATHWAY_ECONOMICS`. Computational energy, water, and carbon limits on the *predictive models* ($E_{\max}$, $W_{\max}$, $C_{\max}$) are handled in Layer 3 by `select_model_under_resource_caps`.

Unit costs $c_i$ and crew labor $\ell_i$ vary realistically by intervention pathway (`assisted_natural_regeneration`, `degraded_forest_recovery`, `riparian_buffer_restoration`, `active_corridor_reconnection`).

## 4. Solvers & Robustness Audits

- **Exact HiGHS MILP (`scipy.optimize.milp`):** Solves extreme anchor Scenarios A–D, an exact **Augmented Chebyshev Minimax** compromise (Scenario E), and exact 2D **$\epsilon$-constraint** Pareto curves (capturing non-convex discrete portfolios missed by weighted sums).
- **Honest solver status:** Every MILP solution is labeled `optimal` (proven within `mip_rel_gap`) or `time_limit_feasible` (best incumbent when the time limit is reached); infeasible problems are reported, never silently relabeled.
- **4-Objective NSGA-II (`pymoo`):** Simultaneously traces the 4D non-dominated trade-off cloud for interactive deliberation in Phase 7. Bit-flip mutation is applied to every offspring with a per-bit flip probability of ≈ 2/n (`BitflipMutation(prob=1.0, prob_var=2/n)`), so the search keeps exploring beyond the greedy seed portfolios.
- **Monte Carlo CQR Robustness & Cross-Scenario Consensus:** Identifies "no-regret" sites selected across predictive uncertainty draws and competing priorities vs. contested sites requiring democratic governance.

## 5. Known Approximation: Additive Connectivity

$B_{\text{connectivity}}$ sums per-unit marginal $\Delta PC$ values. This is exact for a single
unit insertion but ignores synergies (and redundancies) when many adjacent units are restored
together. Re-evaluate any shortlisted portfolio with Phase 1's
`compute_landscape_connectivity()` before presenting connectivity outcomes as final.

## 6. Closing the Democratic Feedback Loop

A proposal deliberated in Notebook 07 or `app.py` can be exported as
`stakeholder_feedback.json` (`schema = dfi.stakeholder_feedback/v1`).
`apply_stakeholder_feedback()` converts it into **new constraints** for this optimizer —
upstream exclusions (FPIC/sovereignty, grassland precaution), deliberated budget/area/labor
caps, risk posture (CQR lower-bound carbon), and objective weights — and Notebook 05
recomputes all scenarios and frontiers under them (`APPLY_STAKEHOLDER_FEEDBACK = True`).

## 7. Scenario F — Community-Defined Priorities

When a community-supplied layer is attached (`dfi.local_layers`, e.g., priorities defined by an
Indigenous Nation or a community assembly) and named via `community_priority_col`, a fifth,
separate objective `b_community_priority_ha_eq` and **Scenario F** appear. `dfi` never invents
these priorities: without such a layer, Scenario F does not exist. Sovereign authority over land
remains an upstream consent boundary (FPIC masks), not an objective.
