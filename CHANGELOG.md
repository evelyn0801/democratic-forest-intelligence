# Changelog

## 0.3.2 — Open-habitat threshold guard

- `open_habitat_min_frac` is re-validated when pathways are classified, and in Notebook 00.
  A notebook cell can set it after the config is built, skipping the constructor's check; at 0
  it would have marked every unit `protected_open_habitat`, mapped or not, leaving nothing to
  restore. Only units with some mapped open-habitat coverage can now be protected.

## 0.3.1 — Open-habitat protection

- **Mapped open habitats are never planted.** Some species at risk need open land: grassland
  birds, alvar and barrens specialists, prairie remnants. Prioritizing their habitat for trees
  would destroy it. `StudyAreaConfig.protected_open_habitat_layers` lists local polygon layers
  of such habitat; units with at least `open_habitat_min_frac` (default 10%) coverage become the
  new `protected_open_habitat` pathway and are excluded from restoration, like native grasslands
  and wetlands. A configured layer that was not attached raises an error instead of silently
  protecting nothing. Notebook 00 exposes `PROTECTED_OPEN_HABITAT_LAYERS` and
  `OPEN_HABITAT_MIN_FRAC`; Notebook 01 records `open_habitat_frac` per unit.
- `HABITAT_PRIORITY_COL` (Notebook 05) is documented as *forest-dependent* habitat, with open
  habitat directed to the new exclusion.
- Menus and map legends in `app.py` and Notebooks 06–07 mark Market and Regulated Market as
  "(comparison)" through `regime_display_label`.
- Notebook 05 text, Notebook 07 status line and `docs/PLAN_ALIGNMENT.md` describe Scenario G.

## 0.3.0 — Conservation-first preset

Restoring biodiversity, ecosystems and natural regrowth is now the default priority.

- **Ecology-led default weights.** `dfi.optimize.CONSERVATION_FIRST_WEIGHTS` sets biodiversity
  35%, connectivity 25%, resilience 25% and carbon 15%. They are the starting values of the
  deliberation sliders (Notebook 07, `app.py`, `StakeholderPreferences`), the weights used for
  the CQR robustness analysis, and the fallback when stakeholder feedback leaves weights unset.
  The previous default was 25% each.
- **Scenario G — Conservation-First.** Notebook 05 solves it alongside Scenarios A–E (and F),
  under the same resource caps, and maps and plots it; findings describe it as the suggested
  starting point for deliberation, not a final decision.
- **Habitat layer in the biodiversity objective.** `build_candidate_optimization_table(...,
  habitat_priority_col=...)` takes a column from a supplied habitat layer (species-at-risk or
  critical habitat, a natural-heritage system, rare ecological communities), usually
  `local_<key>_frac` attached in Notebooks 00/01. It provides `habitat_priority_share` (default
  50%) of the biodiversity objective, so it shapes every scenario and governance regime, and
  `b_habitat_priority_ha_eq` reports how much known habitat each scenario restores. Notebook 05
  exposes `HABITAT_PRIORITY_COL` and `HABITAT_PRIORITY_SHARE`.
- **Market regimes labelled as comparisons.** `RegimeSpec.analytical_role` marks Market and
  Regulated Market as `"comparison"` (profit-driven allocation, modelled for contrast, not
  recommended) and the other four as `"ecology_led"`. The role appears in the comparison table
  and summary JSON, Notebook 06 shows it, findings tag comparison leaders with "(comparison)",
  and a new `ecology_led_consensus_count` counts agreement among the four ecology-led regimes.
- **Fix:** locally supplied priority layers (community and habitat) are scaled by
  `_priority_scale`, which keeps a sparse layer's signal. The old percentile scaling gave every
  unit 0.5 when fewer than about 2% of units were covered, silently erasing the layer.

## 0.2.0 — Robustness & thesis-alignment review

### Evidence-first interpretation
- Interpretation sections in Notebooks 01–07 no longer state results written in advance
  (several carried numbers from one Ottawa–Gatineau run, e.g. fixed R², efficiency ratios and
  overlap percentages, and asserted that particular governance regimes win). They now pose the
  questions as hypotheses, and the new `dfi.evidence` module generates each notebook's findings
  — and Notebook 07's research-ladder synthesis — from the user's own study area's saved
  outputs, including bootstrap intervals and permutation p-values, saying so when evidence is
  inconclusive.
- Findings exclude governance regimes that restore no land (their zero cost and zero Gini
  would otherwise read as "cheapest" and "most equitable") and flag scenarios whose solver
  stopped before proving optimality.
- Map-overlap (Jaccard) statements also leave out empty regime or scenario footprints, which
  would otherwise pull the reported minimum overlap to 0%.
- Findings are null-safe: undefined results saved as JSON `null` (e.g. residual Moran's I on
  tiny landscapes) are reported as "could not be tested" instead of crashing the Notebook 07
  synthesis; Market viability is reported even when no regime restores land.

### Scientific-rigor audit
- **Uncertainty on model comparisons:** paired spatial-block bootstrap intervals for skill and
  skill differences (Notebooks 02/03); Phase 4 flags whether extra compute is justified by a
  *credible* gain (`extra_compute_justified`). Previously, rankings rested on point estimates.
- **Moran's I inference:** permutation z-scores and pseudo p-values for predictors and residuals.
- **Boundary edge effects:** `dist_to_aoi_boundary_m` and `aoi_edge_effect` flag units whose
  interior-core, seed-distance, and connectivity metrics are biased by the bounding box
  (banned as ML features).

### Final audit
- Notebook 06 now applies Phase 5 water / planting-stock limits, so governance regimes are
  compared under exactly the scenario constraints.
- The interface (`app.py`, Notebook 07) exposes community-defined priorities (when a community
  layer exists) and water / planting-stock caps, pre-filled from Phase 5.
- Phase 1 persists the effective study-area configuration, so downstream notebooks always read
  the settings the grid was built with (also when Phase 1 runs without a Phase 0 cache).
- Notebook guide lists every artifact, including the study-area handoff and experiment log.

### Fixed (scientific correctness)
- **Sentinel-2 radiometric harmonization order:** scenes were selected by cloud cover but
  `stackstac` re-sorts them by date, so the Processing Baseline ≥ 04.00 `+1000 DN` offsets
  could be applied to the wrong acquisitions. Scenes are now ordered chronologically,
  stackstac re-sorting is disabled, and offsets are aligned positionally.
- **SAR temporal leakage:** ALOS PALSAR was hard-coded to the 2021 mosaic and used as a
  "pre-disturbance" predictor (e.g., post-fire radar for the Cascadia 2019 baseline). The
  mosaic year now never post-dates the baseline; SAR predictors are dropped automatically
  from pre-disturbance tasks otherwise; the canopy-structure task uses contemporaneous
  (baseline) optical features.
- **Layer 3 → Layers 5/6 cost-tag contract:** the governance simulator and prototype
  read keys Notebook 04 never wrote, so cost tags always fell back to hard-coded defaults.
  A single reader (`extract_layer3_cost_tag`) now supports both schemas and reports its source.
- **NSGA-II mutation:** the per-bit rate was passed as pymoo's per-individual probability,
  leaving >99% of offspring unmutated on large problems.
- **Solver status honesty:** MILP time-limit incumbents are labeled `time_limit_feasible`
  instead of `optimal`.
- **Lifecycle footprint:** lifecycle carbon and water now include inference, consistent
  with lifecycle energy; failed/NaN benchmark rows can no longer be Pareto-efficient.
- **Telemetry:** `profile_callable` samples true peak RSS and time-averaged GPU power.
- Deep-learning inference FLOPs include the deterministic pass alongside MC Dropout.

### Study-area flexibility (any preset or custom bounding box)
- Active study area: Notebook 00 records the chosen area; Notebooks 01–07 and `app.py`
  resolve it automatically (`resolve_study`), reading the cached Phase 0 configuration.
  Notebook 06 previously reloaded the *preset* (ignoring custom areas and Phase 0 overrides).
- Data-driven spatial CV design (block size, buffer, fold count) from each landscape's
  autocorrelation range; Notebooks 02/03 reuse the recommended buffer.
- Resource caps and interface sliders scale to each landscape's eligible area and cost mix
  (previously fixed at $1M / 300 ha / 4,500 days); Notebook 07 exposes the labor cap.
- Mature-forest biomass prior bounds widened to 30–450 Mg/ha (tropical forests were capped
  at temperate values); Notebook 04 defaults to the study area's compute grid.
- Region-neutral labels (monitoring-scale projections, notebook text); tropical
  growing-season warning.

### Plan-alignment additions (second review against the thesis documents)
- **Local GIS layers** (`dfi.local_layers`): `optional_local_layers` was declared but never
  used; polygons, lines, and points (e.g., forest tracts, sensitive areas, tree inventories)
  are now summarized per planning unit for any study area.
- **Scenario F — community-defined priorities** from a community-supplied layer (the Forest
  Project's "Indigenous/community priorities" strategy), never generated by `dfi`.
- **Water and planting-stock limits** (`ResourceConstraints.extra_caps`) enforced in every
  solver (scenarios, ε-frontiers, NSGA-II, governance regimes, interactive prototype).
- **Participatory evaluation instrument** for Phase VI testing of transparency and
  technocratic bias (anonymous, reverse-scored items; app tab and session API).
- **Experiment tracking**: every phase logs provenance to `experiment_log.jsonl`.
- **CodeCarbon cross-check** (the `[sustainability]` extra was declared but unused).
- `docs/PLAN_ALIGNMENT.md` traceability matrix.

### Added
- `disturbance_occurrence` classification task and the Logistic → Tree → Forest → Boosting
  classifier progression with spatial-leakage benchmark (ROC-AUC, PR-AUC, Brier, log loss).
- Closed democratic feedback loop: `DeliberationSession.export_feedback_constraints()`,
  `stakeholder_feedback.json`, `apply_stakeholder_feedback()`, Notebook 05/07 cells and an
  `app.py` panel.
- OSM protected-area **relations** (multipolygons) are assembled, so large parks are no
  longer missed by distance-to-protected-area features.
- Strict JSON exports (`dfi.utils.write_json`) for every artifact; NumPy types and NaN safe.
- Presets packaged inside `dfi` (`DFI_PRESETS_PATH` override); tolerant config loading;
  leap-year-aware growing seasons.
- Retries with backoff for GBIF and Open-Meteo; Open-Meteo never requests future dates and
  annual climate means use complete years only; Chloris prior uses a windowed read.
- Vectorized Folium layers (one GeoJSON per layer) for responsive maps.
- CI: Python 3.10/3.12 matrix, CPU-only PyTorch, pip cache, notebook static checks
  (`tools/check_notebooks.py`), packaged-presets install check.
