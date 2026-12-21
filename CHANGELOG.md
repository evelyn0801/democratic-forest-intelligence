# Changelog

## 0.2.0 — Robustness & thesis-alignment review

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
