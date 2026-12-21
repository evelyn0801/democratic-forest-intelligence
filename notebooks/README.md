# Notebooks Guide (Public Google Colab Ready)

All notebooks in this folder are engineered to run top-to-bottom on **public Google Colab** ([colab.research.google.com](https://colab.research.google.com/)) with pinned `%pip install` cells, interactive `@param` configuration forms, and zero private API keys.

## Execution Order & Artifact Flow

| Notebook | Layer / Artifact | Inputs | Exported Outputs (`data/processed/<study_id>/`) |
| :--- | :--- | :--- | :--- |
| **`00_data_audit_and_study_area.ipynb`** | Layer 1 — Data Audit & Guardrails | `StudyAreaConfig` (preset or custom WGS84 bbox) + optional `LOCAL_LAYERS_JSON` | `audit_summary.json`, `study_area_config.yaml`, `worldcover_10m.tif`, `dem_30m.nc`, `sentinel2_*_20m.nc`, `alos_palsar_25m.nc`, `climate_annual.csv`, `gbif_sample.parquet`, `osm_*.parquet` |
| **`01_spatial_features_and_ecology_baseline.ipynb`** | Layer 1 / Artifact 1 | Cached layers from Notebook 00 (or live STAC fallback) | `planning_units.parquet` (incl. `local_<key>_*` columns), `forest_patches.parquet`, `ecology_baseline_summary.json` (incl. data-driven spatial-CV design), refreshed `study_area_config.yaml` |
| **`02_classical_ml_and_spatial_leakage.ipynb`** | Layer 2 / Artifact 1 | `planning_units.parquet` | `ml_predictions_classical.parquet`, `ml_classical_benchmark.json` (Random vs. Buffered Spatial CV, TreeSHAP, CQR 90% UQ, Abiotic Site Potential) |
| **`03_remote_sensing_and_pytorch_models.ipynb`** | Layer 2 / Artifact 1 | Phase 0 rasters + `planning_units.parquet` | `ml_predictions_deep.parquet`, `ml_deep_benchmark.json` (12-channel chips, `EcoTabularMLP`, `EcoPatchCNN`, FLOPs, Conformal MC Dropout) |
| **`04_sustainable_forest_ai_audit.ipynb`** | Layer 3 / Artifact 2 | Phase 2 & 3 7-model benchmarks | `model_footprint_table.csv`, `model_footprint_by_region.csv`, `monitoring_scale_projections.csv`, `sustainable_ai_audit.json` |
| **`05_multi_objective_restoration_optimizer.ipynb`** | Layers 2 & 4 / Artifact 3 | `ml_predictions_classical.parquet` + `sustainable_ai_audit.json` (+ optional `stakeholder_feedback.json` from Notebook 07 / `app.py`) | `optimization_candidates.parquet`, `scenarios_a_to_e.csv`, `scenario_jaccard_overlap.csv`, `pareto_2d_epsilon.csv`, `pareto_4d_nsga2.csv`, `pareto_4d_nsga2_masks.npz`, `restoration_optimizer_summary.json` |
| **`06_socioeconomic_and_governance_simulator.ipynb`** | Layers 4 & 5 / Artifact 3–4 | `optimization_candidates.parquet`, `planning_units.parquet`, `sustainable_ai_audit.json` | `governance_regime_comparison.csv`, `governance_regime_jaccard.csv`, `governance_sensitivity_sweep.csv`, `governance_sovereignty_impact.csv`, `governance_ocap_care_audit.csv`, `governance_allocations.parquet`, `governance_simulation_summary.json` |
| **`07_democratic_forest_futures_prototype.ipynb`** | Layer 6 / Artifact 4 | Integrated Layers 1–5 (`governance_allocations.parquet`, `pareto_4d_nsga2.csv`, `sustainable_ai_audit.json`, etc.) | `deliberation_briefing_sample.md`, `deliberation_record_sample.json`, optional `stakeholder_feedback.json` (closes the loop into Notebook 05), `participatory_evaluations.jsonl` (via `app.py`) + interactive Colab `ipywidgets` workbench & standalone `app.py` (`streamlit run app.py`) |

### Study-Area Handoff & Provenance

- Notebook 00 records the chosen study area in `data/processed/ACTIVE_STUDY`; leave `STUDY_ID` blank in Notebooks 01–07 to follow it, or type any processed ID to switch.
- Every phase appends a provenance record (code version, git commit, packages, parameters, key metrics) to `data/processed/<study_id>/experiment_log.jsonl`.
