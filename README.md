# Democratic Forest Intelligence (`dfi`)

**Universal, ecologically constrained, and democratically governed AI for forest restoration.**

> *AI as an ecological instrument, not an autonomous authority.*

## Overview

**Democratic Forest Intelligence** is an open-source, reproducible research and modeling toolkit built at the intersection of:

1. **AI for Forests:** Spatial ecological modeling, multi-temporal satellite remote sensing, and uncertainty-aware machine learning to understand forest health, disturbance recovery, biomass structure, and landscape connectivity.
2. **AI Within the Planet:** Physical resource accounting of the AI pipeline itself (compute, runtime, memory, GPU/CPU energy, cooling water, regional grid carbon intensity, and embodied hardware bounds) to evaluate **Ecological Information Efficiency (EIE)** — when additional model complexity is *not* justified by its material cost.
3. **AI Governed by Society:** Multi-objective restoration optimization (Pareto frontiers across biodiversity, carbon, connectivity, and resilience) paired with competing institutional governance simulations and an interactive deliberative prototype that exposes trade-offs and uncertainty instead of dictating a single "optimal" forest.

## Universal by Design

Every notebook and module is driven by a single portable configuration (`StudyAreaConfig`). Rather than locking the project to one regional dataset (such as Northern Ontario's Crown Forest Resources Inventory), `dfi` streams **100% open, zero-API-key global Earth observation and environmental APIs** via Cloud-Optimized GeoTIFFs (COGs) and STAC:

| Layer | Global Open Source | Resolution | Role in `dfi` |
| :--- | :--- | :--- | :--- |
| Land Cover & Exclusion Masks | **ESA WorldCover** (`esa-worldcover`, Planetary Computer STAC) | 10 m | Forest cover + hard ecological exclusion masks (wetlands, mangroves, water, built-up, optional native grasslands) |
| Annual Land-Cover Change | **Esri / Impact Observatory LULC** (`io-lulc-annual-v02`, STAC) | 10 m (2017–2024) | Multi-year land-use transition & deforestation/regrowth tracking |
| Optical Phenology & Disturbance | **Sentinel-2 L2A** (`sentinel-2-l2a`, STAC) | 10–20 m | Cloud-masked seasonal NDVI, NDMI, NBR, and radiometrically harmonized disturbance/recovery trajectories |
| Cloud-Free Woody Structure | **ALOS-2 PALSAR-2 L-band SAR** (`alos-palsar-mosaic`, STAC) | 25 m | Calibrated $\gamma^0$ (`HH`, `HV`) radar backscatter proxy for canopy volume and woody biomass |
| Regional Biomass Prior | **Chloris Biomass** (`chloris-biomass`, STAC) | ~4.6 km | Biome-level aboveground woody biomass calibration prior (explicitly not used as parcel-level ground truth) |
| Topography & Hydrology | **Copernicus DEM GLO-30** (`cop-dem-glo-30`, STAC) | 30 m | Elevation, slope, aspect, Terrain Ruggedness Index (TRI), and Topographic Wetness Index (TWI) |
| Biodiversity & Sampling Bias | **GBIF Occurrence API** + **OpenStreetMap Overpass** | Point / Vector | Taxon richness paired with explicit roadside observer-bias diagnostics |
| Climate & Drought Stress | **Open-Meteo Historical Weather API** | ~9–25 km daily | Temperature, precipitation, and FAO reference evapotranspiration ($ET_0$) water balance |

### Built-in Reference Presets (Switchable in 1 Line)

1. **`ottawa_gatineau_corridor` (Default Reference Landscape):** ~18 × 18 km across the Ottawa River, Gatineau Park foothills, Carp Hills/South March Highlands, and Greenbelt wetlands/barrens. Combines real fragmentation corridors, intact wetlands/alvars (testing non-forest exclusion masks), and observable 2022 Derecho windstorm + Emerald Ash Borer disturbance signals.
2. **`waterloo_grand_river`:** Waterloo–Cambridge–Guelph Carolinian/Mixedwood corridor and Grand River watershed (Southern Ontario).
3. **`cascadia_mckenzie_fire`:** Post-wildfire temperate conifer recovery corridor (McKenzie River / 2020 Holiday Farm Fire zone, Oregon, USA).
4. **`atlantic_forest_serra_do_mar`:** Fragmented tropical/subtropical Atlantic Forest biodiversity hotspot (São Paulo/Rio corridor, Brazil — Southern Hemisphere growing-season test).

Users can also target **any forest on Earth** by supplying any `[west, south, east, north]` WGS84 bounding box (or GeoJSON) plus optional local GIS overlays.

### One Choice, Whole Pipeline

Choose the study area **once** in Notebook 00 (a preset or any custom bounding box). It is recorded as the *active study area* (`data/processed/ACTIVE_STUDY`), and Notebooks 01–07 and `app.py` follow it automatically — leave their `STUDY_ID` blank, or type any processed ID to switch. Settings that depend on the landscape are derived from that landscape's own data instead of being fixed to one region:

| Setting | How it adapts to the chosen area |
| :--- | :--- |
| Spatial CV block size, buffer & fold count | Estimated from the predictors' Moran's I correlogram (autocorrelation range), capped so every fold gets several blocks (`recommend_spatial_cv_design`) |
| Restoration budget, land & labor caps | A share of the area's eligible restorable hectares, costed at its own pathway mix (`ResourceConstraints.scaled_to_landscape`); interface sliders span 2–100% of it |
| Mature-forest biomass prior | Calibrated from the area's Chloris prior and forest share, bounded for boreal through tropical forests (`calibrate_mature_forest_agb`) |
| SAR epoch | Latest ALOS-2 mosaic not after the area's baseline year |
| Compute grid (Notebook 04) | The area's configured `compute_region` unless overridden |

Every automatic value can still be overridden in the notebook forms (set a non-zero value). Tropical custom areas get a warning to set an explicit dry-season `growing_season_months`.

Presets ship inside the package (`src/dfi/presets/study_areas.yaml`), so `pip install git+https://github.com/evelyn0801/democratic-forest-intelligence` works in Colab without a repository checkout. Institutions can point the `DFI_PRESETS_PATH` environment variable at their own presets file.

### Bring Your Own Local Data

Global layers make every area runnable; local layers make results decision-ready. In Notebook 00 set `LOCAL_LAYERS_JSON` (stored as `StudyAreaConfig.optional_local_layers`) to attach any vector files — e.g., Region of Waterloo managed forest tracts and environmentally sensitive policy areas, a municipal tree inventory, land-tenure layers, or priorities defined by an Indigenous Nation or community assembly (`"path.gpkg::attribute"`). Notebook 01 summarizes them per planning unit (`local_<key>_*` columns), and a community-supplied priority column adds **Scenario F — Community-Defined Priorities** in Notebook 05. A habitat layer (species-at-risk or critical habitat, a natural-heritage system) set as `HABITAT_PRIORITY_COL` in Notebook 05 supplies half of the biodiversity objective, so it shapes every scenario and regime; it is the single most valuable local layer for conservation.

## The 6-Layer Architecture & Notebook Roadmap

Every notebook follows the mandatory scientific structure:
`Question → Data → Method → Evidence → Uncertainty → Interpretation → Limitations`.

| Phase | Notebook | Layers / Artifact | Status |
| :--- | :--- | :--- | :--- |
| **Phase 0** | `notebooks/00_data_audit_and_study_area.ipynb` | Layer 1 — Global Data Ingestion, Resolution & Bias Audit | **Ready** |
| **Phase 1** | `notebooks/01_spatial_features_and_ecology_baseline.ipynb` | Layer 1 / Artifact 1 — Hex Planning Grid, Pathways, $\Delta PC$ Connectivity & Spatial CV Splits | **Ready** |
| **Phase 2** | `notebooks/02_classical_ml_and_spatial_leakage.ipynb` | Layer 2 / Artifact 1 — Classical regression & classification progressions (Linear/Logistic → Tree → Forest → Boosting), Spatial Block CV, TreeSHAP & Conformal UQ | **Ready** |
| **Phase 3** | `notebooks/03_remote_sensing_and_pytorch_models.ipynb` | Layer 2 / Artifact 1 — Multi-Sensor Satellite Chips, PyTorch MLP & 2D CNN, FLOPs & Neural UQ | **Ready** |
| **Phase 4** | `notebooks/04_sustainable_forest_ai_audit.ipynb` | Layer 3 / Artifact 2 — Sustainable Forest AI (Energy, Water, Carbon, Embodied Bounds, EIE) | **Ready** |
| **Phase 5** | `notebooks/05_multi_objective_restoration_optimizer.ipynb` | Layers 2 & 4 / Artifact 3 — Multi-Objective Pareto Restoration Optimizer (MILP, NSGA-II & UQ) | **Ready** |
| **Phase 6** | `notebooks/06_socioeconomic_and_governance_simulator.ipynb` | Layers 4 & 5 / Artifact 3–4 — Socioeconomic & Political-Economy Governance Hypotheses + Sovereignty/OCAP® Audit | **Ready** |
| **Phase 7** | `notebooks/07_democratic_forest_futures_prototype.ipynb` + `app.py` | Layer 6 / Artifact 4 — Democratic Forest Futures Interactive Prototype & Closed Feedback Loop | **Ready** |

## The Closed Feedback Loop

```
ML engine (Phases 2–3, with Layer 3 cost tags)
   → Optimizer (Phase 5: Scenarios A–E, G conservation-first default, Pareto frontiers, CQR robustness)
   → Governance simulator (Phase 6: six institutional hypotheses)
   → Democratic interface (Phase 7 / app.py: priorities, guardrails, deliberation)
   → stakeholder_feedback.json → back into Phase 5 as new constraints
```

Stakeholders never hand decisions to the model: a proposal they choose to carry forward is exported as explicit constraints (resource caps, upstream exclusions, risk posture, objective weights), and Notebook 05 recomputes the consequences under them.

## Running the Standalone Web Prototype (`app.py`)

In addition to public Google Colab (`notebooks/07_democratic_forest_futures_prototype.ipynb`), you can launch the decoupled interactive governance & scenario prototype locally or on a public server:

```bash
source .venv/bin/activate
pip install -e ".[prototype]"
streamlit run app.py
```

## Running in Public Google Colab

Open any notebook in [Google Colab](https://colab.research.google.com/), run the pinned `%pip install` setup cell, choose a preset (or enter your own bounding box) in the configuration form, and execute top-to-bottom. No API keys are required for the core pipeline.

## Local Development & Testing

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU-only wheels
pip install -e ".[ml,sustainability,optimization,prototype,dev]"
ruff check src tests app.py tools
python tools/check_notebooks.py notebooks   # notebook syntax, cleared outputs, scientific structure
pytest
```

Continuous integration runs lint, the notebook checks, the full test suite on Python 3.10 and 3.12, and an install-from-wheel check that the packaged presets resolve.

## Plan Alignment, Tracking & Evaluation

- [docs/PLAN_ALIGNMENT.md](docs/PLAN_ALIGNMENT.md) maps every requirement of the thesis blueprint and execution plans to the code that implements it.
- Every phase appends a provenance record (code version, git commit, packages, parameters, key metrics) to `data/processed/<study_id>/experiment_log.jsonl`.
- Phase VI participatory testing is built in: the *Participatory Evaluation* tab in `app.py` records anonymous Likert responses on transparency, uncertainty, and technocratic bias (obtain research-ethics approval before use with participants).

## Ecological & Governance Guardrails

- **No blind afforestation:** Intact wetlands, mangroves, peatlands/moss, water, and (by default) native grasslands/barrens are excluded from tree-planting candidate areas.
- **No magical "ecological value" scores:** Predictive ML models target observable biophysical and landscape-ecological quantities under strict spatial block cross-validation.
- **No temporal leakage:** Pre-disturbance tasks can never use post-baseline columns, and the ALOS PALSAR mosaic epoch is chosen so it never post-dates the baseline year (SAR predictors are dropped automatically if it does). See [docs/ML_METHODOLOGY_AND_LEAKAGE.md](docs/ML_METHODOLOGY_AND_LEAKAGE.md).
- **Conservation first:** the default priority weights are biodiversity 35%, connectivity 25%, resilience 25% and carbon 15%; native grasslands, wetlands, other non-forest ecosystems and mapped open habitats (`protected_open_habitat_layers`, e.g. alvars or grassland-bird habitat) are never planted; natural regeneration is preferred to planting; and the profit-driven Market regimes are labelled as comparisons, not recommendations. The toolkit decides *where* and *which restoration pathway*; species choice, local seed sources, planting design and monitoring remain with ecologists, knowledge holders and field surveys.
- **Sovereignty & data governance:** Indigenous territories, treaties, and OCAP®/CARE principles are never reduced to optimization weights; optional sovereignty/consent masks enforce hard boundaries where required.

## License

Apache License 2.0 — see [LICENSE](LICENSE).
