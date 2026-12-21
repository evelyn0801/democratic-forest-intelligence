# Data Sources, Sensor Calibration, and Global Adaptability

This document specifies the global open-data architecture powering **Democratic Forest Intelligence (`dfi`)**. Every data loader is designed to execute in public **Google Colab** (`colab.research.google.com`) with **zero API keys** and **zero lock-in to regional forest inventories**.

## 1. Universal Configuration Contract (`StudyAreaConfig`)

Any user can adapt the full pipeline to any forest landscape on Earth by modifying a single configuration (the packaged `src/dfi/presets/study_areas.yaml`, a custom YAML file referenced by `DFI_PRESETS_PATH`, or the Colab `@param` form in Notebook 00):

- **Bounding Box (`bbox`):** `[west, south, east, north]` in WGS84 (EPSG:4326). Recommended size is **15–25 km across** (~20,000–60,000 ha) for fast execution within free Google Colab RAM (12 GB). A built-in guard prevents accidental continental queries (`> 2,500 km^2`) unless `allow_large_area=True`.
- **Automatic Metric Projection (`utm_epsg`):** Computed automatically from the bounding-box centroid (`EPSG:32601–32660` Northern Hemisphere, `EPSG:32701–32760` Southern Hemisphere) so all areas (hectares), buffers, edge distances, and graph connectivity edges are metrically exact anywhere on Earth.
- **Hemisphere-Aware Growing Seasons (`growing_season_months`):** Automatically defaults to June–August (`[6, 8]`) in the Northern Hemisphere and January–March (`[1, 3]`) in the Southern Hemisphere, supporting cross-year intervals such as `[11, 3]`.
- **Ecological Exclusion Guardrails:**
  - Hard-excluded by default: Built-up (`50`), Snow/Ice (`70`), Permanent Water (`80`), Herbaceous Wetland (`90`), Mangroves (`95`), Moss/Lichen (`100`).
  - Policy/biome toggles: `protect_native_grasslands` (class `30`) and `allow_cropland_restoration` (class `40`). Note that global land-cover products such as ESA WorldCover conflate intact native prairies/alvars with anthropogenic pastures under class `30`; Notebook 01 combines land cover with topographic, riparian, and optional local GIS overlays to refine restoration eligibility.
- **Sovereignty & Consent Mask (`sovereignty_mask_geojson`):** Optional GeoJSON layer marking Indigenous or community-governed territories that must remain excluded from optimization unless governed directly under explicit consent and OCAP®/CARE data-sovereignty frameworks.

## 2. Verified Global Data Stack

| Layer | Provider & Collection | Resolution | Key Calibration / Safeguards |
| :--- | :--- | :--- | :--- |
| **Land Cover** | Planetary Computer STAC — `esa-worldcover` (v200) | 10 m | Nearest-neighbor resampling (`rescale=False`) to preserve exact categorical class IDs. |
| **Elevation & Hydrology** | Planetary Computer STAC — `cop-dem-glo-30` | 30 m | Derives slope, compass aspect, Riley Terrain Ruggedness Index (TRI), and D8 Topographic Wetness Index (TWI). |
| **Optical Phenology & Disturbance** | Planetary Computer STAC — `sentinel-2-l2a` | 20 m (SWIR-aligned) | Deduplicates ESA Collection-1 reprocessed items by `(mgrs_tile, timestamp)` keeping highest `s2:processing_baseline`; subtracts `+1000 DN` BOA offset for Processing Baseline `>= 04.00`; pixel-masks clouds/shadows/cirrus/snow via `SCL`; emits per-pixel clear-observation count QA. |
| **Woody Structure (SAR)** | Planetary Computer STAC — `alos-palsar-mosaic` | 25 m | Converts `uint16` DN (`> 1`) to calibrated $\gamma^0_{\text{dB}} = 20 \log_{10}(\text{DN}) - 83.0\text{ dB}$ for `HH`, `HV`, and cross-pol ratio `HV - HH`. |
| **Regional Biomass Prior** | Planetary Computer STAC — `chloris-biomass` | ~4.6 km | Explicitly restricted to regional biome carbon-density sanity checks; never used as parcel-level ground truth. |
| **Biodiversity Occurrences** | GBIF Occurrence API v1 | Point | Paired with automated Mann-Whitney U roadside observer-bias audit against OpenStreetMap roads. |
| **Infrastructure & Protected Areas** | OpenStreetMap Overpass API | Vector | Automatic multi-mirror failover (`overpass-api.de`, `overpass.kumi.systems`, `maps.mail.ru`) with local JSON caching. |
| **Historical Climate & Water Stress** | Open-Meteo Archive API (ERA5) | Daily centroid | Computes annual/monthly Climatic Water Balance ($P - ET_0$) using FAO Penman-Monteith reference evapotranspiration. |

## 3. Built-In Reference Presets

1. **`ottawa_gatineau_corridor` (Default):** Great Lakes–St. Lawrence mixedwood/wetland corridor spanning Gatineau Park foothills, Ottawa River, and Carp Hills / South March Highlands (~30,600 ha). Combines real habitat fragmentation, intact wetlands/alvars, and verifiable 2022 derecho windstorm + Emerald Ash Borer disturbance signals.
2. **`waterloo_grand_river`:** Fragmented Carolinian–Mixedwood corridor along the Grand River watershed in Southern Ontario.
3. **`cascadia_mckenzie_fire`:** Post-wildfire temperate coniferous forest recovery benchmark (2020 Holiday Farm Fire zone, Oregon, USA).
4. **`atlantic_forest_serra_do_mar`:** Fragmented tropical/subtropical Mata Atlântica biodiversity hotspot (Brazil — Southern Hemisphere seasonal testbed).

## Local Data Overlays (Any Study Area)

`StudyAreaConfig.optional_local_layers` maps a short key to a vector file (`"path"` or
`"path::attribute"`). `dfi.local_layers.attach_local_layers()` summarizes each layer per planning
unit: polygons → coverage fraction plus area-weighted (numeric) or dominant (categorical)
attribute; lines → length density (m/ha); points → counts and density (e.g., individual trees).
Examples: Region of Waterloo managed forest tracts and environmentally sensitive policy areas,
municipal tree inventories, Ontario natural-heritage layers, land tenure, or community-defined
priorities. Local layers are context for analysis and optimization; they are not ML predictors,
so they cannot leak into model evaluation.
