# Contributing to Democratic Forest Intelligence (`dfi`)

Thank you for contributing to an open, ecologically grounded, and democratically governed forest intelligence toolkit.

## Adding a New Forest Study Area Preset

1. Edit `src/dfi/presets/study_areas.yaml` (or a private copy referenced by the `DFI_PRESETS_PATH` environment variable) and add a new entry under `presets:` with a WGS84 bounding box (`[west, south, east, north]`, ideally 15–25 km across).
2. Always include:
   - `hemisphere` and `growing_season_months` appropriate to your biome.
   - `protect_native_grasslands` and `allow_cropland_restoration` reflecting local ecological reality (never default to afforesting native prairies, savannas, alvars, peatlands, or wetlands).
   - `compute_region` matching the relevant electricity grid profile from `dfi.config.COMPUTE_REGIONS`.
   - `territorial_context` acknowledging the Indigenous nations, treaties, and local land-governance institutions relevant to the landscape.
3. Verify your preset with Notebook 00 and unit tests:

```bash
pytest
ruff check src tests
```

## Scientific & Engineering Guardrails

- Every notebook must preserve the structure:
  `Question → Data → Method → Evidence → Uncertainty → Interpretation → Limitations`.
- Put reusable logic in `src/dfi/` with unit tests in `tests/` rather than duplicating code across notebooks.
- Never collapse ecological values into a single opaque score, and never train spatial ML models without spatial block cross-validation.
