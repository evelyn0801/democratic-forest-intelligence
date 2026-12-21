"""Universal study-area configuration and biome/compute-region presets.

Every notebook and module in ``dfi`` accepts a :class:`StudyAreaConfig` so end
users can redirect the entire pipeline to any forest landscape on Earth without
editing analysis code.
"""

from __future__ import annotations

import calendar
import math
import os
import warnings
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml
from shapely.geometry import box

# Verified ESA WorldCover v200 (10 m) classification schema
WORLDCOVER_CLASSES: dict[int, dict[str, str]] = {
    10: {"name": "Tree cover", "color": "#006400", "role": "existing_forest"},
    20: {"name": "Shrubland", "color": "#FFBB22", "role": "candidate_restoration"},
    30: {"name": "Grassland", "color": "#FFFF4C", "role": "conditional_grassland"},
    40: {"name": "Cropland", "color": "#F096FF", "role": "conditional_cropland"},
    50: {"name": "Built-up", "color": "#FA0000", "role": "excluded_human"},
    60: {"name": "Bare / sparse vegetation", "color": "#B4B4B4", "role": "candidate_restoration"},
    70: {"name": "Snow and ice", "color": "#F0F0F0", "role": "excluded_ecological"},
    80: {"name": "Permanent water bodies", "color": "#0064C8", "role": "excluded_ecological"},
    90: {"name": "Herbaceous wetland", "color": "#0096A0", "role": "excluded_ecological"},
    95: {"name": "Mangroves", "color": "#00CF75", "role": "excluded_ecological"},
    100: {"name": "Moss and lichen", "color": "#FAE6A0", "role": "excluded_ecological"},
}

# Parametric regional electricity carbon intensity (gCO2e/kWh) and data-center
# water usage effectiveness (WUE, L/kWh, direct + indirect bounds) for Layer 3.
# Values represent transparent, published literature ranges (explicitly carrying
# low/high uncertainty bounds rather than false single-point precision).
COMPUTE_REGIONS: dict[str, dict[str, Any]] = {
    "CA-ON": {
        "label": "Ontario, Canada (Hydro + Nuclear dominant)",
        "carbon_intensity_g_per_kwh": 35.0,
        "carbon_range": (25.0, 60.0),
        "wue_l_per_kwh": 1.1,
        "wue_range": (0.5, 2.2),
        "pue": 1.25,
    },
    "CA-QC": {
        "label": "Quebec, Canada (Hydro dominant)",
        "carbon_intensity_g_per_kwh": 15.0,
        "carbon_range": (10.0, 25.0),
        "wue_l_per_kwh": 0.9,
        "wue_range": (0.4, 1.8),
        "pue": 1.20,
    },
    "US-NW": {
        "label": "US Pacific Northwest (Hydro + Gas mix)",
        "carbon_intensity_g_per_kwh": 220.0,
        "carbon_range": (140.0, 320.0),
        "wue_l_per_kwh": 1.6,
        "wue_range": (0.8, 3.0),
        "pue": 1.20,
    },
    "CLOUD-US-EAST": {
        "label": "US-East Hyperscale Cloud Average",
        "carbon_intensity_g_per_kwh": 380.0,
        "carbon_range": (300.0, 480.0),
        "wue_l_per_kwh": 2.4,
        "wue_range": (1.2, 4.5),
        "pue": 1.15,
    },
    "EU-AVG": {
        "label": "European Union Grid Average",
        "carbon_intensity_g_per_kwh": 230.0,
        "carbon_range": (150.0, 320.0),
        "wue_l_per_kwh": 1.5,
        "wue_range": (0.7, 2.8),
        "pue": 1.25,
    },
    "BR": {
        "label": "Brazil National Grid (Hydro + Renewables)",
        "carbon_intensity_g_per_kwh": 95.0,
        "carbon_range": (60.0, 160.0),
        "wue_l_per_kwh": 1.8,
        "wue_range": (0.9, 3.5),
        "pue": 1.35,
    },
    "GLOBAL-AVG": {
        "label": "Global Electricity Grid Average",
        "carbon_intensity_g_per_kwh": 475.0,
        "carbon_range": (380.0, 580.0),
        "wue_l_per_kwh": 2.2,
        "wue_range": (1.1, 4.0),
        "pue": 1.30,
    },
}

DEFAULT_EXCLUDED_WORLDCOVER: tuple[int, ...] = (50, 70, 80, 90, 95, 100)

# Annual JAXA ALOS-2 PALSAR-2 25 m mosaics published in the Planetary Computer
# ``alos-palsar-mosaic`` collection. Used to pick a SAR epoch that does not
# post-date the baseline year (see :meth:`StudyAreaConfig.sar_mosaic_year`).
ALOS_PALSAR_MOSAIC_YEARS: tuple[int, ...] = (2015, 2016, 2017, 2018, 2019, 2020, 2021)

#: Environment variable that can point ``dfi`` at an institution-maintained presets YAML.
PRESETS_ENV_VAR = "DFI_PRESETS_PATH"

_PACKAGED_PRESETS = Path(__file__).resolve().parent / "presets" / "study_areas.yaml"


def _default_presets_path() -> Path:
    """Locate the study-area presets YAML.

    Resolution order:
    1. ``$DFI_PRESETS_PATH`` (institution-maintained override file)
    2. The presets YAML shipped *inside* the installed ``dfi`` package, so
       ``pip install git+https://...`` and Colab installs work without a repo
       checkout.
    """
    env_path = os.environ.get(PRESETS_ENV_VAR, "").strip()
    if env_path:
        candidate = Path(env_path).expanduser()
        if not candidate.exists():
            raise FileNotFoundError(f"${PRESETS_ENV_VAR} points to a missing file: {candidate}")
        return candidate
    if _PACKAGED_PRESETS.exists():
        return _PACKAGED_PRESETS
    raise FileNotFoundError(
        "Could not locate the packaged presets file (dfi/presets/study_areas.yaml). "
        f"Reinstall dfi, set ${PRESETS_ENV_VAR}, or pass an explicit presets_path."
    )


@dataclass
class StudyAreaConfig:
    """Portable configuration describing any forest study area on Earth.

    Parameters
    ----------
    id:
        Short filesystem-safe identifier (e.g., ``"ottawa_gatineau_corridor"``).
    name:
        Human-readable landscape name.
    bbox:
        WGS84 bounding box ``(west, south, east, north)`` in decimal degrees.
    biome:
        Ecological biome or forest region label.
    hemisphere:
        ``"north"`` or ``"south"`` (inferred automatically from latitude if omitted).
    growing_season_months:
        Two-element ``(start_month, end_month)`` tuple (1–12). Supports year
        wrap-around for Southern Hemisphere summers (e.g., ``(11, 3)``).
    baseline_year:
        Earlier Sentinel-2 comparison year (pre-disturbance / baseline).
    recent_year:
        Later Sentinel-2 comparison year (recent state / post-disturbance).
    grid_cell_size_m:
        Size of hexagonal/square spatial planning units in meters (default 250 m).
    max_cloud_cover_pct:
        Initial STAC scene cloud-cover filter (%). Loaders adaptively widen if needed.
    excluded_worldcover_classes:
        Hard-excluded ESA WorldCover class codes that must never be afforested
        (built-up, water, snow/ice, wetlands, mangroves, moss/lichen).
    protect_native_grasslands:
        When True, also excludes ESA WorldCover class 30 (Grassland) to prevent
        harmful afforestation of native prairies, savannas, or alvars.
    allow_cropland_restoration:
        When False, excludes ESA WorldCover class 40 (Cropland) to protect active
        food production; set True to model marginal-farmland / agroforestry transitions.
    compute_region:
        Key from :data:`COMPUTE_REGIONS` for Layer 3 energy/water/carbon accounting.
    reference_disturbance_note:
        Ecological context on known disturbances or restoration priorities.
    territorial_context:
        Explicit non-reductive acknowledgment of Indigenous territories, treaties,
        and local governance institutions applicable to this landscape.
    sovereignty_mask_geojson:
        Optional local path to a GeoJSON polygon layer marking sovereign or
        non-consented lands that must be hard-excluded from optimization.
    optional_local_layers:
        Optional mapping of local GIS overrides (e.g., municipal woodlands, FRI).
    protected_open_habitat_layers:
        Keys of ``optional_local_layers`` that map open habitats which must never be
        planted with trees (alvars, barrens, prairie remnants, grassland-bird or other
        open-habitat species-at-risk habitat). Planning units with at least
        ``open_habitat_min_frac`` of their area in such a layer become the
        ``protected_open_habitat`` pathway and are excluded from restoration.
    open_habitat_min_frac:
        Coverage share (0-1) at which a unit is protected as open habitat (default 0.10).
    allow_large_area:
        Safety guard preventing accidental continental bounding boxes in Colab RAM.
    """

    id: str
    name: str
    bbox: tuple[float, float, float, float]
    biome: str = "Unspecified Forest Biome"
    hemisphere: str | None = None
    growing_season_months: tuple[int, int] | None = None
    baseline_year: int = 2020
    recent_year: int = 2023
    grid_cell_size_m: int = 250
    max_cloud_cover_pct: int = 15
    excluded_worldcover_classes: tuple[int, ...] = DEFAULT_EXCLUDED_WORLDCOVER
    protect_native_grasslands: bool = True
    allow_cropland_restoration: bool = False
    compute_region: str = "GLOBAL-AVG"
    reference_disturbance_note: str = ""
    territorial_context: str = (
        "Verify local Indigenous nations, treaty obligations, FPIC, and OCAP/CARE "
        "data sovereignty frameworks before applying outputs to real land decisions."
    )
    sovereignty_mask_geojson: str | None = None
    optional_local_layers: dict[str, str] = field(default_factory=dict)
    protected_open_habitat_layers: tuple[str, ...] = ()
    open_habitat_min_frac: float = 0.10
    allow_large_area: bool = False

    def __post_init__(self) -> None:
        if len(self.bbox) != 4:
            raise ValueError("bbox must be a 4-tuple of (west, south, east, north).")
        west, south, east, north = (float(v) for v in self.bbox)
        if not (-180.0 <= west < east <= 180.0):
            raise ValueError(f"Invalid longitude bounds: west={west}, east={east}")
        if not (-90.0 <= south < north <= 90.0):
            raise ValueError(f"Invalid latitude bounds: south={south}, north={north}")
        self.bbox = (west, south, east, north)

        if self.hemisphere is None:
            self.hemisphere = "north" if self.centroid_lat >= 0 else "south"
        if self.hemisphere not in {"north", "south"}:
            raise ValueError(f"hemisphere must be 'north' or 'south', got {self.hemisphere!r}")

        if self.growing_season_months is None:
            self.growing_season_months = (6, 8) if self.hemisphere == "north" else (1, 3)
            if abs(self.centroid_lat) < 23.5:
                warnings.warn(
                    f"Study area {self.id!r} lies in the tropics (lat {self.centroid_lat:.1f}); "
                    f"the default growing season {self.growing_season_months} may fall in a "
                    "cloudy wet season. Set growing_season_months explicitly (e.g., the local "
                    "dry season) for cleaner Sentinel-2 composites.",
                    UserWarning,
                    stacklevel=2,
                )
        else:
            m0, m1 = int(self.growing_season_months[0]), int(self.growing_season_months[1])
            if not (1 <= m0 <= 12 and 1 <= m1 <= 12):
                raise ValueError(f"growing_season_months must be in 1..12, got {(m0, m1)}")
            self.growing_season_months = (m0, m1)

        self.excluded_worldcover_classes = tuple(int(c) for c in self.excluded_worldcover_classes)
        if isinstance(self.protected_open_habitat_layers, str):
            self.protected_open_habitat_layers = (self.protected_open_habitat_layers,)
        self.protected_open_habitat_layers = tuple(
            str(k).strip() for k in (self.protected_open_habitat_layers or ()) if str(k).strip()
        )
        if not 0.0 < float(self.open_habitat_min_frac) <= 1.0:
            raise ValueError(f"open_habitat_min_frac must be in (0, 1], got {self.open_habitat_min_frac}.")

        if self.baseline_year >= self.recent_year:
            raise ValueError(
                f"baseline_year ({self.baseline_year}) must be earlier than "
                f"recent_year ({self.recent_year})."
            )
        if self.grid_cell_size_m < 30:
            raise ValueError("grid_cell_size_m should be >= 30 m to match DEM/Sentinel resolution.")
        if self.compute_region not in COMPUTE_REGIONS:
            raise ValueError(
                f"Unknown compute_region {self.compute_region!r}. "
                f"Choose from {sorted(COMPUTE_REGIONS)}."
            )
        if not self.allow_large_area and self.approx_area_km2 > 2500.0:
            raise ValueError(
                f"Study area is ~{self.approx_area_km2:,.0f} km^2 (> 2,500 km^2 Colab guard). "
                "Shrink bbox to ~15-30 km across or set allow_large_area=True explicitly."
            )

    @property
    def centroid_lon(self) -> float:
        return 0.5 * (self.bbox[0] + self.bbox[2])

    @property
    def centroid_lat(self) -> float:
        return 0.5 * (self.bbox[1] + self.bbox[3])

    @property
    def utm_epsg(self) -> int:
        """Return the metric UTM EPSG code for the study-area centroid."""
        zone = math.floor((self.centroid_lon + 180.0) / 6.0) + 1
        zone = max(1, min(60, zone))
        return (32600 if self.centroid_lat >= 0 else 32700) + zone

    @property
    def approx_area_km2(self) -> float:
        """Approximate geodesic bounding-box area in km^2."""
        west, south, east, north = self.bbox
        km_per_deg_lat = 111.32
        km_per_deg_lon = 111.32 * math.cos(math.radians(self.centroid_lat))
        return abs(north - south) * km_per_deg_lat * abs(east - west) * km_per_deg_lon

    @property
    def approx_area_ha(self) -> float:
        return self.approx_area_km2 * 100.0

    @property
    def bbox_polygon_wgs84(self):
        return box(*self.bbox)

    @property
    def effective_excluded_classes(self) -> tuple[int, ...]:
        """Full set of ESA WorldCover codes excluded from tree-planting restoration."""
        excluded = set(self.excluded_worldcover_classes)
        if self.protect_native_grasslands:
            excluded.add(30)
        if not self.allow_cropland_restoration:
            excluded.add(40)
        return tuple(sorted(excluded))

    @property
    def compute_profile(self) -> dict[str, Any]:
        return COMPUTE_REGIONS[self.compute_region]

    def growing_season_range(self, year: int) -> str:
        """Return an ISO-8601 STAC datetime interval for the growing season."""
        assert self.growing_season_months is not None
        m_start, m_end = self.growing_season_months
        end_day = calendar.monthrange(int(year), int(m_end))[1]  # leap-year aware
        start_year = year - 1 if m_start > m_end else year
        return f"{start_year:04d}-{m_start:02d}-01/{year:04d}-{m_end:02d}-{end_day:02d}"

    def sar_mosaic_year(
        self,
        available_years: tuple[int, ...] = ALOS_PALSAR_MOSAIC_YEARS,
    ) -> int:
        """Return the ALOS-2 PALSAR-2 mosaic year to use for this study area.

        Picks the latest annual mosaic that does **not** post-date
        ``baseline_year``. SAR backscatter is used both as an ML target and as
        a *pre-disturbance* predictor of baseline-to-recent disturbance, so a
        SAR epoch acquired after the baseline (e.g., a 2021 mosaic for a 2019
        baseline that brackets a 2020 wildfire) would leak the outcome into the
        predictors. Falls back to the earliest available year (with the
        alignment flagged by the loader) only when the baseline predates every
        available mosaic.
        """
        years = sorted(int(y) for y in available_years)
        not_after = [y for y in years if y <= int(self.baseline_year)]
        return not_after[-1] if not_after else years[0]

    @classmethod
    def from_bbox(
        cls,
        study_id: str,
        name: str,
        bbox: tuple[float, float, float, float] | list[float],
        **kwargs: Any,
    ) -> StudyAreaConfig:
        """Construct a custom study area for any bounding box on Earth."""
        return cls(
            id=study_id,
            name=name,
            bbox=(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
            **kwargs,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StudyAreaConfig:
        """Build a config from a mapping, ignoring derived keys (e.g., ``utm_epsg``).

        Accepts both :meth:`to_yaml` payloads and the richer :meth:`to_dict`
        provenance payloads written into ``audit_summary.json``.
        """
        allowed = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - allowed - _DERIVED_CONFIG_KEYS)
        if unknown:
            warnings.warn(
                f"Ignoring unknown StudyAreaConfig keys: {unknown}", UserWarning, stacklevel=2
            )
        return cls(**{k: v for k, v in data.items() if k in allowed})

    @classmethod
    def from_yaml(cls, path: str | Path) -> StudyAreaConfig:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise TypeError(f"{path} does not contain a StudyAreaConfig mapping.")
        return cls.from_dict(data)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["bbox"] = list(self.bbox)
        d["growing_season_months"] = list(self.growing_season_months or ())
        d["excluded_worldcover_classes"] = list(self.excluded_worldcover_classes)
        d["protected_open_habitat_layers"] = list(self.protected_open_habitat_layers)
        d["effective_excluded_classes"] = list(self.effective_excluded_classes)
        d["utm_epsg"] = self.utm_epsg
        d["approx_area_km2"] = round(self.approx_area_km2, 2)
        d["approx_area_ha"] = round(self.approx_area_ha, 1)
        return d

    def to_yaml(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = asdict(self)
        payload["bbox"] = list(self.bbox)
        payload["growing_season_months"] = list(self.growing_season_months or ())
        payload["excluded_worldcover_classes"] = list(self.excluded_worldcover_classes)
        payload["protected_open_habitat_layers"] = list(self.protected_open_habitat_layers)
        out.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
        return out


# Keys produced by StudyAreaConfig.to_dict() that are derived, not constructor arguments
_DERIVED_CONFIG_KEYS: frozenset[str] = frozenset(
    {"effective_excluded_classes", "utm_epsg", "approx_area_km2", "approx_area_ha"}
)


def list_presets(presets_path: str | Path | None = None) -> list[str]:
    """Return all available preset study-area IDs."""
    path = Path(presets_path) if presets_path else _default_presets_path()
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return sorted(raw.get("presets", {}).keys())


def load_preset(
    preset_id: str = "ottawa_gatineau_corridor",
    presets_path: str | Path | None = None,
    **overrides: Any,
) -> StudyAreaConfig:
    """Load a built-in study-area preset with optional parameter overrides."""
    path = Path(presets_path) if presets_path else _default_presets_path()
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    presets = raw.get("presets", {})
    if preset_id not in presets:
        raise KeyError(
            f"Unknown preset {preset_id!r}. Available presets: {sorted(presets.keys())}"
        )
    params = dict(presets[preset_id])
    params["id"] = preset_id
    params.update(overrides)
    return StudyAreaConfig(**params)


# ---------------------------------------------------------------------------
# Active study area: one choice in Notebook 00 drives every downstream notebook
# ---------------------------------------------------------------------------

ACTIVE_STUDY_FILENAME = "ACTIVE_STUDY"


def set_active_study(processed_dir: str | Path, study_id: str) -> Path:
    """Record ``study_id`` as the active study area under ``processed_dir``.

    Notebook 00 calls this after caching a study area, so Notebooks 01-07 and
    ``app.py`` follow the user's choice (preset *or* custom bounding box)
    without editing a study ID in every notebook.
    """
    root = Path(processed_dir)
    root.mkdir(parents=True, exist_ok=True)
    marker = root / ACTIVE_STUDY_FILENAME
    marker.write_text(str(study_id).strip() + "\n", encoding="utf-8")
    return marker


def get_active_study(processed_dir: str | Path) -> str | None:
    """Return the active study ID recorded by :func:`set_active_study`, if any."""
    marker = Path(processed_dir) / ACTIVE_STUDY_FILENAME
    if not marker.exists():
        return None
    value = marker.read_text(encoding="utf-8").strip()
    return value or None


def resolve_study(
    processed_dir: str | Path,
    study_id: str | None = None,
    require_cache: bool = True,
) -> tuple[str, StudyAreaConfig, Path]:
    """Resolve which study area a downstream notebook should use.

    Resolution order:
    1. an explicit ``study_id`` (any preset *or* custom ID);
    2. the active study recorded by Notebook 00 (:func:`set_active_study`);
    3. the only processed study area, if exactly one exists.

    The configuration is read from ``<processed_dir>/<study_id>/study_area_config.yaml``
    (so Phase 0 overrides such as custom years, bounding boxes, or sovereignty
    masks are honored). Without a cache, a built-in preset of the same ID is
    used when ``require_cache=False``.

    Returns ``(study_id, cfg, study_dir)``.
    """
    root = Path(processed_dir)
    chosen = (study_id or "").strip() or get_active_study(root)
    if not chosen:
        processed = sorted(
            d.name for d in root.glob("*") if (d / "study_area_config.yaml").exists()
        ) if root.exists() else []
        if len(processed) == 1:
            chosen = processed[0]
        else:
            raise ValueError(
                "No study area selected. Run Notebook 00 (which records the active study "
                f"area) or pass a study ID explicitly. Processed study areas: {processed}"
            )

    study_dir = root / chosen
    cfg_path = study_dir / "study_area_config.yaml"
    if cfg_path.exists():
        return chosen, StudyAreaConfig.from_yaml(cfg_path), study_dir
    if require_cache:
        raise FileNotFoundError(
            f"No cached configuration for study area {chosen!r} at {cfg_path}. "
            "Run Notebook 00 for this study area first."
        )
    if chosen in list_presets():
        return chosen, load_preset(chosen), study_dir
    raise FileNotFoundError(
        f"{chosen!r} is neither a processed study area nor a built-in preset. "
        "Run Notebook 00 with a custom bounding box first."
    )
