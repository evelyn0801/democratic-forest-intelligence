"""Attach user-supplied local GIS layers to the planning grid (any study area).

Global open data make the pipeline portable, but real decisions need local
knowledge: municipal or regional managed-forest tracts, natural-heritage and
environmentally sensitive areas, individual-tree inventories, land tenure or
willing-landowner layers, and priorities defined by Indigenous Nations or
community assemblies. ``StudyAreaConfig.optional_local_layers`` maps a short
layer key to a vector file; this module summarizes each layer per planning
unit with geometry-appropriate, transparent statistics:

- **Polygons** -> ``local_<key>_frac`` (share of the unit covered) and, when an
  attribute is requested, its area-weighted mean (numeric) or dominant value
  (categorical): ``local_<key>_<attr>``.
- **Lines** -> ``local_<key>_m_per_ha`` (length density).
- **Points** -> ``local_<key>_count`` and ``local_<key>_per_ha`` (e.g., trees).

Specification strings are ``"path/to/layer.gpkg"`` or
``"path/to/layer.gpkg::attribute"``. Local layers are context for analysis and
optimization (e.g., Scenario F community priorities); they are not added to
the ML feature whitelists, so they cannot leak into model evaluation.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd

from dfi.config import StudyAreaConfig

_SAFE = re.compile(r"[^a-z0-9]+")


def _safe_name(text: str) -> str:
    return _SAFE.sub("_", str(text).strip().lower()).strip("_") or "layer"


def parse_layer_spec(spec: str) -> tuple[Path, str | None]:
    """Split ``"path::attribute"`` into ``(Path, attribute or None)``."""
    path_str, _, attr = str(spec).partition("::")
    return Path(path_str.strip()).expanduser(), (attr.strip() or None)


def summarize_layer_on_units(
    units_gdf: gpd.GeoDataFrame,
    layer_gdf: gpd.GeoDataFrame,
    key: str,
    attribute: str | None = None,
) -> pd.DataFrame:
    """Summarize one vector layer per planning unit (returns columns indexed like ``units_gdf``)."""
    name = _safe_name(key)
    units = units_gdf[["unit_id", "geometry"]].copy()
    area_ha = units.geometry.area.to_numpy() / 10_000.0
    out = pd.DataFrame({"unit_id": units["unit_id"].to_numpy()})

    layer = layer_gdf.copy()
    if layer.crs is None:
        layer = layer.set_crs(epsg=4326)
    layer = layer.to_crs(units.crs)
    layer = layer[layer.geometry.notna() & ~layer.geometry.is_empty]
    if len(layer) == 0:
        out[f"local_{name}_frac"] = 0.0
        return out

    geom_types = set(layer.geom_type.str.replace("Multi", "", regex=False))
    if geom_types <= {"Polygon"}:
        keep = ["geometry"] + ([attribute] if attribute else [])
        pieces = gpd.overlay(units, layer[keep], how="intersection", keep_geom_type=True)
        pieces["piece_ha"] = pieces.geometry.area / 10_000.0
        covered = pieces.groupby("unit_id")["piece_ha"].sum()
        out[f"local_{name}_frac"] = np.clip(
            covered.reindex(out["unit_id"]).fillna(0.0).to_numpy() / np.maximum(area_ha, 1e-9), 0.0, 1.0
        )
        if attribute:
            col = f"local_{name}_{_safe_name(attribute)}"
            if pd.api.types.is_numeric_dtype(pieces[attribute]):
                pieces["_w"] = pieces[attribute].astype(float) * pieces["piece_ha"]
                agg = pieces.groupby("unit_id")[["_w", "piece_ha"]].sum()
                out[col] = (agg["_w"] / agg["piece_ha"].replace(0, np.nan)).reindex(out["unit_id"]).to_numpy()
            else:
                dominant = (
                    pieces.groupby(["unit_id", attribute])["piece_ha"].sum().reset_index()
                    .sort_values("piece_ha", ascending=False)
                    .drop_duplicates("unit_id")
                    .set_index("unit_id")[attribute]
                )
                out[col] = dominant.reindex(out["unit_id"]).to_numpy()
    elif geom_types <= {"LineString"}:
        # Lines go FIRST: ``keep_geom_type`` keeps the geometry type of the left frame, so
        # overlaying units (polygons) on lines would silently discard every line piece.
        pieces = gpd.overlay(layer[["geometry"]], units, how="intersection", keep_geom_type=True)
        length = pieces.assign(_len=pieces.geometry.length).groupby("unit_id")["_len"].sum()
        out[f"local_{name}_m_per_ha"] = (
            length.reindex(out["unit_id"]).fillna(0.0).to_numpy() / np.maximum(area_ha, 1e-9)
        )
    elif geom_types <= {"Point"}:
        joined = gpd.sjoin(layer[["geometry"]], units, predicate="within", how="inner")
        counts = joined.groupby("unit_id").size().reindex(out["unit_id"]).fillna(0).to_numpy()
        out[f"local_{name}_count"] = counts.astype(np.int64)
        out[f"local_{name}_per_ha"] = counts / np.maximum(area_ha, 1e-9)
    else:
        raise ValueError(
            f"Local layer {key!r} mixes geometry types {sorted(geom_types)}; split it by type."
        )
    return out


def attach_local_layers(
    units_gdf: gpd.GeoDataFrame,
    cfg: StudyAreaConfig,
    layers: dict[str, str] | None = None,
) -> tuple[gpd.GeoDataFrame, dict[str, Any]]:
    """Attach every configured local layer to the planning grid.

    ``layers`` defaults to ``cfg.optional_local_layers``. Missing files raise a
    clear error rather than silently producing zeros. Returns the enriched grid
    and a provenance dict (source path, attribute, geometry type, new columns,
    feature count) for the Phase 1 summary.
    """
    specs = dict(layers if layers is not None else cfg.optional_local_layers)
    gdf = units_gdf.copy()
    meta: dict[str, Any] = {}
    for key, spec in specs.items():
        path, attribute = parse_layer_spec(spec)
        if not path.exists():
            raise FileNotFoundError(f"Local layer {key!r} not found at {path}.")
        layer = gpd.read_file(path)
        if attribute and attribute not in layer.columns:
            raise KeyError(f"Attribute {attribute!r} not in local layer {key!r} ({list(layer.columns)}).")
        summary = summarize_layer_on_units(gdf, layer, key, attribute)
        new_cols = [c for c in summary.columns if c != "unit_id"]
        gdf = gdf.drop(columns=[c for c in new_cols if c in gdf.columns]).merge(
            summary, on="unit_id", how="left"
        )
        meta[key] = {
            "source_path": str(path),
            "attribute": attribute,
            "n_features": len(layer),
            "geometry_types": sorted(set(layer.geom_type)),
            "columns_added": new_cols,
        }
    return gdf, meta


def open_habitat_coverage(units_gdf: gpd.GeoDataFrame, cfg: StudyAreaConfig) -> np.ndarray:
    """Share of each unit covered by the configured protected open-habitat layers.

    Reads the ``local_<key>_frac`` columns written by :func:`attach_local_layers`
    for every key in ``cfg.protected_open_habitat_layers`` and returns their
    combined coverage, capped at 1 (overlapping layers may double-count, which errs
    on the side of protection). A configured key whose column is missing raises an
    error rather than silently protecting nothing.
    """
    cov = np.zeros(len(units_gdf), dtype=np.float64)
    for key in cfg.protected_open_habitat_layers:
        col = f"local_{_safe_name(key)}_frac"
        if col not in units_gdf.columns:
            raise KeyError(
                f"Protected open-habitat layer {key!r} needs column {col!r}: add it to "
                "optional_local_layers as a polygon layer and run attach_local_layers() first."
            )
        vals = pd.to_numeric(units_gdf[col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        cov += np.clip(vals, 0.0, 1.0)
    return np.clip(cov, 0.0, 1.0)
