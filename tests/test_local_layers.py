"""Unit tests for attaching user-supplied local GIS layers to any planning grid."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import LineString, Point, box

from dfi.config import StudyAreaConfig
from dfi.local_layers import attach_local_layers, parse_layer_spec


def _grid() -> gpd.GeoDataFrame:
    cells = [box(c * 100, r * 100, (c + 1) * 100, (r + 1) * 100) for r in range(2) for c in range(2)]
    return gpd.GeoDataFrame({"unit_id": [1, 2, 3, 4]}, geometry=cells, crs="EPSG:32617")


def test_parse_layer_spec() -> None:
    assert parse_layer_spec("a/b.gpkg::priority") == (Path("a/b.gpkg"), "priority")
    assert parse_layer_spec("a/b.geojson") == (Path("a/b.geojson"), None)


def test_polygon_point_and_line_layers(tmp_path: Path) -> None:
    crs = "EPSG:32617"
    tracts = gpd.GeoDataFrame(
        {"priority": [5.0, 1.0]}, geometry=[box(0, 0, 100, 50), box(100, 0, 200, 100)], crs=crs
    )
    trees = gpd.GeoDataFrame(geometry=[Point(10, 10), Point(20, 20), Point(150, 150)], crs=crs)
    trails = gpd.GeoDataFrame(geometry=[LineString([(0, 150), (200, 150)])], crs=crs)
    paths = {}
    for name, gdf in {"tracts": tracts, "trees": trees, "trails": trails}.items():
        paths[name] = tmp_path / f"{name}.gpkg"
        gdf.to_file(paths[name], driver="GPKG")

    cfg = StudyAreaConfig.from_bbox(
        "local", "Local", (-80.6, 43.4, -80.5, 43.5),
        optional_local_layers={
            "Managed Tracts": f"{paths['tracts']}::priority",
            "trees": str(paths["trees"]),
            "trails": str(paths["trails"]),
        },
    )
    out, meta = attach_local_layers(_grid(), cfg)
    out = out.set_index("unit_id")
    assert np.isclose(out.loc[1, "local_managed_tracts_frac"], 0.5)
    assert np.isclose(out.loc[2, "local_managed_tracts_frac"], 1.0)
    assert np.isclose(out.loc[1, "local_managed_tracts_priority"], 5.0)
    assert np.isnan(out.loc[3, "local_managed_tracts_priority"])
    assert out.loc[1, "local_trees_count"] == 2 and out.loc[4, "local_trees_count"] == 1
    assert np.isclose(out.loc[3, "local_trails_m_per_ha"], 100.0)  # 100 m in a 1 ha cell
    assert set(meta) == {"Managed Tracts", "trees", "trails"}

    with pytest.raises(FileNotFoundError):
        attach_local_layers(_grid(), cfg, layers={"missing": str(tmp_path / "nope.gpkg")})
