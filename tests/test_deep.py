"""Unit tests for Phase 3 multi-sensor patch extraction, PyTorch models, FLOPs, and UQ."""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import torch
import xarray as xr
from shapely.geometry import Polygon

from dfi.deep import (
    EcoPatchCNN,
    EcoTabularMLP,
    conformalize_mc_dropout_spatial,
    count_parameters,
    estimate_forward_flops,
    evaluate_torch_model_cv,
    extract_multisensor_patches,
)
from dfi.ecology import assign_spatial_blocks


def _synthetic_rasters_and_units(n_side: int = 10) -> tuple[gpd.GeoDataFrame, xr.Dataset, xr.Dataset]:
    """Build synthetic aligned Sentinel-2 (20 m) & DEM (30 m) rasters + unit grid."""
    rng = np.random.default_rng(7)
    x_s2 = np.arange(0, 2600, 20, dtype=np.float64)
    y_s2 = np.arange(2600, 0, -20, dtype=np.float64)
    xx, yy = np.meshgrid(x_s2, y_s2)

    canopy_signal = (0.5 + 0.4 * np.sin(xx / 600.0) * np.cos(yy / 600.0)).astype(np.float32)
    s2_vars = {
        b: (("y", "x"), np.clip(canopy_signal + rng.normal(0, 0.03, xx.shape), 0, 1).astype(np.float32))
        for b in ("B02", "B03", "B04", "B08", "B11", "B12", "ndvi", "ndmi", "nbr")
    }
    s2_ds = xr.Dataset(s2_vars, coords={"y": y_s2, "x": x_s2})

    x_dem = np.arange(0, 2600, 30, dtype=np.float64)
    y_dem = np.arange(2600, 0, -30, dtype=np.float64)
    xd, yd = np.meshgrid(x_dem, y_dem)
    dem_ds = xr.Dataset(
        {
            "elevation_m": (("y", "x"), (120.0 + 0.02 * xd).astype(np.float32)),
            "slope_deg": (("y", "x"), np.full(xd.shape, 3.5, dtype=np.float32)),
            "twi": (("y", "x"), (7.0 + 0.5 * np.sin(yd / 500.0)).astype(np.float32)),
        },
        coords={"y": y_dem, "x": x_dem},
    )

    size_m = 240.0
    rows = []
    geoms = []
    uid = 0
    for r in range(n_side):
        for c in range(n_side):
            uid += 1
            x0, y0 = 60.0 + c * size_m, 60.0 + r * size_m
            cx, cy = x0 + 0.5 * size_m, y0 + 0.5 * size_m
            geoms.append(Polygon([(x0, y0), (x0 + size_m, y0), (x0 + size_m, y0 + size_m), (x0, y0 + size_m)]))
            sig = float(0.5 + 0.4 * np.sin(cx / 600.0) * np.cos(cy / 600.0))
            rows.append(
                {
                    "unit_id": uid,
                    "centroid_x": cx,
                    "centroid_y": cy,
                    "f1": sig,
                    "f2": float(cx / 2600.0),
                    "f3": float(rng.normal(0, 0.1)),
                    "sar_hv_mean_db": float(-20.0 + 10.0 * sig + rng.normal(0, 0.5)),
                }
            )
    gdf = gpd.GeoDataFrame(rows, geometry=geoms, crs="EPSG:32618")
    gdf = assign_spatial_blocks(gdf, block_size_m=800.0, n_folds=5)
    return gdf, s2_ds, dem_ds


def test_patch_extraction_shapes_and_zero_sar_leakage() -> None:
    gdf, s2_ds, dem_ds = _synthetic_rasters_and_units(n_side=8)
    bundle = extract_multisensor_patches(gdf, s2_ds, dem_ds, patch_size_px=16)
    assert bundle.patches.shape == (64, 12, 16, 16)
    assert bundle.patches.dtype == np.float32
    assert np.isfinite(bundle.patches).all()
    assert len(bundle.channel_names) == 12
    assert all("sar" not in ch.lower() for ch in bundle.channel_names)


def test_torch_architectures_and_analytic_flops() -> None:
    mlp = EcoTabularMLP(in_features=25, hidden_dim=128)
    cnn = EcoPatchCNN(in_channels=12, base_width=32)

    y_mlp = mlp(torch.randn(4, 25))
    y_cnn = cnn(torch.randn(4, 12, 16, 16))
    assert y_mlp.shape == (4,)
    assert y_cnn.shape == (4,)

    p_mlp, p_cnn = count_parameters(mlp), count_parameters(cnn)
    f_mlp = estimate_forward_flops(mlp, (25,))
    f_cnn = estimate_forward_flops(cnn, (12, 16, 16))
    assert p_cnn > p_mlp > 10_000
    # 2D spatial convolutions over 16x16 chips require vastly more FLOPs than a tabular MLP
    assert f_cnn > 100 * f_mlp


def test_buffered_spatial_cv_and_conformal_mc_dropout() -> None:
    gdf, s2_ds, dem_ds = _synthetic_rasters_and_units(n_side=10)
    bundle = extract_multisensor_patches(gdf, s2_ds, dem_ds, patch_size_px=16)
    x_tab = gdf[["f1", "f2", "f3"]].to_numpy(dtype=np.float32)

    mlp_metrics, _, _ = evaluate_torch_model_cv(
        gdf,
        x_tab,
        target_col="sar_hv_mean_db",
        model_name="PyTorchMLP",
        model_factory=lambda: EcoTabularMLP(in_features=3, hidden_dim=32),
        is_image=False,
        scheme="buffered_spatial_block",
        buffer_m=250.0,
        epochs=12,
        batch_size=32,
        mc_passes=10,
        prefer_gpu=False,
        seed=42,
    )
    assert mlp_metrics["oof_r2"] > 0.6
    assert mlp_metrics["total_train_gflops"] > 0.0

    cnn_metrics, cnn_pred, cnn_std = evaluate_torch_model_cv(
        gdf,
        bundle.patches,
        target_col="sar_hv_mean_db",
        model_name="PyTorchPatchCNN",
        model_factory=lambda: EcoPatchCNN(in_channels=12, base_width=16),
        is_image=True,
        scheme="buffered_spatial_block",
        buffer_m=250.0,
        epochs=8,
        batch_size=32,
        mc_passes=8,
        prefer_gpu=False,
        seed=42,
    )
    assert cnn_metrics["oof_r2"] > 0.4
    assert cnn_metrics["total_train_gflops"] > mlp_metrics["total_train_gflops"]

    uq_df, uq_sum = conformalize_mc_dropout_spatial(
        gdf, gdf["sar_hv_mean_db"].to_numpy(), cnn_pred, cnn_std, alpha=0.10
    )
    assert (uq_df["conf_ci_high"] >= uq_df["conf_ci_low"]).all()
    assert 0.70 <= uq_sum["conformalized_spatial_coverage"] <= 1.0
