"""Deep learning remote-sensing models, patch extraction, FLOPs, and Neural UQ (Phase 3).

Provides two PyTorch architectures benchmarked on the exact same 500 m Buffered
Spatial Block CV splits as Phase 2 classical models:
- ``EcoTabularMLP``: Residual tabular MLP on identical 25 biophysical features.
- ``EcoPatchCNN``: Lightweight 2D ResNet-style CNN operating directly on aligned
  multi-channel Sentinel-2 + Copernicus DEM satellite image chips (e.g. 12x16x16).

Includes analytic forward/training FLOPs counting (for Phase 4 Sustainable AI
auditing) and Spatially Conformalized MC Dropout uncertainty intervals.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import torch
import xarray as xr
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from dfi.ecology import compute_morans_i
from dfi.models import make_cv_splits
from dfi.utils import log_experiment, write_json

# Strictly non-SAR optical + terrain patch channels (zero target leakage)
PATCH_OPTICAL_BANDS: tuple[str, ...] = ("B02", "B03", "B04", "B08", "B11", "B12", "ndvi", "ndmi", "nbr")
PATCH_TERRAIN_BANDS: tuple[str, ...] = ("elevation_m", "slope_deg", "twi")


@dataclass
class PatchTensorBundle:
    """Aligned multi-channel satellite patches paired with unit IDs and channel names."""

    patches: np.ndarray  # shape (N, C, H, W), float32
    unit_ids: np.ndarray  # shape (N,)
    channel_names: list[str]
    patch_size_px: int
    pixel_resolution_m: float


def get_device(prefer_gpu: bool = True) -> torch.device:
    """Select CUDA or Apple MPS if available and requested, else CPU."""
    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    if prefer_gpu and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_torch_determinism(seed: int = 42) -> None:
    """Seed NumPy and PyTorch RNGs for reproducible research runs."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def extract_multisensor_patches(
    units_gdf: gpd.GeoDataFrame,
    s2_ds: xr.Dataset,
    dem_ds: xr.Dataset,
    patch_size_px: int = 16,
    optical_bands: tuple[str, ...] = PATCH_OPTICAL_BANDS,
    terrain_bands: tuple[str, ...] = PATCH_TERRAIN_BANDS,
) -> PatchTensorBundle:
    """Extract centered ``(N, C, P, P)`` multi-sensor raster chips for all planning units.

    Resamples the 30 m Copernicus DEM derivatives onto the 20 m Sentinel-2 grid
    once, stacks all channels into a single ``(C, H, W)`` float32 cube, and
    slices ``patch_size_px x patch_size_px`` windows centered on each hexagon's
    metric UTM centroid (edge-padded where units touch the AOI border).
    """
    if patch_size_px < 4 or patch_size_px % 2 != 0:
        raise ValueError(f"patch_size_px must be an even integer >= 4, got {patch_size_px}")

    x_coords = np.asarray(s2_ds.coords["x"].values, dtype=np.float64)
    y_coords = np.asarray(s2_ds.coords["y"].values, dtype=np.float64)
    dx = float(np.median(np.diff(x_coords)))
    dy = float(np.median(np.diff(y_coords)))
    res_m = abs(dx)

    dem_aligned = dem_ds.interp(x=s2_ds.coords["x"], y=s2_ds.coords["y"], method="linear")

    channels: list[np.ndarray] = []
    channel_names: list[str] = []
    for b in optical_bands:
        if b in s2_ds:
            channels.append(s2_ds[b].to_numpy().astype(np.float32))
            channel_names.append(f"s2_{b}")
    for b in terrain_bands:
        if b in dem_aligned:
            channels.append(dem_aligned[b].to_numpy().astype(np.float32))
            channel_names.append(f"dem_{b}")

    if not channels:
        raise ValueError("No valid optical or terrain channels found for patch extraction.")

    cube = np.stack(channels, axis=0)  # (C, H, W)
    c_dim, h_dim, w_dim = cube.shape
    half = patch_size_px // 2

    # Edge-pad spatial dims so boundary hexagons still receive full P x P chips
    padded = np.pad(cube, ((0, 0), (half, half), (half, half)), mode="edge")

    cx = units_gdf["centroid_x"].to_numpy(dtype=np.float64)
    cy = units_gdf["centroid_y"].to_numpy(dtype=np.float64)
    col_idx = np.clip(np.rint((cx - x_coords[0]) / dx).astype(np.int64), 0, w_dim - 1)
    row_idx = np.clip(np.rint((cy - y_coords[0]) / dy).astype(np.int64), 0, h_dim - 1)

    n_units = len(units_gdf)
    patches = np.empty((n_units, c_dim, patch_size_px, patch_size_px), dtype=np.float32)
    for i in range(n_units):
        r0 = int(row_idx[i])
        c0 = int(col_idx[i])
        patches[i] = padded[:, r0 : r0 + patch_size_px, c0 : c0 + patch_size_px]

    return PatchTensorBundle(
        patches=patches,
        unit_ids=units_gdf["unit_id"].to_numpy(),
        channel_names=channel_names,
        patch_size_px=patch_size_px,
        pixel_resolution_m=res_m,
    )


class _ResidualMLPBlock(nn.Module):
    def __init__(self, width: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(width, width),
            nn.LayerNorm(width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
            nn.LayerNorm(width),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class EcoTabularMLP(nn.Module):
    """Residual Tabular MLP trained on identical features as classical baselines."""

    def __init__(self, in_features: int, hidden_dim: int = 128, dropout: float = 0.15) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.res1 = _ResidualMLPBlock(hidden_dim, dropout=dropout)
        self.res2 = _ResidualMLPBlock(hidden_dim, dropout=dropout)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.res1(h)
        h = self.res2(h)
        return self.head(h).squeeze(-1)


class _ConvResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.skip = (
            nn.Identity()
            if in_ch == out_ch
            else nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv(x) + self.skip(x))


class EcoPatchCNN(nn.Module):
    """Lightweight 2D ResNet-style remote-sensing CNN for multi-band raster chips."""

    def __init__(self, in_channels: int, base_width: int = 32, dropout: float = 0.20) -> None:
        super().__init__()
        w1, w2, w3 = base_width, base_width * 2, base_width * 3
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, w1, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(w1),
            nn.GELU(),
        )
        self.stage1 = nn.Sequential(_ConvResBlock(w1, w1), nn.AvgPool2d(2))
        self.stage2 = nn.Sequential(_ConvResBlock(w1, w2), nn.AvgPool2d(2))
        self.stage3 = _ConvResBlock(w2, w3)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(w3 * 2, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.stage1(h)
        h = self.stage2(h)
        h = self.stage3(h)
        avg_pool = h.mean(dim=(2, 3))
        max_pool = h.amax(dim=(2, 3))
        pooled = torch.cat([avg_pool, max_pool], dim=1)
        return self.head(pooled).squeeze(-1)


def count_parameters(model: nn.Module) -> int:
    """Count total trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def estimate_forward_flops(model: nn.Module, sample_shape: tuple[int, ...]) -> int:
    """Analytically count forward-pass FLOPs (2 * MACs) for Conv2d and Linear layers.

    Uses temporary forward hooks on a single dummy input so FLOPs accounting
    requires zero external profiling packages and matches both CPU and GPU runs.
    """
    total_flops = 0
    hooks = []

    def _conv_hook(mod: nn.Conv2d, _inp: Any, out: torch.Tensor) -> None:
        nonlocal total_flops
        _, out_c, out_h, out_w = out.shape
        k_h, k_w = mod.kernel_size
        in_c_per_group = mod.in_channels // mod.groups
        macs = out_c * out_h * out_w * in_c_per_group * k_h * k_w
        total_flops += 2 * macs

    def _linear_hook(mod: nn.Linear, _inp: Any, out: torch.Tensor) -> None:
        nonlocal total_flops
        n_vecs = out.numel() // mod.out_features
        macs = n_vecs * mod.in_features * mod.out_features
        total_flops += 2 * macs

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(_conv_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(_linear_hook))

    was_training = model.training
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        dummy = torch.zeros((1, *sample_shape), dtype=torch.float32, device=device)
        model(dummy)
    for h in hooks:
        h.remove()
    if was_training:
        model.train()
    return total_flops


def _augment_satellite_batch(x: torch.Tensor) -> torch.Tensor:
    """Apply random dihedral symmetries (flips + 90-deg rotations) to nadir chips."""
    if torch.rand(1).item() < 0.5:
        x = torch.flip(x, dims=[-1])
    if torch.rand(1).item() < 0.5:
        x = torch.flip(x, dims=[-2])
    k = int(torch.randint(0, 4, (1,)).item())
    if k > 0:
        x = torch.rot90(x, k=k, dims=[-2, -1])
    return x


def _standardize_in_fold(
    x_tr: np.ndarray,
    x_va: np.ndarray,
    is_image: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Impute NaNs and standardize strictly from training-fold statistics."""
    if is_image:
        # Compute per-channel mean/std over (N, H, W)
        mean = np.nanmean(x_tr, axis=(0, 2, 3), keepdims=True).astype(np.float32)
        std = np.nanstd(x_tr, axis=(0, 2, 3), keepdims=True).astype(np.float32)
    else:
        mean = np.nanmean(x_tr, axis=0, keepdims=True).astype(np.float32)
        std = np.nanstd(x_tr, axis=0, keepdims=True).astype(np.float32)

    mean = np.where(np.isfinite(mean), mean, 0.0).astype(np.float32)
    std = np.where(np.isfinite(std) & (std > 1e-6), std, 1.0).astype(np.float32)

    x_tr_clean = np.where(np.isfinite(x_tr), x_tr, mean)
    x_va_clean = np.where(np.isfinite(x_va), x_va, mean)
    return ((x_tr_clean - mean) / std).astype(np.float32), ((x_va_clean - mean) / std).astype(
        np.float32
    )


def _enable_mc_dropout(model: nn.Module) -> None:
    """Keep BatchNorm/LayerNorm frozen in eval mode while enabling Dropout layers."""
    model.eval()
    for mod in model.modules():
        if isinstance(mod, (nn.Dropout, nn.Dropout2d)):
            mod.train()


def _train_single_torch_fold(
    model: nn.Module,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    *,
    is_image: bool,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    mc_passes: int,
    device: torch.device,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Train one fold and return (mean_pred, mc_std, train_sec, infer_sec)."""
    set_torch_determinism(seed)
    x_tr_s, x_va_s = _standardize_in_fold(x_tr, x_va, is_image=is_image)

    y_mean = float(np.mean(y_tr))
    y_std = float(np.std(y_tr)) if float(np.std(y_tr)) > 1e-6 else 1.0
    y_tr_s = ((y_tr - y_mean) / y_std).astype(np.float32)

    ds = TensorDataset(torch.from_numpy(x_tr_s), torch.from_numpy(y_tr_s))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)

    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    loss_fn = nn.HuberLoss(delta=1.0)

    t0 = time.perf_counter()
    model.train()
    for _ in range(epochs):
        for bx, by in loader:
            bx = bx.to(device, non_blocking=True)
            by = by.to(device, non_blocking=True)
            if is_image:
                bx = _augment_satellite_batch(bx)
            optimizer.zero_grad(set_to_none=True)
            pred = model(bx)
            loss = loss_fn(pred, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
        scheduler.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    train_sec = time.perf_counter() - t0

    # Deterministic point prediction + MC Dropout uncertainty passes
    va_tensor = torch.from_numpy(x_va_s)
    va_loader = DataLoader(TensorDataset(va_tensor), batch_size=max(batch_size * 2, 128), shuffle=False)

    t1 = time.perf_counter()
    model.eval()
    det_chunks: list[np.ndarray] = []
    with torch.no_grad():
        for (bx,) in va_loader:
            out = model(bx.to(device)).cpu().numpy()
            det_chunks.append(out)
    det_pred = np.concatenate(det_chunks) * y_std + y_mean

    if mc_passes > 1:
        _enable_mc_dropout(model)
        mc_samples = np.empty((mc_passes, len(x_va_s)), dtype=np.float32)
        with torch.no_grad():
            for t in range(mc_passes):
                chunks = []
                for (bx,) in va_loader:
                    chunks.append(model(bx.to(device)).cpu().numpy())
                mc_samples[t] = np.concatenate(chunks) * y_std + y_mean
        mc_std = np.std(mc_samples, axis=0)
    else:
        mc_std = np.zeros(len(x_va_s), dtype=np.float32)

    if device.type == "cuda":
        torch.cuda.synchronize()
    infer_sec = time.perf_counter() - t1

    return det_pred.astype(np.float64), mc_std.astype(np.float64), train_sec, infer_sec


def conformalize_mc_dropout_spatial(
    df: gpd.GeoDataFrame,
    y_true: np.ndarray,
    oof_pred: np.ndarray,
    oof_mc_std: np.ndarray,
    alpha: float = 0.10,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Calibrate raw MC Dropout std into spatially valid (1-alpha) conformal intervals.

    Uses cross-fold spatial calibration: for each spatial fold f, computes the
    conformal scale factor q_hat from normalized residuals ``|y - y_hat| / (sigma + eps)``
    on all OTHER spatial folds, then applies q_hat strictly out-of-sample to fold f.
    Also reports raw Gaussian 90% MC Dropout coverage to expose neural overconfidence.
    """
    folds = df["spatial_cv_fold"].to_numpy()
    unique_folds = sorted(int(f) for f in np.unique(folds))
    eps = 1e-3

    # Raw Gaussian z_{1 - alpha/2} interval (~1.645 for 90% coverage)
    from scipy.stats import norm

    z_raw = float(norm.ppf(1.0 - alpha / 2.0))
    raw_lo = oof_pred - z_raw * oof_mc_std
    raw_hi = oof_pred + z_raw * oof_mc_std

    conf_lo = np.full(len(df), np.nan, dtype=np.float64)
    conf_hi = np.full(len(df), np.nan, dtype=np.float64)
    q_hats: list[float] = []

    for f in unique_folds:
        te = (folds == f) & np.isfinite(oof_pred)
        cal = (folds != f) & np.isfinite(oof_pred)
        if te.sum() == 0 or cal.sum() < 20:
            continue
        scores = np.abs(y_true[cal] - oof_pred[cal]) / (oof_mc_std[cal] + eps)
        n_cal = len(scores)
        q_level = min(1.0, np.ceil((1.0 - alpha) * (n_cal + 1)) / n_cal)
        q_hat = float(np.quantile(scores, q_level, method="higher"))
        q_hats.append(q_hat)

        half_w = q_hat * (oof_mc_std[te] + eps)
        conf_lo[te] = oof_pred[te] - half_w
        conf_hi[te] = oof_pred[te] + half_w

    valid = np.isfinite(conf_lo) & np.isfinite(conf_hi)
    raw_cov = float(((y_true[valid] >= raw_lo[valid]) & (y_true[valid] <= raw_hi[valid])).mean())
    conf_cov = float(((y_true[valid] >= conf_lo[valid]) & (y_true[valid] <= conf_hi[valid])).mean())
    conf_widths = conf_hi[valid] - conf_lo[valid]

    out_df = pd.DataFrame(
        {
            "unit_id": df["unit_id"].to_numpy(),
            "pred": np.round(oof_pred, 4),
            "mc_std": np.round(oof_mc_std, 4),
            "conf_ci_low": np.round(conf_lo, 4),
            "conf_ci_high": np.round(conf_hi, 4),
            "conf_ci_width": np.round(conf_hi - conf_lo, 4),
            "covered": np.where(valid, (y_true >= conf_lo) & (y_true <= conf_hi), False),
        }
    )
    summary = {
        "target_coverage": round(1.0 - alpha, 3),
        "raw_mc_dropout_coverage": round(raw_cov, 4),
        "conformalized_spatial_coverage": round(conf_cov, 4),
        "mean_interval_width": round(float(np.mean(conf_widths)), 4),
        "median_interval_width": round(float(np.median(conf_widths)), 4),
        "mean_conformal_scale_q_hat": round(float(np.mean(q_hats)), 4),
    }
    return out_df, summary


def evaluate_torch_model_cv(
    df: gpd.GeoDataFrame,
    x_data: np.ndarray,
    target_col: str,
    *,
    model_name: str,
    model_factory: Any,
    is_image: bool,
    scheme: str = "buffered_spatial_block",
    buffer_m: float = 500.0,
    epochs: int = 25,
    batch_size: int = 128,
    lr: float = 1.5e-3,
    weight_decay: float = 1e-3,
    mc_passes: int = 20,
    prefer_gpu: bool = True,
    seed: int = 42,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Run full K-fold / Buffered Spatial Block CV for a PyTorch model with FLOPs & UQ."""
    # Cap PyTorch CPU threads cleanly to avoid OpenMP contention on large hosts
    torch.set_num_threads(min(4, os.cpu_count() or 2))
    device = get_device(prefer_gpu=prefer_gpu)
    y = df[target_col].to_numpy(dtype=np.float64)
    splits = make_cv_splits(df, scheme=scheme, buffer_m=buffer_m, seed=seed)

    # Profile architecture parameters and analytic forward FLOPs once
    probe_model = model_factory()
    n_params = count_parameters(probe_model)
    fwd_flops = estimate_forward_flops(probe_model, sample_shape=tuple(x_data.shape[1:]))
    del probe_model

    oof_pred = np.full(len(df), np.nan, dtype=np.float64)
    oof_mc_std = np.full(len(df), np.nan, dtype=np.float64)
    fold_r2s: list[float] = []
    total_train_sec = 0.0
    total_infer_sec = 0.0
    total_train_samples_seen = 0

    for fold_i, (tr_idx, va_idx) in enumerate(splits):
        model = model_factory()
        pred_va, std_va, tr_s, inf_s = _train_single_torch_fold(
            model,
            x_data[tr_idx],
            y[tr_idx],
            x_data[va_idx],
            is_image=is_image,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            mc_passes=mc_passes,
            device=device,
            seed=seed + fold_i,
        )
        oof_pred[va_idx] = pred_va
        oof_mc_std[va_idx] = std_va
        fold_r2s.append(float(r2_score(y[va_idx], pred_va)))
        total_train_sec += tr_s
        total_infer_sec += inf_s
        total_train_samples_seen += len(tr_idx) * epochs

    valid = np.isfinite(oof_pred)
    oof_r2 = float(r2_score(y[valid], oof_pred[valid]))
    oof_rmse = float(root_mean_squared_error(y[valid], oof_pred[valid]))
    oof_mae = float(mean_absolute_error(y[valid], oof_pred[valid]))
    rho, _ = spearmanr(y[valid], oof_pred[valid])

    tmp = df[["centroid_x", "centroid_y"]].copy()
    tmp["oof_residual"] = y - oof_pred
    res_moran = compute_morans_i(tmp, "oof_residual")["morans_i"]

    # Standard training FLOPs accounting: ~3x forward FLOPs per sample (1 fwd + 2 bwd)
    total_train_gflops = (3.0 * fwd_flops * total_train_samples_seen) / 1e9
    # One deterministic pass + (optional) MC Dropout passes over every landscape unit
    n_infer_passes = 1 + (mc_passes if mc_passes > 1 else 0)
    infer_gflops = (fwd_flops * len(df) * n_infer_passes) / 1e9

    metrics = {
        "cv_scheme": scheme,
        "model": model_name,
        "device": str(device),
        "n_params": n_params,
        "forward_flops_per_sample": fwd_flops,
        "total_train_gflops": round(total_train_gflops, 3),
        "landscape_infer_gflops": round(infer_gflops, 4),
        "epochs": epochs,
        "mc_passes": mc_passes,
        "n_inference_passes": n_infer_passes,
        "oof_r2": round(oof_r2, 4),
        "fold_r2_mean": round(float(np.mean(fold_r2s)), 4),
        "fold_r2_std": round(float(np.std(fold_r2s)), 4),
        "oof_rmse": round(oof_rmse, 4),
        "oof_mae": round(oof_mae, 4),
        "spearman_rho": round(float(rho) if np.isfinite(rho) else 0.0, 4),
        "residual_morans_i": round(float(res_moran), 4) if np.isfinite(res_moran) else np.nan,
        "total_train_sec": round(total_train_sec, 3),
        "total_infer_sec": round(total_infer_sec, 4),
    }
    return metrics, oof_pred, oof_mc_std


def save_deep_ml_artifacts(
    study_id: str,
    predictions_gdf: gpd.GeoDataFrame,
    benchmark_payload: dict[str, Any],
    output_dir: str | Path,
) -> dict[str, Path]:
    """Persist Phase 3 PyTorch predictions, conformal MC Dropout UQ, and FLOPs benchmarks."""
    out_dir = Path(output_dir) / study_id
    out_dir.mkdir(parents=True, exist_ok=True)

    pred_path = out_dir / "ml_predictions_deep.parquet"
    bench_path = out_dir / "ml_deep_benchmark.json"

    predictions_gdf.to_parquet(pred_path)
    write_json(bench_path, benchmark_payload)
    log_experiment(
        out_dir,
        "phase3_deep_learning",
        params={k: v for k, v in benchmark_payload.items() if k != "metrics"},
        metrics={"metrics": benchmark_payload.get("metrics")},
        artifacts=[pred_path, bench_path],
    )
    return {"predictions": pred_path, "benchmark": bench_path}
