"""Small shared helpers: JSON-safe serialization and MILP solver status mapping.

Every ``save_*`` function in ``dfi`` writes JSON provenance files that mix
Python, NumPy, and pandas scalars. :func:`to_jsonable` and :func:`write_json`
make those exports robust (NumPy booleans, integers, floats, arrays, paths,
timestamps, NaN/inf) so a long-running notebook never fails at the very last
"save" cell.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np

# scipy.optimize.milp status codes (HiGHS backend)
MILP_STATUS_OPTIMAL = 0
MILP_STATUS_LIMIT_REACHED = 1


def to_jsonable(obj: Any) -> Any:
    """Recursively convert ``obj`` into strict, standards-compliant JSON values.

    - NumPy scalars -> Python scalars; arrays -> lists
    - Non-finite floats (NaN, +/-inf) -> ``None`` (strict JSON has no NaN)
    - Paths, timestamps, and other objects -> ``str``
    - Dataclasses -> dicts
    """
    if obj is None or isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.ndarray):
        return [to_jsonable(v) for v in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [to_jsonable(v) for v in obj]
    if is_dataclass(obj) and not isinstance(obj, type):
        return to_jsonable(asdict(obj))
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def write_json(path: str | Path, payload: Any, indent: int = 2) -> Path:
    """Write ``payload`` as strict JSON (UTF-8), creating parent folders as needed."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(to_jsonable(payload), indent=indent, allow_nan=False),
        encoding="utf-8",
    )
    return out


def milp_solution_status(res: Any) -> str | None:
    """Map a ``scipy.optimize.milp`` result to an honest solution-status label.

    Returns ``"optimal"`` when HiGHS proved optimality (within ``mip_rel_gap``),
    ``"time_limit_feasible"`` when a limit was hit but a feasible incumbent
    exists, and ``None`` when no usable solution was found.
    """
    if getattr(res, "x", None) is None:
        return None
    status = getattr(res, "status", None)
    if status == MILP_STATUS_OPTIMAL:
        return "optimal"
    if status == MILP_STATUS_LIMIT_REACHED:
        return "time_limit_feasible"
    return None


# ---------------------------------------------------------------------------
# Lightweight experiment tracking (reproducibility stack)
# ---------------------------------------------------------------------------

EXPERIMENT_LOG_FILENAME = "experiment_log.jsonl"
_TRACKED_PACKAGES = (
    "numpy", "pandas", "scipy", "scikit-learn", "lightgbm", "torch", "pymoo",
    "geopandas", "shapely", "rasterio", "xarray", "stackstac", "pystac-client",
)


def _package_versions() -> dict[str, str]:
    from importlib import metadata

    versions: dict[str, str] = {}
    for pkg in _TRACKED_PACKAGES:
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            continue
    return versions


def _git_commit() -> str | None:
    """Return the current git commit of the dfi checkout, if available (never raises)."""
    import subprocess

    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip() or None


def run_provenance(stage: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Describe *how* an artifact was produced: code version, environment, parameters.

    ``params_sha256`` fingerprints the (JSON-normalized) parameters so two runs
    with identical settings are recognizable in the experiment log.
    """
    import hashlib
    import platform
    from datetime import datetime, timezone

    try:
        from dfi import __version__ as dfi_version
    except ImportError:  # pragma: no cover - during partial installs
        dfi_version = "unknown"
    clean = to_jsonable(params or {})
    digest = hashlib.sha256(json.dumps(clean, sort_keys=True).encode("utf-8")).hexdigest()
    return {
        "stage": stage,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dfi_version": dfi_version,
        "git_commit": _git_commit(),
        "python": platform.python_version(),
        "platform": platform.platform(terse=True),
        "packages": _package_versions(),
        "params_sha256": digest[:16],
        "params": clean,
    }


def log_experiment(
    study_dir: str | Path,
    stage: str,
    params: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
    artifacts: list[str | Path] | None = None,
) -> dict[str, Any]:
    """Append one run record to ``<study_dir>/experiment_log.jsonl`` and return it.

    Every Phase 0-7 ``save_*`` function calls this, so each study area keeps a
    chronological, machine-readable record of which code, environment, and
    settings produced which artifacts.
    """
    record = run_provenance(stage, params)
    record["metrics"] = to_jsonable(metrics or {})
    record["artifacts"] = [Path(a).name for a in (artifacts or [])]
    log_path = Path(study_dir) / EXPERIMENT_LOG_FILENAME
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, allow_nan=False) + "\n")
    except OSError as exc:  # tracking must never break an analysis save
        import warnings

        warnings.warn(f"Could not append to {log_path}: {exc}", UserWarning, stacklevel=2)
    return record


def read_experiment_log(study_dir: str | Path) -> list[dict[str, Any]]:
    """Read all run records for a study area (oldest first)."""
    log_path = Path(study_dir) / EXPERIMENT_LOG_FILENAME
    if not log_path.exists():
        return []
    return [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
