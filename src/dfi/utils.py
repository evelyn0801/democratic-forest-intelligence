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
