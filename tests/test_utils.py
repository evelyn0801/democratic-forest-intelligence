"""Unit tests for shared JSON serialization and MILP status helpers."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from dfi.utils import milp_solution_status, to_jsonable, write_json


def test_to_jsonable_handles_numpy_nan_and_paths(tmp_path: Path) -> None:
    payload = {
        "f32": np.float32(1.5),
        "flag": np.bool_(True),
        "ints": np.arange(3, dtype=np.int64),
        "nan": float("nan"),
        "inf": np.float64("inf"),
        7: Path("/tmp/x"),
        "nested": [{"v": np.int32(4)}],
    }
    out = to_jsonable(payload)
    assert out == {
        "f32": 1.5,
        "flag": True,
        "ints": [0, 1, 2],
        "nan": None,
        "inf": None,
        "7": "/tmp/x",
        "nested": [{"v": 4}],
    }
    path = write_json(tmp_path / "sub" / "doc.json", payload)
    # Strict JSON: no NaN/Infinity tokens, parseable by any JSON consumer
    text = path.read_text(encoding="utf-8")
    assert "NaN" not in text and "Infinity" not in text
    assert json.loads(text)["flag"] is True


def test_milp_status_mapping_is_honest() -> None:
    assert milp_solution_status(SimpleNamespace(x=np.ones(2), status=0)) == "optimal"
    assert milp_solution_status(SimpleNamespace(x=np.ones(2), status=1)) == "time_limit_feasible"
    assert milp_solution_status(SimpleNamespace(x=np.ones(2), status=2)) is None
    assert milp_solution_status(SimpleNamespace(x=None, status=0)) is None


def test_experiment_log_records_provenance(tmp_path: Path) -> None:
    from dfi.utils import log_experiment, read_experiment_log

    log_experiment(tmp_path, "phase_x", params={"seed": np.int64(42)}, metrics={"r2": float("nan")})
    log_experiment(tmp_path, "phase_x", params={"seed": 42}, artifacts=[tmp_path / "a.json"])
    records = read_experiment_log(tmp_path)
    assert [r["stage"] for r in records] == ["phase_x", "phase_x"]
    assert records[0]["params_sha256"] == records[1]["params_sha256"]  # same settings
    assert records[0]["metrics"]["r2"] is None and records[1]["artifacts"] == ["a.json"]
    assert records[0]["dfi_version"] and "numpy" in records[0]["packages"]
