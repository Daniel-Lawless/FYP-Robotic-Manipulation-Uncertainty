import csv
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

# The script imports the Lift environment, so loading it needs MuJoCo and robosuite;
# these tests run no physics: trial() is replaced by synthetic results.
pytest.importorskip("mujoco")
pytest.importorskip("robosuite")

from robot_uncertainty.sim.primitives import GraspResult, PhaseResult  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "diagnose_yaw_switch.py"
COMMITTED = ROOT / "data" / "validation" / "yaw_switch.csv"
YAW_ERROR, FINAL_YAW_ERROR = 0.01, -0.02  # radians, in every synthetic closed grasp


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("diagnose_yaw_switch", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_mean_abs_uses_only_the_available_measurements(script) -> None:
    mixed = [{"e": -2.0}, {"e": ""}, {"e": 1.0}]
    assert script.mean_abs(mixed, "e") == "1.500 (2/3)"  # not 1.000: no zero substituted
    assert script.mean_abs([{"e": ""}, {"e": ""}], "e") == "n/a (0/2)"
    values = [0.1234, -0.5, 2.25]
    rows = [{"e": v} for v in values]
    # All available: the same number the summary printed before, with its count.
    assert script.mean_abs(rows, "e") == f"{np.mean([abs(v) for v in values]):.3f} (3/3)"


def synthetic(aborted: bool) -> GraspResult:
    """An early-aborted grasp (descend timed out, no close) or a verified one."""
    phases = [PhaseResult("open", True, 10, 0.0, 0.0), PhaseResult("pregrasp", True, 12, 0.0, 0.0)]
    if aborted:
        phases += [
            PhaseResult("descend", False, 80, 0.03, 0.0),
            PhaseResult("withdraw", True, 15, 0.008, 0.0),
        ]
    else:
        phases += [PhaseResult(p, True, 10, 0.0, 0.0) for p in ("descend", "close", "lift", "hold")]
    return GraspResult(
        success=not aborted,
        phases=phases,
        object_start=np.zeros(3),
        object_final=np.array([0.0, 0.0, 0.0 if aborted else 0.09]),
        finger_gap=0.08 if aborted else 0.042,
        face_axis=None if aborted else 0,
        yaw_error=None if aborted else YAW_ERROR,
        final_yaw_error=None if aborted else FINAL_YAW_ERROR,
        control_steps=sum(p.steps for p in phases),
        close_executed=not aborted,
    )


def test_report_handles_early_aborts_and_still_writes_every_row(
    script, monkeypatch, tmp_path, capsys
) -> None:
    """Two seeds. eps = 0: both trials abort early (no measurement); eps > 0: seed 0
    aborts (mixed); eps < 0: both close (all available)."""

    def trial(seed, delta, eps):
        aborted = eps == 0.0 or (eps > 0.0 and seed == 0)
        return synthetic(aborted), "state", None if aborted else 0.042

    monkeypatch.setattr(script, "trial", trial)
    out = tmp_path / "yaw_switch.csv"
    monkeypatch.setattr(sys, "argv", ["diagnose_yaw_switch.py", "--seeds", "2", "--out", str(out)])
    script.main()
    printed = capsys.readouterr().out

    with open(out, newline="") as f:
        rows = list(csv.DictReader(f))
    with open(COMMITTED, newline="") as f:
        assert list(rows[0]) == next(csv.reader(f))  # the committed columns, in order
    assert len(rows) == 2 * len(script.DELTAS_DEG) * len(script.EPS_DEG)  # every trial kept
    unavailable = ("yaw_err_close_deg", "yaw_err_final_deg", "face_axis", "face_width_mm")
    for row in rows:
        eps, seed = float(row["eps_deg"]), int(row["seed"])
        if eps == 0.0 or (eps > 0.0 and seed == 0):
            assert all(row[k] == "" for k in unavailable), row  # empty, not zero
            assert row["success"] == "False"
        else:
            assert float(row["yaw_err_close_deg"]) == np.degrees(YAW_ERROR)
            assert float(row["yaw_err_final_deg"]) == np.degrees(FINAL_YAW_ERROR)
            assert row["face_axis"] == "0"

    close, final = abs(np.degrees(YAW_ERROR)), abs(np.degrees(FINAL_YAW_ERROR))
    lines = {tuple(line.split()[:2]): line for line in printed.splitlines() if line[:5].strip()}
    assert "n/a (0/2)" in lines["45", "+0.00"]  # nothing measured
    assert lines["45", "+0.00"].count("n/a (0/2)") == 2
    assert f"{close:.3f} (1/2)" in lines["45", "+0.50"]  # mixed: the closed trial only
    assert f"{final:.3f} (1/2)" in lines["45", "+0.50"]
    assert f"{close:.3f} (2/2)" in lines["45", "-0.50"]  # all available
    assert f"{final:.3f} (2/2)" in lines["45", "-0.50"]
    assert f"Per-trial rows written to {out}" in printed
