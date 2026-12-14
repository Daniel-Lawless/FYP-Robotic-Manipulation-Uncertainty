"""Simulator-free formal plans and runs. The planner, scheduler, runner, validator, calibration
and analysis run unchanged; only R3 admission (Admitter), snapshot decoding, the implementation
identity and the physical attempts (stochastic_synthetic.Script) are substituted."""

import dataclasses
import hashlib
import json
import math
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stochastic"))

import dev_synthetic as D  # noqa: E402
import stochastic_synthetic as S  # noqa: E402

from robot_uncertainty.dataset.observations import ObjectRow, PreActionObservation  # noqa: E402
from robot_uncertainty.formal import config, population  # noqa: E402
from robot_uncertainty.sim import decision  # noqa: E402
from robot_uncertainty.stochastic import plan as planning  # noqa: E402

HALF = [0.10398971991233079, 0.031635917302881476]
PROTOCOL = Path(__file__).resolve().parents[2] / "notes" / "M3_4b_FINAL_PROTOCOL.md"

# Every cardinality regime, small quotas, the production rules and thresholds.
TEST = dataclasses.replace(
    config.FORMAL,
    evaluation=config.Namespace("syn_eval", "syne", "tests/formal/evaluation"),
    calibration=config.Namespace("syn_oodcal", "sync", "tests/formal/calibration"),
    representative=((0, 4), (1, 4), (2, 4), (3, 4), (4, 14), (5, 2), (6, 12), (7, 6), (8, 3)),
    calibration_roots=((6, 4), (7, 2), (8, 1)),
    audits=3,
    diagnostic=True,
)


def empty_inventory(layouts=()):
    rows = [{"id": f"p{i}", "count": len(v) - 1, "layout": v} for i, v in enumerate(layouts)]
    sources = [{"name": "synthetic", "layouts": rows}]
    return {"inventory_version": 1, "sources": sources, "entries": len(rows)}


def observation(layout, shift=None):
    objects = [
        ObjectRow(
            n,
            "target" if n == "target" else "distractor",
            [v[0], v[1], 0.8398921984397832 if n == "target" else 0.8548921984397888],
            math.remainder(v[2], 2 * math.pi),
            [0.04, 0.04, 0.08] if n == "target" else [0.05, 0.05, 0.11],
            False,
        )
        for n, v in layout.items()
    ]
    return PreActionObservation(
        objects=tuple(objects),
        goal_position=[0.0, 0.18, 0.8],
        goal_radius=0.05,
        eef_position=[-0.1, 0.0, 1.0],
        eef_yaw=1.6 + (shift or 0.0),
        gripper_width=0.08,
        joint_positions=[0.0, 0.2, 0.0, -2.6, 0.0, 2.9, 0.8],
        robot_base_position=[-0.56, 0.0, 0.912],
        robot_base_rotation=np.eye(3),
        decision_index=0,
        targets_remaining=1,
        decisions_remaining=1,
        observation_model="exact",
    )


class Admitter:
    """Admits every layout except the scene ids in refuse; counts its calls."""

    def __init__(self, refuse=(), shift=None):
        self.refuse, self.shift, self.calls = set(refuse), shift or {}, []

    def __call__(self, scene_id, count, layout):
        self.calls.append(scene_id)
        if scene_id in self.refuse:
            return population.Refusal("inadmissible", ["synthetic refusal"])
        payload = json.dumps([scene_id, layout]).encode()
        return population.Admission(
            observation(layout, self.shift.get(scene_id)),
            {
                "file": f"snapshots/{scene_id}.snapshot",
                "sha256": hashlib.sha256(payload).hexdigest(),
                "bytes": len(payload),
                "snapshot_id": S.h("snapshot", scene_id),
                "state_id": S.h("state", scene_id),
                "compatibility_id": S.h("environment", count),
            },
            HALF,
            payload,
        )


def decode_snapshot(payload):
    scene_id, layout = json.loads(payload)
    return NS(
        snapshot_id=S.h("snapshot", scene_id),
        state_id=S.h("state", scene_id),
        compatibility_id=S.h("environment", len(layout) - 1),
        lineage=NS(label=scene_id),
        witness=None,
    )


config.SPECS[TEST.study] = TEST  # this study exists only in the tests


def install_plan(monkeypatch, spec=TEST):
    from robot_uncertainty.stochastic import devplan

    monkeypatch.setitem(config.SPECS, spec.study, spec)
    monkeypatch.setattr(decision, "decode_snapshot", decode_snapshot)
    monkeypatch.setattr(devplan, "witness_problems", lambda pre, snapshot, count: [])
    monkeypatch.setattr(population.devplan, "witness_problems", lambda *a: [])


def write_plan(out, spec=TEST, inventory=None, admitter=None):
    """The frozen synthetic plan directory (install_plan first)."""
    from robot_uncertainty.sim import replay

    original = replay.execution_identity
    replay.execution_identity = lambda c: D.REAL
    try:
        population.write_plan(
            out,
            spec,
            inventory or empty_inventory(),
            PROTOCOL,
            admitter=admitter or Admitter(),
            log=lambda m: None,
        )
    finally:
        replay.execution_identity = original
    return out


def resealed_plan(source, target, name, change):
    """A copy of a frozen plan directory with one JSON document (plan.json, variants.json or
    predecessors.json) changed, its digest in plan.json, the plan's seal and SHA256SUMS
    recomputed: every ordinary internal hash agrees with the change, so only an independent
    check can refuse it."""
    shutil.copytree(source, target)
    for n in {name, population.PLAN_FILE, "SHA256SUMS"}:  # the files rewritten
        (target / n).chmod(0o644)
    value = json.loads((target / name).read_bytes())
    change(value)
    if name == population.PLAN_FILE:
        plan = value
    else:
        data = planning.canonical_json(value)
        (target / name).write_bytes(data)
        plan = json.loads((target / population.PLAN_FILE).read_bytes())
        key = {population.VARIANTS_FILE: "variants", population.INVENTORY_FILE: "inventory"}[name]
        plan[key]["sha256"] = planning.sha256_bytes(data)
    (target / population.PLAN_FILE).write_bytes(planning.canonical_json(population.seal(plan)))
    lines = []
    for line in (target / "SHA256SUMS").read_text().splitlines():
        n = line.split("  ", 1)[1]
        lines.append(f"{planning.sha256_bytes((target / n).read_bytes())}  {n}\n")
    (target / "SHA256SUMS").write_text("".join(lines))
    return target


def shift_first_alpha(package: dict) -> None:
    """Adds 0.25 to the first fitted floating-point alpha of a calibration package's strategies,
    depth first in document order."""

    def first(value):
        if isinstance(value, dict):
            if isinstance(value.get("alpha"), float):
                return value
            values = value.values()
        elif isinstance(value, list):
            values = value
        else:
            return None
        return next((c for v in values if (c := first(v)) is not None), None)

    coefficients = first(package["strategies"])
    if coefficients is None:
        raise AssertionError("the calibration package has no fitted alpha to alter")
    coefficients["alpha"] += 0.25


# --- calibration populations --------------------------------------------------------------------


def population_data(name="ood", per_count=130, seed=0, informative=0.0, study=None):
    """A calibration population with genuine ensemble arithmetic. informative > 0 makes the
    members' disagreement predict failures beyond their mean (0: it carries no information)."""
    from robot_uncertainty.ensemble.signals import log_mean_probabilities, signals
    from robot_uncertainty.formal.calibration import CalibrationData

    rng = np.random.default_rng(seed)
    counts = np.repeat([6, 7, 8] if name == "ood" else range(5), per_count)
    n = len(counts)
    logit = rng.normal(-0.6, 1.5, (n, 1)) + rng.normal(0, 1.3, (n, 2))  # failure logit
    spread = rng.gamma(2.0, 0.35, (n, 2))
    z = -logit[:, None, :, None] + rng.normal(0, 0.15, (n, 5, 2, 1))
    z = z + spread[:, None, :, None] * rng.normal(0, 1, (n, 5, 2, 5))
    true = logit + informative * (spread - 0.7)
    y = (rng.random((n, 2)) > 1 / (1 + np.exp(-true))).astype(float)
    flat = z.reshape(-1, 5)
    log_p, log_f = log_mean_probabilities(flat)
    shape = (n, 5, 2)
    return CalibrationData(
        name,
        study or f"syn_{name}",
        tuple(f"{name}-{i:05d}" for i in range(n)),
        counts,
        log_p.reshape(shape),
        log_f.reshape(shape),
        signals(flat)["u_epi"].reshape(shape),
        y,
    )


# --- instruments --------------------------------------------------------------------------------


class SyntheticModel:
    """Five by five deterministic functions of the real relational features. Members spread more
    as distractors accumulate near the grasp, and a little with every one present."""

    synthetic = True
    identity = {"synthetic": "test model 1"}

    def member_logits(self, inputs):
        from robot_uncertainty.ensemble.relational_features import build_features

        f = build_features(inputs)
        d = np.hypot(f.relations[..., 0], f.relations[..., 1])
        near = np.where(f.relation_mask, np.exp(-d / 0.08), 0.0).sum(axis=1)
        offset = np.sin(137.0 * f.context[:, 0] + 91.0 * f.context[:, 29])
        base = 2.6 - 5.0 * near + 0.8 * offset
        spread = 0.15 + 0.06 * f.count + 1.2 * near
        k = np.arange(25).reshape(5, 5)
        phase = 53.0 * f.context[:, 1] + 29.0 * f.context[:, 29]
        noise = np.sin(phase[:, None, None] + 2.399 * k) + 0.4 * np.cos(1.7 * k)
        z = base[:, None, None] + spread[:, None, None] * noise
        return z, {"count_outside_training_range": f.count > 4, "any": f.count > 4}
