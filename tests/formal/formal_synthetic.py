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
from robot_uncertainty.formal import config, population, schedule  # noqa: E402
from robot_uncertainty.sim import decision  # noqa: E402
from robot_uncertainty.stochastic import plan as planning  # noqa: E402
from robot_uncertainty.stochastic import run as running  # noqa: E402
from robot_uncertainty.stochastic import validate  # noqa: E402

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


def script(outcomes=None, **kw):
    return S.Script(outcomes=outcomes, ident=D.IDENT, **kw)


def install_run(monkeypatch, sc):
    """Scripted attempts under the runner's own create, execute, recover and aggregate."""
    monkeypatch.setattr(running.replay, "execution_identity", lambda c: D.REAL)
    monkeypatch.setattr(validate, "decode", D.decode)
    monkeypatch.setattr(validate, "compare", S.compare)
    monkeypatch.setitem(running._W, "plan", None)

    def prepare(task):
        view = running._plan(task)
        idx = running._W["plan"][2]
        root = idx.by_id[task["root_id"]]
        return {
            "units": validate.root_units(view, root, idx),
            "root": root,
            "spec": idx.spec,
            "env_build_seconds": 0.0,
        }

    monkeypatch.setattr(running, "_prepare", prepare)
    monkeypatch.setattr(running, "_attempt", sc.attempt)
    monkeypatch.setattr(running, "free_bytes", lambda path: sc.free)


def stage_run(plan_dir, run_dir, stage, prerequisite=None, workers=1):
    _, verified = running.create_run_verified(
        plan_dir, run_dir, "diagnostic", workers, stage, prerequisite=prerequisite
    )
    return S.execute(run_dir, workers, verified=verified)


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


def uniform(*key):
    return int(S.h(*key)[:13], 16) / 16**13


def outcomes_for(loaded, predictions_by_population, effect=1.5, technical=()):
    """unit_id -> status. Success probability follows the ensemble mean, lowered where members
    disagree; the uniform is shared by every scene and action of a family and rollout."""
    out = {}
    tables = {}
    for p in predictions_by_population:
        u = np.sqrt(p.arrays["u_epi"].mean(axis=1))
        z = p.arrays["logits"].mean(axis=(1, 2)) * 0.8 - effect * 4 * (u - 0.15)
        tables |= {k: float(1 / (1 + np.exp(-z[i]))) for k, i in p.index.items()}
    for unit in schedule.scientific_units(loaded.plan):
        u = uniform("outcome", unit["parent_root_id"], unit["rollout"], unit["slot"])
        success = u < tables[unit["scene_id"], unit["slot"]]
        status = "success" if success else ("abort" if u > 0.97 else "failure")
        uid = f"{unit['scene_id']}/r{unit['rollout']:02d}/a{unit['slot']}"
        out[uid] = status
        out[uid.replace("/r", "/rep")] = status
    out.update(dict.fromkeys(technical, "technical"))
    return out


WORLD = dataclasses.replace(
    TEST,
    evaluation=config.Namespace("syn_world", "synw", "tests/formal/world"),
    calibration=config.Namespace("syn_worldcal", "synv", "tests/formal/world-calibration"),
    representative=(
        (0, 6), (1, 6), (2, 6), (3, 6), (4, 14), (5, 4), (6, 112), (7, 12), (8, 6),
    ),
    calibration_roots=((6, 6), (7, 3), (8, 2)),
)  # fmt: skip
config.SPECS[WORLD.study] = WORLD


def synthetic_package(loaded, predictions, out, seed=11):
    """A calibration package bound to the plan, fitted on separate synthetic populations large
    enough for the production feasibility thresholds."""
    from robot_uncertainty.formal import calibration

    populations = {
        "ood": population_data("ood", 160, seed, informative=2.0),
        "id": population_data("id", 100, seed, informative=2.0),
    }
    bindings = calibration.package_bindings(
        loaded, predictions, predictions, {"mode": "diagnostic"}, {"population": "synthetic"}
    )
    calibration.write_package(out, calibration.build_package(populations, bindings))
    return calibration.load_package(out)


def build_world(root, monkeypatch, spec=WORLD, workers=3):
    """The complete pipeline up to the report inputs, on disk under root: plan, predictions,
    Stage C, calibration package, Stage R and Stage K (with one approved technical failure in
    each of R and K). Returns the paths and the script."""
    from robot_uncertainty.formal import instruments

    install_plan(monkeypatch, spec)
    plan_dir = write_plan(root / "plan", spec)
    loaded = population.load(plan_dir)
    model = SyntheticModel()
    evaluation = instruments.predict_plan(loaded, "evaluation", model, root / "evaluation")
    calibration = instruments.predict_plan(loaded, "calibration", model, root / "calibration")
    controlled = [c for c in loaded.plan["controlled"] if c["parent_count"] == 6]
    lost = {
        "R": f"{loaded.plan['stages']['R']['roots'][100]['root_id']}/r00/a1",
        "K": f"{controlled[3]['scene_id']}/r01/a{controlled[3]['slot']}",
    }
    sc = script(outcomes_for(loaded, (evaluation, calibration), technical=lost.values()))
    install_run(monkeypatch, sc)
    stage_run(plan_dir, root / "C", "C", workers=workers)
    package = synthetic_package(loaded, calibration, root / "package")
    for stage, prerequisite in (("R", root / "package"), ("K", root / "R")):
        out = stage_run(plan_dir, root / stage, stage, prerequisite, workers=workers)
        assert not out["complete"]  # halted on the first technical failure
        running.approve_technical(root / stage, [lost[stage]], "synthetic owner decision")
        assert S.execute(root / stage, workers)["complete"]
    return NS(
        root=root, spec=spec, loaded=loaded, script=sc, lost=lost, package=package,
        evaluation=evaluation, calibration=calibration,
        paths=(plan_dir, root / "R", root / "K", root / "evaluation", root / "package"),
    )  # fmt: skip


# --- analysis inputs without a plan or run ---------------------------------------------------

STUDY = "mini"


class Package:
    """Risk-only and augmented failure probabilities that differ by a known amount."""

    sha256 = "package"
    content = {
        "bindings": {"plan_identity": "plan", "model": {"m": 1}},
        "strategies": {
            s: {
                "repetitions": [
                    {
                        "intervention": {
                            "cutoffs": {
                                c: [
                                    {"budget": b, "cutoff": 0.3 - b, "fraction": 0.5}
                                    for b in config.BUDGETS
                                ]
                                for c in ("risk_only", "augmented")
                            }
                        }
                    }
                ]
                * 5
            }
            for s in ("ood", "id")
        },
    }

    def __init__(self, shift):
        self.shift = shift

    def failure(self, strategy, purpose, comparator, log_success, log_failure, u_epi):
        f = np.clip(np.exp(log_failure), 0.02, 0.98)
        return np.clip(f + self.shift * u_epi, 0.01, 0.99) if comparator == "augmented" else f


def mini(per_count=(6, 5, 4), seed=0, missing=(), shift=2.0, names=None):
    """Roots at D6 to D8, every third one with one eligible action, with random predictions and
    labels, as analysis.Inputs."""
    from robot_uncertainty.formal import analysis, instruments, outcomes

    rng = np.random.default_rng(seed)
    roots, controlled, keys, units = [], [], [], {}
    for count, n in zip((6, 7, 8), per_count, strict=True):
        for i in range(n):
            rid = (names or "d{}-{:03d}").format(count, i)
            roots.append({"root_id": rid, "role": "representative", "count": count})
            keys += [(rid, 0), (rid, 1)]
            for slot in (0, 1) if i % 3 else (i % 2,):
                scene = f"{rid}-keep{slot}"
                controlled.append(
                    {
                        "parent_root_id": rid,
                        "parent_count": count,
                        "slot": slot,
                        "scene_id": scene,
                    }
                )
                keys.append((scene, slot))
            for scene, slot in keys[-4 if i % 3 else -3 :]:
                for j in (0, 1):
                    eid = f"{scene}/{slot}/{j}"
                    units[eid] = {
                        "scene_id": scene,
                        "slot": slot,
                        "rollout": j,
                        "execution_id": eid,
                    }
    n = len(keys)
    arrays, _ = instruments.derived_signals(rng.normal(0, 1.2, (n, 5, 5)))
    slot = np.array([k[1] for k in keys])
    arrays |= {
        "scene_id": np.array([k[0] for k in keys]),
        "parent_root_id": np.array([k[0].split("-keep")[0] for k in keys]),
        "slot": slot,
        "is_baseline": slot == 0,
        "p_geometric": rng.uniform(0.01, 0.99, n),
    }
    predictions = instruments.Predictions(
        {"bindings": {"plan_identity": "plan"}, "model": {"m": 1}},
        arrays,
        "predictions",
        {k: i for i, k in enumerate(keys)},
    )
    labels = {e: int(rng.random() < 0.6) for e in units}
    labels.update(dict.fromkeys(missing))
    evidence = outcomes.Evidence(
        units, labels, {"R": {"formal": {"prerequisite": {"sha256": "package"}}}}, []
    )
    plan = {
        "plan_identity": "plan",
        "spec": {"study": STUDY},
        "roots": roots,
        "controlled": controlled,
    }
    return analysis.Inputs.bind(NS(plan=plan), predictions, Package(shift), evidence)
