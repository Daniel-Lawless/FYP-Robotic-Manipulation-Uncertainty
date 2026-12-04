"""In-memory synthetic M3 datasets in devset.load's LoadedDataset form (no bundle, no
simulator), for the relational-ensemble tests. The study is registered in devplan.SPECS
only by the `synthetic_spec` fixture (monkeypatched), so devset.select/batch run unchanged.

Scenes: one target and D distractors with the M3 sizes, an optional rotated/translated
upright base, the target stored at a random row, two nominal actions per root (the two
grasp_candidates headings). Success is learnable: failure when a distractor lies within
0.09 m of the target on the closing axis' side, plus label noise.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np

from robot_uncertainty.dataset.observations import PER_ROOT_ARRAYS
from robot_uncertainty.ensemble.relational_features import build_features
from robot_uncertainty.sim.actions import QUARTER, wrap_angle
from robot_uncertainty.stochastic import devplan
from robot_uncertainty.stochastic.devset import LoadedDataset

STUDY = "m3_relational_synthetic_test"
TARGET_SIZE, DISTRACTOR_SIZE = (0.04, 0.04, 0.08), (0.05, 0.05, 0.11)


def spec(
    per_split=(("training", 8), ("validation", 3), ("calibration", 3)),
    subsets=(2, 4, 8),
    counts=(0, 1, 2, 3, 4),
):
    return dataclasses.replace(
        devplan.M3_ACCEPTANCE,
        study=STUDY,
        counts=tuple(counts),
        splits=tuple(per_split),
        training_subsets=tuple(subsets),
        diagnostic=True,
    )


def rotation_z(beta: float) -> np.ndarray:
    c, s = math.cos(beta), math.sin(beta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def make_dataset(
    spec_=None,
    *,
    seed=0,
    base_yaw=0.0,
    base_position=(-0.46, 0.0, 0.912),
    technical=(),
    noise=0.05,
):
    """A LoadedDataset over spec_.counts x spec_.splits, two actions per root."""
    spec_ = spec_ or spec()
    rng = np.random.default_rng(seed)
    roles, positions, yaws, sizes, placed, offsets = [], [], [], [], [], [0]
    per_root = {k: [] for k in PER_ROOT_ARRAYS}
    task = {k: [] for k in ("decision_index", "targets_remaining", "decisions_remaining")}
    roots, examples, ys, labelled = [], [], [], []
    example_root, headings, target_rows = [], [], []
    rot = rotation_z(base_yaw)
    for count in spec_.counts:
        for split, quota in spec_.splits:
            ranks = rng.permutation(quota)
            for j in range(quota):
                r = len(roots)
                rid = f"syn-d{count}-{split[:3]}-{j:04d}"
                t = np.array([rng.uniform(-0.1, 0.1), rng.uniform(-0.2, 0.06), 0.86])
                psi_t = rng.uniform(-math.pi, math.pi)
                objs = [("target", t, psi_t, TARGET_SIZE)]
                for _ in range(count):
                    d = t + np.r_[rng.uniform(-0.2, 0.2, 2), 0.01]
                    objs.append(("distractor", d, rng.uniform(-math.pi, math.pi), DISTRACTOR_SIZE))
                order = rng.permutation(len(objs))
                target_row = int(np.flatnonzero(order == 0)[0])
                for k in order:
                    role, p, yaw, size = objs[k]
                    roles.append(role)
                    positions.append(p)
                    yaws.append(yaw)
                    sizes.append(size)
                    placed.append(False)
                offsets.append(offsets[-1] + len(objs))
                base_p = np.asarray(base_position, float)
                per_root["goal_position"].append([0.0, 0.18, 0.82])
                per_root["goal_radius"].append(0.05)
                per_root["eef_position"].append(t + np.r_[rng.normal(0, 0.05, 2), 0.2])
                per_root["eef_yaw"].append(rng.uniform(-math.pi, math.pi))
                per_root["gripper_width"].append(0.08)
                per_root["joint_positions"].append(rng.normal(0, 0.3, 7))
                per_root["robot_base_position"].append(base_p)
                per_root["robot_base_rotation"].append(rot)
                for k in task:
                    task[k].append(0 if k == "decision_index" else 1)
                subset_rank = int(ranks[j]) if split == "training" else None
                roots.append(
                    {
                        "root_id": rid,
                        "family_id": rid,
                        "split": split,
                        "count": count,
                        "subset_rank": subset_rank,
                    }
                )
                canonical = wrap_angle(psi_t, QUARTER)
                for slot, a in enumerate((canonical, canonical + QUARTER)):
                    axis = np.array([math.cos(a), math.sin(a)])
                    risk = any(
                        np.linalg.norm(p[:2] - t[:2]) < 0.09
                        and abs(np.dot((p[:2] - t[:2]) / np.linalg.norm(p[:2] - t[:2]), axis)) > 0.6
                        for role, p, _, _ in objs[1:]
                    )
                    success = (not risk) != (rng.random() < noise)
                    is_technical = (rid, slot) in technical
                    examples.append(
                        {
                            "example_id": f"{rid}/a{slot}",
                            "root_id": rid,
                            "slot": slot,
                            "unit_id": f"{rid}/r00/a{slot}",
                            "action_id": f"{slot}" * 64,
                            "is_baseline": slot == 1,
                            "subset_rank": subset_rank,
                            "split": split,
                            "count": count,
                            "family_id": rid,
                            "scene_id": f"scene-{rid}",
                            "population": "broad",
                            "status": "technical"
                            if is_technical
                            else ("success" if success else "failure"),
                        }
                    )
                    ys.append(math.nan if is_technical else float(success))
                    labelled.append(not is_technical)
                    example_root.append(r)
                    headings.append(a)
                    target_rows.append(target_row)
    objects = {
        "object_role": np.array(roles, dtype="<U16"),
        "object_position": np.array(positions, dtype="<f8").reshape(-1, 3),
        "object_yaw": np.array(yaws, dtype="<f8"),
        "object_size": np.array(sizes, dtype="<f8").reshape(-1, 3),
        "object_placed": np.array(placed, dtype=bool),
    }
    roots_arrays = {k: np.array(v, dtype="<f8") for k, v in per_root.items()}
    roots_arrays.update({k: np.array(v, dtype="<i8") for k, v in task.items()})
    return LoadedDataset(
        inputs={
            "objects": objects,
            "object_offset": np.array(offsets, dtype="<i8"),
            "roots": roots_arrays,
            "example_root": np.array(example_root, dtype="<i8"),
            "action_closing_heading": np.array(headings, dtype="<f8"),
            "action_target_object": np.array(target_rows, dtype="<i8"),
        },
        labels={"y": np.array(ys), "labelled": np.array(labelled, dtype=bool)},
        metadata={
            "bindings": {
                "schema": "stochastic_relational_dataset/v1",
                "study": STUDY,
                "diagnostic": True,
            },
            "examples": examples,
            "roots": roots,
            "repeats": [],
        },
    )


IDENTITY = {
    "schema": "stochastic_relational_dataset/v1",
    "study": STUDY,
    "plan_sha256": "p" * 64,
    "run_id": "r" * 64,
    "manifest_sha256": "m" * 64,
    "diagnostic": True,
    "producer_implementation_id": "i" * 64,
    "physical_contract_sha256": "c" * 64,
    "observations_sha256": "o" * 64,
}


def opener(ds):
    """An open_scientific stand-in for tests: the synthetic dataset, its identity and its
    accounting (the scientific expectations are not applied)."""
    from robot_uncertainty.ensemble import relational_training as rt

    def open_(_path):
        return ds, dict(IDENTITY), rt.reconcile(ds)

    return open_


def scene_inputs(
    target=(0.0, 0.0, 0.86),
    target_yaw=0.0,
    distractors=(),
    heading=0.0,
    eef_yaw=0.0,
    eef=(0.0, 0.0, 1.06),
    base_yaw=0.0,
    base=(0.0, 0.0, 0.0),
    target_row=0,
    pad=0,
    pad_value=0.0,
):
    """One example's devset.batch-style inputs (B = 1). distractors: (position, yaw)."""
    rows = [("distractor", np.asarray(p, float), y, DISTRACTOR_SIZE) for p, y in distractors]
    rows.insert(target_row, ("target", np.asarray(target, float), target_yaw, TARGET_SIZE))
    n = len(rows) + pad
    role = np.full((1, n), "", dtype="<U16")
    pos = np.full((1, n, 3), pad_value)
    yaw = np.full((1, n), pad_value)
    size = np.full((1, n, 3), pad_value)
    mask = np.zeros((1, n), bool)
    for i, (r, p, y, s) in enumerate(rows):
        role[0, i], pos[0, i], yaw[0, i], size[0, i], mask[0, i] = r, p, y, s, True
    return {
        "objects": {
            "object_role": role,
            "object_position": pos,
            "object_yaw": yaw,
            "object_size": size,
            "object_placed": np.zeros((1, n), bool),
        },
        "object_mask": mask,
        "roots": {
            "goal_position": np.array([[0.0, 0.18, 0.82]]),
            "goal_radius": np.array([0.05]),
            "eef_position": np.array([eef], float),
            "eef_yaw": np.array([eef_yaw]),
            "gripper_width": np.array([0.08]),
            "joint_positions": np.arange(7, dtype=float)[None] / 10,
            "robot_base_position": np.array([base], float),
            "robot_base_rotation": rotation_z(base_yaw)[None],
            "decision_index": np.array([0]),
            "targets_remaining": np.array([1]),
            "decisions_remaining": np.array([1]),
        },
        "action_closing_heading": np.array([heading]),
        "action_target_object": np.array([target_row]),
    }


def features_of(**kw):
    return build_features(scene_inputs(**kw))
