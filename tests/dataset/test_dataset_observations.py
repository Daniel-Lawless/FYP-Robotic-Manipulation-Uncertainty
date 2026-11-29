import ast
import dataclasses
import inspect
import math
from pathlib import Path

import numpy as np
import pytest

from robot_uncertainty.dataset import observations as obs_module
from robot_uncertainty.dataset.execution import action_rows, legacy_tie, pre_action
from robot_uncertainty.dataset.files import load_npz, npz_bytes
from robot_uncertainty.dataset.observations import (
    FLAT42_NAMES,
    ObjectRow,
    PreActionAction,
    PreActionObservation,
    differences,
    flat42,
    from_arrays,
    to_arrays,
)
from robot_uncertainty.sim.actions import execution_heading

Y0 = 1.5712849681603749  # the home end-effector yaw (spec 1.2 (2))


def row(name, role, x=0.0, y=0.0, yaw=0.1, size=(0.04, 0.04, 0.08)):
    return ObjectRow(name, role, [x, y, 0.84], yaw, list(size), False)


def record(objects, eef_yaw=Y0):
    return PreActionObservation(
        objects=tuple(objects),
        goal_position=[0.0, 0.18, 0.8],
        goal_radius=0.05,
        eef_position=[-0.1, 0.0, 1.0],
        eef_yaw=eef_yaw,
        gripper_width=0.08,
        joint_positions=[0.0, 0.19, 0.0, -2.6, 0.0, 2.9, 0.78],
        robot_base_position=[-0.56, 0.0, 0.912],
        robot_base_rotation=np.eye(3),
        decision_index=0,
        targets_remaining=1,
        decisions_remaining=1,
        observation_model="exact",
    )


def scene(target_yaw=0.3, distractor=(0.07, -0.02, 1.1)):
    return record(
        [
            row("target", "target", 0.01, -0.05, target_yaw),
            row("distractor", "distractor", *distractor, size=(0.05, 0.05, 0.11)),
        ]
    )


@pytest.mark.parametrize("count", [1, 2, 5])
def test_the_raw_schema_round_trips_any_number_of_named_objects(count):
    objects = [row("target", "target")] + [
        row(f"clutter_{i}", "distractor", 0.01 * i, -0.02 * i, 0.3 * i) for i in range(count - 1)
    ]
    pre = record(objects)
    back = from_arrays(load_npz(npz_bytes(to_arrays(pre))))
    assert differences(pre, back) == []
    assert [(o.name, o.role) for o in back.objects] == [(o.name, o.role) for o in objects]
    # The stored information suffices for relative (relational) features later: every pair's
    # displacement in the first object's frame, sizes, roles, base pose and task context.
    t = back.object("target")
    for other in back.objects[1:]:
        c, s = math.cos(t.yaw), math.sin(t.yaw)
        d = other.position - t.position
        rel = np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]])
        assert np.all(np.isfinite(rel)) and other.size.shape == (3,)
    assert back.robot_base_rotation.shape == (3, 3) and back.decisions_remaining == 1


def test_observation_storage_is_strict():
    arrays = to_arrays(scene())
    with pytest.raises(ValueError, match="differ from"):
        from_arrays({**arrays, "extra": np.zeros(1)})
    bad = dict(arrays)
    bad["object_yaw"] = bad["object_yaw"].astype("<f4")
    with pytest.raises(ValueError, match="object_yaw"):
        from_arrays(bad)
    with pytest.raises(ValueError, match="1-32 characters"):
        row("x" * 33, "target")  # never truncated
    with pytest.raises(ValueError, match="role"):
        row("box", "furniture")
    with pytest.raises(ValueError, match="finite"):
        row("box", "target", x=float("nan"))
    with pytest.raises(ValueError, match="unique"):
        record([row("target", "target"), row("target", "distractor")])


def test_flat42_is_the_spec_projection_in_order():
    pre = scene()
    action = PreActionAction("target", "top", 0.3 + math.pi / 2)
    x = flat42(pre, action)
    assert x.dtype == np.dtype("<f8") and x.shape == (42,) and len(FLAT42_NAMES) == 42
    t, d = pre.object("target"), pre.object("distractor")
    named = dict(zip(FLAT42_NAMES, x, strict=True))
    assert named["target_pos_x"] == t.position[0] and named["distractor_size_z"] == 0.11
    assert named["target_yaw4_sin"] == math.sin(4 * t.yaw)
    assert named["distractor_yaw4_cos"] == math.cos(4 * d.yaw)
    assert named["goal_radius"] == 0.05 and named["joint_6"] == 0.78
    assert named["distractor_minus_target_y"] == d.position[1] - t.position[1]
    assert named["goal_minus_target_z"] == 0.8 - t.position[2]
    assert named["heading2_sin"] == math.sin(2 * action.closing_heading)
    expected_wrist = execution_heading(action.closing_heading, t.yaw, Y0) - Y0
    assert named["wrist_turn"] == expected_wrist  # exactly, as execution_heading - eef_yaw
    assert flat42(pre, action).tobytes() == x.tobytes()  # deterministic


def test_flat42_selects_by_role_not_by_storage_order():
    pre = scene()
    reordered = dataclasses.replace(pre, objects=pre.objects[::-1])
    action = PreActionAction("target", "top", 0.3)
    assert flat42(pre, action).tobytes() == flat42(reordered, action).tobytes()


def test_flat42_rejects_unsupported_scenes_and_other_inputs():
    action = PreActionAction("target", "top", 0.3)
    with pytest.raises(ValueError, match="exactly one target"):
        flat42(record([row("target", "target")]), action)
    with pytest.raises(ValueError, match="exactly one target"):
        flat42(
            record([row("target", "target"), row("a", "distractor"), row("b", "distractor")]),
            action,
        )
    with pytest.raises(ValueError, match="not the target"):
        flat42(scene(), PreActionAction("distractor", "top", 0.3))
    for wrong in ({"objects": []}, to_arrays(scene()), "root.json"):
        with pytest.raises(TypeError):
            flat42(wrong, action)
    with pytest.raises(TypeError):
        flat42(scene(), {"closing_heading": 0.3, "slot": 0})
    # The action type has no slot and no outcome field at all.
    assert {f.name for f in dataclasses.fields(PreActionAction)} == {
        "target",
        "approach",
        "closing_heading",
    }


def test_the_projection_module_cannot_reach_execution_evidence():
    source = Path(inspect.getfile(obs_module)).read_text()
    imported = {
        node.module
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.ImportFrom) and node.module
    } | {
        alias.name
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    for forbidden in ("replay", "pick_place", "outcome", "decision", "tabletop", "storage"):
        assert not any(m.split(".")[-1] == forbidden for m in imported), imported


def physical_rows(target_yaw):
    pre = scene(target_yaw=target_yaw)
    rows = action_rows(pre, "r")
    return pre, {round(math.degrees(r["closing_heading"]) % 180, 6): r for r in rows}, rows


def test_heading_features_are_continuous_across_the_candidate_slot_swap():
    eps = 1e-9
    _, below, rows_below = physical_rows(math.pi / 4 - eps)
    _, above, rows_above = physical_rows(math.pi / 4 + eps)
    # The slot of the face pair at 45 degrees changes; its heading features do not.
    assert rows_below[0]["closing_heading"] != rows_above[0]["closing_heading"]
    for pre, rows in (
        (scene(math.pi / 4 - eps), rows_below),
        (scene(math.pi / 4 + eps), rows_above),
    ):
        for r in rows:
            r["x"] = flat42(pre, pre_action(r))
    near_45 = [r for r in rows_below if abs(math.sin(2 * r["closing_heading"]) - 1) < 1e-6]
    near_45_above = [r for r in rows_above if abs(math.sin(2 * r["closing_heading"]) - 1) < 1e-6]
    assert near_45[0]["slot"] != near_45_above[0]["slot"]
    assert np.allclose(near_45[0]["x"][39:41], near_45_above[0]["x"][39:41], atol=1e-8)


def test_the_wrist_turn_jumps_only_at_the_real_execution_discontinuity():
    jump = Y0 - math.pi / 2  # heading where wrap_angle(theta - y0, pi) wraps (0.028 deg)
    before = flat42(scene(target_yaw=jump - 1e-7), PreActionAction("target", "top", jump - 1e-7))
    after = flat42(scene(target_yaw=jump + 1e-7), PreActionAction("target", "top", jump + 1e-7))
    assert before[41] == pytest.approx(math.pi / 2, abs=1e-6)
    assert after[41] == pytest.approx(-math.pi / 2, abs=1e-6)
    assert np.allclose(before[39:41], after[39:41], atol=1e-6)  # heading2 is continuous
    smooth_a = flat42(scene(target_yaw=0.5), PreActionAction("target", "top", 0.5))
    smooth_b = flat42(scene(target_yaw=0.5 + 1e-7), PreActionAction("target", "top", 0.5 + 1e-7))
    assert abs(smooth_a[41] - smooth_b[41]) < 1e-6


def test_baseline_ties_follow_legacy_equivalent_and_are_flagged():
    # Gripper yaw 0 and block yaw -pi/4: the candidates -pi/4 and pi/4 need turns of exactly
    # -pi/4 and +pi/4, the documented tie, which goes to the -pi/4 turn.
    pre = record(
        [
            row("target", "target", yaw=-math.pi / 4),
            row("distractor", "distractor", 0.1, 0.0, 0.0, (0.05, 0.05, 0.11)),
        ],
        eef_yaw=0.0,
    )
    rows = action_rows(pre, "r")
    assert [r["legacy_turn"] for r in rows] == [-math.pi / 4, math.pi / 4]
    assert legacy_tie(rows)
    assert [r["is_baseline"] for r in rows] == [True, False]
    rows = action_rows(scene(target_yaw=0.3), "r")
    assert sum(r["is_baseline"] for r in rows) == 1 and not legacy_tie(rows)
    assert abs(next(r for r in rows if r["is_baseline"])["wrist_turn"]) < math.pi / 4 + 1e-9


@pytest.mark.parametrize(
    "rotation",
    [
        np.zeros((3, 3)),
        2 * np.eye(3),
        np.diag([1.0, 1.0, -1.0]),
        np.array([[1.0, 0.1, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
    ],
    ids=["zero", "scaled", "reflected", "sheared"],
)
def test_malformed_robot_base_rotations_are_rejected(rotation):
    with pytest.raises(ValueError, match="rotation"):
        dataclasses.replace(scene(), robot_base_rotation=rotation)


def test_a_proper_rotation_with_rounding_is_accepted():
    c, s = math.cos(0.3), math.sin(0.3)
    rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) + 1e-13
    assert dataclasses.replace(scene(), robot_base_rotation=rotation).robot_base_rotation.shape


def test_stored_observation_arrays_cannot_be_made_writable():
    pre = from_arrays(load_npz(npz_bytes(to_arrays(scene()))))
    for array in (
        pre.goal_position,
        pre.joint_positions,
        pre.robot_base_rotation,
        pre.objects[0].position,
        pre.objects[0].size,
    ):
        with pytest.raises(ValueError):
            array.setflags(write=True)
        with pytest.raises(ValueError):
            array[0] = 1.0
