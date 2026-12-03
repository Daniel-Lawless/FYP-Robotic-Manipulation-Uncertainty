"""The held criterion (outcome rules 3, primitives.HELD_SLIP): bilateral finger clamp, no
external support and grip-frame relative slip under 10 mm decide top_grasp's success check
and pick_and_place's drop check; the 2 cm grasp-point radius (HELD_RADIUS) is diagnostic.

The decision functions are tested directly (they are the ones top_grasp, pick_and_place and
the stochastic diagnostics call), then frozen decisions from the stoch_pilot_v1 plan are
executed: their physical traces must equal the v2 records bit for bit, and only the labels
of the off-centre grasps change.
"""

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("robosuite")

from robot_uncertainty.sim import primitives  # noqa: E402
from robot_uncertainty.sim.primitives import (  # noqa: E402
    HELD_SLIP,
    GripGeoms,
    clamp_state,
    grip_frame_position,
    held_at_grasp,
    held_slip,
    slipped,
    transport_losses,
)

DATA = Path(__file__).parent / "data" / "held_v3"
LEFT, RIGHT, PALM, ARM = 10, 20, 30, 40
TABLE, OTHER_BLOCK, OBJECT = 1, 2, 5
GRIP = GripGeoms(
    frozenset({LEFT, 11}), frozenset({RIGHT, 21}), frozenset({LEFT, 11, RIGHT, 21, PALM, ARM})
)
OBJ = frozenset({OBJECT})


def rotation(axis, angle: float) -> np.ndarray:
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


# --- slip ------------------------------------------------------------------------------------


def test_slip_of_exactly_10_mm_is_lost_and_9_99_mm_is_not() -> None:
    assert HELD_SLIP == 0.010
    eye, origin = np.eye(3), np.zeros(3)
    reference = grip_frame_position(origin, origin, eye)
    at_limit = held_slip(grip_frame_position(np.array([0.010, 0.0, 0.0]), origin, eye), reference)
    below = held_slip(grip_frame_position(np.array([0.00999, 0.0, 0.0]), origin, eye), reference)
    assert at_limit == 0.010 and slipped(at_limit)
    assert below < 0.010 and not slipped(below)
    # The same through the drop check and the grasp check.
    local = [reference, reference, np.array([0.00999, 0, 0]), np.array([0.010, 0, 0])]
    slips, lost = transport_losses(local, [True] * 4, carried=[2, 3])
    assert slips == [below, at_limit] and lost == [3]
    assert held_at_grasp(True, False, below) and not held_at_grasp(True, False, at_limit)


def test_rigid_gripper_and_object_motion_produces_no_slip() -> None:
    rng = np.random.default_rng(0)
    d = np.array([0.0015, 0.021, 0.0165])  # an off-centre grasp's offset, in the grip frame
    r0, e0 = rotation([0, 0, 1], 0.3) @ np.diag([1.0, -1.0, -1.0]), np.array([0.1, -0.2, 0.9])
    reference = grip_frame_position(e0 + r0 @ d, e0, r0)
    local, world = [], []
    for _ in range(50):  # carry-like motions: translations of decimetres, turns up to 20 deg
        r = rotation(rng.normal(size=3), rng.uniform(-0.35, 0.35)) @ r0
        e = e0 + rng.uniform(-0.3, 0.3, size=3)
        p = e + r @ d  # the object moves rigidly with the gripper
        local.append(grip_frame_position(p, e, r))
        world.append(float(np.linalg.norm((p - e) - (r0 @ d))))
    slips = [held_slip(x, reference) for x in local]
    assert max(slips) < 1e-15  # invariant (floating-point exact to rounding)
    assert max(world) > 0.005  # a world-frame offset difference would invent slip
    _, lost = transport_losses([reference, *local], [True] * 51, carried=list(range(1, 51)))
    assert lost == []


# --- clamp ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("pairs", "bilateral", "external"),
    [
        ([(OBJECT, LEFT), (RIGHT, OBJECT)], True, False),  # either geom order
        ([(OBJECT, 11), (OBJECT, 21)], True, False),  # finger bodies, not only pads
        ([(OBJECT, LEFT), (OBJECT, RIGHT), (OBJECT, PALM)], True, False),  # palm too: robot
        ([(OBJECT, LEFT)], False, False),  # unilateral
        ([(OBJECT, RIGHT), (OBJECT, PALM)], False, False),  # one finger and the palm
        ([(OBJECT, PALM)], False, False),  # palm only
        ([(OBJECT, ARM)], False, False),
        ([(OBJECT, LEFT), (OBJECT, RIGHT), (OBJECT, TABLE)], True, True),  # supported
        ([(OBJECT, LEFT), (OBJECT, RIGHT), (OTHER_BLOCK, OBJECT)], True, True),
        ([(LEFT, RIGHT), (TABLE, OTHER_BLOCK)], False, False),  # not the object's contacts
        ([], False, False),
    ],
)
def test_clamp_state(pairs, bilateral, external) -> None:
    assert clamp_state(pairs, OBJ, GRIP) == (bilateral, external)


def test_unilateral_palm_only_or_supported_contact_is_not_held_at_the_grasp() -> None:
    for pairs in ([(OBJECT, LEFT)], [(OBJECT, PALM)], [(OBJECT, RIGHT), (OBJECT, PALM)],
                  [(OBJECT, LEFT), (OBJECT, RIGHT), (OBJECT, TABLE)]):  # fmt: skip
        assert not held_at_grasp(*clamp_state(pairs, OBJ, GRIP), 0.0)
    assert held_at_grasp(*clamp_state([(OBJECT, LEFT), (OBJECT, RIGHT)], OBJ, GRIP), 0.0)


def test_contact_loss_alone_is_a_loss_in_transport() -> None:
    local = [np.zeros(3)] * 4
    assert transport_losses(local, [True, True, False, True], carried=[1, 2, 3])[1] == [2]


# --- frozen decisions, executed ---------------------------------------------------------------

CASES = json.loads((DATA / "cases.json").read_text())["cases"]


@pytest.fixture(scope="module")
def executed():
    from robot_uncertainty.sim import decision, replay
    from robot_uncertainty.sim.actions import GraspAction
    from robot_uncertainty.stochastic import diagnostics
    from robot_uncertainty.stochastic import plan as planning
    from robot_uncertainty.stochastic.run import env_limits

    spec = planning.SPECS["stoch_pilot_v1"]
    out, envs = {}, {}
    try:
        for case in CASES:
            if case["count"] not in envs:
                envs[case["count"]] = planning.make_env(case["count"], case["layout"])
            env = envs[case["count"]]
            payload = (DATA / case["snapshot"]).read_bytes()
            assert planning.sha256_bytes(payload) == case["snapshot_sha256"]
            action = replay.make_action_spec(
                target=planning.TARGET,
                grasp=GraspAction(planning.TARGET, case["closing_heading"]),
                params=planning.PLACE_PARAMS,
            )
            assert action.action_id == case["action_id"]
            root_id = case["unit_id"].split("/")[0]
            p = planning.draw(spec, root_id, case["rollout"])
            assert p.perturbation_id == case["perturbation_id"]
            record = replay.execute_from_snapshot(
                env, decision.decode_snapshot(payload), action, perturbation=p
            )
            s = diagnostics.summarize(record, env_limits(env))
            out[case["unit_id"]] = (record, s)
    finally:
        for env in envs.values():
            env.close()
    return out


@pytest.mark.parametrize("case", CASES, ids=[c["unit_id"] for c in CASES])
def test_frozen_decisions_keep_their_physics_and_get_v3_labels(executed, case) -> None:
    record, s = executed[case["unit_id"]]
    o = record.outcome
    # Paired v2/v3: the same physical trace (every command, state, contact) and final state.
    assert record.trace.trace_id == case["v2"]["trace_id"]
    assert record.final_state_id == case["v2"]["final_state_id"]
    assert dict(record.identity.semantic_versions)["outcome_rules"] == 3
    assert (o.y, sorted(k for k, _ in o.flags)) == (case["v3"]["y"], case["v3"]["flags"])
    assert s["held"]["reconstruction"]["exact"]  # the diagnostics agree with the labels
    if case["v2"]["y"] == 0 and case["v3"]["y"] == 1:  # the audited off-centre grasps
        assert set(case["v2"]["flags"]) <= {"grasp_miss", "dropped"}
        assert s["held"]["grasp"]["success"] and not o.dropped and o.success
        assert s["held"]["carried"]["max"]["distance_mm"] >= 19.5  # still off-centre
        assert "held_near_threshold" in s["anomalies"]  # proximity stays visible


def test_the_audited_grasps_are_held_and_the_toppled_one_never_closed(executed) -> None:
    audited = [c for c in CASES if c["v2"]["y"] != c["v3"]["y"]]
    assert len(audited) == 5
    toppled = executed["sp1-d3-focused_grasp-0000003/r17/a0"][1]
    assert not toppled["held"]["grasp"]["close_executed"] and toppled["y"] == 0
    for c in audited:
        h = executed[c["unit_id"]][1]["held"]
        assert h["grasp"]["bilateral"] and not h["grasp"]["external"]
        assert h["transport"]["lost_steps"] == 0 and h["transport"]["max_slip_m"] < 0.003
    assert primitives.HELD_SLIP == 0.010
