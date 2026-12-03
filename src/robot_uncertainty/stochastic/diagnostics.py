"""Compact per-execution evidence read from an R4 record. Nothing here changes a label: the
outcome (y, failure stage, flags) is R4's, copied; everything else is a diagnostic.

The held criterion (outcome rules 3, primitives.HELD_SLIP). top_grasp and pick_place judge
"held" from per-control-step reads of the target body's xpos, the grip site's site_xpos and
site_xmat (derived arrays, which describe the configuration the step's last substep started
from) and the contact list (built by that substep). The R4 trace records site_xpos and
site_xmat as control eef_pos and eef_rot, every substep's contact geom pairs, and qpos after
every substep; for a free body xpos is its free joint's position, so the xpos read after
control step k is the qpos sampled after step k's second-to-last substep, and the contact
list read then is step k's last substep's. All are reconstructed exactly, and every execution
checks the reconstruction against the record's own decisions: the grasp-end pose (bit-equal
to GraspResult.object_final and eef_final), grasp.success, dropped, drop_phase and max_slip,
each recomputed with the primitives' own functions (held_criterion). A mismatch is reported
(anomaly held_reconstruction_mismatch), never repaired. The proximity of the grasp point to
the grip site (HELD_RADIUS) is reported as a diagnostic only.

Measured quantities and proxies are named as such in the output. "Proxy" marks a quantity
derived by a rule declared here (e.g. carry_height_retained), not by the simulator.
"""

from __future__ import annotations

import inspect
import math
import struct

import numpy as np

from robot_uncertainty.sim import decision, primitives, replay
from robot_uncertainty.sim.pick_place import HELD_RADIUS

MIN_LIFT = inspect.signature(primitives.top_grasp).parameters["min_lift"].default
MIN_FINGER_GAP = 0.005  # top_grasp's finger_gap > 0.005 (primitives.top_grasp)
NEAR_THRESHOLD = 0.9 * HELD_RADIUS  # carried proximity within 10% of the radius (diagnostic)
JOINT_PROXIMITY = 0.05  # rad: a joint within this of a limit is flagged
SHOVE_INSPECT = 0.010  # m: a success that moved a distractor further is flagged for inspection
SCENE_DIAGNOSTIC_FLAGS = ("unresolved_pose", "unsettled", "com_outside_base")
GRIPPER_PARTS = ("fingers", "palm")


# --- result leaves ----------------------------------------------------------------------------


def _decode(b: bytes, i: int = 0):
    """Inverse of decision._encode for the leaf types a PickPlaceResult holds."""
    tag = b[i : i + 1]
    i += 1
    if tag == b"N":
        return None, i
    if tag in (b"T", b"F"):
        return tag == b"T", i
    if tag in (b"I", b"S", b"Y"):
        (n,) = struct.unpack("<Q", b[i : i + 8])
        raw = b[i + 8 : i + 8 + n]
        i += 8 + n
        return (int(raw) if tag == b"I" else raw.decode() if tag == b"S" else raw), i
    if tag == b"D":
        return struct.unpack("<d", b[i : i + 8])[0], i + 8
    if tag == b"L":
        (n,) = struct.unpack("<Q", b[i : i + 8])
        i += 8
        out = []
        for _ in range(n):
            v, i = _decode(b, i)
            out.append(v)
        return out, i
    if tag == b"A":
        (dtype, shape), i = _decode(b, i)
        (n,) = struct.unpack("<Q", b[i : i + 8])
        arr = np.frombuffer(b[i + 8 : i + 8 + n], dtype=np.dtype(dtype)).reshape(shape)
        return arr.copy(), i + 8 + n
    raise ValueError(f"unexpected leaf tag {tag!r}")


def leaves(outcome: replay.ReplayOutcome) -> dict:
    """Every result leaf decoded; each must re-encode to its recorded bytes (exact)."""
    out = {}
    for path, raw in outcome.result:
        value, end = _decode(raw)
        if end != len(raw) or decision._encode(value) != raw:
            raise ValueError(f"leaf {path} does not decode exactly")
        out[path] = value
    return out


def _seq(leaf: dict, path: str) -> list[int]:
    return list(range(leaf.get(f"{path}#len", 0)))


# --- HELD_RADIUS ------------------------------------------------------------------------------


def _vector(v) -> dict:
    v = np.asarray(v, dtype=float)
    return {
        "distance_mm": 1000 * float(np.linalg.norm(v)),
        "planar_mm": 1000 * float(math.hypot(v[0], v[1])),
        "vertical_mm": 1000 * float(v[2]),
    }


def phase_rows(outcome: replay.ReplayOutcome) -> list[str]:
    """phase_of[i]: the phase of control step i + 1 (pick_place's phase_of)."""
    return [name for name, _, steps, *_ in outcome.phases for _ in range(steps)]


def held_criterion(
    phase_of: list[str],
    xpos: np.ndarray,
    eef_pos: np.ndarray,
    eef_rot: np.ndarray,
    bilateral: np.ndarray,
    external: np.ndarray,
    leaf: dict,
) -> dict:
    """top_grasp's success check and pick_place's drop check under the held criterion, from
    per-control-step reads (index i: after control step i + 1): the target's xpos, the grip
    site's position and rotation (3 x 3), and whether the endpoint contact list has the target
    clamped by both fingers (bilateral) and touching anything outside the robot (external).
    Uses the primitives' own functions, so a faithful reconstruction is bit-exact."""
    out: dict = {}
    executed = bool(leaf["result.grasp.close_executed"])
    close = [i for i, p in enumerate(phase_of) if p == "close"]
    g = leaf["result.grasp.control_steps"] - 1  # the grasp's last control step
    lift = leaf["result.grasp.object_final"][2] - leaf["result.grasp.object_start"][2]
    grasp = {
        "close_executed": executed,
        "lift_ok": bool(lift >= MIN_LIFT),
        "gap_ok": bool(leaf["result.grasp.finger_gap"] > MIN_FINGER_GAP),
        "bilateral": None,
        "external": None,
        "slip_m": None,
        "success": False,
    }
    if executed and close:
        c = close[-1]
        reference = primitives.grip_frame_position(xpos[c], eef_pos[c], eef_rot[c])
        final = primitives.grip_frame_position(
            leaf["result.grasp.object_final"], leaf["result.grasp.eef_final"], eef_rot[g]
        )
        slip = primitives.held_slip(final, reference)
        grasp.update(bilateral=bool(bilateral[g]), external=bool(external[g]), slip_m=slip)
        grasp["success"] = bool(
            grasp["lift_ok"]
            and grasp["gap_ok"]
            and primitives.held_at_grasp(grasp["bilateral"], grasp["external"], slip)
        )
    out["grasp"] = grasp
    carried = [i for i, p in enumerate(phase_of) if p in ("carry", "lower")]
    local = [
        primitives.grip_frame_position(xpos[i], eef_pos[i], eef_rot[i])
        for i in range(len(phase_of))
    ]
    slips, lost = primitives.transport_losses(local, bilateral, carried)
    out["transport"] = {
        "carried_steps": len(carried),
        "max_slip_m": float(max(slips, default=0.0)),
        "lost_steps": len(lost),
        "lost_to_slip": sum(primitives.slipped(s) for s in slips),
        "lost_to_contact": sum(not bilateral[i] for i in carried),
        "dropped": bool(lost),
        "drop_phase": phase_of[lost[0]] if lost else "",
    }
    return out


def _endpoint_contacts(record: replay.ReplayRecord, limits: dict, steps: int):
    """Per control step: (bilateral, external) of the target at the step's last substep."""
    t = record.trace
    sub, con = dict(t.substeps), dict(t.contacts)
    grip = primitives.GripGeoms(
        frozenset(limits["grip_left"]), frozenset(limits["grip_right"]),
        frozenset(limits["grip_robot"]),
    )  # fmt: skip
    target = frozenset(limits["block_geoms"][record.action.target])
    ends = np.cumsum(sub["ncon"])
    starts = ends - sub["ncon"]
    pairs = con["pairs"]
    last = np.arange(1, steps + 1) * t.substeps_per_step - 1
    flags = [
        primitives.clamp_state(pairs[starts[k] : ends[k]].tolist(), target, grip) for k in last
    ]
    return np.array([f[0] for f in flags], bool), np.array([f[1] for f in flags], bool)


def held_radius(record: replay.ReplayRecord, leaf: dict, limits: dict) -> dict:
    """The held criterion reconstructed and checked (held_criterion), with the grasp point's
    proximity to the grip site (HELD_RADIUS) as a diagnostic."""
    o, trace = record.outcome, record.trace
    ctrl, sub = dict(trace.control), dict(trace.substeps)
    per = trace.substeps_per_step
    phase_of = phase_rows(o)
    steps = len(phase_of)
    at = replay.ROBOT_QPOS + replay.BLOCK_QPOS * trace.observed_objects.index(record.action.target)
    picks = np.arange(steps) * per + (per - 2)
    usable = (
        per >= 2
        and ctrl["qpos"].shape[0] == steps + 1
        and sub["qpos"].shape[0] == steps * per
        and np.array_equal(sub["control"][picks], np.arange(1, steps + 1))
    )
    out: dict = {"criterion": "bilateral clamp, no external support, slip", "slip_limit_m":
                 primitives.HELD_SLIP, "proximity_radius_m": HELD_RADIUS}  # fmt: skip
    if not usable:
        out["reconstruction"] = {"available": False}
        return out
    xpos = sub["qpos"][picks, at : at + 3]  # block xpos after control step i + 1
    eef = ctrl["eef_pos"][1:]  # site_xpos after control step i + 1
    rot = ctrl["eef_rot"][1:].reshape(-1, 3, 3)  # site_xmat after control step i + 1
    bilateral, external = _endpoint_contacts(record, limits, steps)
    h = leaf["result.grasp.grasp_height"]
    grasp_rows = leaf["result.grasp.control_steps"]
    found = held_criterion(phase_of, xpos, eef, rot, bilateral, external, leaf)
    out.update(found)
    out["reconstruction"] = {
        "available": True,
        "grasp_end_exact": bool(
            grasp_rows >= 1
            and np.array_equal(xpos[grasp_rows - 1], leaf["result.grasp.object_final"])
            and np.array_equal(eef[grasp_rows - 1], leaf["result.grasp.eef_final"])
        ),
        "grasp_success_reproduced": found["grasp"]["success"] == leaf["result.grasp.success"],
        "dropped_reproduced": found["transport"]["dropped"] == o.dropped
        and found["transport"]["drop_phase"] == o.drop_phase,
        "max_slip_reproduced": found["transport"]["max_slip_m"] == leaf["result.max_slip"],
    }
    out["reconstruction"]["exact"] = all(out["reconstruction"].values())
    # Proximity diagnostics (not criteria): the grasp point's distance from the grip site.
    offsets = xpos - eef
    object_start = leaf["result.grasp.object_start"]
    grasp_vector = (
        leaf["result.grasp.object_final"] + [0.0, 0.0, h] - leaf["result.grasp.eef_final"]
    )
    close = [i for i, p in enumerate(phase_of) if p == "close"]
    if close:
        out["at_close"] = _vector(offsets[close[-1]] + [0.0, 0.0, h])
    out["grasp_check"] = {
        **_vector(grasp_vector),
        "lift_mm": 1000 * float(leaf["result.grasp.object_final"][2] - object_start[2]),
        "finger_gap_mm": 1000 * float(leaf["result.grasp.finger_gap"]),
        "close_executed": bool(leaf["result.grasp.close_executed"]),
    }
    out["max_slip_mm"] = 1000 * found["transport"]["max_slip_m"]
    carried = [i for i, phase in enumerate(phase_of) if phase in ("carry", "lower")]
    if carried:
        distances = [float(np.linalg.norm(offsets[i] + [0.0, 0.0, h])) for i in carried]
        beyond = [i for i, d in zip(carried, distances, strict=True) if d >= HELD_RADIUS]
        k = int(np.argmax(distances))
        i = carried[k]
        out["carried"] = {
            "rows": len(carried),
            "max": {**_vector(offsets[i] + [0.0, 0.0, h]), "phase": phase_of[i]},
            "crossings": len(beyond),  # proximity rows at or beyond HELD_RADIUS (diagnostic)
            "first_crossing_phase": phase_of[beyond[0]] if beyond else None,
            "near_threshold_rows": int(sum(d >= NEAR_THRESHOLD for d in distances)),
            "margin_mm": 1000 * (HELD_RADIUS - max(distances)),
        }
        carry = [j for j in carried if phase_of[j] == "carry"]
        if carry:
            # Proxy: the target stayed at least MIN_LIFT above its start throughout carry.
            low = float(min(xpos[j, 2] for j in carry) - object_start[2])
            out["carried"]["min_carry_height_above_start_mm"] = 1000 * low
            out["carried"]["carry_height_retained_proxy"] = low >= MIN_LIFT
    return out


# --- wrist, controller, contacts --------------------------------------------------------------


def wrist_controller(record: replay.ReplayRecord, limits: dict) -> dict:
    """Joint-limit margins (measured from trace qpos and the model's joint ranges), command
    clipping (commands at the OSC input bound +-1) and arm actuator saturation (ctrl at its
    ctrlrange bound). Joint 7 is the wrist roll; a commanded end-effector yaw perturbation
    is not a joint-7 rotation, so only measured joint positions are reported."""
    ctrl = dict(record.trace.control)
    q = ctrl["qpos"][:, limits["arm_qpos"]]
    lo, hi = np.array(limits["joint_lo"]), np.array(limits["joint_hi"])
    margin = np.minimum(q - lo, hi - q)
    per_joint = margin.min(axis=0)
    commands = record.trace.commands
    clipped = np.abs(commands[:, :6]) >= 1.0 if commands.size else np.zeros((0, 6), bool)
    # The control trace has one row per control step after row 0, the restored decision
    # state (commands has one row per step): saturation counts control steps only.
    u = ctrl["ctrl"][1:, limits["arm_actuators"]]
    clo, chi = np.array(limits["ctrl_lo"]), np.array(limits["ctrl_hi"])
    saturated = (u <= clo) | (u >= chi)
    out = {
        "min_joint_margin_rad": float(margin.min()),
        "min_margin_joint": int(np.argmin(per_joint)) + 1,  # 1..7
        "joint_min_margin_rad": [float(v) for v in per_joint],
        "joint7_margin_at_decision_rad": float(margin[0, 6]),
        "joint7_min_margin_rad": float(per_joint[6]),
        "joint_limit_proximity": bool(margin.min() < JOINT_PROXIMITY),
        "command_clipped_steps": int(clipped.any(axis=1).sum()),
        "actuator_saturated_steps": int(saturated.any(axis=1).sum()),
        "control_steps": int(commands.shape[0]),
    }
    return out


def gripper_contacts(leaf: dict, outcome: replay.ReplayOutcome) -> dict:
    """Fraction of carry and lower control steps whose endpoint contact list has the target
    touching the fingers (endpoint_contacts; measured)."""
    steps = {name: s for name, _, s, *_ in outcome.phases}
    found: dict[str, int] = {}
    for i in _seq(leaf, "result.endpoint_contacts"):
        p = f"result.endpoint_contacts[{i}]"
        parts = set(leaf[f"{p}.pair"].split("-"))
        if "target" in parts and parts & set(GRIPPER_PARTS):
            key = f"{leaf[f'{p}.phase']}:{'fingers' if 'fingers' in parts else 'palm'}"
            found[key] = max(found.get(key, 0), leaf[f"{p}.steps"])
    out = {}
    for phase in ("carry", "lower"):
        if steps.get(phase):
            fingers = found.get(f"{phase}:fingers", 0)
            out[f"{phase}_finger_contact_fraction"] = fingers / steps[phase]
    out["target_gripper_contact_steps"] = dict(sorted(found.items()))
    return out


# --- scene ----------------------------------------------------------------------------------


OBJECT_FIELDS = (
    "final_displacement", "max_displacement", "vertical_displacement", "yaw_change",
    "tilt_final", "tilt_max", "off_table", "at_rest", "toppled", "tilted", "leaning",
    "unresolved_pose", "unsettled", "com_outside_base",
)  # fmt: skip


def scene(leaf: dict) -> dict:
    objects = []
    for i in _seq(leaf, "result.objects"):
        p = f"result.objects[{i}]"
        o = {"name": leaf[f"{p}.name"], "role": leaf[f"{p}.role"]}
        for k in OBJECT_FIELDS:
            v = leaf[f"{p}.{k}"]
            o[k] = float(v) if isinstance(v, float) else v
        objects.append(o)
    distractors = [o for o in objects if o["role"] == "distractor"]
    placement = {
        k: leaf[f"result.placement.{k}"]
        for k in ("in_goal", "upright", "on_table", "at_rest", "centre_error", "tilt")
    }
    return {
        "objects": objects,
        "placement": placement,
        # A placement proxy from the record's placement leaves: in_goal, upright and
        # on_table. It is not R4's target_placed (which also requires at_rest, height above
        # the table and no robot contact) and it labels nothing.
        "target_placement_proxy": bool(
            placement["in_goal"] and placement["upright"] and placement["on_table"]
        ),
        "max_distractor_final_displacement_mm": 1000
        * max((o["final_displacement"] for o in distractors), default=0.0),
        "max_distractor_peak_displacement_mm": 1000
        * max((o["max_displacement"] for o in distractors), default=0.0),
        "unintended_contacts": [
            {
                k: leaf[f"result.unintended_contacts[{i}].{k}"]
                for k in ("pair", "phase", "first_step", "steps")
            }
            for i in _seq(leaf, "result.unintended_contacts")
        ],
    }


# --- the summary ------------------------------------------------------------------------------


def summarize(record: replay.ReplayRecord, limits: dict) -> dict:
    """The diagnostics of a complete record (outcome copied from R4), and its anomaly codes."""
    o = record.outcome
    leaf = leaves(o)
    held = held_radius(record, leaf, limits)
    wrist = wrist_controller(record, limits)
    contacts = gripper_contacts(leaf, o)
    sc = scene(leaf)
    flags = {name: list(items) for name, items in o.flags}
    grasp = {
        "success": leaf["result.grasp.success"],
        "close_executed": leaf["result.grasp.close_executed"],
        "grasp_yaw": o.grasp_yaw,
        "nominal_grasp_yaw": o.nominal_grasp_yaw,
        "wrist_rotation": leaf["result.grasp.wrist_rotation"],
        "yaw_error": leaf["result.grasp.yaw_error"],
        "final_yaw_error": leaf["result.grasp.final_yaw_error"],
        "face_axis": leaf["result.grasp.face_axis"],
        "commanded_face_axis": leaf["result.grasp.commanded_face_axis"],
    }
    anomalies = []
    rec = held.get("reconstruction", {})
    if not rec.get("exact", False):
        anomalies.append("held_reconstruction_mismatch")
    hg = held.get("grasp")
    if hg and hg["close_executed"] and hg["lift_ok"] and hg["gap_ok"] and not grasp["success"]:
        # Lifted with the fingers apart, yet not held: no bilateral clamp, external support
        # or relative slip (the held criterion's own clauses).
        anomalies.append("held_criterion_grasp")
    carried = held.get("carried", {})
    if (
        o.dropped
        and carried.get("carry_height_retained_proxy")
        and contacts.get("carry_finger_contact_fraction", 0.0) >= 0.9
    ):
        anomalies.append("held_criterion_drop")  # "dropped" yet lifted and in finger contact
    if sc["target_placement_proxy"] and (not grasp["success"] or o.dropped):
        anomalies.append("placement_proxy_despite_grasp_or_drop")
    if carried and carried["max"]["distance_mm"] >= 1000 * NEAR_THRESHOLD:
        # Proximity diagnostic: an off-centre grasp near or beyond HELD_RADIUS (not a failure).
        anomalies.append("held_near_threshold")
    if o.y == 1 and any(flags.get(f) for f in SCENE_DIAGNOSTIC_FLAGS):
        anomalies.append("success_scene_diagnostic")
    if o.y == 1 and sc["max_distractor_final_displacement_mm"] > 1000 * SHOVE_INSPECT:
        anomalies.append("success_distractor_shove")
    if wrist["joint_limit_proximity"]:
        anomalies.append("joint_limit_proximity")
    return {
        "status": o.status,
        "y": o.y,
        "failure_stage": o.failure_stage,
        "failure_reason": o.failure_reason,
        "flags": flags,
        "abort": o.abort,
        "dropped": o.dropped,
        "drop_phase": o.drop_phase,
        "released": o.released,
        "holding": o.holding,
        "timeouts": [name for name, reached, *_ in o.phases if not reached],
        "phases": [[name, reached, steps] for name, reached, steps, *_ in o.phases],
        "control_steps": o.control_steps,
        "sim_time": o.sim_time,
        "grasp": grasp,
        "held": held,
        "contacts": contacts,
        "wrist": wrist,
        "scene": sc,
        "anomalies": anomalies,
    }
