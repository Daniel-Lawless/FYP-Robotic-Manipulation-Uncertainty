from __future__ import annotations

import time
from dataclasses import dataclass, field

import mujoco
import numpy as np
import robosuite.utils.transform_utils as T
from robosuite.environments.base import MujocoEnv

from robot_uncertainty.sim.actions import execution_heading
from robot_uncertainty.sim.perturbation import ExecutionPerturbation

GRIPPER_OPEN, GRIPPER_CLOSED = -1.0, 1.0

# Grip-site orientation for a top grasp at yaw 0: approach axis (site z) pointing straight
# down and fingers closing along world x. Other yaws rotate this about world z.
TOP_DOWN = np.diag([1.0, -1.0, -1.0])

# Distance from the grip site back along the approach axis to the nearest point of the
# Panda hand's palm collision mesh (31.0 mm, measured from the robosuite 1.5.2 model;
# checked by tests/sim/test_tabletop.py). An object taller than this, gripped at its
# centre, would have its top face under the palm.
PALM_DEPTH = 0.031

# Limits of the withdraw movement after a pregrasp or descend timeout, inherited from
# the grasp's own movements (descend's speed, pregrasp's tolerance and step limit).
# Candidate values, not validated safety limits; see withdraw.
WITHDRAW_SPEED = 0.02  # m per control step
WITHDRAW_TOL = 0.01  # m
WITHDRAW_STEPS = 100


# The held criterion (replay.OUTCOME_RULES_VERSION 3). An object is held while it is clamped
# between both fingers (it touches a left-finger geom and a right-finger geom), touches
# nothing outside the robot, and has moved less than HELD_SLIP relative to the gripper since
# a phase-specific reference: the end of the close for top_grasp's check, the end of the
# grasp for pick_and_place's drop check. The relative position is taken in the grip-site
# frame (grip_frame_position), so a rigidly held object shows no slip however the gripper
# moves or turns. Where on the faces the fingers bit (the grasp point's distance from the grip
# site, pick_place.HELD_RADIUS) is diagnostic, not part of the criterion: an off-centre grasp
# that holds the object firmly is held.
HELD_SLIP = 0.010  # m


@dataclass(frozen=True)
class GripGeoms:
    """Geom ids of the left finger, the right finger and every robot geom (arm and gripper,
    the fingers included); anything else (table, floor, mount, other objects) is external."""

    left: frozenset[int]
    right: frozenset[int]
    robot: frozenset[int]


def grip_geoms(env: MujocoEnv) -> GripGeoms:
    """The fingers from the gripper model's important geoms; the robot geoms by the robot
    and gripper naming prefixes."""
    robot = env.robots[0]
    gripper = robot.gripper["right"]
    model = env.sim.model._model

    def ids(names) -> frozenset[int]:
        return frozenset(int(model.geom(n).id) for n in names)

    prefixes = (robot.robot_model.naming_prefix, gripper.naming_prefix)
    return GripGeoms(
        left=ids(gripper.important_geoms["left_finger"]),
        right=ids(gripper.important_geoms["right_finger"]),
        robot=frozenset(
            g for g in range(model.ngeom) if (model.geom(g).name or "").startswith(prefixes)
        ),
    )


def body_geoms(model: mujoco.MjModel, body: int) -> frozenset[int]:
    return frozenset(int(g) for g in np.flatnonzero(model.geom_bodyid == body))


def contact_pairs(data: mujoco.MjData) -> list[tuple[int, int]]:
    """The geom pair of every current contact (the list the last physics step built)."""
    return [(int(a), int(b)) for a, b in data.contact.geom[: data.ncon]]


def clamp_state(pairs, object_geoms: frozenset[int], grip: GripGeoms) -> tuple[bool, bool]:
    """(bilateral, external) for an object, from contact geom pairs: bilateral when it
    touches a left-finger geom and a right-finger geom; external when it touches any geom
    outside the robot (a support other than the gripper). One finger, or the palm alone,
    is never bilateral."""
    left = right = external = False
    for a, b in pairs:
        if a in object_geoms and b not in object_geoms:
            other = b
        elif b in object_geoms and a not in object_geoms:
            other = a
        else:
            continue
        left = left or other in grip.left
        right = right or other in grip.right
        external = external or other not in grip.robot
    return left and right, external


def grip_frame_position(
    object_pos: np.ndarray, eef_pos: np.ndarray, eef_rot: np.ndarray
) -> np.ndarray:
    """An object's position relative to the grip site, in the grip-site frame."""
    return eef_rot.T @ (object_pos - eef_pos)


def held_slip(position: np.ndarray, reference: np.ndarray) -> float:
    """Relative slip: how far an object's grip-frame position moved from a reference."""
    return float(np.linalg.norm(position - reference))


def slipped(slip: float) -> bool:
    """The held criterion's slip clause: lost at HELD_SLIP or more."""
    return slip >= HELD_SLIP


def held_at_grasp(bilateral: bool, external: bool, slip: float) -> bool:
    """The held clauses of top_grasp's success check (with lift and finger gap there):
    clamped by both fingers, no external support, slip since the end of the close under
    HELD_SLIP."""
    return bool(bilateral and not external and not slipped(slip))


def transport_losses(
    local: list[np.ndarray], bilateral, carried: list[int]
) -> tuple[list[float], list[int]]:
    """pick_and_place's drop check. local[i] and bilateral[i]: the target's grip-frame
    position and bilateral clamp after control step i + 1; carried: the carry and lower
    step indices, in order. Returns each carried step's slip from the step before the first
    carried one (the end of the grasp) and the steps at which the target was lost: not
    clamped by both fingers, or slipped HELD_SLIP or more."""
    if not carried:
        return [], []
    reference = local[carried[0] - 1]
    slips = [held_slip(local[i], reference) for i in carried]
    lost = [i for i, s in zip(carried, slips, strict=True) if slipped(s) or not bilateral[i]]
    return slips, lost


def wrap_angle(angle: float, period: float = 2 * np.pi) -> float:
    """Wrap an angle into [-period/2, period/2)."""
    return float((angle + period / 2) % period - period / 2)


def heading(rot: np.ndarray) -> float:
    """Yaw of a frame's x axis projected onto the world xy-plane."""
    return float(np.arctan2(rot[1, 0], rot[0, 0]))


def box_yaw(rot: np.ndarray) -> float:
    """Yaw of a horizontal face normal of a box resting on any of its faces.

    The body axis closest to world z is the vertical one; the next body axis is then
    horizontal and normal to a pair of opposing side faces.
    """
    vertical = int(np.argmax(np.abs(rot[2])))
    side = rot[:, (vertical + 1) % 3]
    return float(np.arctan2(side[1], side[0]))


def top_down_rotation(yaw: float) -> np.ndarray:
    """Top-down grip-site orientation with the fingers closing along heading yaw."""
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ TOP_DOWN


def aligned_grasp_yaw(object_yaw: float, current_yaw: float, symmetry: float = np.pi / 2) -> float:
    """Gripper yaw that closes on opposing faces with the least wrist rotation.

    Closing along object_yaw + k * symmetry grips the same pair of faces (or the other
    pair, for a square cross-section) for any integer k; pick the k nearest the current
    gripper yaw, so the wrist turns at most symmetry / 2.
    """
    return current_yaw + wrap_angle(object_yaw - current_yaw, symmetry)


def top_grasp_height(object_height: float, palm_clearance: float = 0.006) -> float:
    """Height of a top grasp point above an upright object's centre.

    Grip at the centre unless that would bring the palm within palm_clearance of the
    object's top face; then grip just high enough to keep that gap. Zero for objects up
    to 50 mm tall (the Lift cube), 15 mm for the 80 mm block. The descend phase may stop
    up to its 5 mm tolerance short of the grasp point, which only adds clearance.
    """
    return max(0.0, object_height / 2 - PALM_DEPTH + palm_clearance)


@dataclass
class PhaseResult:
    """One attempted movement; reached=False means it timed out."""

    name: str
    reached: bool
    steps: int
    pos_error: float  # metres, at the end of the phase
    ori_error: float  # radians, at the end of the phase


@dataclass
class GraspResult:
    """Outcome of one top-grasp attempt, measured from the true simulator state.

    phases lists only the phases that ran. A pregrasp or descend timeout ends the grasp
    before the close command: the remaining grasp phases are skipped, a withdraw phase
    follows (see withdraw), close_executed is False, success is False and the alignment
    measurements taken at and after the close (face_axis, yaw_error, final_yaw_error)
    are None. A lift timeout skips the hold. close_executed means the close phase ran,
    not that the fingers closed on or secured anything. object_final, eef_final and
    finger_gap are read at the end of the last phase that ran.
    """

    success: bool
    phases: list[PhaseResult] = field(default_factory=list)
    object_start: np.ndarray | None = None
    object_final: np.ndarray | None = None
    eef_final: np.ndarray | None = None
    finger_gap: float = 0.0  # metres between the fingers at the end of the grasp
    # Grasp selection (yaws in radians, as headings in the world xy-plane).
    true_yaw: float = 0.0  # object's true face yaw at the start
    observed_yaw: float = 0.0  # face yaw the grasp was planned from
    start_yaw: float = 0.0  # gripper yaw at the start
    target_yaw: float = 0.0  # commanded gripper yaw: the nominal one plus any perturbation
    # The gripper yaw resolved from the observation before any perturbation (equal to
    # target_yaw, bit for bit, when there is none or its dyaw is zero).
    nominal_target_yaw: float = 0.0
    # Object body axis (0, 1, 2) along the fingers as the grip closes; None if the close
    # never ran.
    face_axis: int | None = -1
    wrist_rotation: float = 0.0  # target_yaw - start_yaw
    yaw_error: float | None = 0.0  # fingers vs true object faces as the grip closes, or None
    # The same at the end of the grasp (after the hold, or the timed-out lift), or None.
    final_yaw_error: float | None = 0.0
    control_steps: int = 0
    sim_time: float = 0.0  # simulated seconds
    wall_time: float = 0.0  # seconds
    grasp_height: float = 0.0  # grasp point above the observed object centre, metres
    # True horizontal body axis (0 or 1) most aligned with the closing heading decided
    # before the grasp (the legacy selection when no heading was given), at the start.
    # Privileged evaluation information: not for policy or outcome-model inputs.
    commanded_face_axis: int = -1
    close_executed: bool = True  # the close phase ran (see the class docstring)
    # The last gripper command sent to env.step by the grasp (GRIPPER_OPEN or
    # GRIPPER_CLOSED), or None if it sent none.
    gripper_command: float | None = None

    @property
    def lift_height(self) -> float:
        return float(self.object_final[2] - self.object_start[2])


class OSCArm:
    """Closed-loop pose control of one Panda arm through robosuite's OSC_POSE."""

    def __init__(self, env: MujocoEnv) -> None:
        self.env = env
        robot = env.robots[0]
        controller = robot.part_controllers["right"]
        self.model: mujoco.MjModel = env.sim.model._model
        self.data: mujoco.MjData = env.sim.data._data
        self.controller = controller
        self.site_id = self.model.site(controller.ref_name).id
        # Full-scale OSC deltas per control step (m, rad), for an input of 1.
        self.pos_scale = float(controller.output_max[0])
        self.rot_scale = float(controller.output_max[3])
        self.finger_qpos_adr = [
            self.model.joint(name).qposadr[0] for name in robot.gripper["right"].joints
        ]
        self.steps = 0
        self.gripper_command: float | None = None  # the last one sent to env.step

    def eef_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.site_id].copy()

    def eef_rot(self) -> np.ndarray:
        return self.data.site_xmat[self.site_id].reshape(3, 3).copy()

    def finger_gap(self) -> float:
        left, right = self.data.qpos[self.finger_qpos_adr]
        return float(left - right)

    def errors(self, target_pos: np.ndarray, target_rot: np.ndarray) -> tuple[np.ndarray, ...]:
        """Position error and rotation error (axis-angle), both in the world frame."""
        pos_err = target_pos - self.eef_pos()
        # World-frame rotation taking the current orientation to the target.
        rot_err = T.quat2axisangle(T.mat2quat(target_rot @ self.eef_rot().T))
        return pos_err, rot_err

    def step(self, target_pos, target_rot, gripper: float, max_speed: float) -> None:
        pos_err, rot_err = self.errors(target_pos, target_rot)
        pos_delta = np.clip(pos_err, -max_speed, max_speed)
        # Clip the rotation by its magnitude, not per component, so the axis is kept.
        rot_norm = np.linalg.norm(rot_err)
        rot_delta = rot_err * min(1.0, self.rot_scale / rot_norm) if rot_norm > 0 else rot_err
        # OSC_POSE deltas are in the robot base frame (goal = R_delta @ current, there),
        # so rotate both world-frame deltas by the inverse of the base orientation.
        to_base = self.controller.origin_ori.T
        action = np.concatenate(
            [to_base @ pos_delta / self.pos_scale, to_base @ rot_delta / self.rot_scale, [gripper]]
        )
        command = np.clip(action, -1.0, 1.0)
        self.env.step(command)
        self.gripper_command = float(command[-1])
        self.steps += 1

    def move_to(
        self,
        name: str,
        target_pos: np.ndarray,
        target_rot: np.ndarray = TOP_DOWN,
        gripper: float = GRIPPER_OPEN,
        pos_tol: float = 0.005,
        ori_tol: float = 0.05,
        max_speed: float = 0.05,
        max_steps: int = 100,
    ) -> PhaseResult:
        """Servo the grip site to a pose; max_speed caps the commanded step in metres."""
        for steps in range(max_steps + 1):
            pos_err, rot_err = self.errors(target_pos, target_rot)
            reached = np.linalg.norm(pos_err) < pos_tol and np.linalg.norm(rot_err) < ori_tol
            if reached or steps == max_steps:
                break
            self.step(target_pos, target_rot, gripper, max_speed)
        return self._phase_result(name, bool(reached), steps, target_pos, target_rot)

    def hold(self, name: str, gripper: float, steps: int) -> PhaseResult:
        """Hold the current pose for a fixed number of steps while actuating the gripper."""
        target_pos, target_rot = self.eef_pos(), self.eef_rot()
        for _ in range(steps):
            self.step(target_pos, target_rot, gripper, max_speed=0.05)
        return self._phase_result(name, True, steps, target_pos, target_rot)

    def _phase_result(self, name, reached, steps, target_pos, target_rot) -> PhaseResult:
        pos_err, rot_err = self.errors(target_pos, target_rot)
        return PhaseResult(
            name, reached, steps, float(np.linalg.norm(pos_err)), float(np.linalg.norm(rot_err))
        )


def withdraw_target(entry: np.ndarray, pregrasp_z: float) -> np.ndarray:
    """The withdraw target: the grip site's x and y at recovery entry, and the higher of
    its height then and the pregrasp target height (never below the entry height)."""
    return np.array([entry[0], entry[1], max(float(entry[2]), float(pregrasp_z))])


def withdraw(arm: OSCArm, pregrasp_z: float) -> PhaseResult:
    """Recovery after a pregrasp or descend timeout, before any close command: servo the
    grip site straight towards withdraw_target, keeping the orientation measured at
    entry, with the gripper commanded open. One bounded attempt (WITHDRAW_* limits), no
    retry. reached means the pose criterion was met (immediately, in zero steps, if the
    entry pose already meets it); it does not establish clearance from obstacles, that
    the gripper is empty or that the robot is ready for another action.
    """
    entry_pos, entry_rot = arm.eef_pos(), arm.eef_rot()
    return arm.move_to(
        "withdraw",
        withdraw_target(entry_pos, pregrasp_z),
        entry_rot,
        gripper=GRIPPER_OPEN,
        pos_tol=WITHDRAW_TOL,
        max_speed=WITHDRAW_SPEED,
        max_steps=WITHDRAW_STEPS,
    )


def settle(env: MujocoEnv, steps: int = 5) -> None:
    """Hold the robot still with the gripper open while objects come to rest.

    Lift spawns the cube 1 cm above the table; it is at rest within 5 control steps
    (0.25 s, the settle time in the proposal), so observe objects only after this.
    """
    OSCArm(env).hold("settle", GRIPPER_OPEN, steps)


def top_grasp(
    env: MujocoEnv,
    object_pos: np.ndarray,
    object_yaw: float,
    object_body: str,
    symmetry: float = np.pi / 2,
    pregrasp_height: float = 0.10,
    lift_height: float = 0.10,
    min_lift: float = 0.05,
    grasp_height: float = 0.0,
    closing_heading: float | None = None,
    perturbation: ExecutionPerturbation | None = None,
) -> GraspResult:
    """Grasp an object from above at its observed pose and lift it.

    Phases: open the gripper; move above the object while turning the fingers onto a
    pair of opposing faces; descend to the grasp point; close; lift; hold. A movement
    timeout ends the normal sequence: after a pregrasp or descend timeout nothing is
    closed and the hand withdraws instead (see withdraw and GraspResult); after a lift
    timeout the hold is skipped. object_pos
    and object_yaw (a face-normal heading, see box_yaw) are what the robot believes (for
    now the true values); symmetry is the object's rotational symmetry about vertical
    (pi/2 for a square cross-section). The grasp point is grasp_height above object_pos:
    zero, the centre, for short objects; see top_grasp_height for tall ones. Success is
    judged from the true pose of object_body and the contacts at the end of the grasp
    (after the hold, or the timed-out lift): the object has risen at least min_lift, the
    fingers have not closed on nothing, and it is held (see HELD_SLIP): clamped between
    both fingers, touching nothing outside the robot, and moved less than HELD_SLIP in the
    grip-site frame since the end of the close. It is False whenever the close never ran.
    Success is evaluation only: it changes no command or phase.

    closing_heading, if given, is a finger-closing heading decided beforehand (an
    actions.GraspAction); the wrist then follows actions.execution_heading on
    object_yaw instead of the least-rotation face pair.

    perturbation, if given (Option C; see the perturbation module), offsets the commanded
    grasp once the nominal grasp is resolved: the grasp point by (dx, dy) in the world
    plane and the gripper yaw by dyaw. The pregrasp, descend and lift targets use the
    perturbed pose; open, close, hold and the withdraw (planned from the pose reached)
    are unchanged, and nothing is re-observed or re-planned. It perturbs the command, not
    the motion: the achieved pose is what the controller's tolerances and the contacts
    make of it. A zero offset is not added at all, so None, the zero perturbation and
    any zero component reproduce the unperturbed grasp bit for bit (a -0.0 included).
    nominal_target_yaw is the yaw before the offset, target_yaw the yaw commanded.

    An off-centre grasp that holds the object firmly leaves the grasp point (the object's
    centre raised by grasp_height) away from the grip site by about the offset along the
    finger pads, which the closing fingers do not centre. Under outcome rules 2 a 2 cm
    radius on that distance decided success, so such a grasp failed although the object was
    held; under rules 3 the distance is a diagnostic (pick_place.HELD_RADIUS) and holding is
    judged by contact and relative slip.
    """
    if perturbation is not None:
        if type(perturbation) is not ExecutionPerturbation:
            raise TypeError(
                f"perturbation must be an ExecutionPerturbation, not {type(perturbation).__name__}"
            )
        perturbation.validate()  # ValueError, before anything moves
    arm = OSCArm(env)
    body_id = arm.model.body(object_body).id
    grip = grip_geoms(env)
    object_geoms = body_geoms(arm.model, body_id)
    start_wall, start_sim = time.perf_counter(), arm.data.time
    object_start = arm.data.xpos[body_id].copy()

    def true_object_rot() -> np.ndarray:
        return arm.data.xmat[body_id].reshape(3, 3)

    true_start_yaw = box_yaw(true_object_rot())
    start_yaw = heading(arm.eef_rot())
    if closing_heading is None:
        nominal_grasp_yaw = aligned_grasp_yaw(object_yaw, start_yaw, symmetry)
        commanded_heading = nominal_grasp_yaw
    else:
        nominal_grasp_yaw = execution_heading(closing_heading, object_yaw, start_yaw)
        commanded_heading = closing_heading
    commanded = [np.cos(commanded_heading), np.sin(commanded_heading), 0.0]
    commanded_face_axis = int(np.argmax(np.abs(true_object_rot()[:, :2].T @ commanded)))

    # Adding a zero offset is exact, so grasp_height=0 reproduces the Lift results.
    nominal_grasp_pos = object_pos + [0.0, 0.0, grasp_height]
    # The perturbation, applied once; a zero offset is not added (-0.0 + 0.0 is +0.0).
    if perturbation is None or perturbation.dyaw == 0.0:
        grasp_yaw = nominal_grasp_yaw
    else:
        grasp_yaw = nominal_grasp_yaw + perturbation.dyaw
    if perturbation is None or (perturbation.dx == 0.0 and perturbation.dy == 0.0):
        grasp_pos = nominal_grasp_pos
    else:
        grasp_pos = nominal_grasp_pos + np.array([perturbation.dx, perturbation.dy, 0.0])
    grasp_rot = top_down_rotation(grasp_yaw)
    above = grasp_pos + [0.0, 0.0, pregrasp_height]
    phases = [
        arm.hold("open", GRIPPER_OPEN, steps=10),
        arm.move_to("pregrasp", above, grasp_rot, pos_tol=0.01, max_steps=100),
    ]
    if phases[-1].reached:
        phases.append(arm.move_to("descend", grasp_pos, grasp_rot, max_speed=0.02, max_steps=80))
    close_executed = phases[-1].reached
    yaw_error = face_axis = final_yaw_error = None
    if close_executed:
        # Alignment actually achieved, against the object's true pose, as the grip closes.
        yaw_error = wrap_angle(heading(arm.eef_rot()) - box_yaw(true_object_rot()), symmetry)
        finger_axis = arm.eef_rot()[:, 0]
        face_axis = int(np.argmax(np.abs(true_object_rot().T @ finger_axis)))
        lifted = grasp_pos + [0.0, 0.0, lift_height]
        phases.append(arm.hold("close", GRIPPER_CLOSED, steps=15))
        # The held criterion's reference: the object in the grip-site frame as the close ends.
        close_reference = grip_frame_position(arm.data.xpos[body_id], arm.eef_pos(), arm.eef_rot())
        phases.append(arm.move_to("lift", lifted, grasp_rot, gripper=GRIPPER_CLOSED, pos_tol=0.01))
        if phases[-1].reached:
            phases.append(arm.hold("hold", GRIPPER_CLOSED, steps=10))
        final_yaw_error = wrap_angle(heading(arm.eef_rot()) - box_yaw(true_object_rot()), symmetry)
    else:
        # Failure before the close command: whatever the fingers touch is unknown here.
        phases.append(withdraw(arm, above[2]))

    object_final = arm.data.xpos[body_id].copy()
    eef_final = arm.eef_pos()
    finger_gap = arm.finger_gap()
    success = False
    if close_executed:
        # Held at the end of the grasp: clamped by both fingers, no external support, and no
        # relative slip of HELD_SLIP or more since the end of the close (see HELD_SLIP).
        bilateral, external = clamp_state(contact_pairs(arm.data), object_geoms, grip)
        final = grip_frame_position(object_final, eef_final, arm.eef_rot())
        success = (
            object_final[2] - object_start[2] >= min_lift
            and finger_gap > 0.005
            and held_at_grasp(bilateral, external, held_slip(final, close_reference))
        )
    return GraspResult(
        success=bool(success),
        phases=phases,
        object_start=object_start,
        object_final=object_final,
        eef_final=eef_final,
        finger_gap=finger_gap,
        true_yaw=true_start_yaw,
        observed_yaw=float(object_yaw),
        start_yaw=start_yaw,
        target_yaw=grasp_yaw,
        nominal_target_yaw=nominal_grasp_yaw,
        face_axis=face_axis,
        wrist_rotation=grasp_yaw - start_yaw,
        yaw_error=yaw_error,
        final_yaw_error=final_yaw_error,
        control_steps=arm.steps,
        sim_time=float(arm.data.time - start_sim),
        wall_time=time.perf_counter() - start_wall,
        grasp_height=float(grasp_height),
        commanded_face_axis=commanded_face_axis,
        close_executed=close_executed,
        gripper_command=arm.gripper_command,
    )
