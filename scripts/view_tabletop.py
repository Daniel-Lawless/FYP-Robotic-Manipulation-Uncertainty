from __future__ import annotations

import argparse
import os
import signal
import sys
import threading
import time

import numpy as np

from robot_uncertainty.sim import distractor_trials as trials
from robot_uncertainty.sim.pick_place import PickPlaceResult, pick_and_place
from robot_uncertainty.sim.primitives import GraspResult, settle
from robot_uncertainty.sim.scene import DISTRACTOR_TALL, BlockSpec, TabletopConfig
from robot_uncertainty.sim.tabletop import TabletopEnv, grasp_block_from_above, make_tabletop_env

TARGET = "target"
# The tall-distractor grasp-axis comparison of scripts/run_distractor_trials.py (beside):
# one scene per seed, built by distractor_trials.beside_scene with the distractor along
# the closing axis of candidate seed % 2, then either that candidate (tall-A, "blocked")
# or the other one (tall-B, "alternative") on the same scene.
SCENARIOS = ("normal", "blocked", "alternative")
EXPERIMENT_LABELS = {"blocked": "tall-A", "alternative": "tall-B"}
# Phase names as nouns in the timeout message.
TIMEOUT_NAMES = {"descend": "DESCENT"}
# Free camera looking at the table from in front of the robot (robosuite's default sits
# 2 m from a point 20 cm above the table).
CAMERA = {"lookat": [-0.12, 0.0, 0.88], "distance": 1.5, "azimuth": 150, "elevation": -25}
START_PAUSE = 1.0  # wall seconds showing the scene before the robot moves


class ViewerClosed(Exception):
    """The viewer window was closed."""


class InvalidScene(Exception):
    """The requested scene could not be laid out, or its settled start is invalid."""


def make_viewer_env(config: TabletopConfig | None = None) -> TabletopEnv:
    """The viewer's environment; config None is the default, target-only scene."""
    return make_tabletop_env(
        config,
        seed=0,
        has_renderer=True,
        has_offscreen_renderer=False,
        use_camera_obs=False,
        renderer="mjviewer",
        renderer_config={"cam_config": CAMERA},
        render_camera=None,  # free camera, moved with the mouse
    )


def viewer_is_open(env: TabletopEnv) -> bool:
    handle = env.viewer.viewer if env.viewer is not None else None
    return handle is not None and handle.is_running()


def pace(env: TabletopEnv, speed: float) -> None:
    """Make env.step wait so simulated time advances at speed x wall time.

    robosuite's step already syncs the viewer after the physics; this only adds the
    wait, and raises ViewerClosed once the window has been closed.
    """
    step = env.step
    start_sim, start_wall = env.sim.data.time, time.perf_counter()

    def paced_step(action):
        out = step(action)
        if not viewer_is_open(env):
            raise ViewerClosed
        ahead = (env.sim.data.time - start_sim) / speed - (time.perf_counter() - start_wall)
        if ahead > 0:
            time.sleep(ahead)
        return out

    env.step = paced_step


def open_viewer(env: TabletopEnv) -> None:
    """Open the viewer window on the current state.

    robosuite closes the mjviewer window on every reset. A Ctrl+C while MuJoCo creates
    the window would leave it without a handle to close it, so it is held back until
    the window is open.
    """
    interrupted = []
    previous = signal.signal(signal.SIGINT, lambda *_: interrupted.append(True))
    try:
        env.initialize_renderer()
        env.viewer.update()
    finally:
        signal.signal(signal.SIGINT, previous)
    if interrupted:
        raise KeyboardInterrupt


def show_scene(env: TabletopEnv, seconds: float) -> None:
    """Open the viewer on the current state and keep it there for a while."""
    open_viewer(env)
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        if not viewer_is_open(env):
            raise ViewerClosed
        time.sleep(0.02)


def report(result: GraspResult) -> None:
    verdict = "VERIFIED GRASP" if result.success else "GRASP NOT VERIFIED"
    print(f"\nResult: {verdict}")
    for p in result.phases:
        status = "reached" if p.reached else "TIMED OUT"
        print(
            f"  {p.name:<9} {status:<9} {p.steps:>3} steps, "
            f"pos err {1000 * p.pos_error:5.1f} mm, ori err {np.degrees(p.ori_error):4.1f} deg"
        )
    print(
        f"  grasp point {1000 * result.grasp_height:.0f} mm above the block centre; "
        f"wrist turned {np.degrees(result.wrist_rotation):+.1f} deg"
    )
    print(f"  lift {100 * result.lift_height:.2f} cm, finger gap {1000 * result.finger_gap:.1f} mm")
    print(f"  {result.control_steps} control steps, {result.sim_time:.2f} s simulated")


def report_pick_place(result: PickPlaceResult) -> None:
    verdict = "PLACED IN THE GOAL" if result.success else f"FAILED: {result.failure_reason}"
    print(f"\nResult: {verdict}")
    for p in result.phases:
        status = "reached" if p.reached else "TIMED OUT"
        print(f"  {p.name:<9} {status:<9} {p.steps:>3} steps, pos err {1000 * p.pos_error:5.1f} mm")
    pl = result.placement
    print(
        f"  grasp {'verified' if result.grasp_success else 'NOT verified'}, "
        f"released {result.released}, dropped {result.dropped}"
    )
    print(
        f"  block centre {1000 * pl.centre_error:.1f} mm from the goal centre; every corner "
        f"inside the circle by at least {1000 * pl.goal_margin:.1f} mm"
        if pl.in_goal
        else f"  block outside the goal circle by {-1000 * pl.goal_margin:.1f} mm"
    )
    print(
        f"  tilt {np.degrees(pl.tilt):.2f} deg, upright {pl.upright}, on the table "
        f"{pl.on_table}, at rest {pl.at_rest}"
    )
    contacts = [f"{e.pair} during {e.phase}" for e in result.unintended_contacts]
    print(f"  unintended contacts: {', '.join(contacts) or 'none'}")
    print(f"  {result.control_steps} control steps, {result.sim_time:.2f} s simulated")


def unavailable(value, fmt: str) -> str:
    """A measurement, or "unavailable" when it was never taken (None)."""
    return "unavailable (close not executed)" if value is None else format(value, fmt)


def report_attempt(result: PickPlaceResult) -> None:
    """The actual result of a monitored pick-and-place attempt: the action's own success
    and Y first, then the evaluation-only end-of-attempt diagnostics, kept apart."""
    verdict = "SUCCEEDED (placed in the goal)" if result.success else "FAILED"
    reason = "" if result.success else f": {result.failure_reason}"
    label = result.label
    print(f"\nResult: action {verdict}{reason}; Y = {label.y}")
    flags = ", ".join(f"{name} ({'/'.join(what)})" for name, what in label.flags.items())
    print(f"  failure stage {label.failure_stage or 'none'}; flags {flags or 'none'}")
    for p in result.phases:
        status = "reached" if p.reached else "TIMED OUT"
        print(f"  {p.name:<9} {status:<9} {p.steps:>3} steps, pos err {1000 * p.pos_error:5.1f} mm")
    g = result.grasp
    yaw = None if g.yaw_error is None else np.degrees(g.yaw_error)
    print(
        f"  close executed {g.close_executed}; commanded face axis {g.commanded_face_axis}, "
        f"achieved face axis {unavailable(g.face_axis, 'd')}, "
        f"yaw error at close {unavailable(yaw, '+.2f')}{'' if yaw is None else ' deg'}"
    )
    abort = result.evidence.abort
    print(f"  original abort cause: {abort or 'none'}")
    if abort.startswith("timeout in "):
        phase = abort.removeprefix("timeout in ")
        print(
            f"  the attempt stopped after a {TIMEOUT_NAMES.get(phase, phase.upper())} TIMEOUT; "
            "contacts below are recorded evidence, not an online contact-abort trigger"
        )
    withdraw = next((p for p in result.phases if p.name == "withdraw"), None)
    if withdraw is None:
        print("  withdrawal: not attempted")
    elif withdraw.reached:
        print(
            f"  withdrawal: reached in {withdraw.steps} steps (the pose target only; not a "
            "clearance or safety check)"
        )
    else:
        print(f"  withdrawal: TIMED OUT after {withdraw.steps} steps")
    events = [e for e in result.evidence.contacts if e.unintended]
    print("  unintended contacts over every physics substep (historical):")
    for e in events:
        print(
            f"    {e.pair} during {e.phase}: {e.steps} control intervals, {e.substeps} "
            f"substeps, peak {e.peak_force:.1f} N"
        )
    if not events:
        print("    none")
    pl = result.placement
    print(
        f"  target centre {1000 * pl.centre_error:.1f} mm from the goal centre, "
        f"{'inside' if pl.in_goal else 'outside'} the goal circle"
    )
    print("  end of attempt (evaluation only, not a canonical reset or a safe-continuation check):")
    print(f"    holding {result.holding}")
    print(f"    scene problems: {'; '.join(result.scene_problems) or 'none'}")
    print(f"    readiness problems: {'; '.join(result.readiness_problems) or 'none'}")
    print(f"  {result.control_steps} control steps, {result.sim_time:.2f} s simulated")


def experiment_config(scenario: str) -> TabletopConfig | None:
    """The scene configuration: the default for normal; the target and the tall
    distractor, as the runner's beside experiment, for both comparison scenarios."""
    if scenario == "normal":
        return None
    return TabletopConfig(blocks=(BlockSpec(TARGET), DISTRACTOR_TALL))


def experiment_scene(env: TabletopEnv, seed: int) -> trials.Scene:
    """The seed's comparison scene. The geometry is the same for both scenarios: the
    distractor lies along the closing axis of candidate seed % 2 (tall-A)."""
    scene, _ = trials.beside_scene(env, seed, axis_candidate=seed % 2)
    return scene


def candidate_index(scenario: str, seed: int) -> int:
    """tall-A (blocked) takes candidate seed % 2, tall-B (alternative) the other one."""
    return seed % 2 if scenario == "blocked" else 1 - seed % 2


def run_normal(env: TabletopEnv, args: argparse.Namespace) -> None:
    """The original viewer: the seed's sampled target-only scene, legacy action."""
    env.reset(scene_seed=args.seed)
    placed = env.layout[TARGET]
    goal = env.config.goal
    print(
        f"Scene seed {args.seed}: block at ({100 * placed.x:+.1f}, {100 * placed.y:+.1f}) cm "
        f"from the table centre, yaw {np.degrees(placed.yaw):+.1f} deg; goal circle at "
        f"({100 * goal.center[0]:+.1f}, {100 * goal.center[1]:+.1f}) cm, "
        f"radius {100 * goal.radius:.0f} cm"
    )
    show_scene(env, START_PAUSE)
    pace(env, args.speed)
    print(f"Settling and running the {args.task} at {args.speed:g}x real time ...")
    settle(env)
    if args.task == "grasp":
        report(grasp_block_from_above(env, TARGET))
    else:
        report_pick_place(pick_and_place(env, TARGET))


def run_experiment(env: TabletopEnv, args: argparse.Namespace) -> PickPlaceResult:
    """One attempt of the comparison, in the experiment's order (distractor_trials.attempt)
    but with the window opened and pacing installed after the layout and before the
    settle: reset, layout, show, pace, settle once, check the start, choose the action
    from the settled observation, pick_and_place. trials.attempt is not called because
    it resets the environment, which closes the viewer window."""
    scene = experiment_scene(env, args.seed)
    env.reset(scene_seed=scene.scene_seed)
    try:
        env.set_layout(scene.layout)
    except ValueError as e:
        raise InvalidScene(f"{scene.config}: {e}") from None
    target, distractor = scene.layout[TARGET], scene.layout[trials.DISTRACTOR]
    goal = env.config.goal
    size = 100 * np.asarray(trials.distractor_spec(env).size)
    print(
        f"Scene {scene.config} (seed {args.seed}): target at ({100 * target.x:+.1f}, "
        f"{100 * target.y:+.1f}) cm, yaw {np.degrees(target.yaw):+.1f} deg; tall distractor "
        f"({size[0]:.0f} x {size[1]:.0f} x {size[2]:.0f} cm) at ({100 * distractor.x:+.1f}, "
        f"{100 * distractor.y:+.1f}) cm, {100 * trials.BESIDE_GAP:.0f} cm face to face along "
        f"tall-A's closing axis; goal circle at ({100 * goal.center[0]:+.1f}, "
        f"{100 * goal.center[1]:+.1f}) cm, radius {100 * goal.radius:.0f} cm"
    )
    show_scene(env, START_PAUSE)
    pace(env, args.speed)
    print(f"Settling and running the {args.task} at {args.speed:g}x real time ...")
    settle(env)
    problems = env.check_initial_state()
    if problems:
        raise InvalidScene(f"{scene.config}: invalid initial state: {problems}")
    index = candidate_index(args.scenario, args.seed)
    action = trials.candidates_now(env)[index]
    print(
        f"Action: {EXPERIMENT_LABELS[args.scenario]}, candidate {index}, closing heading "
        f"{np.degrees(action.closing_heading):+.1f} deg (world frame)"
    )
    result = pick_and_place(env, TARGET, action=action)
    report_attempt(result)
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Watch the top grasp or pick-and-place in the tabletop scene in MuJoCo's "
        "viewer, or one side of the validated tall-distractor grasp-axis comparison."
    )
    parser.add_argument("--seed", type=int, default=0, help="scene seed (default 0)")
    parser.add_argument(
        "--scenario",
        choices=SCENARIOS,
        default="normal",
        help="normal (default): the seed's sampled target-only scene, as before. blocked "
        "and alternative: the tall-distractor grasp-axis comparison scene of the seed, "
        "with the distractor beside the target along candidate seed %% 2's closing axis; "
        "blocked runs that candidate (tall-A), alternative the other one (tall-B), on the "
        "same scene. Both run the full monitored pick-and-place, so --task defaults to "
        "pick-place for them and grasp is refused. Seed 0 is the validated comparison "
        "(data/validation/abort_termination/beside.csv).",
    )
    parser.add_argument(
        "--task",
        choices=("grasp", "pick-place"),
        default=None,
        help="grasp and lift only (the default for --scenario normal), or the full "
        "pick-and-place into the goal (the default, and the only choice, for blocked and "
        "alternative)",
    )
    parser.add_argument(
        "--speed", type=float, default=1.0, help="playback speed; 1 is real time, 0.5 half"
    )
    return parser


def parse_args(
    argv: list[str] | None = None, parser: argparse.ArgumentParser | None = None
) -> argparse.Namespace:
    """The arguments with the effective task resolved: normal keeps the grasp default;
    blocked and alternative use pick-place, and refuse an explicit --task grasp."""
    parser = parser or build_parser()
    args = parser.parse_args(argv)
    if not args.speed > 0:
        parser.error("--speed must be positive")
    if args.scenario == "normal":
        args.task = args.task or "grasp"
    elif args.task == "grasp":
        parser.error(
            f"--scenario {args.scenario} shows the full monitored pick-and-place attempt; "
            "use --task pick-place or leave --task out"
        )
    else:
        args.task = "pick-place"
    return args


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parse_args(argv, parser)
    if os.name == "posix" and not os.environ.get("DISPLAY"):
        parser.error("DISPLAY is not set, so there is no window to open (on WSL2 this needs WSLg)")
    print(f"Scenario {args.scenario}, seed {args.seed}, task {args.task}")

    env, failed = None, None
    threads = set(threading.enumerate())
    try:
        env = make_viewer_env(experiment_config(args.scenario))
        if args.scenario == "normal":
            run_normal(env, args)
        else:
            run_experiment(env, args)
        print("\nFinal state shown; close the window or press Ctrl+C to exit.")
        while viewer_is_open(env):
            time.sleep(0.05)
    except ViewerClosed:
        print("\nViewer window closed.")
    except KeyboardInterrupt:
        print("\nInterrupted.")
    except InvalidScene as e:
        failed = f"view_tabletop.py: error: {e}"
    finally:
        if env is not None:
            env.close()
        # MuJoCo's viewer renders in its own thread, which close() only asks to stop. Let
        # it finish, or glfw's exit hook can terminate GLFW under it (a segfault).
        for thread in set(threading.enumerate()) - threads:
            thread.join(timeout=2.0)
    if failed:
        sys.exit(failed)


if __name__ == "__main__":
    main()
