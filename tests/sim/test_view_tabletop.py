import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("robosuite")

from robot_uncertainty.sim import distractor_trials as trials  # noqa: E402
from robot_uncertainty.sim.outcome import ContactEvent, OutcomeLabel  # noqa: E402
from robot_uncertainty.sim.primitives import PhaseResult, settle  # noqa: E402
from robot_uncertainty.sim.scene import (  # noqa: E402
    DISTRACTOR_TALL,
    BlockSpec,
    Placement,
    TabletopConfig,
)
from robot_uncertainty.sim.tabletop import make_tabletop_env  # noqa: E402

# No window is opened here: the viewer's scene, action and reporting logic runs on a
# headless environment, with the window and pacing functions replaced by recorders.
SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "view_tabletop.py"
COMPARISON = TabletopConfig(blocks=(BlockSpec("target"), DISTRACTOR_TALL))


@pytest.fixture(scope="module")
def view():
    spec = importlib.util.spec_from_file_location("view_tabletop", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def env():
    env = make_tabletop_env(COMPARISON, seed=0)
    yield env
    env.close()


@pytest.fixture(scope="module")
def plain_env():
    env = make_tabletop_env(seed=0)
    yield env
    env.close()


# --- command line ------------------------------------------------------------------------


def test_defaults_are_the_original_viewer(view) -> None:
    args = view.parse_args([])
    assert (args.scenario, args.task, args.seed, args.speed) == ("normal", "grasp", 0, 1.0)


def test_the_original_pick_place_command_is_unchanged(view) -> None:
    args = view.parse_args(["--task", "pick-place", "--seed", "0", "--speed", "0.5"])
    assert (args.scenario, args.task, args.seed, args.speed) == ("normal", "pick-place", 0, 0.5)
    explicit = view.parse_args(["--scenario", "normal", "--task", "pick-place"])
    assert (explicit.scenario, explicit.task) == ("normal", "pick-place")


@pytest.mark.parametrize("scenario", ["blocked", "alternative"])
def test_comparison_scenarios_run_the_full_pick_and_place(view, scenario) -> None:
    assert view.parse_args(["--scenario", scenario]).task == "pick-place"
    args = view.parse_args(["--scenario", scenario, "--task", "pick-place", "--seed", "3"])
    assert (args.task, args.seed) == ("pick-place", 3)


@pytest.mark.parametrize("scenario", ["blocked", "alternative"])
def test_an_explicit_grasp_task_is_refused(view, scenario, capsys) -> None:
    with pytest.raises(SystemExit) as exit_info:
        view.parse_args(["--scenario", scenario, "--task", "grasp"])
    assert exit_info.value.code == 2
    err = capsys.readouterr().err
    assert f"--scenario {scenario} shows the full monitored pick-and-place attempt" in err


def test_speed_must_be_positive(view) -> None:
    with pytest.raises(SystemExit):
        view.parse_args(["--speed", "0"])


class FakeWindowEnv:
    viewer = None  # viewer_is_open is False: the final-state loop ends at once

    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


@pytest.mark.parametrize(
    "argv, runner, expected",
    [
        (["--scenario", "blocked", "--seed", "3", "--speed", "0.25"], "run_experiment",
         ("blocked", "pick-place", 3, 0.25)),
        (["--seed", "5", "--speed", "2"], "run_normal", ("normal", "grasp", 5, 2.0)),
    ],
)  # fmt: skip
def test_main_passes_the_resolved_arguments_and_cleans_up(
    view, monkeypatch, capsys, argv, runner, expected
) -> None:
    monkeypatch.setenv("DISPLAY", ":0")
    window, configs, seen = FakeWindowEnv(), [], []
    monkeypatch.setattr(view, "make_viewer_env", lambda config: configs.append(config) or window)
    monkeypatch.setattr(view, runner, lambda env, args: seen.append(args))
    view.main(argv)
    (args,) = seen
    assert (args.scenario, args.task, args.seed, args.speed) == expected
    assert configs == [view.experiment_config(expected[0])] and window.closed
    assert (
        f"Scenario {expected[0]}, seed {expected[2]}, task {expected[1]}" in capsys.readouterr().out
    )


def test_an_invalid_scene_is_reported_and_the_environment_closed(view, monkeypatch) -> None:
    monkeypatch.setenv("DISPLAY", ":0")
    window = FakeWindowEnv()
    monkeypatch.setattr(view, "make_viewer_env", lambda config: window)

    def invalid(env, args):
        raise view.InvalidScene("beside0: invalid initial state: ['distractor moving']")

    monkeypatch.setattr(view, "run_experiment", invalid)
    with pytest.raises(SystemExit, match="error: beside0: invalid initial state"):
        view.main(["--scenario", "blocked"])
    assert window.closed


# --- same scene, different action --------------------------------------------------------


def test_both_comparison_scenarios_use_the_tall_distractor_scene(view) -> None:
    assert view.experiment_config("blocked") == view.experiment_config("alternative") == COMPARISON
    assert view.experiment_config("normal") is None  # the original target-only default


@pytest.mark.parametrize("seed", [0, 1, 4, 7])
def test_the_geometry_uses_seed_mod_2_for_both_scenarios(view, env, monkeypatch, seed) -> None:
    calls = []
    real = trials.beside_scene

    def beside_scene(env, seed, axis_candidate):
        calls.append((seed, axis_candidate))
        return real(env, seed, axis_candidate=axis_candidate)

    monkeypatch.setattr(trials, "beside_scene", beside_scene)
    scenes = [view.experiment_scene(env, seed) for _ in ("blocked", "alternative")]
    assert calls == [(seed, seed % 2)] * 2
    assert scenes[0] == scenes[1] == real(env, seed, axis_candidate=seed % 2)[0]
    assert scenes[0].scene_seed == seed
    assert {view.candidate_index("blocked", seed), view.candidate_index("alternative", seed)} == {
        0,
        1,
    }
    assert view.candidate_index("blocked", seed) == seed % 2


class Recorder:
    """Replaces the window, pacing and attempt with recorders; settle still runs."""

    def __init__(self, view, env, monkeypatch):
        self.log, self.actions, self.candidates = [], [], []
        for name in ("reset", "set_layout", "check_initial_state"):
            real = getattr(env, name)

            def wrapped(*args, _name=name, _real=real, **kwargs):
                self.log.append(_name)
                return _real(*args, **kwargs)

            monkeypatch.setattr(env, name, wrapped)
        monkeypatch.setattr(view, "show_scene", lambda env, seconds: self.log.append("show"))
        monkeypatch.setattr(view, "pace", lambda env, speed: self.log.append("pace"))
        monkeypatch.setattr(view, "settle", lambda env: self.log.append("settle") or settle(env))
        real_candidates = trials.candidates_now

        def candidates_now(env):
            self.log.append("candidates")
            out = real_candidates(env)
            self.candidates.append(out)
            return out

        monkeypatch.setattr(trials, "candidates_now", candidates_now)

        def pick_and_place(env, name, **kwargs):
            self.log.append("pick_and_place")
            self.actions.append((name, kwargs))
            return SimpleNamespace(kind="result")

        monkeypatch.setattr(view, "pick_and_place", pick_and_place)
        monkeypatch.setattr(view, "report_attempt", lambda result: self.log.append("report"))


ORDER = [
    "reset", "set_layout", "show", "pace", "settle", "check_initial_state", "candidates",
    "pick_and_place", "report",
]  # fmt: skip


@pytest.mark.parametrize("seed", [0, 1])
def test_actions_differ_on_one_scene_and_follow_the_experiment_order(
    view, env, monkeypatch, seed
) -> None:
    chosen, layouts = {}, {}
    for scenario in ("blocked", "alternative"):
        rec = Recorder(view, env, monkeypatch)
        args = view.parse_args(["--scenario", scenario, "--seed", str(seed)])
        view.run_experiment(env, args)
        assert rec.log == ORDER  # one reset and one settle, window after the layout
        ((name, kwargs),) = rec.actions
        (candidates,) = rec.candidates
        index = seed % 2 if scenario == "blocked" else 1 - seed % 2
        assert name == "target" and kwargs == {"action": candidates[index]}
        chosen[scenario] = candidates[index]
        layouts[scenario] = dict(env.layout)
        monkeypatch.undo()
    assert layouts["blocked"] == layouts["alternative"]  # the distractor did not move
    a, b = chosen["blocked"], chosen["alternative"]
    assert a != b and abs(np.cos(a.closing_heading - b.closing_heading)) < 1e-9  # 90 deg apart


def test_an_invalid_settled_start_stops_before_any_action(view, env, monkeypatch) -> None:
    rec = Recorder(view, env, monkeypatch)
    monkeypatch.setattr(env, "check_initial_state", lambda: ["distractor moving at 0.0100 m/s"])
    with pytest.raises(view.InvalidScene, match="beside0: invalid initial state"):
        view.run_experiment(env, view.parse_args(["--scenario", "blocked"]))
    assert "candidates" not in rec.log and rec.actions == []


def test_invalid_geometry_is_refused_before_the_window_opens(view, env, monkeypatch) -> None:
    rec = Recorder(view, env, monkeypatch)
    overlap = {"target": Placement(0.0, -0.1, 0.0), "distractor": Placement(0.0, -0.1, 0.0)}
    bad = trials.Scene("beside0", 0, overlap)
    monkeypatch.setattr(view, "experiment_scene", lambda env, seed: bad)
    with pytest.raises(view.InvalidScene, match="beside0: invalid layout"):
        view.run_experiment(env, view.parse_args(["--scenario", "blocked"]))
    assert "show" not in rec.log and rec.actions == []


@pytest.mark.parametrize("task", ["grasp", "pick-place"])
def test_normal_keeps_the_legacy_path(view, plain_env, monkeypatch, task) -> None:
    log, calls = [], []
    monkeypatch.setattr(view, "show_scene", lambda env, seconds: log.append("show"))
    monkeypatch.setattr(view, "pace", lambda env, speed: log.append("pace"))
    monkeypatch.setattr(view, "settle", lambda env: log.append("settle"))

    def grasp(env, name, **kwargs):
        log.append("grasp")
        calls.append((name, kwargs))

    def pick_and_place(env, name, **kwargs):
        log.append("pick_and_place")
        calls.append((name, kwargs))

    monkeypatch.setattr(view, "grasp_block_from_above", grasp)
    monkeypatch.setattr(view, "pick_and_place", pick_and_place)
    monkeypatch.setattr(view, "report", lambda result: None)
    monkeypatch.setattr(view, "report_pick_place", lambda result: None)
    real_reset = plain_env.reset
    monkeypatch.setattr(
        plain_env, "reset", lambda **kw: log.append(("reset", kw)) or real_reset(**kw)
    )
    view.run_normal(plain_env, view.parse_args(["--task", task, "--seed", "2"]))
    run = "grasp" if task == "grasp" else "pick_and_place"
    assert log == [("reset", {"scene_seed": 2}), "show", "pace", "settle", run]
    assert calls == [("target", {})]  # the legacy action: no explicit GraspAction


# --- reporting ---------------------------------------------------------------------------


def attempt(**kw):
    """A synthetic PickPlaceResult with just the fields report_attempt reads."""
    fields = dict(
        success=False,
        failure_reason="grasp failed",
        phases=[
            PhaseResult("open", True, 10, 0.0, 0.0),
            PhaseResult("pregrasp", True, 19, 0.004, 0.0),
            PhaseResult("descend", False, 80, 0.031, 0.0),
            PhaseResult("withdraw", True, 15, 0.009, 0.0),
            PhaseResult("settle", True, 5, 0.0, 0.0),
        ],
        grasp=SimpleNamespace(
            close_executed=False, commanded_face_axis=0, face_axis=None, yaw_error=None
        ),
        evidence=SimpleNamespace(
            abort="timeout in descend",
            contacts=(
                ContactEvent("table-target", "descend", 30, 80, 1.3, False, "object", 726, 2000),
                ContactEvent(
                    "distractor-palm", "descend", 45, 64, 108.0, True, "object", 1101, 1594
                ),
                ContactEvent("distractor-palm", "withdraw", 110, 2, 50.0, True, "object", 2726, 34),
            ),
        ),
        label=OutcomeLabel(
            0,
            "grasp",
            {
                "grasp_miss": ("target",),
                "grasp_timeout": ("descend",),
                "placement_failure": ("target",),
                "collision_object": ("distractor-palm@descend", "distractor-palm@withdraw"),
            },
        ),
        placement=SimpleNamespace(centre_error=0.156, in_goal=False),
        holding="empty",
        scene_problems=(),
        readiness_problems=(),
        control_steps=129,
        sim_time=6.45,
    )
    return SimpleNamespace(**{**fields, **kw})


def test_an_early_abort_reports_unavailable_measurements_and_stays_failed(view, capsys) -> None:
    view.report_attempt(attempt())
    out = capsys.readouterr().out
    assert "Result: action FAILED: grasp failed; Y = 0" in out and "SUCCEEDED" not in out
    assert "failure stage grasp" in out and "grasp_timeout (descend)" in out
    assert "close executed False" in out
    assert out.count("unavailable (close not executed)") == 2  # face axis and yaw error
    assert "original abort cause: timeout in descend" in out
    assert "stopped after a DESCENT TIMEOUT" in out
    assert "not an online contact-abort trigger" in out
    assert "withdrawal: reached in 15 steps (the pose target only" in out
    # Historical unintended contacts with their phases, the recovery's included; the
    # expected table contact is not listed.
    assert "distractor-palm during descend: 64 control intervals, 1594 substeps" in out
    assert "distractor-palm during withdraw" in out and "table-target" not in out
    # A clean end state is reported apart from the failed action, without promises.
    assert "holding empty" in out and "scene problems: none" in out
    assert "not a canonical reset or a safe-continuation check" in out
    descend = next(line for line in out.splitlines() if line.strip().startswith("descend"))
    assert "TIMED OUT" in descend and "80 steps" in descend


def test_a_withdrawal_timeout_is_reported(view, capsys) -> None:
    phases = attempt().phases[:3] + [PhaseResult("withdraw", False, 100, 0.03, 0.0)]
    view.report_attempt(attempt(phases=phases, readiness_problems=("withdraw timed out",)))
    out = capsys.readouterr().out
    assert "withdrawal: TIMED OUT after 100 steps" in out
    assert "readiness problems: withdraw timed out" in out and "Y = 0" in out


def test_a_successful_alternative_reports_its_actual_result(view, capsys) -> None:
    names = ("open", "pregrasp", "descend", "close", "lift", "hold", "carry", "lower",
             "release", "retract", "settle")  # fmt: skip
    view.report_attempt(
        attempt(
            success=True,
            failure_reason="",
            phases=[PhaseResult(n, True, 10, 0.001, 0.0) for n in names],
            grasp=SimpleNamespace(
                close_executed=True, commanded_face_axis=1, face_axis=1, yaw_error=np.radians(0.3)
            ),
            evidence=SimpleNamespace(abort="", contacts=()),
            label=OutcomeLabel(1, "", {}),
            placement=SimpleNamespace(centre_error=0.002, in_goal=True),
        )
    )
    out = capsys.readouterr().out
    assert "Result: action SUCCEEDED (placed in the goal); Y = 1" in out
    assert "failure stage none; flags none" in out
    assert "achieved face axis 1, yaw error at close +0.30 deg" in out
    assert "original abort cause: none" in out and "withdrawal: not attempted" in out
    assert "TIMEOUT" not in out and "unavailable" not in out
    assert "inside the goal circle" in out


# --- pacing ------------------------------------------------------------------------------


class Clock:
    def __init__(self):
        self.now, self.sleeps = 100.0, []

    def perf_counter(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


class SteppedEnv:
    """Just what pace reads: step, sim.data.time and the viewer handle."""

    def __init__(self):
        self.sim = SimpleNamespace(data=SimpleNamespace(time=0.0))
        self.running = True
        self.viewer = SimpleNamespace(viewer=SimpleNamespace(is_running=lambda: self.running))
        self.forwarded = []

    def step(self, action):
        self.forwarded.append(action)
        self.sim.data.time += 0.05  # one 20 Hz control step
        return f"out{len(self.forwarded)}"


def test_pace_forwards_each_action_once_and_only_waits(view, monkeypatch) -> None:
    clock = Clock()
    monkeypatch.setattr(view, "time", clock)
    fake = SteppedEnv()
    view.pace(fake, 0.5)
    actions = [np.full(7, i) for i in range(3)]
    outs = [fake.step(a) for a in actions]
    assert outs == ["out1", "out2", "out3"]
    assert fake.forwarded == actions  # each exactly once, in order, unchanged
    assert fake.sim.data.time == pytest.approx(0.15)  # only the wrapped steps advanced it
    assert clock.sleeps == pytest.approx([0.1, 0.1, 0.1])  # 0.05 s simulated at 0.5x
    clock.now += 1.0  # the wall clock is already ahead: no wait at all
    fake.step(actions[0])
    assert len(clock.sleeps) == 3 and len(fake.forwarded) == 4


def test_pace_stops_once_the_window_is_closed(view, monkeypatch) -> None:
    monkeypatch.setattr(view, "time", Clock())
    fake = SteppedEnv()
    view.pace(fake, 1.0)
    fake.running = False
    with pytest.raises(view.ViewerClosed):
        fake.step(np.zeros(7))
    assert len(fake.forwarded) == 1  # the step itself ran once, then the stop
