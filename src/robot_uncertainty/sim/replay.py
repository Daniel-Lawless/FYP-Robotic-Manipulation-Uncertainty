from __future__ import annotations

import base64
import dataclasses
import functools
import hashlib
import importlib.metadata
import json
import math
import os
import struct
import subprocess
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

import robot_uncertainty
from robot_uncertainty.sim import decision
from robot_uncertainty.sim.actions import GraspAction, execution_heading
from robot_uncertainty.sim.decision import (
    ARM_STATE,
    CONTACT_ID_FIELDS,
    CONTACT_VALUE_FIELDS,
    CONTACT_VALUE_WIDTH,
    DERIVED_DATA,
    DYNAMICS_DATA,
    GRIPPER_CONTROLLER_STATE,
    DecisionMismatch,
    DecisionSnapshot,
    read_witness,
    restore_decision,
)
from robot_uncertainty.sim.outcome import FLAGS, STAGES, OutcomeThresholds, PlacementTolerances
from robot_uncertainty.sim.perturbation import (  # noqa: F401 (re-exported)
    OPTION_C_TRUNCATION_SIGMA,
    PERTURBATION_LAWS,
    PERTURBATION_VERSION,
    ExecutionPerturbation,
    manual_perturbation,
    sample_perturbation,
    zero_perturbation,
)
from robot_uncertainty.sim.pick_place import PickPlaceResult, PlaceParams, pick_and_place
from robot_uncertainty.sim.primitives import aligned_grasp_yaw
from robot_uncertainty.sim.scene import cross_section_symmetry
from robot_uncertainty.sim.tabletop import TabletopEnv

# Same-decision action replay (R4): execute one pick-and-place action from a verified R3
# decision state under a passive trace, and compare two such executions exactly.
#
#   T(S0, a; I) = T(Restore(S0), a; I)
#
# A ReplayRecord binds the decision (snapshot, verified state), the action and its
# evaluation criteria, the execution identity I, the trace and the deterministic result.
# compare_replays approves two records only if every part of the trace and result is equal
# bit for bit; there is no tolerance anywhere. Equality is claimed for the pinned runtime on
# one machine type only, as for R3. The primitive, outcome rules and contact aggregation
# are run unchanged; nothing here changes what they do.
#
# What a match establishes: the same commands, control-step and substep sequence, physical
# trajectory, contacts and constraint forces, observations, phases, termination and result
# (wall-clock times excepted). What it does not: that code branches this execution never
# ran are the same (the execution identity covers that, by source content), that the label
# is right, or anything stochastic. Replay is independent of earlier executions and order
# because every execution starts from restore_decision, which rebuilds and verifies the
# state; tests/sim/test_replay.py checks this directly.
#
# An execution may carry an Option C perturbation of the commanded grasp (the perturbation
# module): (snapshot, action, perturbation) then determine the execution, the record binds
# the perturbation by its id, and replay of the same triple is again exact. Without one
# (perturbation None) the execution is the unperturbed one, bit for bit.

ACTION_VERSION = 1
EVALUATION_VERSION = 1
TRACE_VERSION = 1
# 2: nominal_grasp_yaw (GraspResult.nominal_target_yaw, a new result leaf).
OUTCOME_VERSION = 2  # the projection of PickPlaceResult (ReplayOutcome)
IDENTITY_VERSION = 1
# 2: the record carries its R3 snapshot (see ReplayRecord); 3: and its perturbation.
RECORD_VERSION = 3
# Hand-maintained names for the behaviour executed and judged, bumped on a deliberate change
# of it. They label a behaviour for people; the source manifest is the mechanical check.
# primitive 2: top_grasp takes an optional perturbation of the commanded grasp (unperturbed
# executions are unchanged). outcome_rules 2: tilted and leaning blocks fail the scene, and
# leaning is judged on the final geometry whatever the block's speed (outcome.FLAGS).
# outcome_rules 3: the held criterion (primitives.HELD_SLIP) decides top_grasp's success check
# and pick_and_place's drop check (bilateral finger clamp, no external support, relative slip
# under 10 mm in the grip-site frame, so result.max_slip is now grip-frame); the 2 cm
# grasp-point radius (pick_place.HELD_RADIUS) is a diagnostic. Both checks are evaluation, so
# commands, phases, traces and final states are unchanged and the primitive version stays 2;
# labels, outcome ids and record ids change, so version 2 records are refused (see below).
PRIMITIVE_VERSION = 2
OUTCOME_RULES_VERSION = 3
SEMANTIC_VERSIONS = (
    ("action", ACTION_VERSION),
    ("evaluation", EVALUATION_VERSION),
    ("trace", TRACE_VERSION),
    ("outcome", OUTCOME_VERSION),
    ("record", RECORD_VERSION),
    ("primitive", PRIMITIVE_VERSION),
    ("outcome_rules", OUTCOME_RULES_VERSION),
    ("perturbation", PERTURBATION_VERSION),
)
# Historical records. This decoder refuses records of earlier versions (record versions 1
# and 2, whose identities also name earlier semantic versions) rather than reinterpret
# them under the current label rules. Audit one with the implementation that wrote it: the
# identity's git_commit (and its source manifest) with the pinned runtime. An independent
# replay matches the original in record_id and in every compared part, not necessarily in
# its raw encoded bytes, which carry wall-clock metadata.

GRASP_MODES = ("explicit_heading", "legacy_alignment")
PLACEMENT_MODES = ("goal_centre", "explicit_xy")
STATUSES = ("success", "failure", "abort", "incomplete")
_HEX64 = frozenset("0123456789abcdef")


class ReplayError(ValueError):
    """An action, evaluation or replay record is malformed, of an unsupported version, or
    fails its checks (every id is recomputed)."""


class ReplayExecutionError(RuntimeError):
    """An execution that gave no complete replay. record is the incomplete ReplayRecord
    (status "incomplete": the trace prefix actually recorded and the error), which never
    takes part in an approved comparison and carries no label; or None when not even a
    valid partial record could be built (the trace could not be frozen), and the message
    then says so. The original exception is the __cause__."""

    def __init__(self, message: str, record: ReplayRecord | None) -> None:
        super().__init__(message)
        self.record = record


class ExecutionFailed(ReplayExecutionError):
    """Something raised during execution: the primitive, the simulation, the trace
    collection or the construction of the result."""


class IncompleteTrace(ReplayExecutionError):
    """The primitive returned, but the trace failed its completeness checks (see
    ExecutionTrace.problems) or the instrumentation was not removed exactly."""


# --- small helpers --------------------------------------------------------------------------


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ReplayError(message)


def _real(value, what: str) -> float:
    """A real number given as input, as a float (exact: no rounding of a float64)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ReplayError(f"{what} must be a real number, not {value!r}")
    number = float(value)
    _require(math.isfinite(number), f"{what} must be finite, not {number!r}")
    return number


def _is_digest(value) -> bool:
    return type(value) is str and len(value) == 64 and set(value) <= _HEX64


def _fields(obj, *skip: str) -> dict:
    return {f.name: getattr(obj, f.name) for f in dataclasses.fields(obj) if f.name not in skip}


def _content_id(tag: str, fields: Mapping) -> str:
    """The digest of a record's fields (by name, so independent of their order)."""
    return decision._digest((tag, [[k, fields[k]] for k in sorted(fields)]))


def _resolve(instance, cls, what: str) -> tuple[tuple[str, float | int], ...]:
    """Every field of a parameter dataclass, spelled out: ints stay ints (non-negative),
    everything else is a finite float."""
    if type(instance) is not cls:
        raise ReplayError(f"{what} must be a {cls.__name__}, not {type(instance).__name__}")
    out = []
    for f in dataclasses.fields(cls):
        value = getattr(instance, f.name)
        if type(f.default) is int:
            _require(
                isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)),
                f"{what}.{f.name} must be an int, not {value!r}",
            )
            _require(int(value) >= 0, f"{what}.{f.name} must not be negative")
            out.append((f.name, int(value)))
        else:
            out.append((f.name, _real(value, f"{what}.{f.name}")))
    return tuple(out)


def _check_params(pairs, cls, what: str) -> None:
    names = tuple(f.name for f in dataclasses.fields(cls))
    _require(type(pairs) is tuple and all(type(p) is tuple and len(p) == 2 for p in pairs), what)
    _require(tuple(p[0] for p in pairs) == names, f"{what} must name {names} in order")
    for f, (name, value) in zip(dataclasses.fields(cls), pairs, strict=True):
        if type(f.default) is int:
            _require(type(value) is int and value >= 0, f"{what}.{name} must be an int >= 0")
        else:
            _require(type(value) is float and math.isfinite(value), f"{what}.{name}: bad float")


# --- the action and its evaluation ----------------------------------------------------------

# The action is what is executed; ReplayEvaluation is how its result is judged. Both name
# every value explicitly (defaults resolved), so a later change of a default changes the id
# instead of silently changing what an old record meant. Neither refers to a snapshot.
#
# Grasp modes: explicit_heading runs pick_and_place with GraspAction(target, heading), the
# heading kept to the bit (h and h + pi grip the same faces but round differently in
# actions.execution_heading, so they are different actions); legacy_alignment runs the
# least-rotation selection exactly as M1.2 did (action=None), which is not the same as an
# explicit candidate in floating point at ties (actions.legacy_equivalent). Placement modes:
# goal_centre is place_at=None, the goal centre as the primitive observes it after the grasp
# (the value used is recorded in ReplayOutcome.resolved_place_at); explicit_xy is place_at.


@dataclass(frozen=True, slots=True)
class ReplayAction:
    version: int
    target: str
    grasp_mode: str
    closing_heading: float | None  # explicit_heading only
    placement_mode: str
    place_at: tuple[float, float] | None  # explicit_xy only
    params: tuple[tuple[str, float | int], ...]  # every PlaceParams field, in field order
    action_id: str

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        _require(type(self.version) is int and self.version == ACTION_VERSION, "action version")
        _require(type(self.target) is str and self.target != "", "target must be a name")
        _require(self.grasp_mode in GRASP_MODES, f"grasp_mode must be one of {GRASP_MODES}")
        if self.grasp_mode == "explicit_heading":
            heading = self.closing_heading
            _require(
                type(heading) is float and math.isfinite(heading), "closing_heading: bad float"
            )
        else:
            _require(self.closing_heading is None, "legacy_alignment takes no closing_heading")
        _require(self.placement_mode in PLACEMENT_MODES, f"placement_mode: {PLACEMENT_MODES}")
        if self.placement_mode == "explicit_xy":
            xy = self.place_at
            _require(
                type(xy) is tuple
                and len(xy) == 2
                and all(type(v) is float and math.isfinite(v) for v in xy),
                "place_at must be two finite floats",
            )
        else:
            _require(self.place_at is None, "goal_centre takes no place_at")
        _check_params(self.params, PlaceParams, "params")
        _require(
            self.action_id == _content_id("action", _fields(self, "action_id")),
            "action_id does not match the action",
        )

    def grasp_action(self) -> GraspAction | None:
        if self.grasp_mode == "legacy_alignment":
            return None
        return GraspAction(self.target, self.closing_heading)

    def place_params(self) -> PlaceParams:
        return PlaceParams(**dict(self.params))


def make_action_spec(
    *,
    target: str,
    grasp: GraspAction | None = None,
    place_at=None,
    params: PlaceParams | None = None,
) -> ReplayAction:
    """The action pick_and_place(env, target, place_at, params, action=grasp) runs.

    grasp None selects legacy_alignment, a GraspAction (for target) explicit_heading;
    place_at None selects goal_centre, (x, y) explicit_xy. Numbers are checked (finite,
    not bools) and stored exactly; params defaults to PlaceParams(), spelled out. Raises
    ReplayError.
    """
    if type(target) is not str or not target:
        raise ReplayError(f"target must be a block name, not {target!r}")
    if grasp is None:
        grasp_mode, heading = "legacy_alignment", None
    else:
        if type(grasp) is not GraspAction:
            raise ReplayError(f"grasp must be a GraspAction, not {type(grasp).__name__}")
        if grasp.object != target:
            raise ReplayError(f"grasp is for {grasp.object!r}, not {target!r}")
        grasp_mode, heading = "explicit_heading", _real(grasp.closing_heading, "closing_heading")
    if place_at is None:
        placement_mode, xy = "goal_centre", None
    else:
        if isinstance(place_at, (str, bytes)) or not hasattr(place_at, "__len__"):
            raise ReplayError(f"place_at must be (x, y), not {place_at!r}")
        if len(place_at) != 2:
            raise ReplayError(f"place_at must be (x, y), not {place_at!r}")
        placement_mode = "explicit_xy"
        xy = (_real(place_at[0], "place_at[0]"), _real(place_at[1], "place_at[1]"))
    fields = dict(
        version=ACTION_VERSION,
        target=target,
        grasp_mode=grasp_mode,
        closing_heading=heading,
        placement_mode=placement_mode,
        place_at=xy,
        params=_resolve(PlaceParams() if params is None else params, PlaceParams, "params"),
    )
    return ReplayAction(**fields, action_id=_content_id("action", fields))


# evaluation_id identifies the evaluation's parameter schema and values only. What the
# parameters mean, the label rules themselves (outcome.FLAGS, object_outcome), is code: the
# complete label semantics of a record are (evaluation_id, identity.implementation_id),
# with OUTCOME_RULES_VERSION in the identity's semantic versions naming the rule set.
#
# Evaluation parameters move nothing: in pick_and_place they are read at the start, by
# outcome.initial_resting_face (which refuses a start with a block on no resting face,
# before any command), and after the settle phase (assess_placement, object_outcome,
# outcome). So a changed evaluation can only refuse an execution before it starts or change
# the result, never the trace; comparison still requires equal evaluation ids.
@dataclass(frozen=True, slots=True)
class ReplayEvaluation:
    version: int
    tolerances: tuple[tuple[str, float], ...]  # every PlacementTolerances field
    thresholds: tuple[tuple[str, float], ...]  # every OutcomeThresholds field
    evaluation_id: str

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        _require(
            type(self.version) is int and self.version == EVALUATION_VERSION, "evaluation version"
        )
        _check_params(self.tolerances, PlacementTolerances, "tolerances")
        _check_params(self.thresholds, OutcomeThresholds, "thresholds")
        _require(
            self.evaluation_id == _content_id("evaluation", _fields(self, "evaluation_id")),
            "evaluation_id does not match the evaluation",
        )

    def placement_tolerances(self) -> PlacementTolerances:
        return PlacementTolerances(**dict(self.tolerances))

    def outcome_thresholds(self) -> OutcomeThresholds:
        return OutcomeThresholds(**dict(self.thresholds))


def make_evaluation(
    tolerances: PlacementTolerances | None = None, thresholds: OutcomeThresholds | None = None
) -> ReplayEvaluation:
    """The evaluation criteria, defaults spelled out; raises ReplayError."""
    fields = dict(
        version=EVALUATION_VERSION,
        tolerances=_resolve(
            PlacementTolerances() if tolerances is None else tolerances,
            PlacementTolerances,
            "tolerances",
        ),
        thresholds=_resolve(
            OutcomeThresholds() if thresholds is None else thresholds,
            OutcomeThresholds,
            "thresholds",
        ),
    )
    return ReplayEvaluation(**fields, evaluation_id=_content_id("evaluation", fields))


# --- execution identity ---------------------------------------------------------------------

# What implementation ran, by content. sources is a SHA-256 manifest of every Python file of
# the robot_uncertainty package as it is on disk (primitives, outcome rules, contacts, R3 and
# this runner included; untracked files too), configuration the same for the project and
# lock files, and dependencies the result of checking the installed robosuite, MuJoCo and
# NumPy files against their wheels' RECORD hashes (once per process). implementation_id,
# the comparison key, covers these with the library and semantic versions. Git facts are
# recorded for people, not compared: a commit hash says nothing about uncommitted edits, the
# files actually loaded, site-packages or anything patched at run time.
#
# status: "clean" (git available, no change to the relevant paths, every loaded package
# module is a manifest file, dependencies verified); "modified" (all that, but with
# uncommitted or untracked changes: the manifest identifies the content exactly, but the
# content is not kept, so a modified run is diagnostic, not auditable, unless those exact
# files are archived elsewhere); "unverifiable" (git unavailable, a package module loaded
# from outside the manifest, a dependency mismatch, or the sources changed while the action
# ran). Runtime monkeypatching and changes to native libraries are outside what any of this
# can detect; the trace catches them only when they change the execution.
PACKAGE_DIR = Path(robot_uncertainty.__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parents[1]  # src layout
CONFIGURATION_FILES = ("pyproject.toml", "data/validation/requirements-lock.txt")
GIT_PATHS = ("src", *CONFIGURATION_FILES)
DEPENDENCIES = ("robosuite", "mujoco", "numpy")
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
IDENTITY_STATUSES = ("clean", "modified", "unverifiable")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_manifest(
    package_dir: Path = PACKAGE_DIR, root: Path = PROJECT_ROOT
) -> tuple[tuple[str, str], ...]:
    """(root-relative path, sha256) of every .py file under package_dir, sorted."""
    files = sorted(p for p in package_dir.rglob("*.py") if "__pycache__" not in p.parts)
    return tuple((p.relative_to(root).as_posix(), _sha256_file(p)) for p in files)


def _configuration_manifest(root: Path = PROJECT_ROOT) -> tuple[tuple[str, str], ...]:
    return tuple(
        (name, _sha256_file(root / name) if (root / name).is_file() else "missing")
        for name in CONFIGURATION_FILES
    )


def _git(*args: str) -> str | None:
    """git's stdout in PROJECT_ROOT, or None if git is unavailable or fails."""
    try:
        done = subprocess.run(
            ["git", "-C", str(PROJECT_ROOT), *args], capture_output=True, text=True, timeout=30
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.rstrip("\n") if done.returncode == 0 else None


@functools.cache
def _dependency_integrity() -> tuple[tuple[str, str, str], ...]:
    """(distribution, version, "verified" | "mismatch: n files" | "unavailable") for each
    of DEPENDENCIES: every installed file with a RECORD hash, rehashed. Once per process."""
    out = []
    for name in DEPENDENCIES:
        try:
            dist = importlib.metadata.distribution(name)
        except importlib.metadata.PackageNotFoundError:
            out.append((name, "", "unavailable"))
            continue
        files = [f for f in dist.files or () if f.hash is not None and f.hash.mode == "sha256"]
        bad = 0
        for f in files:
            path = Path(f.locate())
            if not path.is_file():
                bad += 1
                continue
            digest = base64.urlsafe_b64encode(hashlib.sha256(path.read_bytes()).digest())
            bad += digest.rstrip(b"=").decode() != f.hash.value
        status = "unavailable" if not files else ("verified" if not bad else f"mismatch: {bad}")
        out.append((name, dist.version, status))
    return tuple(out)


def _loaded_modules() -> tuple[tuple[tuple[str, str], ...], tuple[str, ...]]:
    """(module, root-relative file) of every loaded robot_uncertainty module, and problems
    with any not loaded from a file of the package."""
    modules, problems = [], []
    for name in sorted(sys.modules):
        if name != "robot_uncertainty" and not name.startswith("robot_uncertainty."):
            continue
        file = getattr(sys.modules[name], "__file__", None)
        if file is None:
            problems.append(f"module {name} has no source file")
            continue
        path = Path(file).resolve()
        if path.suffix != ".py" or not path.is_relative_to(PACKAGE_DIR):
            problems.append(f"module {name} is loaded from {path}, outside the package sources")
            continue
        modules.append((name, path.relative_to(PROJECT_ROOT).as_posix()))
    return tuple(modules), tuple(problems)


@dataclass(frozen=True, slots=True)
class ExecutionIdentity:
    version: int
    semantic_versions: tuple[tuple[str, int], ...]
    sources: tuple[tuple[str, str], ...]  # (path, sha256) of every package .py file
    configuration: tuple[tuple[str, str], ...]  # (path, sha256 or "missing")
    loaded_modules: tuple[tuple[str, str], ...]  # (module, path)
    versions: tuple[tuple[str, str], ...]  # python, mujoco, robosuite, numpy (as R3)
    dependencies: tuple[tuple[str, str, str], ...]  # see _dependency_integrity
    runtime: tuple[tuple[str, str], ...]  # platform and thread settings: information only
    git_commit: str | None
    git_changes: tuple[str, ...]  # porcelain status lines for GIT_PATHS (untracked included)
    compatibility_id: str  # the R3 environment the action ran in
    status: str
    problems: tuple[str, ...]  # why the status is not "clean"
    implementation_id: str  # the comparison key (see _implementation_id)
    identity_id: str  # all of the above

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        _require(type(self.version) is int and self.version == IDENTITY_VERSION, "identity")
        _require(self.semantic_versions == SEMANTIC_VERSIONS, "unsupported semantic versions")
        for what in ("sources", "configuration", "loaded_modules", "versions", "runtime"):
            pairs = getattr(self, what)
            _require(
                type(pairs) is tuple
                and all(
                    type(p) is tuple and len(p) == 2 and all(type(v) is str for v in p)
                    for p in pairs
                ),
                f"identity {what} must be (str, str) pairs",
            )
        _require(
            type(self.dependencies) is tuple
            and all(
                type(d) is tuple and len(d) == 3 and all(type(v) is str for v in d)
                for d in self.dependencies
            ),
            "identity dependencies must be (str, str, str) triples",
        )
        _require(self.git_commit is None or type(self.git_commit) is str, "git_commit")
        _require(
            type(self.git_changes) is tuple and all(type(v) is str for v in self.git_changes),
            "git_changes must be strings",
        )
        _require(_is_digest(self.compatibility_id), "compatibility_id must be a digest")
        _require(
            type(self.problems) is tuple and all(type(v) is str for v in self.problems), "problems"
        )
        _require(self.status == _identity_status(self), f"identity status {self.status!r}")
        _require(
            self.implementation_id == _implementation_id(self), "implementation_id does not match"
        )
        _require(
            self.identity_id == _content_id("identity", _fields(self, "identity_id")),
            "identity_id does not match",
        )


def _implementation_id(fields) -> str:
    get = fields.get if isinstance(fields, Mapping) else lambda k: getattr(fields, k)
    return decision._digest(
        (
            "implementation",
            get("version"),
            get("semantic_versions"),
            get("sources"),
            get("configuration"),
            get("versions"),
            get("dependencies"),
        )
    )


def _identity_status(fields) -> str:
    get = fields.get if isinstance(fields, Mapping) else lambda k: getattr(fields, k)
    unverifiable = (
        get("git_commit") is None
        or any(not p.startswith("modified: ") for p in get("problems"))
        or any(status != "verified" for _, _, status in get("dependencies"))
    )
    if unverifiable:
        return "unverifiable"
    return "modified" if get("git_changes") else "clean"


def _new_identity(**fields) -> ExecutionIdentity:
    fields["status"] = _identity_status(fields)
    fields["implementation_id"] = _implementation_id(fields)
    return ExecutionIdentity(**fields, identity_id=_content_id("identity", fields))


def execution_identity(compatibility_id: str) -> ExecutionIdentity:
    """The identity of the implementation now (see ExecutionIdentity), for an execution in
    the R3 environment compatibility_id."""
    modules, problems = _loaded_modules()
    problems = list(problems)
    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain=v1", "--untracked-files=all", "--", *GIT_PATHS)
    if commit is None or status is None:
        problems.append("git is unavailable: the source revision is unknown")
        commit, changes = None, ()
    else:
        changes = tuple(status.splitlines())
        if changes:
            problems.append(f"modified: {len(changes)} uncommitted or untracked paths")
    dependencies = _dependency_integrity()
    problems += [f"{n} {v}: {s}" for n, v, s in dependencies if s != "verified"]
    runtime = decision._runtime() + tuple((v, os.environ.get(v, "")) for v in THREAD_VARIABLES)
    return _new_identity(
        version=IDENTITY_VERSION,
        semantic_versions=SEMANTIC_VERSIONS,
        sources=_source_manifest(),
        configuration=_configuration_manifest(),
        loaded_modules=modules,
        versions=decision._versions(),
        dependencies=dependencies,
        runtime=runtime,
        git_commit=commit,
        git_changes=changes,
        compatibility_id=compatibility_id,
        problems=tuple(problems),
    )


# --- the trace ------------------------------------------------------------------------------

# Sampling convention (robosuite's lite stepping, base.py:454-465: each env.step runs
# substeps_per_step times sim.step1, the controllers, sim.step2):
#
# control rows: row 0 is the restored decision state, read before any instrumentation is
#   installed; row k is read inside the traced env.step, right after control step k
#   returns. commands[k - 1] is the exact array passed to env.step for control step k, copied
#   on entry; an attempt that raises has a command and no row.
# substeps: one sample right after each real sim.step2, inside a control step.
#
# At either kind of sample qpos, qvel, time and the integration state are after the
# substep's integration, while xpos, site_xpos and the other derived arrays, the contact
# list and the constraint forces describe the configuration that substep started from (the
# convention StepMonitor documents). Nothing is forwarded to make them agree: mj_forward,
# mj_kinematics and mj_collision are never called on the live data, since the primitive
# itself reads those lagging arrays (OSCArm.eef_pos) and a forward would change its
# commands. The reads below are copies of existing arrays, mj_getState and mj_contactForce
# into private buffers.
#
# Exact encodings (little-endian, C order), so an independent reader can recompute them:
#   state_digest   = sha256(mj_getState(INTEGRATION) f8 || qacc f8)
#   contact_digest = sha256(ncon i8 || ids (ncon, 5) i8 || values (ncon, 35) f8
#                           || nefc i8 || efc_force[:nefc] f8)
#     with ids the CONTACT_ID_FIELDS and values the CONTACT_VALUE_FIELDS then the 6-vector
#     of mj_contactForce, as in R3's witness rows.
#   integration_digest = sha256(mj_getState(INTEGRATION) f8)
#   derived_digest     = sha256 over DERIVED_DATA then DYNAMICS_DATA arrays, f8
#   controller_digest  = sha256(R3 _encode of the R3 controller fields: ARM_STATE,
#                        GRIPPER_CONTROLLER_STATE, gripper.current_action, robot.torques,
#                        env.timestep, env.cur_time, env.done)
# Observations are the values env.observe() returned to the primitive, at the calls it made.
#
# Left out, with reasons: wall-clock times (nondeterministic); robosuite's observation dicts
# and its robot recent_* buffers (never read by the primitive or controllers; a difference
# that mattered would show in the commands or trajectory); the efc row-index scratch arrays
# and visual model fields (see R3).

INTEGRATION = mujoco.mjtState.mjSTATE_INTEGRATION
FULLPHYSICS = mujoco.mjtState.mjSTATE_FULLPHYSICS
DIGEST = 32
CONTROL_FIELDS = (
    ("time", "<f8"),
    ("timestep", "<i8"),
    ("qpos", "<f8"),
    ("qvel", "<f8"),
    ("ctrl", "<f8"),
    ("eef_pos", "<f8"),
    ("eef_rot", "<f8"),
    ("gripper_action", "<f8"),
    ("goal_pos", "<f8"),
    ("goal_ori", "<f8"),
    ("integration_digest", "|u1"),
    ("derived_digest", "|u1"),
    ("contact_digest", "|u1"),
    ("controller_digest", "|u1"),
)
SUBSTEP_FIELDS = (
    ("control", "<i8"),  # the control step (from 1) this substep ran in
    ("time", "<f8"),
    ("qpos", "<f8"),
    ("qvel", "<f8"),
    ("ctrl", "<f8"),
    ("ncon", "<i8"),
    ("nefc", "<i8"),
    ("state_digest", "|u1"),
    ("contact_digest", "|u1"),
)
# Every contact of every substep, in order (substep i owns ncon[i] rows): its geom pair and
# its distance and normal force, readable without the digest.
CONTACT_FIELDS = (("pairs", "<i8"), ("dist_force", "<f8"))
OBSERVATION_FIELDS = (("position", "<i8"), ("values", "<f8"))  # position: (control, substeps)
COUNTERS = (
    "attempted_steps",  # env.step calls entered
    "completed_steps",  # env.step calls that returned and were recorded
    "step1_calls",
    "step2_calls",
    "untracked_physics",  # step1/step2 outside env.step, or sim.step (the non-lite path)
    "forward_calls",  # sim.forward during the execution (the primitive makes none)
    "discontinuities",  # physics state changed between two recorded substeps
    "observe_calls",
    "mujoco_warnings",  # new MuJoCo warnings (instability, auto-reset)
)
_SCALAR = frozenset({"time", "timestep", "control", "ncon", "nefc"})
# The structure of the one supported profile (R3's _profile_problems): a fixed-base Panda
# with 7 arm and 2 finger joints (9 qpos, 9 qvel) and 9 actuators, commanded through
# OSC_POSE (6 pose deltas and 1 gripper command), whose gripper keeps a 2-vector command
# accumulator, and blocks on free joints (7 qpos, 6 qvel each). Every trace width follows
# from these and the block count, which the qpos width records; _Tracer checks the live
# model against them before recording, so a record cannot carry another structure.
ROBOT_QPOS = ROBOT_QVEL = ACTUATORS = 9
ARM_JOINTS = 7
ACTION_WIDTH = 7
GRIPPER_WIDTH = 2
BLOCK_QPOS, BLOCK_QVEL = 7, 6
OBJECT_OBSERVATION = 7  # position, yaw, size
ROBOT_OBSERVATION = 3 + 1 + 3 + 1 + 1 + ARM_JOINTS  # goal, radius, eef, yaw, width, joints


def _trace_widths(blocks: int) -> dict[str, dict[str, int | None]]:
    """The column count of every trace array (None: one value per row) for blocks blocks."""
    model = dict(
        qpos=ROBOT_QPOS + BLOCK_QPOS * blocks, qvel=ROBOT_QVEL + BLOCK_QVEL * blocks, ctrl=ACTUATORS
    )
    digests = dict.fromkeys(
        ("integration_digest", "derived_digest", "contact_digest", "controller_digest"), DIGEST
    )
    return {
        "commands": dict(commands=ACTION_WIDTH),
        "control": dict(
            time=None,
            timestep=None,
            **model,
            eef_pos=3,
            eef_rot=9,
            gripper_action=GRIPPER_WIDTH,
            goal_pos=3,
            goal_ori=9,
            **digests,
        ),
        "substeps": dict(
            control=None,
            time=None,
            **model,
            ncon=None,
            nefc=None,
            state_digest=DIGEST,
            contact_digest=DIGEST,
        ),
        "contacts": dict(pairs=2, dist_force=2),
        "observations": dict(position=2, values=OBJECT_OBSERVATION * blocks + ROBOT_OBSERVATION),
    }


_FORCE_COLUMN = 1 + 3 + 9 + 1 + 5 + 2 + 2 + 5 + 1  # first column of the contact force
_ACTUAL_DTYPES = {"<f8": np.dtype("<f8"), "<i8": np.dtype("<i8"), "|u1": np.dtype("|u1")}


def _frozen(data: bytes, dtype: str, width: int | None) -> np.ndarray:
    """A read-only array over immutable bytes."""
    array = np.frombuffer(data, dtype=_ACTUAL_DTYPES[dtype])
    if width is None:
        return array
    return array.reshape(0, 0) if width == 0 else array.reshape(-1, width)


def _le(array) -> bytes:
    return np.ascontiguousarray(array, dtype="<f8").tobytes()


def _f8(value) -> bytes:
    return struct.pack("<d", float(value))


def _i8(value) -> bytes:
    return struct.pack("<q", int(value))


@dataclass(frozen=True, slots=True, eq=False)
class ExecutionTrace:
    """A frozen trace: see the sampling convention above. Arrays are read-only views of
    bytes; control rows are 0..completed_steps, row 0 the restored decision state."""

    version: int
    substeps_per_step: int
    counters: tuple[tuple[str, int], ...]  # COUNTERS order
    commands: np.ndarray  # (attempted_steps, action_dim) f8
    control: tuple[tuple[str, np.ndarray], ...]  # CONTROL_FIELDS order
    substeps: tuple[tuple[str, np.ndarray], ...]  # SUBSTEP_FIELDS order
    contacts: tuple[tuple[str, np.ndarray], ...]  # CONTACT_FIELDS order
    observed_objects: tuple[str, ...]  # block names, in observation order
    observations: tuple[tuple[str, np.ndarray], ...]  # OBSERVATION_FIELDS order
    final_boundary_matches: bool  # the state after the result was built is row -1's
    errors: tuple[str, ...]  # trace collection errors
    trace_id: str

    def __post_init__(self) -> None:
        self.validate()

    def counter(self, name: str) -> int:
        return dict(self.counters)[name]

    def validate(self) -> None:
        _require(type(self.version) is int and self.version == TRACE_VERSION, "trace version")
        _require(
            type(self.substeps_per_step) is int and self.substeps_per_step >= 1,
            "substeps_per_step must be a positive int",
        )
        _require(
            type(self.counters) is tuple
            and tuple(n for n, _ in self.counters) == COUNTERS
            and all(type(v) is int and v >= 0 for _, v in self.counters),
            "trace counters",
        )
        groups = {
            "control": (self.control, CONTROL_FIELDS),
            "substeps": (self.substeps, SUBSTEP_FIELDS),
            "contacts": (self.contacts, CONTACT_FIELDS),
            "observations": (self.observations, OBSERVATION_FIELDS),
        }
        arrays = [("commands", self.commands, "<f8")]
        for what, (group, fields) in groups.items():
            _require(
                type(group) is tuple and tuple(n for n, _ in group) == tuple(n for n, _ in fields),
                f"trace {what} must hold {[n for n, _ in fields]} in order",
            )
            arrays += [
                (f"{what}.{n}", a, dtype) for (n, a), (_, dtype) in zip(group, fields, strict=True)
            ]
        for name, array, dtype in arrays:
            _require(type(array) is np.ndarray, f"trace {name} must be an array")
            _require(array.dtype == _ACTUAL_DTYPES[dtype], f"trace {name} must be {dtype}")
            _require(not array.flags.writeable, f"trace {name} must be read-only")
            short = name.split(".")[1] if "." in name else name
            _require(array.ndim == (1 if short in _SCALAR else 2), f"trace {name}: bad rank")
        rows = {what: {len(a) for _, a in group} for what, (group, _) in groups.items()}
        _require(all(len(r) == 1 for r in rows.values()), "trace fields of unequal length")
        attempted, completed = self.counter("attempted_steps"), self.counter("completed_steps")
        _require(len(self.commands) == attempted, "one command per attempted control step")
        _require(rows["control"] == {completed + 1}, "control rows must be 0..completed_steps")
        ncon = dict(self.substeps)["ncon"]
        _require(rows["contacts"] == {int(ncon.sum())}, "contact rows must total the ncon")
        # Whole shapes: the block count is what the restored state's qpos width records,
        # if it is one the supported structure allows; every width follows from it.
        extra = dict(self.control)["qpos"].shape[1] - ROBOT_QPOS
        _require(extra > 0 and extra % BLOCK_QPOS == 0, "qpos width is not the supported robot's")
        widths = _trace_widths(extra // BLOCK_QPOS)
        for name, array, _ in arrays:
            group, field = name.split(".") if "." in name else ("commands", name)
            width = widths[group][field]
            expected = (len(array),) if width is None else (len(array), width)
            _require(
                array.shape == expected, f"trace {name} has shape {array.shape}, not {expected}"
            )
        sub = dict(self.substeps)
        steps = sub["control"]
        _require(
            bool(np.all((steps >= 1) & (steps <= attempted))) and bool(np.all(np.diff(steps) >= 0)),
            "substeps must belong to attempted control steps, in order",
        )
        _require(
            bool(np.all(sub["ncon"] >= 0)) and bool(np.all(sub["nefc"] >= 0)), "negative counts"
        )
        _require(
            type(self.observed_objects) is tuple
            and all(type(n) is str for n in self.observed_objects),
            "observed_objects must be names",
        )
        blocks = extra // BLOCK_QPOS
        _require(
            len(self.observed_objects)
            == (blocks if len(dict(self.observations)["position"]) else 0),
            f"observed_objects must name the {blocks} blocks once anything was observed",
        )
        _require(type(self.final_boundary_matches) is bool, "final_boundary_matches")
        _require(type(self.errors) is tuple and all(type(e) is str for e in self.errors), "errors")
        _require(self.trace_id == _trace_id(self), "trace_id does not match the trace")

    def problems(self) -> list[str]:
        """Why this trace is not a complete execution trace (empty if it is)."""
        out = list(self.errors)
        count = dict(self.counters)
        attempted, completed = count["attempted_steps"], count["completed_steps"]
        per = self.substeps_per_step
        if attempted != completed:
            out.append(f"control step {completed + 1} was attempted and did not complete")
        if count["step1_calls"] != count["step2_calls"]:
            out.append(f"{count['step1_calls']} step1 calls but {count['step2_calls']} step2")
        sub = dict(self.substeps)
        if count["step2_calls"] != len(sub["control"]):
            out.append(f"{count['step2_calls']} substeps ran, {len(sub['control'])} recorded")
        if attempted == completed:
            expected = np.repeat(np.arange(1, completed + 1), per)
            if not np.array_equal(sub["control"], expected):
                out.append(f"control steps do not each own exactly {per} recorded substeps")
            else:
                # Nothing changes the contacts between a control step's last substep and its
                # endpoint, so their digests must agree.
                ends = dict(self.control)["contact_digest"][1:]
                last = sub["contact_digest"][per - 1 :: per]
                if not np.array_equal(ends, last):
                    out.append("an endpoint's contacts differ from its last substep's")
        for name in ("untracked_physics", "forward_calls", "discontinuities", "mujoco_warnings"):
            if count[name]:
                out.append(f"{name}: {count[name]}")
        if count["observe_calls"] != len(dict(self.observations)["position"]):
            out.append("an observation call was not recorded")
        if not self.final_boundary_matches:
            out.append(
                "the state changed after the last control step (evaluation is not read-only)"
            )
        return out


def _stream(digest, value) -> None:
    """Feed digest the bytes of decision._encode(value) without building them: the same
    digest as decision._digest, with arrays hashed in place."""
    if isinstance(value, np.ndarray):
        array = np.ascontiguousarray(value, dtype=value.dtype.newbyteorder("<"))
        digest.update(b"A" + decision._encode((array.dtype.str, list(array.shape))))
        digest.update(struct.pack("<Q", array.nbytes))
        digest.update(array.data if array.size else b"")
    elif isinstance(value, (list, tuple)):
        digest.update(b"L" + struct.pack("<Q", len(value)))
        for item in value:
            _stream(digest, item)
    else:
        digest.update(decision._encode(value))


def _trace_id(fields) -> str:
    get = fields.get if isinstance(fields, Mapping) else lambda k: getattr(fields, k)
    names = [f.name for f in dataclasses.fields(ExecutionTrace) if f.name != "trace_id"]
    digest = hashlib.sha256()
    _stream(digest, ("trace", [[n, get(n)] for n in names]))
    return digest.hexdigest()


def _new_trace(**fields) -> ExecutionTrace:
    return ExecutionTrace(**fields, trace_id=_trace_id(fields))


_UNSET = object()  # an instance attribute that was absent
_ENV_HOOKS = ("step", "observe")
_SIM_HOOKS = ("step1", "step2", "step", "forward")


def _hook_state(env) -> tuple:
    """The instance attributes the tracer may set, as they are now (_UNSET if absent)."""
    return tuple(vars(env).get(n, _UNSET) for n in _ENV_HOOKS) + tuple(
        vars(env.sim).get(n, _UNSET) for n in _SIM_HOOKS
    )


class _Tracer:
    """The passive collector: instance-attribute wrappers on env.step, env.observe and the
    MjSim's step1, step2, step and forward, installed after restoration and removed
    exactly (absent attributes deleted, present ones put back) in reverse order. Each
    wrapper calls the operation it wraps exactly once with the same arguments and returns
    its result unchanged; StepMonitor, installed later by pick_and_place, wraps these in
    turn and restores them on exit."""

    def __init__(self, env: TabletopEnv, substeps_per_step: int) -> None:
        self.env, self.sim = env, env.sim
        self.model, self.data = env.sim.model._model, env.sim.data._data
        robot = env.robots[0]
        self.robot = robot
        self.arm = robot.part_controllers[decision._ARM]
        self.gripper_controller = robot.part_controllers[decision._GRIPPER]
        self.gripper = robot.gripper[decision._ARM]
        self.site = robot.eef_site_id[decision._ARM]
        self.action_dim = env.action_dim
        self.per = substeps_per_step
        m = self.model
        self._state = np.empty(mujoco.mj_stateSize(m, INTEGRATION))
        self._physics = np.empty(mujoco.mj_stateSize(m, FULLPHYSICS))
        self._force = np.zeros(6)
        widths = _trace_widths(len(env.blocks))
        found = dict(
            qpos=m.nq,
            qvel=m.nv,
            ctrl=m.nu,
            commands=self.action_dim,
            gripper_action=len(self.gripper.current_action),
            joints=len(robot._ref_joint_pos_indexes),
            blocks=[
                (
                    int(m.joint(env.blocks[spec.name].joints[0]).qposadr[0]),
                    int(m.joint(env.blocks[spec.name].joints[0]).dofadr[0]),
                )
                for spec in env.config.blocks
            ],
        )
        expected = dict(
            qpos=widths["control"]["qpos"],
            qvel=widths["control"]["qvel"],
            ctrl=ACTUATORS,
            commands=ACTION_WIDTH,
            gripper_action=GRIPPER_WIDTH,
            joints=ARM_JOINTS,
            blocks=[  # config order, after the robot (what _check_structure relies on)
                (ROBOT_QPOS + BLOCK_QPOS * i, ROBOT_QVEL + BLOCK_QVEL * i)
                for i in range(len(env.config.blocks))
            ],
        )
        if found != expected:
            raise decision.IncompatibleEnvironment(
                ["structure"], f"unsupported model structure {found}, expected {expected}"
            )
        self.observation_width = widths["observations"]["values"]
        self.widths = {k: v for k, v in widths.items() if k != "commands"}
        # One growing buffer per field (no per-sample objects); counts kept beside them.
        self.rows = {group: {n: bytearray() for n in names} for group, names in self.widths.items()}
        self._last_control: dict[str, bytes] | None = None
        self._substeps_recorded = 0
        self.commands: list[bytes] = []
        self.counters = dict.fromkeys(COUNTERS, 0)
        self.observed_objects: tuple[str, ...] | None = None
        self.errors: list[str] = []
        self._in_control = False
        self._last_physics: bytes | None = None
        self._saved: list[tuple[object, str, object]] = []
        self._warnings = self._warning_total()

    # --- reads (no writes to the simulation, no forwarding) ----------------------------------

    def _warning_total(self) -> int:
        return int(sum(w.number for w in self.data.warning))

    def _physics_bytes(self) -> bytes:
        mujoco.mj_getState(self.model, self.data, self._physics, FULLPHYSICS)
        return self._physics.tobytes()

    def _contact_rows(self) -> tuple[np.ndarray, np.ndarray]:
        model, data = self.model, self.data
        n = data.ncon
        if n == 0:
            return np.zeros((0, len(CONTACT_ID_FIELDS)), "<i8"), np.zeros(
                (0, CONTACT_VALUE_WIDTH), "<f8"
            )
        contact = data.contact
        ids = np.stack([np.asarray(getattr(contact, f)) for f in CONTACT_ID_FIELDS], axis=1)
        forces = np.empty((n, 6))
        for i in range(n):
            mujoco.mj_contactForce(model, data, i, self._force)
            forces[i] = self._force
        values = [
            np.asarray(getattr(contact, f), dtype=float).reshape(n, -1)
            for f in CONTACT_VALUE_FIELDS
        ]
        values = np.concatenate([*values, forces], axis=1)
        if values.shape[1] != CONTACT_VALUE_WIDTH:
            raise RuntimeError(f"contact rows have {values.shape[1]} values")
        return np.ascontiguousarray(ids, "<i8"), np.ascontiguousarray(values, "<f8")

    def _contact_digest(self, ids: np.ndarray, values: np.ndarray) -> bytes:
        data = self.data
        digest = hashlib.sha256(_i8(len(ids)))
        digest.update(ids.tobytes())
        digest.update(values.tobytes())
        digest.update(_i8(data.nefc))
        digest.update(_le(data.efc_force[: data.nefc]))
        return digest.digest()

    def _controller_values(self) -> list:
        value = decision._state_value
        out = [[f"arm.{n}", value(getattr(self.arm, n))] for n in ARM_STATE]
        out += [
            [f"gripper_controller.{n}", value(getattr(self.gripper_controller, n))]
            for n in GRIPPER_CONTROLLER_STATE
        ]
        out += [
            ["gripper.current_action", value(self.gripper.current_action)],
            ["robot.torques", value(self.robot.torques)],
        ]
        out += [[f"env.{n}", value(getattr(self.env, n))] for n in ("timestep", "cur_time", "done")]
        return out

    def summary(self) -> dict[str, bytes]:
        """A control row of the current state."""
        env, model, data = self.env, self.model, self.data
        goal_pos, goal_ori = self.arm.goal_pos, self.arm.goal_ori
        if goal_pos is None or goal_ori is None:
            raise RuntimeError("the arm controller has no goal: the env was never stepped")
        mujoco.mj_getState(model, data, self._state, INTEGRATION)
        derived = hashlib.sha256()
        for name in DERIVED_DATA + DYNAMICS_DATA:
            derived.update(_le(getattr(data, name)))
        ids, values = self._contact_rows()
        controller = decision._encode(self._controller_values())
        return dict(
            time=_f8(data.time),
            timestep=_i8(env.timestep),
            qpos=_le(data.qpos),
            qvel=_le(data.qvel),
            ctrl=_le(data.ctrl),
            eef_pos=_le(data.site_xpos[self.site]),
            eef_rot=_le(data.site_xmat[self.site]),
            gripper_action=_le(self.gripper.current_action),
            goal_pos=_le(goal_pos),
            goal_ori=_le(goal_ori),
            integration_digest=hashlib.sha256(_le(self._state)).digest(),
            derived_digest=derived.digest(),
            contact_digest=self._contact_digest(ids, values),
            controller_digest=hashlib.sha256(controller).digest(),
        )

    def _append(self, group: str, row: dict[str, bytes]) -> None:
        rows = self.rows[group]
        if row.keys() != rows.keys():
            raise RuntimeError(f"{group} sample fields {sorted(row)} are incomplete")
        for name, value in row.items():
            rows[name] += value
        if group == "control":
            self._last_control = row
        elif group == "substeps":
            self._substeps_recorded += 1

    def boundary(self) -> None:
        """Record row 0, the restored state; before install."""
        self._append("control", self.summary())
        self._last_physics = self._physics_bytes()

    def _record_control(self) -> None:
        self._append("control", self.summary())

    def _record_substep(self) -> None:
        data = self.data
        mujoco.mj_getState(self.model, data, self._state, INTEGRATION)
        ids, values = self._contact_rows()
        row = dict(
            control=_i8(self.counters["attempted_steps"]),
            time=_f8(data.time),
            qpos=_le(data.qpos),
            qvel=_le(data.qvel),
            ctrl=_le(data.ctrl),
            ncon=_i8(len(ids)),
            nefc=_i8(data.nefc),
            state_digest=hashlib.sha256(_le(self._state) + _le(data.qacc)).digest(),
            contact_digest=self._contact_digest(ids, values),
        )
        contacts = dict(
            pairs=np.ascontiguousarray(ids[:, :2]).tobytes(),
            dist_force=np.ascontiguousarray(values[:, [0, _FORCE_COLUMN]]).tobytes(),
        )
        physics = self._physics_bytes()
        self._append("substeps", row)
        self._append("contacts", contacts)
        self._last_physics = physics

    def _record_observation(self, obs) -> None:
        names = tuple(o.name for o in obs.objects)
        if self.observed_objects is None:
            self.observed_objects = names
        elif names != self.observed_objects:
            raise RuntimeError(f"observed objects changed from {self.observed_objects} to {names}")
        values = [np.concatenate([o.position, [o.yaw], o.size]) for o in obs.objects]
        values.append(
            np.concatenate(
                [
                    obs.goal_position,
                    [obs.goal_radius],
                    obs.eef_position,
                    [obs.eef_yaw, obs.gripper_width],
                    obs.joint_positions,
                ]
            )
        )
        packed = _le(np.concatenate(values))
        if len(packed) != 8 * self.observation_width:
            raise RuntimeError(
                f"observation has {len(packed) // 8} values, not {self.observation_width}"
            )
        position = _i8(self.counters["completed_steps"]) + _i8(self._substeps_recorded)
        self._append("observations", dict(position=position, values=packed))

    def _fail(self, what: str, error: BaseException) -> None:
        self.errors.append(f"{what}: {type(error).__name__}: {error}")

    # --- the wrappers ------------------------------------------------------------------------

    def _wrap_step(self, inner):
        def traced_step(action):
            command = np.array(action, copy=True)
            self.commands.append(_le(command) if command.dtype == np.float64 else b"")
            self.counters["attempted_steps"] += 1
            if command.dtype != np.float64 or command.shape != (self.action_dim,):
                self.errors.append(f"malformed command {command.dtype} {command.shape}")
            self._in_control = True
            try:
                out = inner(action)
            finally:
                self._in_control = False
            try:
                self._record_control()
            except BaseException as error:
                self._fail(f"recording control step {self.counters['attempted_steps']}", error)
                raise
            self.counters["completed_steps"] += 1
            return out

        return traced_step

    def _wrap_observe(self, inner):
        def traced_observe(*args, **kwargs):
            self.counters["observe_calls"] += 1
            obs = inner(*args, **kwargs)
            try:
                self._record_observation(obs)
            except BaseException as error:
                self._fail(f"recording observation {self.counters['observe_calls']}", error)
                raise
            return obs

        return traced_observe

    def _wrap_step1(self, inner):
        def traced_step1(*args, **kwargs):
            self.counters["step1_calls"] += 1
            if not self._in_control:
                self.counters["untracked_physics"] += 1
            if self._last_physics is not None and self._physics_bytes() != self._last_physics:
                self.counters["discontinuities"] += 1
            return inner(*args, **kwargs)

        return traced_step1

    def _wrap_step2(self, inner):
        def traced_step2(*args, **kwargs):
            self.counters["step2_calls"] += 1
            if not self._in_control:
                self.counters["untracked_physics"] += 1
            out = inner(*args, **kwargs)
            try:
                self._record_substep()
            except BaseException as error:
                self._fail(f"recording substep {self.counters['step2_calls']}", error)
                raise
            return out

        return traced_step2

    def _wrap_sim_step(self, inner):
        def traced_sim_step(*args, **kwargs):
            self.counters["untracked_physics"] += 1  # the non-lite path is not supported
            return inner(*args, **kwargs)

        return traced_sim_step

    def _wrap_forward(self, inner):
        def traced_forward(*args, **kwargs):
            self.counters["forward_calls"] += 1
            return inner(*args, **kwargs)

        return traced_forward

    def install(self) -> None:
        plan = [
            (self.sim, "step2", self._wrap_step2),
            (self.sim, "step1", self._wrap_step1),
            (self.sim, "step", self._wrap_sim_step),
            (self.sim, "forward", self._wrap_forward),
            (self.env, "observe", self._wrap_observe),
            (self.env, "step", self._wrap_step),
        ]
        try:
            for obj, name, wrap in plan:
                prior = vars(obj).get(name, _UNSET)
                inner = getattr(obj, name)
                self._saved.append((obj, name, prior))
                setattr(obj, name, wrap(inner))
        except BaseException:
            self.uninstall()
            raise

    def uninstall(self) -> None:
        while self._saved:
            obj, name, prior = self._saved.pop()
            if prior is _UNSET:
                vars(obj).pop(name, None)
            else:
                setattr(obj, name, prior)

    def freeze(self, final: dict[str, bytes] | None) -> ExecutionTrace:
        """The trace collected so far; final is a summary taken after the execution (None
        if it could not be taken), compared with the last control row."""
        last = self._last_control
        self.counters["mujoco_warnings"] = max(0, self._warning_total() - self._warnings)
        groups = {}
        layouts = dict(
            control=CONTROL_FIELDS,
            substeps=SUBSTEP_FIELDS,
            contacts=CONTACT_FIELDS,
            observations=OBSERVATION_FIELDS,
        )
        for group, widths in self.widths.items():
            dtypes = dict(layouts[group])
            out = []
            for name, width in widths.items():
                data = bytes(self.rows[group][name])
                out.append((name, _frozen(data, dtypes[name], width)))
            groups[group] = tuple(out)
        commands = b"".join(c for c in self.commands if len(c) == 8 * self.action_dim)
        errors = list(self.errors)
        if len(commands) != 8 * self.action_dim * len(self.commands):
            errors.append("a command could not be recorded")
            commands = b"\0" * (8 * self.action_dim * len(self.commands))
        return _new_trace(
            version=TRACE_VERSION,
            substeps_per_step=self.per,
            counters=tuple((n, self.counters[n]) for n in COUNTERS),
            commands=_frozen(commands, "<f8", self.action_dim),
            control=groups["control"],
            substeps=groups["substeps"],
            contacts=groups["contacts"],
            observed_objects=self.observed_objects or (),
            observations=groups["observations"],
            final_boundary_matches=final is not None and final == last,
            errors=tuple(errors),
        )


# --- the deterministic result -----------------------------------------------------------------

# PickPlaceResult, whole, except its wall-clock fields: every leaf (dataclass fields
# recursively, sequences and mappings with their lengths and keys) as (path, R3 _encode
# bytes), in order, so a difference is reported by path. The fields people read are kept
# beside it, typed, and checked against the leaves and against each other.
EXCLUDED_RESULT_FIELDS = frozenset({"wall_time"})  # PickPlaceResult's and GraspResult's
GRASP_TIMEOUT_PHASES = ("pregrasp", "descend")  # timeouts that end in a withdraw


def _result_leaves(value, path: str = "result"):
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        yield (f"{path}#type", decision._encode(type(value).__name__))
        for f in dataclasses.fields(value):
            if f.name not in EXCLUDED_RESULT_FIELDS:
                yield from _result_leaves(getattr(value, f.name), f"{path}.{f.name}")
    elif isinstance(value, Mapping):
        yield (f"{path}#keys", decision._encode([repr(k) for k in value]))
        for key, item in value.items():
            yield from _result_leaves(item, f"{path}[{key!r}]")
    elif isinstance(value, (list, tuple)):
        yield (f"{path}#len", decision._encode(len(value)))
        for i, item in enumerate(value):
            yield from _result_leaves(item, f"{path}[{i}]")
    else:
        yield (path, decision._encode(value))  # TypeError for anything unexpected


@dataclass(frozen=True, slots=True)
class ReplayOutcome:
    version: int
    y: int  # label.y
    success: bool  # the legacy target-placement success
    failure_stage: str
    failure_reason: str
    flags: tuple[tuple[str, tuple[str, ...]], ...]  # label.flags, FLAGS order
    abort: str  # evidence.abort: the first cause of skipping the remaining movements, or ""
    gripper_empty: bool
    released: bool
    dropped: bool
    drop_phase: str
    phases: tuple[tuple[str, bool, int, float, float], ...]  # name, reached, steps, errors
    withdraw: tuple[bool, int] | None  # (reached, steps) of the withdraw phase, if any
    holding: str
    scene_problems: tuple[str, ...]
    readiness_problems: tuple[str, ...]
    settle_gripper: float
    control_steps: int
    sim_time: float
    grasp_yaw: float  # the gripper yaw the grasp commanded (GraspResult.target_yaw)
    # The gripper yaw resolved from the observation before any perturbation
    # (GraspResult.nominal_target_yaw); grasp_yaw when there is none.
    nominal_grasp_yaw: float
    resolved_place_at: tuple[float, float] | None  # the destination the carry aimed at
    result: tuple[tuple[str, bytes], ...]  # every deterministic leaf of the PickPlaceResult
    outcome_id: str

    def __post_init__(self) -> None:
        self.validate()

    @property
    def status(self) -> str:
        return "success" if self.y == 1 else ("abort" if self.abort else "failure")

    def validate(self) -> None:
        _require(type(self.version) is int and self.version == OUTCOME_VERSION, "outcome version")
        _require(type(self.y) is int and self.y in (0, 1), "y must be 0 or 1")
        for name in ("success", "gripper_empty", "released", "dropped"):
            _require(type(getattr(self, name)) is bool, f"{name} must be a bool")
        for name in ("failure_stage", "failure_reason", "abort", "drop_phase", "holding"):
            _require(type(getattr(self, name)) is str, f"{name} must be a str")
        _require(self.failure_stage in ("", *STAGES), f"failure_stage {self.failure_stage!r}")
        _require((self.y == 1) == (self.failure_stage == ""), "y and failure_stage disagree")
        _require(
            type(self.flags) is tuple
            and all(
                type(f) is tuple
                and len(f) == 2
                and type(f[0]) is str
                and type(f[1]) is tuple
                and all(type(v) is str for v in f[1])
                for f in self.flags
            ),
            "flags must be (name, (str, ...)) pairs",
        )
        names = [n for n, _ in self.flags]
        _require(
            names == [n for n in FLAGS if n in names] and len(set(names)) == len(names),
            "flags must be known, unique and in FLAGS order",
        )
        _require(
            type(self.phases) is tuple
            and all(
                type(p) is tuple
                and len(p) == 5
                and type(p[0]) is str
                and type(p[1]) is bool
                and type(p[2]) is int
                and p[2] >= 0
                and type(p[3]) is float
                and type(p[4]) is float
                for p in self.phases
            ),
            "phases must be (name, reached, steps, pos_error, ori_error)",
        )
        _require(bool(self.phases) and self.phases[-1][0] == "settle", "the last phase is settle")
        _require(type(self.control_steps) is int, "control_steps must be an int")
        _require(
            self.control_steps == sum(p[2] for p in self.phases),
            "control_steps must total the phase steps",
        )
        # Termination evidence, as pick_and_place decides it: the first phase that timed
        # out names the abort; with every phase reached, the abort is the empty grip or none.
        unreached = [p[0] for p in self.phases if not p[1]]
        if unreached:
            _require(self.abort == f"timeout in {unreached[0]}", "abort must name the timeout")
        else:
            expected = "grasp failed: the gripper closed on nothing" if self.gripper_empty else ""
            _require(self.abort == expected, "abort disagrees with the phases and grip")
        _require(not self.abort or self.y == 0, "an aborted attempt cannot have y = 1")
        names = [p[0] for p in self.phases]
        needs_withdraw = bool(unreached) and unreached[0] in GRASP_TIMEOUT_PHASES
        if needs_withdraw:
            at = names.index(unreached[0]) + 1
            _require(
                at < len(names) and names[at] == "withdraw",
                "a pregrasp or descend timeout must be followed by its withdraw",
            )
            _require(
                self.withdraw == (self.phases[at][1], self.phases[at][2]),
                "withdraw must be the withdraw phase's (reached, steps)",
            )
        else:
            _require("withdraw" not in names and self.withdraw is None, "unexpected withdraw")
        for name in ("scene_problems", "readiness_problems"):
            value = getattr(self, name)
            _require(type(value) is tuple and all(type(v) is str for v in value), name)
        for name in ("settle_gripper", "sim_time", "grasp_yaw", "nominal_grasp_yaw"):
            _require(type(getattr(self, name)) is float, f"{name} must be a float")
        _require(math.isfinite(self.nominal_grasp_yaw), "nominal_grasp_yaw must be finite")
        xy = self.resolved_place_at
        _require(
            xy is None
            or (type(xy) is tuple and len(xy) == 2 and all(type(v) is float for v in xy)),
            "resolved_place_at must be None or two floats",
        )
        _require(
            type(self.result) is tuple
            and all(
                type(r) is tuple and len(r) == 2 and type(r[0]) is str and type(r[1]) is bytes
                for r in self.result
            ),
            "result must be (path, bytes) leaves",
        )
        leaves = dict(self.result)
        _require(len(leaves) == len(self.result), "result paths must be unique")
        # Every summary field is the canonical result's, exactly (signed zeros included).
        for path, value in _summary_leaves(self):
            _require(leaves.get(path) == decision._encode(value), f"{path} disagrees with result")
        _require(
            self.outcome_id == _content_id("outcome", _fields(self, "outcome_id")),
            "outcome_id does not match the outcome",
        )


def _sequence_leaves(path: str, values) -> list[tuple[str, object]]:
    return [(f"{path}#len", len(values))] + [(f"{path}[{i}]", v) for i, v in enumerate(values)]


def _summary_leaves(outcome: ReplayOutcome) -> list[tuple[str, object]]:
    """(result leaf path, value) for every ReplayOutcome field the result also holds; the
    withdraw is checked against the phases, and resolved_place_at against the trace."""
    o = outcome
    out = [
        ("result.label.y", o.y),
        ("result.success", o.success),
        ("result.label.failure_stage", o.failure_stage),
        ("result.failure_reason", o.failure_reason),
        ("result.evidence.abort", o.abort),
        ("result.evidence.gripper_empty", o.gripper_empty),
        ("result.released", o.released),
        ("result.dropped", o.dropped),
        ("result.evidence.drop_phase", o.drop_phase),
        ("result.holding", o.holding),
        ("result.settle_gripper", o.settle_gripper),
        ("result.control_steps", o.control_steps),
        ("result.sim_time", o.sim_time),
        ("result.grasp.target_yaw", o.grasp_yaw),
        ("result.grasp.nominal_target_yaw", o.nominal_grasp_yaw),
        ("result.label.flags#keys", [repr(name) for name, _ in o.flags]),
    ]
    for name, values in o.flags:
        out += _sequence_leaves(f"result.label.flags[{name!r}]", values)
    out += _sequence_leaves("result.scene_problems", o.scene_problems)
    out += _sequence_leaves("result.readiness_problems", o.readiness_problems)
    out.append(("result.phases#len", len(o.phases)))
    for i, phase in enumerate(o.phases):
        fields = ("name", "reached", "steps", "pos_error", "ori_error")
        out += [(f"result.phases[{i}].{f}", v) for f, v in zip(fields, phase, strict=True)]
    return out


def _resolved_destination(phases, trace: ExecutionTrace, action: ReplayAction):
    """Where the carry aimed: None if it never ran, else place_at or the goal centre of
    the post-grasp observation the primitive planned the carry from."""
    if not any(p[0] == "carry" for p in phases):
        return None
    if action.placement_mode == "explicit_xy":
        return action.place_at
    observations = dict(trace.observations)["values"]
    if len(observations) < 2:
        raise RuntimeError("the post-grasp observation was not recorded")
    goal = observations[1][OBJECT_OBSERVATION * len(trace.observed_objects) :][:2]
    return (float(goal[0]), float(goal[1]))


def _expected_grasp_yaws(
    action: ReplayAction, trace: ExecutionTrace, perturbation: ExecutionPerturbation | None
) -> tuple[float, float]:
    """(nominal, commanded) gripper yaw of the grasp, as primitives.top_grasp resolves them
    from the observation it planned from (tabletop.grasp_block_from_above: the first one
    recorded), the action and the perturbation, with the same arithmetic."""
    observations = dict(trace.observations)["values"]
    if len(observations) < 1:
        raise RuntimeError("the grasp's observation was not recorded")
    names, first = trace.observed_objects, observations[0]
    at = OBJECT_OBSERVATION * names.index(action.target)
    yaw, size = float(first[at + 3]), first[at + 4 : at + 7]
    eef_yaw = float(first[OBJECT_OBSERVATION * len(names) + 7])  # after goal 3, radius, eef 3
    if action.grasp_mode == "explicit_heading":
        nominal = execution_heading(action.closing_heading, yaw, eef_yaw)
    else:
        nominal = aligned_grasp_yaw(yaw, eef_yaw, cross_section_symmetry(size))
    if perturbation is None or perturbation.dyaw == 0.0:
        return nominal, nominal
    return nominal, nominal + perturbation.dyaw


def _new_outcome(**fields) -> ReplayOutcome:
    return ReplayOutcome(**fields, outcome_id=_content_id("outcome", fields))


def _outcome_record(
    result: PickPlaceResult, trace: ExecutionTrace, action: ReplayAction
) -> ReplayOutcome:
    if type(result) is not PickPlaceResult:
        raise TypeError(f"pick_and_place returned a {type(result).__name__}")
    phases = tuple(
        (p.name, bool(p.reached), int(p.steps), float(p.pos_error), float(p.ori_error))
        for p in result.phases
    )
    withdraw = next(((p[1], p[2]) for p in phases if p[0] == "withdraw"), None)
    resolved = _resolved_destination(phases, trace, action)
    evidence = result.evidence
    return _new_outcome(
        version=OUTCOME_VERSION,
        y=int(result.label.y),
        success=bool(result.success),
        failure_stage=result.label.failure_stage,
        failure_reason=result.failure_reason,
        flags=tuple((k, tuple(v)) for k, v in result.label.flags.items()),
        abort=evidence.abort,
        gripper_empty=bool(evidence.gripper_empty),
        released=bool(result.released),
        dropped=bool(result.dropped),
        drop_phase=evidence.drop_phase,
        phases=phases,
        withdraw=withdraw,
        holding=result.holding,
        scene_problems=tuple(result.scene_problems),
        readiness_problems=tuple(result.readiness_problems),
        settle_gripper=float(result.settle_gripper),
        control_steps=int(result.control_steps),
        sim_time=float(result.sim_time),
        grasp_yaw=float(result.grasp.target_yaw),
        nominal_grasp_yaw=float(result.grasp.nominal_target_yaw),
        resolved_place_at=resolved,
        result=tuple(_result_leaves(result)),
    )


# --- the replay record ----------------------------------------------------------------------


@dataclass(frozen=True, slots=True, eq=False)
class ReplayRecord:
    """One execution of action from snapshot's decision state. status: "success" (y = 1),
    "failure" (y = 0, no abort), "abort" (y = 0 after an abort: a movement timeout or an
    empty grip) or "incomplete" (no outcome; error says why). metadata holds wall-clock
    seconds, for information only: neither an id nor a comparison reads it.

    snapshot is the decision's canonical R3 encoding (encode_snapshot). Validation decodes it
    with R3's decoder (every R3 check and id recomputed), requires its ids and target to be
    the record's, and binds the trace to it (_check_structure): the blocks the decision
    names, in their order, fix every model-dependent trace width and the observed objects,
    and row 0's block columns must be the decision's recorded block poses and velocities,
    bit for bit. So a record cannot keep a decision's ids while presenting a trace of other
    objects or another starting state. What this does not do: authenticate a record whose
    snapshot, trace and ids were all replaced together and rehashed; that needs a trusted
    reference outside the record (the snapshot the experiment itself recorded).

    perturbation is the Option C perturbation the execution applied, or None (none at all;
    the zero perturbation is a different, recorded choice with the same behaviour). It is
    bound by its id into record_id, on incomplete records too, and a complete record's
    grasp yaws must be the ones the action, the first recorded observation and the
    perturbation give (nominal_grasp_yaw and grasp_yaw, bit for bit)."""

    version: int
    status: str
    snapshot_id: str
    state_id: str  # the verified starting state (R3 witness)
    compatibility_id: str
    snapshot: bytes  # encode_snapshot of the decision (R3's canonical JSON)
    action: ReplayAction
    evaluation: ReplayEvaluation
    perturbation: ExecutionPerturbation | None
    identity: ExecutionIdentity
    trace: ExecutionTrace
    outcome: ReplayOutcome | None
    final_state_id: str | None  # R3 witness of the state after execution
    error: str
    metadata: tuple[tuple[str, float], ...]
    record_id: str

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        _require(type(self.version) is int and self.version == RECORD_VERSION, "record version")
        _require(self.status in STATUSES, f"status must be one of {STATUSES}")
        for name in ("snapshot_id", "state_id", "compatibility_id"):
            _require(_is_digest(getattr(self, name)), f"{name} must be a digest")
        for name, cls in (
            ("action", ReplayAction),
            ("evaluation", ReplayEvaluation),
            ("identity", ExecutionIdentity),
            ("trace", ExecutionTrace),
        ):
            _require(type(getattr(self, name)) is cls, f"{name} must be a {cls.__name__}")
            getattr(self, name).validate()
        _require(
            self.perturbation is None or type(self.perturbation) is ExecutionPerturbation,
            "perturbation must be None or an ExecutionPerturbation",
        )
        if self.perturbation is not None:
            try:
                self.perturbation.validate()
            except ValueError as error:
                raise ReplayError(f"invalid perturbation: {error}") from error
        _require(
            self.identity.compatibility_id == self.compatibility_id,
            "the identity is for another environment",
        )
        _require(type(self.snapshot) is bytes, "snapshot must be the encoded R3 snapshot")
        try:
            snapshot = decision.decode_snapshot(self.snapshot)
        except decision.SnapshotError as error:
            raise ReplayError(f"the embedded snapshot is invalid: {error}") from error
        _require(
            decision.encode_snapshot(snapshot) == self.snapshot,
            "the embedded snapshot is not in its canonical encoding",
        )
        _require(
            (snapshot.snapshot_id, snapshot.state_id, snapshot.compatibility_id)
            == (self.snapshot_id, self.state_id, self.compatibility_id),
            "the embedded snapshot is not the decision the record names",
        )
        _require(
            snapshot.target == self.action.target, "the action is not for the decision's target"
        )
        _check_structure(self.trace, snapshot)
        _require(type(self.error) is str, "error must be a str")
        _require(
            type(self.metadata) is tuple
            and all(
                type(m) is tuple and len(m) == 2 and type(m[0]) is str and type(m[1]) is float
                for m in self.metadata
            ),
            "metadata must be (str, float) pairs",
        )
        if self.status == "incomplete":
            _require(self.outcome is None and self.error != "", "an incomplete record has an error")
            _require(self.final_state_id is None or _is_digest(self.final_state_id), "final")
        else:
            _require(type(self.outcome) is ReplayOutcome, "a complete record has an outcome")
            self.outcome.validate()
            _require(self.status == self.outcome.status, "status disagrees with the outcome")
            _require(self.error == "", "a complete record has no error")
            _require(_is_digest(self.final_state_id), "a complete record has a final state")
            problems = self.trace.problems()
            _require(not problems, f"a complete record has a complete trace: {problems}")
            _require(
                self.trace.counter("completed_steps") == self.outcome.control_steps,
                "the trace and the result disagree on the control steps",
            )
            try:
                destination = _resolved_destination(self.outcome.phases, self.trace, self.action)
            except RuntimeError as error:
                raise ReplayError(str(error)) from error
            _require(
                decision._encode(destination) == decision._encode(self.outcome.resolved_place_at),
                "resolved_place_at disagrees with the action and the observations",
            )
            try:
                nominal, commanded = _expected_grasp_yaws(
                    self.action, self.trace, self.perturbation
                )
            except (RuntimeError, ValueError) as error:
                raise ReplayError(str(error)) from error
            _require(
                decision._encode(self.outcome.nominal_grasp_yaw) == decision._encode(nominal),
                "nominal_grasp_yaw is not the action's grasp on the recorded observation",
            )
            _require(
                decision._encode(self.outcome.grasp_yaw) == decision._encode(commanded),
                "grasp_yaw is not the nominal grasp yaw with the perturbation's dyaw",
            )
            row0 = dict(self.trace.control)
            _require(len(row0["time"]) >= 1, "the trace has no starting boundary")
        _require(self.record_id == _record_id(_fields(self, "record_id")), "record_id mismatch")


def _check_structure(trace: ExecutionTrace, snapshot: DecisionSnapshot) -> None:
    """Bind a (self-consistent) trace to its validated decision: the decision's blocks, by
    name and in config order, fix the qpos width (and through ExecutionTrace.validate every
    other width) and are the objects observed; row 0's block columns (block i at qpos
    ROBOT_QPOS + 7 i and qvel ROBOT_QVEL + 6 i, as _Tracer checks on the live model) are the
    decision's boundary poses and velocities, exactly."""
    names = tuple(name for name, _ in snapshot.constructor_poses)
    _require(
        tuple(n for n, _ in snapshot.boundary_object_poses) == names
        and tuple(n for n, _ in snapshot.boundary_object_velocities) == names,
        "the decision's block records disagree",
    )
    control = dict(trace.control)
    qpos, qvel = control["qpos"], control["qvel"]
    expected = ROBOT_QPOS + BLOCK_QPOS * len(names)
    _require(
        qpos.shape[1] == expected,
        f"the trace has {qpos.shape[1]} qpos columns; the blocks {names} give {expected}",
    )
    _require(
        trace.observed_objects in ((), names),
        f"observed objects {trace.observed_objects} are not the decision's blocks {names}",
    )
    for i, ((name, pose), (_, velocity)) in enumerate(
        zip(snapshot.boundary_object_poses, snapshot.boundary_object_velocities, strict=True)
    ):
        q = qpos[0, ROBOT_QPOS + BLOCK_QPOS * i : ROBOT_QPOS + BLOCK_QPOS * (i + 1)]
        v = qvel[0, ROBOT_QVEL + BLOCK_QVEL * i : ROBOT_QVEL + BLOCK_QVEL * (i + 1)]
        _require(
            q.tobytes() == np.array(pose, "<f8").tobytes()
            and v.tobytes() == np.array(velocity, "<f8").tobytes(),
            f"row 0 of the trace is not the decision's state of {name}",
        )


def _record_id(fields: Mapping) -> str:
    outcome = fields["outcome"]
    return decision._digest(
        (
            "replay",
            fields["version"],
            fields["status"],
            fields["snapshot_id"],
            fields["state_id"],
            fields["compatibility_id"],
            hashlib.sha256(fields["snapshot"]).hexdigest(),
            fields["action"].action_id,
            fields["evaluation"].evaluation_id,
            None if fields["perturbation"] is None else fields["perturbation"].perturbation_id,
            fields["identity"].identity_id,
            fields["trace"].trace_id,
            None if outcome is None else outcome.outcome_id,
            fields["final_state_id"],
            fields["error"],
        )
    )


def _new_record(**fields) -> ReplayRecord:
    fields.pop("record_id", None)
    return ReplayRecord(**fields, record_id=_record_id(fields))


# --- execution --------------------------------------------------------------------------------


def substeps_per_step(env: TabletopEnv) -> int:
    """Physics substeps per control step, computed as robosuite's step loop computes it
    (environments/base.py:454); 25 in the supported profile (20 Hz control, 2 ms)."""
    value = int(env.control_timestep / env.model_timestep)
    if value < 1 or env.lite_physics is not True:
        raise decision.IncompatibleEnvironment(["stepping"], f"unsupported stepping: {value}")
    return value


def _witness_id(env: TabletopEnv) -> str:
    return decision._state_id(decision._witness(read_witness(env)))


def execute_from_snapshot(
    env: TabletopEnv,
    snapshot: DecisionSnapshot,
    action: ReplayAction,
    evaluation: ReplayEvaluation | None = None,
    perturbation: ExecutionPerturbation | None = None,
) -> ReplayRecord:
    """Restore snapshot in env, verify it, execute action under the passive trace and
    return the complete record.

    perturbation, if given, is the Option C perturbation of the commanded grasp (see
    pick_place.pick_and_place); it is bound into the record, complete or incomplete. It is
    applied as given: never redrawn, whatever the execution's difficulty or outcome.

    Before anything changes: TypeError or ReplayError for bad arguments (the action must be
    for snapshot.target), R3's SnapshotError and IncompatibleEnvironment. Then R3's
    restore_decision rebuilds and verifies the state (DecisionMismatch,
    InadmissibleDecision); the state is checked again here, independently, before tracing
    starts. Nothing is executed after a failed restoration. During execution: ExecutionFailed
    if anything raises (the primitive, the simulation, the trace or the result), and
    IncompleteTrace if the trace fails its checks or the instrumentation was not removed
    exactly; both carry the incomplete record, never a label. A manipulation failure or an
    abort is a complete record like a success. Afterwards env is wherever the action left
    it; the next execution restores again.
    """
    if type(snapshot) is not DecisionSnapshot:
        raise TypeError(f"expected a DecisionSnapshot, not {type(snapshot).__name__}")
    if type(action) is not ReplayAction:
        raise TypeError(f"expected a ReplayAction, not {type(action).__name__}")
    evaluation = make_evaluation() if evaluation is None else evaluation
    if type(evaluation) is not ReplayEvaluation:
        raise TypeError(f"expected a ReplayEvaluation, not {type(evaluation).__name__}")
    if perturbation is not None and type(perturbation) is not ExecutionPerturbation:
        raise TypeError(
            f"expected an ExecutionPerturbation or None, not {type(perturbation).__name__}"
        )
    action.validate()
    evaluation.validate()
    if perturbation is not None:
        try:
            perturbation.validate()
        except ValueError as error:
            raise ReplayError(f"invalid perturbation: {error}") from error
    encoded_snapshot = decision.encode_snapshot(snapshot)  # validates it; carried by the record
    if action.target != snapshot.target:
        raise ReplayError(
            f"the action is for {action.target!r}, the decision for {snapshot.target!r}"
        )
    decision._checked_baseline(env)
    per = substeps_per_step(env)
    started = time.perf_counter()
    identity = execution_identity(snapshot.compatibility_id)
    identity_seconds = time.perf_counter() - started

    restore_decision(env, snapshot)
    if _witness_id(env) != snapshot.state_id:  # e.g. a restoration that was skipped
        raise DecisionMismatch(["state_id"])
    hooks = _hook_state(env)
    tracer = _Tracer(env, per)
    tracer.boundary()
    tracer.install()
    began = time.perf_counter()
    failure: BaseException | None = None
    result = None
    try:
        result = pick_and_place(
            env,
            snapshot.target,
            place_at=None if action.place_at is None else np.array(action.place_at),
            params=action.place_params(),
            tolerances=evaluation.placement_tolerances(),
            action=action.grasp_action(),
            thresholds=evaluation.outcome_thresholds(),
            perturbation=perturbation,
        )
    except Exception as error:
        failure = error
    finally:
        tracer.uninstall()
    executed = time.perf_counter() - began
    leftover = _hook_state(env) != hooks

    def incomplete(error: str, trace, final_state_id: str | None = None) -> ReplayRecord | None:
        """The incomplete record, or None if trace is None or the record cannot be built."""
        if trace is None:
            return None
        try:
            return _new_record(
                version=RECORD_VERSION,
                status="incomplete",
                snapshot_id=snapshot.snapshot_id,
                snapshot=encoded_snapshot,
                state_id=snapshot.state_id,
                compatibility_id=snapshot.compatibility_id,
                action=action,
                evaluation=evaluation,
                perturbation=perturbation,
                identity=identity,
                trace=trace,
                outcome=None,
                final_state_id=final_state_id,
                error=error,
                metadata=(("execution_seconds", float(executed)),),
            )
        except Exception:  # noqa: BLE001 (the partial record is best effort; the cause is kept)
            return None

    def fail(kind, message: str, trace, cause: BaseException | None, final_state_id=None):
        record = incomplete(message, trace, final_state_id)
        if record is None:
            message += "; no valid partial record could be built"
        error = kind(message, record)
        if cause is not None:
            raise error from cause
        raise error

    def freeze(final):
        """The frozen trace, once (a failed freeze is not retried), and why not."""
        try:
            return tracer.freeze(final), ""
        except Exception as error:  # noqa: BLE001
            return None, f"freezing the trace raised {type(error).__name__}: {error}"

    if failure is not None:
        trace, why = freeze(None)
        message = f"execution raised {type(failure).__name__}: {failure}"
        fail(ExecutionFailed, message + (f"; {why}" if why else ""), trace, failure)
    final = None
    if not leftover:
        try:
            final = tracer.summary()  # the state after evaluation, against the last row
        except Exception as error:
            trace, why = freeze(None)
            message = f"reading the final state raised {type(error).__name__}: {error}"
            fail(ExecutionFailed, message + (f"; {why}" if why else ""), trace, error)
    try:
        trace = tracer.freeze(final)
    except Exception as error:
        fail(
            ExecutionFailed,
            f"freezing the trace raised {type(error).__name__}: {error}",
            None,
            error,
        )
    try:
        outcome = _outcome_record(result, trace, action)
    except Exception as error:
        message = f"building the result raised {type(error).__name__}: {error}"
        fail(ExecutionFailed, message, trace, error)
    try:
        problems = trace.problems()
        if leftover:
            problems.append("instrumentation was left on the env after execution")
        else:
            try:
                decision._checked_baseline(env)  # the model and configuration are unchanged
            except decision.IncompatibleEnvironment as error:
                problems.append(f"the environment changed during execution: {error}")
        final_state_id = None if leftover else _witness_id(env)
        if _source_manifest() != identity.sources:
            identity = _new_identity(
                **{
                    **_fields(identity, "status", "implementation_id", "identity_id"),
                    "problems": (*identity.problems, "the sources changed during execution"),
                }
            )
    except Exception as error:
        message = f"checking the execution raised {type(error).__name__}: {error}"
        fail(ExecutionFailed, message, trace, error)
    if problems:
        fail(
            IncompleteTrace, "incomplete trace: " + "; ".join(problems), trace, None, final_state_id
        )
    try:
        return _new_record(
            version=RECORD_VERSION,
            status=outcome.status,
            snapshot_id=snapshot.snapshot_id,
            snapshot=encoded_snapshot,
            state_id=snapshot.state_id,
            compatibility_id=snapshot.compatibility_id,
            action=action,
            evaluation=evaluation,
            perturbation=perturbation,
            identity=identity,
            trace=trace,
            outcome=outcome,
            final_state_id=final_state_id,
            error="",
            metadata=(
                ("execution_seconds", float(executed)),
                ("identity_seconds", float(identity_seconds)),
            ),
        )
    except Exception as error:
        message = f"finalising the record raised {type(error).__name__}: {error}"
        fail(ExecutionFailed, message, trace, error, final_state_id)


# --- comparison -------------------------------------------------------------------------------

VERDICTS = (
    "identical",
    "incomplete",  # a record has no outcome or an incomplete trace
    "different_decision",  # snapshot, starting state or environment
    "different_action",
    "different_perturbation",  # None, the zero perturbation and other offsets all differ
    "different_evaluation",
    "different_implementation",
    "trace_mismatch",  # commands, control rows, substeps, contacts, observations or phases
    "outcome_mismatch",  # the trace agrees, the result does not
)
TRACE_CATEGORIES = ("commands", "control", "substeps", "contacts", "observations", "phases")


@dataclass(frozen=True, slots=True)
class ReplayComparison:
    """verdict is the first of: incomplete, the prerequisites (decision, action,
    perturbation, evaluation, implementation; all that differ are in prerequisites; the
    perturbations are compared by id, None being its own value), trace_mismatch,
    outcome_mismatch, identical. The divergence fields describe the earliest difference in
    execution order, whatever the verdict (also when prerequisites differ, as a
    diagnostic): its category, control step (from 1; 0 is the restored state), substep
    (global index from 0), and field with component. approved requires identical and no
    unverifiable provenance; audited also requires both identities clean."""

    verdict: str
    approved: bool
    audited: bool
    prerequisites: tuple[str, ...]
    category: str
    control_step: int | None
    substep: int | None
    field: str
    differences: tuple[str, ...]


def _first_row(a: np.ndarray, b: np.ndarray) -> tuple[int, int | None] | None:
    """(row, component) of the first bitwise difference, row by row; component None when
    one array simply has fewer rows (or another row shape). Empty arrays (a zero-step trace)
    are compared by length alone, without reshaping."""
    if a.dtype != b.dtype or a.shape[1:] != b.shape[1:]:
        return (0, None)
    n = min(len(a), len(b))
    if n and a[:n].size:
        x = np.ascontiguousarray(a[:n]).reshape(n, -1)
        y = np.ascontiguousarray(b[:n]).reshape(n, -1)
        rows = np.flatnonzero((x.view(np.uint8) != y.view(np.uint8)).any(axis=1))
        if len(rows):
            row = int(rows[0])
            component = int(np.flatnonzero(x[row].view(np.uint8) != y[row].view(np.uint8))[0])
            return row, component // x.dtype.itemsize
    return None if len(a) == len(b) else (n, None)


def _describe(name: str, a: np.ndarray, b: np.ndarray, row: int, component: int | None) -> str:
    if component is None:
        return f"{name}: {len(a)} rows vs {len(b)}"
    x, y = a.reshape(len(a), -1)[row, component], b.reshape(len(b), -1)[row, component]
    return f"{name}[{row}][{component}]: {x!r} vs {y!r}"


def _trace_differences(left: ExecutionTrace, right: ExecutionTrace) -> list[tuple]:
    """(order key, category, control step, substep, field, text) of each first difference."""
    out = []
    per = left.substeps_per_step
    lsub, rsub = dict(left.substeps), dict(right.substeps)
    if left.substeps_per_step != right.substeps_per_step:
        out.append(((0, -1), "control", 0, None, "substeps_per_step", "stepping ratio differs"))
    found = _first_row(left.commands, right.commands)
    if found:
        row, component = found
        text = _describe("command", left.commands, right.commands, row, component)
        out.append(((row + 1, 0), "commands", row + 1, None, f"command[{component}]", text))
    for name, _ in CONTROL_FIELDS:
        a, b = dict(left.control)[name], dict(right.control)[name]
        found = _first_row(a, b)
        if found:
            row, component = found
            text = _describe(f"control.{name}", a, b, row, component)
            out.append(((row, per + 1), "control", row, None, f"{name}[{component}]", text))
    for name, _ in SUBSTEP_FIELDS:
        a, b = lsub[name], rsub[name]
        found = _first_row(a, b)
        if found:
            index, component = found
            controls = lsub["control"] if index < len(lsub["control"]) else rsub["control"]
            step = int(controls[index]) if index < len(controls) else None
            within = index % per + 1
            text = _describe(f"substep.{name}", a, b, index, component)
            key = ((step if step is not None else 10**9), within)
            out.append((key, "substeps", step, index, f"{name}[{component}]", text))
    for name, _ in CONTACT_FIELDS:
        a, b = dict(left.contacts)[name], dict(right.contacts)[name]
        found = _first_row(a, b)
        if found:
            row, component = found
            text = _describe(f"contacts.{name}", a, b, row, component)
            out.append(((10**9, 0), "contacts", None, None, f"{name}[{component}]", text))
    if left.observed_objects != right.observed_objects:
        text = f"observed objects {left.observed_objects} vs {right.observed_objects}"
        out.append(((10**9, 0), "observations", None, None, "observed_objects", text))
    lobs, robs = dict(left.observations), dict(right.observations)
    for name, _ in OBSERVATION_FIELDS:
        found = _first_row(lobs[name], robs[name])
        if found:
            row, component = found
            positions = lobs["position"] if row < len(lobs["position"]) else robs["position"]
            step = int(positions[row][0]) if row < len(positions) else None
            text = _describe(f"observation.{name}", lobs[name], robs[name], row, component)
            key = ((step if step is not None else 10**9), per + 2)
            out.append((key, "observations", step, None, f"{name}[{component}]", text))
    for name in ("counters", "final_boundary_matches", "errors"):
        if getattr(left, name) != getattr(right, name):
            out.append(((10**9, 1), "control", None, None, name, f"{name} differ"))
    return out


def _outcome_differences(left: ReplayOutcome, right: ReplayOutcome) -> list[tuple]:
    out = []
    encode = decision._encode  # exact: bits of every float, signed zeros included
    for i, (a, b) in enumerate(zip(left.phases, right.phases, strict=False)):
        if encode(a) != encode(b):
            out.append(((10**9, 2), "phases", None, None, f"phases[{i}]", f"{a} vs {b}"))
            break
    else:
        if len(left.phases) != len(right.phases):
            out.append(((10**9, 2), "phases", None, None, "phases", "phase counts differ"))
    for a, b in zip(left.result, right.result, strict=False):
        if a != b:
            path = a[0] if a[0] == b[0] else f"{a[0]} / {b[0]}"
            out.append(((10**9, 3), "outcome", None, None, path, f"result leaf {path} differs"))
            break
    else:
        if len(left.result) != len(right.result):
            out.append(((10**9, 3), "outcome", None, None, "result", "result lengths differ"))
    for f in dataclasses.fields(ReplayOutcome):
        if f.name not in ("result", "phases", "outcome_id"):
            if encode(getattr(left, f.name)) != encode(getattr(right, f.name)):
                text = f"{f.name}: {getattr(left, f.name)!r} vs {getattr(right, f.name)!r}"
                out.append(((10**9, 4), "outcome", None, None, f.name, text))
    if left.outcome_id != right.outcome_id:
        out.append(((10**9, 5), "outcome", None, None, "outcome_id", "outcome_id differs"))
    return out


def compare_replays(left: ReplayRecord, right: ReplayRecord) -> ReplayComparison:
    """Compare two records exactly (see ReplayComparison); raises TypeError or
    ReplayError for anything that is not a valid record."""
    for record in (left, right):
        if type(record) is not ReplayRecord:
            raise TypeError(f"expected a ReplayRecord, not {type(record).__name__}")
        record.validate()
    prerequisites = []
    if (left.snapshot_id, left.state_id, left.compatibility_id) != (
        right.snapshot_id,
        right.state_id,
        right.compatibility_id,
    ):
        prerequisites.append("decision")
    if left.action.action_id != right.action.action_id:
        prerequisites.append("action")
    perturbations = [
        None if r.perturbation is None else r.perturbation.perturbation_id for r in (left, right)
    ]
    if perturbations[0] != perturbations[1]:
        prerequisites.append("perturbation")
    if left.evaluation.evaluation_id != right.evaluation.evaluation_id:
        prerequisites.append("evaluation")
    if left.identity.implementation_id != right.identity.implementation_id:
        prerequisites.append("implementation")
    trace = _trace_differences(left.trace, right.trace)
    outcome = []
    if left.outcome is not None and right.outcome is not None:
        outcome = _outcome_differences(left.outcome, right.outcome)
        if left.final_state_id != right.final_state_id:
            outcome.append(((10**9, 5), "outcome", None, None, "final_state_id", "final differs"))
    differences = sorted(trace + outcome, key=lambda d: d[0])
    first = differences[0] if differences else None
    incomplete = "incomplete" in (left.status, right.status)
    if incomplete:
        verdict = "incomplete"
    elif prerequisites:
        verdict = f"different_{prerequisites[0]}"
    elif any(d[1] in TRACE_CATEGORIES for d in differences):
        verdict = "trace_mismatch"
        first = next(d for d in differences if d[1] in TRACE_CATEGORIES)
    elif differences:
        verdict = "outcome_mismatch"
    else:
        verdict = "identical"
    statuses = (left.identity.status, right.identity.status)
    texts = [d[5] for d in differences]
    if incomplete:
        texts.insert(0, "; ".join(r.error for r in (left, right) if r.error))
    if "unverifiable" in statuses:
        texts.append("provenance is unverifiable")
    approved = verdict == "identical" and "unverifiable" not in statuses
    return ReplayComparison(
        verdict=verdict,
        approved=approved,
        audited=approved and statuses == ("clean", "clean"),
        prerequisites=tuple(prerequisites),
        category="" if first is None else first[1],
        control_step=None if first is None else first[2],
        substep=None if first is None else first[3],
        field="" if first is None else first[4],
        differences=tuple(texts),
    )


# --- deterministic encoding -------------------------------------------------------------------

# Records encode to MAGIC, a little-endian u64 header length, a canonical JSON header
# (sorted keys, no whitespace, ASCII; floats as Python's exact shortest repr) and the array
# bytes, concatenated in header order. Decoding rebuilds every record through its
# constructor, so every check and id is recomputed; anything malformed is a ReplayError.
MAGIC = b"R4REPLAY\x01"
MAX_ARRAY_RANK = 2  # every array a record holds is 1-D or 2-D
_RECORD_TYPES = {
    cls.__name__: cls
    for cls in (
        ReplayAction,
        ReplayEvaluation,
        ExecutionPerturbation,
        ExecutionIdentity,
        ExecutionTrace,
        ReplayOutcome,
        ReplayRecord,
    )
}


def _plain(value, arrays: list):
    if type(value).__name__ in _RECORD_TYPES and type(value) is _RECORD_TYPES[type(value).__name__]:
        fields = {f.name: _plain(getattr(value, f.name), arrays) for f in dataclasses.fields(value)}
        return {"record": type(value).__name__, "fields": fields}
    if type(value) is np.ndarray:
        arrays.append(value)
        return {"array": len(arrays) - 1}
    if type(value) is bytes:
        return {"bytes": value.hex()}
    if type(value) is tuple:
        return [_plain(v, arrays) for v in value]
    if value is None or type(value) in (bool, int, float, str):
        return value
    raise TypeError(f"cannot encode a {type(value).__name__}")


def _encode_payload(record) -> bytes:
    arrays: list[np.ndarray] = []
    body = _plain(record, arrays)
    table, offset = [], 0
    for array in arrays:
        table.append([array.dtype.str, list(array.shape), offset])
        offset += array.nbytes
    header = json.dumps(
        {"arrays": table, "body": body}, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("ascii")
    return b"".join([MAGIC, struct.pack("<Q", len(header)), header, *(a.tobytes() for a in arrays)])


def _unique_keys(pairs):
    keys = [k for k, _ in pairs]
    _require(len(set(keys)) == len(keys), f"duplicate keys {sorted(keys)} in the header")
    return dict(pairs)


def _reject_constant(name):
    raise ReplayError(f"non-finite number {name} in the header")


def _decode_payload(payload: bytes, expected: type):
    """Parse and rebuild; every malformed input is a ReplayError (with its cause): bad
    magic or lengths, header text that is not ASCII JSON, duplicate keys at any level,
    containers of the wrong type, missing or unexpected fields, bad array descriptors,
    arrays that do not exactly fill the rest, and records that fail their checks."""
    if type(payload) is not bytes:
        raise TypeError(f"expected bytes, not {type(payload).__name__}")
    _require(payload.startswith(MAGIC) and len(payload) >= len(MAGIC) + 8, "not a replay record")
    (size,) = struct.unpack_from("<Q", payload, len(MAGIC))
    start = len(MAGIC) + 8
    _require(size <= len(payload) - start, "truncated header")
    try:
        header = json.loads(
            payload[start : start + size].decode("ascii"),
            object_pairs_hook=_unique_keys,
            parse_constant=_reject_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as error:
        raise ReplayError(f"header is not ASCII JSON: {error}") from error
    _require(type(header) is dict and set(header) == {"arrays", "body"}, "bad header fields")
    _require(type(header["arrays"]) is list, "header arrays must be a list")
    blob = start + size
    arrays, offset = [], 0
    for entry in header["arrays"]:
        _require(
            type(entry) is list and len(entry) == 3, "an array entry must be [dtype, shape, offset]"
        )
        dtype, shape, at = entry
        _require(type(dtype) is str and dtype in _ACTUAL_DTYPES, f"bad array dtype {dtype!r}")
        # Records hold arrays of rank 1 or 2, and no dimension of a real record exceeds the
        # payload's length; anything else is malformed, checked before NumPy sees it (it
        # rejects ranks over 32 and huge dimensions of empty arrays only when building).
        _require(
            type(shape) is list
            and 1 <= len(shape) <= MAX_ARRAY_RANK
            and all(type(n) is int and 0 <= n <= len(payload) for n in shape),
            f"bad array shape {shape!r}",
        )
        _require(type(at) is int and at == offset, "array offsets must be contiguous")
        count = math.prod(shape)  # exact (Python ints), no overflow
        nbytes = count * _ACTUAL_DTYPES[dtype].itemsize
        _require(nbytes <= len(payload) - blob - offset, "truncated arrays")
        try:
            array = np.frombuffer(payload, _ACTUAL_DTYPES[dtype], count, blob + offset)
            arrays.append(array.reshape(shape))
        except (ValueError, OverflowError) as error:  # only the NumPy view of the payload
            raise ReplayError(f"array {len(arrays)} cannot be read: {error}") from error
        offset += nbytes
    _require(blob + offset == len(payload), "trailing bytes after the arrays")

    def build(value):
        if type(value) is list:
            return tuple(build(v) for v in value)
        if type(value) is dict:
            if set(value) == {"array"}:
                index = value["array"]
                _require(type(index) is int and 0 <= index < len(arrays), "bad array reference")
                return arrays[index]
            if set(value) == {"bytes"}:
                _require(type(value["bytes"]) is str, "bad bytes")
                try:
                    return bytes.fromhex(value["bytes"])
                except ValueError as error:
                    raise ReplayError("bad bytes") from error
            _require(set(value) == {"record", "fields"}, f"bad object with keys {sorted(value)}")
            cls = _RECORD_TYPES.get(value["record"]) if type(value["record"]) is str else None
            _require(cls is not None, f"unknown record type {value['record']!r}")
            _require(type(value["fields"]) is dict, f"{cls.__name__} fields must be an object")
            names = {f.name for f in dataclasses.fields(cls)}
            _require(set(value["fields"]) == names, f"{cls.__name__} fields differ from {names}")
            fields = {k: build(v) for k, v in value["fields"].items()}
            try:
                return cls(**fields)
            except ReplayError:
                raise
            # A field of the wrong type can fail inside a check before the check names it
            # (e.g. unpacking a non-pair); only while building a record from the payload.
            except (TypeError, ValueError, KeyError, IndexError) as error:
                raise ReplayError(f"malformed {cls.__name__}: {error}") from error
        _require(value is None or type(value) in (bool, int, float, str), "bad value")
        return value

    _require(type(header["body"]) is dict, "the body must be a record")
    out = build(header["body"])
    _require(type(out) is expected, f"expected a {expected.__name__}")
    return out


def encode_replay(record: ReplayRecord) -> bytes:
    """The record's canonical bytes: equal records encode to equal bytes."""
    if type(record) is not ReplayRecord:
        raise TypeError(f"expected a ReplayRecord, not {type(record).__name__}")
    record.validate()
    return _encode_payload(record)


def decode_replay(payload: bytes) -> ReplayRecord:
    """The record encode_replay wrote; ReplayError for anything malformed or tampered."""
    return _decode_payload(payload, ReplayRecord)


def encode_action(action: ReplayAction) -> bytes:
    if type(action) is not ReplayAction:
        raise TypeError(f"expected a ReplayAction, not {type(action).__name__}")
    action.validate()
    return _encode_payload(action)


def decode_action(payload: bytes) -> ReplayAction:
    return _decode_payload(payload, ReplayAction)
