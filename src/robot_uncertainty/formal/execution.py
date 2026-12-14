"""Order, prerequisites and preflight of the formal execution stages (protocol sections 7.2, 32.3,
33). The runner calls bind() when it creates a run and preflight() before every dispatch.

  C  needs nothing but the frozen plan
  R  needs the immutable calibration package fitted for this plan
  K  needs the complete, validated Stage R run of this plan, and through it R's calibration
     package, verified again against the freeze R accepted
A scientific run additionally needs a plan without audit or repeat shortfalls, the physical
contract of the development producer, and a genuine (not synthetic) calibration package.
"""

from __future__ import annotations

import sys
from pathlib import Path

from robot_uncertainty.dataset.files import IntegrityError
from robot_uncertainty.formal import compatibility, config
from robot_uncertainty.stochastic import validate
from robot_uncertainty.stochastic.validate import RunError


def scientific_plan(plan: dict) -> bool:
    """A formal plan of the scientific (not diagnostic) specification. The classification is
    the authoritative one: the recorded configuration must be this code's exactly for its study
    (config.check_configuration), and the plan's study and top-level specification must be that
    configuration's. A diagnostic flag alone, however consistently rehashed, decides nothing."""
    try:
        spec = config.check_configuration(plan["configuration"])
    except (IntegrityError, KeyError, TypeError) as error:
        raise RunError(f"the plan's formal specification does not validate: {error}") from error
    if plan.get("spec") != spec.as_json() or plan["spec"].get("study") != spec.study:
        raise RunError("the plan's study and specification are not its configuration's")
    return not spec.diagnostic


def _package(plan: dict, path: Path, mode: str, accepted: str | None = None) -> dict:
    """The calibration package an R run takes. A scientific run takes only the owner-accepted
    freeze: its FREEZE.json digest is given explicitly and every binding it records is
    verified again (protocol 33 step 4)."""
    from robot_uncertainty.formal import calibration

    try:
        package = calibration.load_package(path)
    except (IntegrityError, OSError) as error:
        raise RunError(f"the calibration package does not verify: {error}") from error
    bindings = package.content["bindings"]
    if bindings["plan_identity"] != plan["plan_identity"]:
        raise RunError("the calibration package was not fitted for this plan")
    out = {"directory": str(Path(path).resolve()), "sha256": package.sha256}
    if mode == "scientific":
        if bindings["synthetic"]:
            raise RunError("a scientific run is refused: the calibration package is synthetic")
        if accepted is None:
            raise RunError("a scientific Stage R takes the accepted calibration freeze digest")
        try:
            freeze = calibration.verify_freeze(Path(path), plan, scientific=True)
        except IntegrityError as error:
            raise RunError(f"the calibration freeze does not verify: {error}") from error
        if freeze["sha256"] != accepted:
            raise RunError("the calibration package is not the accepted freeze")
        out["freeze_sha256"] = freeze["sha256"]
    return out


# What a Stage K records of its Stage R. The M3.4c diagnostic runs recorded less; check_binding
# admits that form for a diagnostic run only.
K_KEYS = {
    "directory", "run_id", "plan_identity", "binding_sha256", "executions_sha256",
    "physical_contract_sha256", "package",
}  # fmt: skip
LEGACY_K_KEYS = {"directory", "run_id", "executions_sha256", "physical_contract_sha256"}


def stage_r_binding(plan: dict, path: Path, run: dict, v: dict) -> dict:
    """What a Stage K binds of its complete, validated Stage R (run reopened, v its
    validate_aggregate): the exact run, its plan identity and binding digest, its evidence, its
    physical contract, and its calibration package, reconstructed now from the package directory
    (for a scientific R against the freeze R accepted) and required to be R's recorded binding."""
    bound = run["formal"]["prerequisite"]
    package = _package(plan, Path(bound["directory"]), run["mode"], bound.get("freeze_sha256"))
    if package != bound:
        raise RunError("the calibration package is not the one Stage R was run after")
    return {
        "directory": str(Path(path).resolve()),
        "run_id": run["run_id"],
        "plan_identity": run["formal"]["plan_identity"],
        "binding_sha256": run.get("binding_sha256"),
        "executions_sha256": v["aggregate"]["executions_sha256"],
        "physical_contract_sha256": run["formal"]["physical_contract_sha256"],
        "package": package,
    }


def _previous(plan: dict, plan_sha: str, path: Path, mode: str, verified) -> dict:
    """The complete, validated Stage R run of this plan a Stage K follows (stage_r_binding)."""
    from robot_uncertainty.stochastic import run as running

    run, view, _ = running.load_run_verified(Path(path), verified)
    if run["stage"] != "R" or run["plan_sha256"] != plan_sha:
        raise RunError(f"{path} is not a Stage R run of this plan")
    if mode == "scientific" and run["mode"] != "scientific":
        raise RunError("a scientific Stage K follows a scientific Stage R")
    v = validate.validate_aggregate(Path(path), run, view)
    if v["repeats"]["approved"] != v["repeats"]["planned"]:
        raise RunError("Stage R has operational repeats without an identical comparison")
    return stage_r_binding(plan, path, run, v)


def _compatibility(plan: dict, identity, path: Path | None, mode: str) -> dict | None:
    """The complete development-to-formal comparison (compatibility.record), mandatory for a
    scientific run: the retained record is recomputed from the current implementation, plan
    and development identities and must be identical and compatible."""
    if path is None:
        if mode == "scientific":
            raise RunError("a scientific run takes the plan's physical compatibility record")
        return None
    path = Path(path).resolve()
    try:
        record = compatibility.verify_record(path, identity, plan)
    except IntegrityError as error:
        raise RunError(f"physical compatibility: {error}") from error
    if mode == "scientific" and not record["compatible"]:
        raise RunError(f"a scientific run is refused: {record['problems']}")
    return {"file": str(path), "sha256": validate.planning.sha256_bytes(path.read_bytes())}


def bind(
    stage, plan, plan_sha, prerequisite, mode, run_dir, identity, verified=None, inputs=None
) -> dict:
    """run.json's formal binding, after every check that can refuse the run. verified: this
    invocation's plan verification, reused while the plan's files are unchanged. inputs:
    {"compatibility": record file, "accepted_freeze": sha256} (both required for a scientific
    run, the freeze for Stage R only)."""
    inputs = dict(inputs or {})
    if set(inputs) - {"compatibility", "accepted_freeze"}:
        raise RunError(f"unknown formal inputs {sorted(inputs)}")
    needs = {"C": None, "R": "the calibration package", "K": "the complete Stage R run"}[stage]
    if (needs is None) != (prerequisite is None):
        raise RunError(f"stage {stage} takes {needs or 'no prerequisite'}")
    if (inputs.get("accepted_freeze") is not None) and stage != "R":
        raise RunError("only Stage R takes the accepted calibration freeze")
    if scientific_plan(plan) and mode != "scientific":
        raise RunError("the scientific formal plan executes in scientific mode only")
    contract = compatibility.contract_sha256(identity)
    problems = admission_problems(plan, identity) if mode == "scientific" else []
    if problems:
        raise RunError(f"a scientific run is refused: {problems}")
    bound = {
        "plan_identity": plan["plan_identity"],
        "protocol_sha256": config.PROTOCOL_SHA256,
        "physical_contract_sha256": contract,
        "compatibility": _compatibility(plan, identity, inputs.get("compatibility"), mode),
        "prerequisite": None,
    }
    if stage == "R":
        bound["prerequisite"] = _package(plan, prerequisite, mode, inputs.get("accepted_freeze"))
    elif stage == "K":
        bound["prerequisite"] = _previous(plan, plan_sha, prerequisite, mode, verified)
        if bound["prerequisite"]["physical_contract_sha256"] != contract:
            raise RunError("the physical contract changed since Stage R")
    check_disk(Path(run_dir).parent)
    return {"formal": bound}


def admission_problems(plan: dict, identity) -> list[str]:
    """Why a scientific run of this plan cannot start: the physical contract, the plan's audit
    and repeat shortfalls, and a diagnostic plan."""
    problems = list(compatibility.problems(identity))
    if plan["shortfalls"]:
        problems.append(f"the plan has audit or repeat shortfalls: {plan['shortfalls']}")
    if not scientific_plan(plan):
        problems.append("a diagnostic plan is never scientific")
    return problems


BINDING_KEYS = {
    "plan_identity", "protocol_sha256", "physical_contract_sha256", "compatibility",
    "prerequisite",
}  # fmt: skip
LEGACY_KEYS = BINDING_KEYS - {"compatibility"}  # the M3.4c diagnostic runs
R_KEYS = {"directory", "sha256"}
SCIENTIFIC_R_KEYS = R_KEYS | {"freeze_sha256"}


def check_binding(run: dict, plan: dict) -> None:
    """On every reopening and ingestion of a formal run: its recorded binding is well formed,
    of this plan and protocol, consistent with its stage and mode, and (when the run records
    one, as every scientific run does) reproduces its own binding digest. The run's identity is
    reconstructed from its recorded fields. A scientific Stage K records the exact Stage R (run,
    plan identity, binding, evidence, contract) and its explicit calibration package binding;
    the shorter M3.4c forms are accepted from diagnostic runs only."""
    from robot_uncertainty.stochastic import run as running

    bound = run.get("formal")
    if not isinstance(bound, dict) or set(bound) not in (BINDING_KEYS, LEGACY_KEYS):
        raise RunError("the run's formal binding is malformed")
    problems = []
    if run.get("run_id") != running.run_identity(run):
        problems.append("the run id is not the run's own")
    if "binding_sha256" in run and "instance" not in run:
        problems.append("a bound run records its instance")
    if run.get("study") != plan["spec"]["study"]:
        problems.append("study")
    if bound["plan_identity"] != plan["plan_identity"]:
        problems.append("plan identity")
    if bound["protocol_sha256"] != config.PROTOCOL_SHA256:
        problems.append("protocol")
    prerequisite = bound["prerequisite"]
    if (prerequisite is None) != (run["stage"] == "C"):
        problems.append("prerequisite of the stage")
    if scientific_plan(plan) != (run["mode"] == "scientific"):
        problems.append("mode of the plan")
    if run["mode"] == "scientific":
        if "binding_sha256" not in run or bound.get("compatibility") is None:
            problems.append("a scientific run records its compatibility and binding digest")
        if run["stage"] == "R" and "freeze_sha256" not in (prerequisite or {}):
            problems.append("a scientific Stage R records the accepted freeze")
    if isinstance(prerequisite, dict):
        keys = set(prerequisite)
        scientific = run["mode"] == "scientific"
        if run["stage"] == "R" and keys != (SCIENTIFIC_R_KEYS if scientific else R_KEYS):
            problems.append("the Stage R calibration package binding")
        if run["stage"] == "K":
            if keys not in ((K_KEYS,) if scientific else (K_KEYS, LEGACY_K_KEYS)):
                problems.append("a Stage K records its exact Stage R and calibration package")
            elif scientific and set(prerequisite["package"] or {}) != SCIENTIFIC_R_KEYS:
                problems.append("a scientific Stage K records the accepted calibration package")
            elif keys == K_KEYS and prerequisite["plan_identity"] != plan["plan_identity"]:
                problems.append("the Stage R plan identity")
    if "binding_sha256" in run and run["binding_sha256"] != running.binding_digest(run):
        problems.append("the binding digest is not the run's binding")
    if problems:
        raise RunError(f"the run's formal binding does not validate: {problems}")


def check_collection(loaded, run_r: Path, run_k: Path, package_dir: Path) -> dict:
    """The complete, validated R and K runs of a plan in one chain: K after this R, R after this
    calibration package (and, for a scientific plan, after its accepted freeze), one physical
    contract, every operational repeat identical. Required before formal evaluation prediction
    and analysis (protocol 33 step 7)."""
    from robot_uncertainty.formal import calibration, outcomes

    scientific = scientific_plan(loaded.plan)
    package = calibration.load_package(Path(package_dir))
    chain = {}
    for stage, path in (("R", run_r), ("K", run_k)):
        run, view, _ = outcomes.stage_ready(loaded, Path(path), stage, scientific)
        v = validate.validate_aggregate(Path(path), run, view)
        if v["repeats"]["approved"] != v["repeats"]["planned"]:
            raise RunError(f"Stage {stage} has operational repeats without an identical comparison")
        chain[stage] = {
            "run": run,
            "v": v,
            "executions_sha256": v["aggregate"]["executions_sha256"],
        }
    r, k = chain["R"]["run"]["formal"], chain["K"]["run"]["formal"]
    if r["prerequisite"]["sha256"] != package.sha256:
        raise RunError("Stage R was run after another calibration package")
    if k["prerequisite"]["executions_sha256"] != chain["R"]["executions_sha256"]:
        raise RunError("Stage K was not run after this Stage R")
    if k["prerequisite"]["run_id"] != chain["R"]["run"]["run_id"]:
        raise RunError("Stage K was run after another Stage R run")
    if set(k["prerequisite"]) != LEGACY_K_KEYS:  # every K but the M3.4c diagnostic ones
        now = stage_r_binding(loaded.plan, Path(run_r), chain["R"]["run"], chain["R"]["v"])
        if now != k["prerequisite"]:
            raise RunError("Stage K was not run after this Stage R and its calibration package")
    if k["physical_contract_sha256"] != r["physical_contract_sha256"]:
        raise RunError("Stages R and K have different physical contracts")
    out = {s: c["executions_sha256"] for s, c in chain.items()}
    if scientific:
        freeze = calibration.verify_freeze(Path(package_dir), loaded.plan, scientific=True)
        if freeze["sha256"] != r["prerequisite"].get("freeze_sha256"):
            raise RunError("Stage R was run after another calibration freeze")
        out["freeze_sha256"] = freeze["sha256"]
    return out


def check_disk(path: Path) -> int:
    from robot_uncertainty.stochastic import run as running

    while not path.exists():
        path = path.parent
    free = running.free_bytes(path)
    if free < config.DISK["launch"]:
        raise RunError(f"{free / 2**30:.1f} GiB free: a formal stage reserves 30 GiB")
    if free < config.DISK["prefer"]:
        print(f"warning: {free / 2**30:.1f} GiB free (50 GiB preferred)", file=sys.stderr)
    return free


def preflight(run_dir: Path, run: dict, plan: dict, verified=None) -> None:
    """Before every dispatch: the bound contract and prerequisite are unchanged. A Stage K's
    Stage R and calibration package are reconstructed completely (stage_r_binding)."""
    from robot_uncertainty.sim import replay
    from robot_uncertainty.stochastic import run as running

    check_binding(run, plan)
    bound = run["formal"]
    identity = replay.execution_identity(plan["roots"][0]["snapshot"]["compatibility_id"])
    if compatibility.contract_sha256(identity) != bound["physical_contract_sha256"]:
        raise RunError("the physical contract changed since the run was created")
    if run["mode"] == "scientific" and compatibility.problems(identity):
        raise RunError(f"physical compatibility: {compatibility.problems(identity)}")
    if bound.get("compatibility") is not None:  # recomputed before every continuation
        record = bound["compatibility"]
        now = _compatibility(plan, identity, Path(record["file"]), run["mode"])
        if now != record:
            raise RunError("the physical compatibility record changed since the run was created")
    if run["stage"] == "R":
        prerequisite = bound["prerequisite"]
        now = _package(
            plan, Path(prerequisite["directory"]), run["mode"], prerequisite.get("freeze_sha256")
        )
        if now != prerequisite:
            raise RunError("the calibration package changed since the run was created")
    elif run["stage"] == "K":
        recorded = bound["prerequisite"]
        folder = Path(recorded["directory"])
        if set(recorded) == LEGACY_K_KEYS:  # an M3.4c diagnostic run (check_binding)
            digest = validate.planning.sha256_bytes((folder / "executions.jsonl").read_bytes())
            if digest != recorded["executions_sha256"]:
                raise RunError("the Stage R evidence changed since the run was created")
        elif _previous(plan, run["plan_sha256"], folder, run["mode"], verified) != recorded:
            raise RunError("the Stage R run or its calibration package changed since K was created")
    free = running.free_bytes(run_dir)
    if free < config.DISK["warn"]:
        running._log(run_dir, f"warning: {free / 2**30:.1f} GiB free, below 20 GiB")
