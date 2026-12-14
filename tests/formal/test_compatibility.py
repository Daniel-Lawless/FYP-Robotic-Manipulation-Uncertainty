"""The physical-contract gate and the completeness of the predecessor inventory."""

import copy
import json
from pathlib import Path
from types import SimpleNamespace as NS

import formal_synthetic as F
import pytest

from robot_uncertainty.dataset.files import IntegrityError
from robot_uncertainty.formal import compatibility, config, population, predecessors
from robot_uncertainty.stochastic.validate import RunError

FIELDS = compatibility.FIELDS


@pytest.fixture
def identity(monkeypatch):
    """A producer identity whose contract is declared the development one."""
    sources = sorted([p, "0" * 64] for p in compatibility.KNOWN)
    value = NS(sources=sources, **{f: [[f, "1"]] for f in FIELDS})
    monkeypatch.setattr(
        compatibility, "DEVELOPMENT_CONTRACT_SHA256", compatibility.contract_sha256(value)
    )
    return value


def altered(identity, path, digest="1" * 64):
    out = copy.deepcopy(identity)
    out.sources = [s for s in out.sources if s[0] != path] + [[path, digest]]
    return out


def test_only_the_named_nonphysical_sources_may_differ(identity):
    assert compatibility.problems(identity) == []
    for name in compatibility.CHANGED:
        assert compatibility.problems(altered(identity, compatibility.PREFIX + name)) == []
    for name in ("sim/pick_place.py", "stochastic/plan.py", "ensemble/signals.py", "sim/scene.py"):
        assert compatibility.problems(altered(identity, compatibility.PREFIX + name))


@pytest.mark.parametrize("field", FIELDS)
def test_every_other_identity_field_is_physical(identity, field):
    changed = copy.deepcopy(identity)
    setattr(changed, field, [[field, "2"]])
    assert "not the development producer's" in compatibility.problems(changed)[0]


def test_new_sources_only_in_the_named_packages(identity):
    new = altered(identity, compatibility.PREFIX + "formal/analysis.py")
    assert compatibility.problems(new) == []
    new = altered(identity, compatibility.PREFIX + "sim/patch.py")
    assert "new sources outside" in compatibility.problems(new)[0]
    gone = copy.deepcopy(identity)
    gone.sources = gone.sources[1:]
    assert "are gone" in compatibility.problems(gone)[0]


def test_the_simulator_never_imports_the_formal_package():
    import ast
    from pathlib import Path

    import robot_uncertainty

    sim = Path(robot_uncertainty.__file__).parent / "sim"
    for path in sim.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else []
            if isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            assert not [n for n in names if "robot_uncertainty.formal" in n], path


# --- the predecessor inventory --------------------------------------------------------------------


def row(i, count=1, shift=0.0):
    layout = {"target": [0.0 + shift, 0.0, 0.0]}
    layout |= {f"distractor_{k}": [0.1 * (k + 1), 0.05 * i, 0.5] for k in range(count)}
    return {"id": f"r{i}", "count": count, "layout": layout}


def finished(sources):
    return predecessors._finish(copy.deepcopy(sources), {})


@pytest.fixture
def inventory(monkeypatch):
    """A synthetic inventory in the production form: one row per historical source."""
    value = finished(
        [{"name": n, "layouts": [row(i)]} for i, n in enumerate(predecessors.HISTORICAL)]
    )
    monkeypatch.setattr(predecessors, "HISTORICAL_SHA256", predecessors.historical_digest(value))
    return value


@pytest.fixture
def complete(inventory, monkeypatch):
    """The synthetic inventory with its smoke source, pinned as the accepted final one."""
    rows = [row(20, 2), row(21, 3), row(22, 4)]
    digest = predecessors.layouts_sha256(rows)
    smoke = {"name": config.SMOKE.study, "layouts": rows, "input": "smoke", "input_sha256": digest}
    value = finished([*inventory["sources"], smoke])
    monkeypatch.setattr(predecessors, "SMOKE_LAYOUTS_SHA256", digest)
    monkeypatch.setattr(
        predecessors,
        "FORMAL_INVENTORY_SHA256",
        predecessors.planning.sha256_bytes(predecessors.planning.canonical_json(value)),
    )
    return value


def test_an_incomplete_or_altered_inventory_plans_nothing(inventory):
    predecessors.check_complete(inventory, scientific=False)
    changed = copy.deepcopy(inventory)
    changed["sources"][3]["layouts"][0]["layout"]["target"][0] = 1e-9
    with pytest.raises(IntegrityError, match="geometry hash"):
        predecessors.check_complete(changed, scientific=False)
    changed = finished(changed["sources"])  # its own hashes recomputed: still not the reconciled
    with pytest.raises(IntegrityError, match="not the reconciled one"):
        predecessors.check_complete(changed, scientific=False)
    del inventory["sources"][-1]
    with pytest.raises(IntegrityError, match="not complete"):
        predecessors.check_complete(inventory, scientific=False)


def smoke_of(value):
    return next(s for s in value["sources"] if s["name"] == config.SMOKE.study)


def mutated(value, change):
    """value with its smoke rows changed, every derived hash and tally recomputed and the
    declared input_sha256 copied, so only the content itself can refuse it."""
    out = copy.deepcopy(value)
    smoke = smoke_of(out)
    smoke["layouts"] = change(
        [{k: r[k] for k in ("id", "count", "layout")} for r in smoke["layouts"]]
    )
    return finished(out["sources"])


MUTANTS = {
    "empty": lambda rows: [],
    "truncated": lambda rows: rows[:-1],
    "altered": lambda rows: [
        {**rows[0], "layout": {**rows[0]["layout"], "target": [1e-9, 0.0, 0.0]}},
        *rows[1:],
    ],
    "substituted": lambda rows: [row(0), *rows[1:]],
    "reordered": lambda rows: rows[::-1],
}


def test_a_scientific_plan_needs_the_smoke_geometries_themselves(complete, tmp_path):
    """The smoke rows must reproduce the accepted layouts digest; copying the declared
    input_sha256 onto empty, truncated, altered, substituted or reordered rows is refused."""
    predecessors.check_complete(complete, scientific=True)
    predecessors.check_complete(complete, scientific=False)
    for name, change in MUTANTS.items():
        bad = mutated(complete, change)
        assert smoke_of(bad)["input_sha256"] == predecessors.SMOKE_LAYOUTS_SHA256, name
        predecessors.check_complete(bad, scientific=False)  # a well-formed diagnostic inventory
        with pytest.raises(IntegrityError, match="must exclude the m34_smoke_eval_v1"):
            predecessors.check_complete(bad, scientific=True)
    without = finished([s for s in complete["sources"] if s["name"] != config.SMOKE.study])
    with pytest.raises(IntegrityError, match="must exclude"):
        predecessors.check_complete(without, scientific=True)
    twice = finished([*complete["sources"], copy.deepcopy(smoke_of(complete))])
    with pytest.raises(IntegrityError, match="must exclude"):
        predecessors.check_complete(twice, scientific=True)
    extra = finished([*complete["sources"], {"name": "other", "layouts": [row(30)]}])
    with pytest.raises(IntegrityError, match="accepted final predecessor inventory"):
        predecessors.check_complete(extra, scientific=True)
    with pytest.raises(IntegrityError, match="must exclude"):
        population.write_plan(
            tmp_path / "plan", config.FORMAL, mutated(complete, MUTANTS["empty"]), F.PROTOCOL
        )
    assert not (tmp_path / "plan").exists()


def malformed_rows():
    def nan(r):
        r["layout"]["target"][0] = float("nan")

    def text(r):
        r["layout"]["target"][0] = "0.0"

    def count(r):
        r["count"] += 1

    def key(r):
        r["note"] = 1

    def ident(r):
        r["id"] = 7

    def digest(r):
        r["geometry_sha256"] = "0" * 64

    return {"nan": nan, "text": text, "count": count, "key": key, "id": ident, "digest": digest}


@pytest.mark.parametrize("fault", sorted(malformed_rows()))
def test_a_malformed_row_in_any_source_is_refused(complete, fault):
    for index in (0, len(complete["sources"]) - 1):  # a historical source and the smoke source
        bad = copy.deepcopy(complete)
        malformed_rows()[fault](bad["sources"][index]["layouts"][0])
        with pytest.raises(IntegrityError, match="malformed|geometry hash|not the reconciled"):
            predecessors.check_complete(bad, scientific=True)


def test_malformed_inventories_and_tallies_are_refused(complete):
    for bad in ([], {"sources": None}, {"sources": [1]}):
        with pytest.raises(IntegrityError, match="malformed"):
            predecessors.check_complete(bad, scientific=True)
    tally = copy.deepcopy(complete)
    smoke_of(tally)["by_count"] = {"2": 3}
    with pytest.raises(IntegrityError, match="tally"):
        predecessors.check_complete(tally, scientific=True)
    entries = copy.deepcopy(complete)
    entries["entries"] += 1
    with pytest.raises(IntegrityError, match="entry count"):
        predecessors.check_complete(entries, scientific=True)
    duplicate = copy.deepcopy(complete)
    rows = smoke_of(duplicate)["layouts"]
    rows[1] = {**rows[0]}
    with pytest.raises(IntegrityError, match="malformed"):
        predecessors.check_complete(duplicate, scientific=True)


RETAINED = Path("/home/daniel/fyp-data/m3/m3.4c-implementation/predecessors_formal.json")


@pytest.mark.skipif(not RETAINED.exists(), reason="the retained M3.4c inventory is not here")
def test_the_retained_final_inventory_is_accepted_and_its_mutants_are_not():
    """The real artifact (read only): accepted for a scientific plan; with its smoke rows emptied
    or truncated under the copied declared digest, refused."""
    raw = RETAINED.read_bytes()
    assert predecessors.planning.sha256_bytes(raw) == predecessors.FORMAL_INVENTORY_SHA256
    value = json.loads(raw)
    predecessors.check_complete(value, scientific=True)
    for name in ("empty", "truncated", "substituted"):
        with pytest.raises(IntegrityError, match="must exclude"):
            predecessors.check_complete(mutated(value, MUTANTS[name]), scientific=True)


def test_plan_verification_re_establishes_completeness(tmp_path, monkeypatch):
    """A plan whose stored inventory is incomplete does not verify as a formal plan, even when
    it is otherwise internally consistent."""
    F.install_plan(monkeypatch)
    d = F.write_plan(tmp_path / "plan")
    population.verify_plan(d)  # a synthetic diagnostic spec: no inventory requirement
    monkeypatch.setattr(config, "SMOKE", F.TEST)  # the same plan, read as the smoke study
    with pytest.raises(population.PlanError, match="predecessor inventory"):
        population.verify_plan(d)


def test_every_scene_of_a_diagnostic_plan_becomes_a_predecessor():
    plan = {
        "roots": [{"root_id": "p", "count": 6, "layout": {"a": 1}}],
        "refusals": [
            {"scene_id": "x", "count": 5, "layout": {"b": 1}},
            {"scene_id": "p", "count": 6, "layout": {"a": 1}},
        ],
    }
    variants = {
        "scenes": [{"root_id": "p-keep1", "count": 1, "layout": {"c": 1}}],
        "unresolved_scenes": [{"root_id": "p-keep2", "count": 1, "layout": {"d": 1}}],
    }
    rows = json.loads(predecessors.plan_layouts(plan, variants))
    assert sorted(r["id"] for r in rows) == ["p", "p-keep1", "p-keep2", "x"]


# --- M3.4c corrections, C4: the full compatibility record is a scientific condition ----------


@pytest.fixture
def development(identity, tmp_path, monkeypatch):
    """A development identity record of this identity, declared the accepted one, and a plan
    whose environment identities are the development ones."""
    identity.implementation_id, identity.status = "impl", "clean"
    row = {"identity_id": "dev", "sources": identity.sources}
    row |= {f: compatibility._rows(getattr(identity, f)) for f in FIELDS}
    path = tmp_path / "identities.jsonl"
    path.write_bytes(json.dumps(row, sort_keys=True, separators=(",", ":")).encode() + b"\n")
    monkeypatch.setitem(
        config.DEVELOPMENT,
        "identities_sha256",
        compatibility.planning.sha256_bytes(path.read_bytes()),
    )
    ids = {str(c): v for c, v in config.COMPATIBILITY_IDS.items()}
    plan = {"plan_identity": "the plan", "compatibility_ids": ids}
    return NS(path=path, plan=plan)


def retained(identity, development, tmp_path, plan=None):
    value = compatibility.record(identity, development.path, plan or development.plan)
    path = tmp_path / f"record-{len(list(tmp_path.glob('record-*')))}.json"
    path.write_bytes(compatibility.planning.canonical_json(value))
    return path, value


def test_a_retained_record_is_recomputed_and_must_be_compatible(identity, development, tmp_path):
    from robot_uncertainty.formal import execution

    path, value = retained(identity, development, tmp_path)
    assert compatibility.verify_record(path, identity, development.plan) == value
    expected = value["compatible"]
    if expected:
        bound = execution._compatibility(development.plan, identity, path, "scientific")
        assert bound["sha256"] == compatibility.planning.sha256_bytes(path.read_bytes())
    else:  # the resolved physical configuration of this checkout is not the development one
        with pytest.raises(RunError, match="scientific run is refused"):
            execution._compatibility(development.plan, identity, path, "scientific")


def test_an_overlapping_environment_identity_that_differs_refuses_science(
    identity, development, tmp_path
):
    from robot_uncertainty.formal import execution

    plan = copy.deepcopy(development.plan)
    first = sorted(plan["compatibility_ids"])[0]
    plan["compatibility_ids"][first] = "another environment"
    path, value = retained(identity, development, tmp_path, plan)
    assert not value["compatible"]
    assert any("environment identities differ" in p for p in value["problems"])
    assert value["count_compatibility"][first]["identical"] is False
    with pytest.raises(RunError, match="scientific run is refused"):
        execution._compatibility(plan, identity, path, "scientific")
    # A diagnostic run records the incompatibility; it is never a scientific one.
    assert execution._compatibility(plan, identity, path, "diagnostic")


def test_missing_compatibility_evidence_refuses_science(identity, development):
    from robot_uncertainty.formal import execution

    with pytest.raises(RunError, match="takes the plan's physical compatibility record"):
        execution._compatibility(development.plan, identity, None, "scientific")
    assert execution._compatibility(development.plan, identity, None, "diagnostic") is None


@pytest.mark.parametrize(
    "fault, message",
    [
        (lambda r: r.update(compatible=not r["compatible"]), "not reproduced"),
        (lambda r: r["problems"].append("hidden"), "not reproduced"),
        (lambda r: r.update(plan_identity="another plan"), "another plan"),
        (lambda r: r.update(record_version=0), "of this version"),
        (lambda r: r.update(implementation_id="another"), "not reproduced"),
        (lambda r: r["development_identities"].update(sha256="0" * 64), "not reproduced"),
    ],
)
def test_an_edited_or_substituted_record_is_refused(
    identity, development, tmp_path, fault, message
):
    path, value = retained(identity, development, tmp_path)
    fault(value)
    path.write_bytes(compatibility.planning.canonical_json(value))
    with pytest.raises(IntegrityError, match=message):
        compatibility.verify_record(path, identity, development.plan)


def test_a_record_of_another_plan_or_implementation_is_refused(identity, development, tmp_path):
    path, _ = retained(identity, development, tmp_path)
    other = {**development.plan, "plan_identity": "another plan"}
    with pytest.raises(IntegrityError, match="another plan"):
        compatibility.verify_record(path, identity, other)
    moved = copy.deepcopy(identity)
    moved.implementation_id = "a later implementation"
    with pytest.raises(IntegrityError, match="not reproduced"):
        compatibility.verify_record(path, moved, development.plan)


def test_a_changed_physical_configuration_field_is_a_problem_and_stales_the_record(
    identity, development, tmp_path, monkeypatch
):
    path, _ = retained(identity, development, tmp_path)
    real = population.physical_configuration

    def changed(spec):
        out = copy.deepcopy(real(spec))
        out["changed for the test"] = 1
        return out

    monkeypatch.setattr(population, "physical_configuration", changed)
    value = compatibility.record(identity, development.path, development.plan)
    assert any("physical configuration differs" in p for p in value["problems"])
    with pytest.raises(IntegrityError, match="not reproduced"):
        compatibility.verify_record(path, identity, development.plan)


def test_another_development_identity_record_is_refused(identity, development, tmp_path):
    other = tmp_path / "other.jsonl"
    other.write_bytes(development.path.read_bytes().replace(b'"dev"', b'"dex"'))
    with pytest.raises(IntegrityError, match="not the development identity record"):
        compatibility.record(identity, other, development.plan)
