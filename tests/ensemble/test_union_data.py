"""Dev1 ∪ Dev2 composition checks (no PyTorch needed)."""

import numpy as np
import pytest
from conftest import make_pool

from robot_uncertainty.dataset.files import DatasetError
from robot_uncertainty.ensemble import training as tr


def _pool_rows(raw):
    """example id -> (stored row, root, slot, status, x row) straight from one pool."""
    examples = {e["example_id"]: e for e in raw["examples"]}
    outcomes = {o["example_id"]: o for o in raw["outcomes"]}
    out = {}
    for row, eid in enumerate(str(e) for e in raw["flat42"]["example_id"]):
        out[eid] = (row, examples[eid]["root_id"], examples[eid]["slot"], outcomes[eid]["y"])
    return out


def test_union_composition_alignment_and_reconciliation(pools):
    union, identity = tr.compose_union([pools["dev1"], pools["dev2"]])
    sizes = {n: len(p["flat42"]["example_id"]) for n, p in pools.items()}
    assert len(union.y) == sum(sizes.values())
    assert union.source.tolist() == ["dev1"] * sizes["dev1"] + ["dev2"] * sizes["dev2"]
    roots = {n: {r["root_id"]: r for r in p["roots"]} for n, p in pools.items()}
    for i, eid in enumerate(union.example_id.tolist()):
        pool = pools[union.source[i]]
        row, root, slot, y = _pool_rows(pool)[eid]
        assert union.source_row[i] == row and union.root_id[i] == root and union.slot[i] == slot
        assert union.x[i].tobytes() == pool["flat42"]["x"][row].tobytes()  # 42 floats, in order
        assert (np.isnan(union.y[i]) and y is None) or union.y[i] == y
        stored = roots[union.source[i]][root]
        assert union.split[i] == stored["split"] and union.family_id[i] == stored["family_id"]
    combined, by_pool = union.report["combined"], union.report["pools"]
    assert by_pool == {n: tr.build_table(p).report for n, p in pools.items()}
    for split in tr.SPLITS:
        for key in ("admitted_roots", "examples", "labelled", "technical", "incomplete_pairs"):
            assert combined[split][key] == by_pool["dev1"][split][key] + by_pool["dev2"][split][key]
        assert combined[split]["examples"] == int((union.split == split).sum())
    assert combined["train"]["admitted_roots"] == 24 + 20
    assert [p["dataset_id"] for p in identity["pools"]] == ["dev1", "dev2"]
    assert identity["pilot"] == pools["dev1"]["identity"]["declared_predecessors"][0]


def test_union_order_does_not_depend_on_the_caller(pools):
    a, ida = tr.compose_union([pools["dev1"], pools["dev2"]])
    b, idb = tr.compose_union([pools["dev2"], pools["dev1"]])
    for attr in ("x", "example_id", "root_id", "family_id", "split", "slot", "source"):
        assert np.array_equal(getattr(a, attr), getattr(b, attr))
    assert np.array_equal(a.y, b.y, equal_nan=True) and ida == idb
    for name in ("dev1", "dev2"):  # within a pool, stored projection order
        assert a.source_row[a.source == name].tolist() == list(range((a.source == name).sum()))


def test_technical_rows_and_incomplete_pairs_are_kept_unlabelled():
    dev2 = make_pool("dev2", technical=((0, 1),), inadmissible=(3,))
    union, _ = tr.compose_union([make_pool("dev1"), dev2])
    report = union.report["combined"]["train"]
    assert report["technical"] == 1 and report["incomplete_pairs"] == 1
    assert report["inadmissible_roots"] == 1
    assert int((~union.labelled).sum()) == 1
    assert union.example_id[~union.labelled].tolist() == ["dev2-0000/a1"]


def _rename(raw, old, new):
    for row in raw["roots"]:
        if row["family_id"] == old:
            row["family_id"] = new


@pytest.mark.parametrize("what", ["example", "family"])
def test_cross_pool_collisions_are_refused(what):
    dev1 = make_pool("dev1")
    if what == "example":  # the same ids in both pools (roots and families collide too)
        dev2 = make_pool("dev2", prefix="dev1")
        match = "example_id 'dev1-0000/a0' occurs in both dev1 and dev2"
    else:  # one dev2 train family reuses a dev1 train family's id
        dev2 = make_pool("dev2")
        _rename(dev2, "dev2-0001", "dev1-0001")
        match = "family_id 'dev1-0001' occurs in both"
    with pytest.raises(DatasetError, match=match):
        tr.compose_union([dev1, dev2])


def _identity(name, **changes):
    raw = make_pool(name)
    raw["identity"].update(changes)
    return raw


@pytest.mark.parametrize(
    "dev1, dev2, match",
    [
        (lambda: make_pool("dev1"), lambda: make_pool("dev1"), "supplied twice"),
        (lambda: make_pool("dev1"), lambda: None, r"union is \['dev1', 'dev2'\], not \['dev1'\]"),
        (
            lambda: make_pool("dev1"),
            lambda: _identity("dev2", dataset_id="dev3"),
            r"not \['dev1', 'dev3'\]",
        ),
        (lambda: _identity("dev1", role="final"), lambda: make_pool("dev2"), "not development"),
        (
            lambda: make_pool("dev1"),
            lambda: _identity("dev2", predecessors=["pilot"]),
            "validated with predecessors",
        ),
        (lambda: _identity("dev1", config_id="9" * 64), lambda: make_pool("dev2"), "planned on"),
        (lambda: _identity("dev1", plan_sha256="9" * 64), lambda: make_pool("dev2"), "planned on"),
        (
            lambda: _identity(
                "dev1", declared_predecessors=[{"dataset_id": "pilot", "config_id": "x"}]
            ),
            lambda: make_pool("dev2"),
            "different pilots",
        ),
        (lambda: make_pool("dev1"), lambda: _identity("dev2", split_salt="other"), "salts"),
    ],
)
def test_incompatible_pools_are_refused(dev1, dev2, match):
    raws = [r for r in (dev1(), dev2()) if r is not None]
    with pytest.raises(DatasetError, match=match):
        tr.compose_union(raws)


@pytest.mark.parametrize("damage", ["version", "names"])
def test_a_pool_with_another_representation_is_refused(damage):
    dev2 = make_pool("dev2")
    if damage == "version":
        dev2["flat42"]["version"] = np.array(2, dtype="<i8")
    else:
        dev2["flat42"]["names"] = dev2["flat42"]["names"][::-1].copy()
    with pytest.raises(DatasetError, match="flat42 is not version 1"):
        tr.compose_union([make_pool("dev1"), dev2])


def test_union_fitting_record_and_reproduction_rules():
    union = tr.fitting_record(tr.SPEC, tr.UNION_KIND)
    assert union["repetitions"] == 5 and union["configuration"] == [64, 0.0]
    assert union["patience"] == 25 and union["max_epochs"] == 300 and union["lr"] == 1e-3
    assert not {"grid", "fractions", "timing_limit_s", "delta"} & set(union)
    dev1 = tr.fitting_record(tr.SPEC)
    assert {"grid", "fractions", "timing_limit_s", "delta"} <= set(dev1)
    assert tr.ALLOWED_REPETITIONS == {"dev1": (3, 5), "dev-union": (5,)}
