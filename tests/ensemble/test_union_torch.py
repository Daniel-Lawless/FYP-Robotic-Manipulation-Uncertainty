"""dev-union fixed refit: leakage, fixed repetitions, outputs, reload, replay and protection
(skipped in the lightweight CI)."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from conftest import make_pool  # noqa: E402

from robot_uncertainty.dataset.files import DatasetError, load_npz, read_bytes  # noqa: E402
from robot_uncertainty.ensemble import flat  # noqa: E402
from robot_uncertainty.ensemble import training as tr  # noqa: E402

TINY = tr.Settings(patience=2, max_epochs=4)  # five members, as the protocol fixes


@pytest.fixture(autouse=True)
def deterministic():
    flat.configure_runtime()


def _union(pools):
    return tr.compose_union([pools["dev1"], pools["dev2"]])


def _same_fits(a, b):
    return all(
        fa.repetition == fb.repetition
        and ma.train_loss == mb.train_loss
        and ma.validation_loss == mb.validation_loss
        and all(torch.equal(ma.state_dict[k], mb.state_dict[k]) for k in ma.state_dict)
        for fa, fb in zip(a["retained"], b["retained"], strict=True)
        for ma, mb in zip(fa.members, fb.members, strict=True)
    )


def test_fixed_refit_is_five_default_ensembles_even_below_the_comparator(pools, monkeypatch):
    monkeypatch.setattr(tr.sig, "constant_nll", lambda prevalence, y: 0.0)  # cannot be beaten
    table, identity = _union(pools)
    result = tr.run_union(table, identity, TINY)
    refit = result["union_refit"]
    assert not refit["base_rate_descriptive"]["beats_comparator"]  # reported, nothing acts
    assert [f.repetition for f in result["retained"]] == [0, 1, 2, 3, 4]
    assert result["fits"] == result["retained"]  # no curve, grid or extra fits
    assert {(f.width, f.weight_decay, f.fraction) for f in result["fits"]} == {(64, 0.0, 1)}
    assert [[m.seeds["spawn_key"] for m in f.members] for f in result["fits"]] == [
        [[0, r, k] for k in range(5)] for r in range(5)
    ]
    assert result["logits"].shape == (5, len(table.y), 5)
    assert len(result["metrics"]) == 5 and refit["repetitions"] == 5


def test_training_only_scaler_and_calibration_shift_exclusion(pools):
    table, identity = _union(pools)
    base = tr.run_union(table, identity, TINY)
    train = (table.split == "train") & table.labelled
    scaler = base["scalers"][1]
    np.testing.assert_array_equal(scaler.mean, table.x[train].mean(axis=0))  # both pools
    for name in ("dev1", "dev2"):
        alone = table.x[train & (table.source == name)].mean(axis=0)
        assert not np.array_equal(scaler.mean, alone)
    # Change every calibration and dev_shift input and label in both pools.
    for raw in pools.values():
        rows = {r["root_id"]: r["split"] for r in raw["roots"]}
        for e, o in zip(raw["examples"], raw["outcomes"], strict=True):
            if rows[e["root_id"]] in ("calibration", "dev_shift"):
                raw["flat42"]["x"][e["projection_row"], :6] += 7.0
                o["status"], o["y"] = ("failure", 0) if o["y"] == 1 else ("success", 1)
    perturbed_table, _ = _union(pools)
    perturbed = tr.run_union(perturbed_table, identity, TINY)
    held_out = np.isin(table.split, ["calibration", "dev_shift"])
    assert _same_fits(base, perturbed)
    np.testing.assert_array_equal(perturbed["scalers"][1].mean, scaler.mean)
    assert np.array_equal(base["logits"][:, ~held_out], perturbed["logits"][:, ~held_out])
    assert not np.array_equal(base["logits"][:, held_out], perturbed["logits"][:, held_out])


def test_unsupported_validation_rows_are_predicted_but_not_used(pools):
    # Columns 6-11 are constant in training, so departing on one makes a row unsupported.
    dev2 = pools["dev2"]
    split = {r["root_id"]: r["split"] for r in dev2["roots"]}
    odd = next(e for e in dev2["examples"] if split[e["root_id"]] == "validation")
    dev2["flat42"]["x"][odd["projection_row"], 6] += 1.0
    table, identity = _union(pools)
    base = tr.run_union(table, identity, TINY)
    refit = base["union_refit"]
    labelled_val = int(((table.split == "validation") & table.labelled).sum())
    assert refit["validation_unsupported_excluded"] == 1
    assert refit["checkpoint_validation_rows"] == labelled_val - 1
    assert refit["checkpoint_validation_rows_by_pool"]["dev2"] == 20 - 1
    row = int(np.flatnonzero(table.example_id == odd["example_id"])[0])
    assert np.all(np.isfinite(base["logits"][:, row]))  # still predicted
    assert all(m["validation"]["n"] == labelled_val - 1 for m in base["metrics"])
    outcome = next(o for o in dev2["outcomes"] if o["example_id"] == odd["example_id"])
    outcome["status"], outcome["y"] = ("failure", 0) if outcome["y"] == 1 else ("success", 1)
    flipped_table, _ = _union(pools)
    assert _same_fits(base, tr.run_union(flipped_table, identity, TINY))


def _reader(pools, seen=None):
    def read(path, predecessors):
        if seen is not None:
            seen.append((path.name, sorted(predecessors)))
        return pools[path.name]

    return read


def _union_command(tmp_path, pools, out, **kwargs):
    return tr.run_command(
        tr.UNION_KIND,
        tmp_path / "dev1",
        out,
        pilot=tmp_path / "pilot",
        dev2=tmp_path / "dev2",
        reader=_reader(pools, kwargs.pop("seen", None)),
        settings=TINY,
        protect=(),
        **kwargs,
    )


@pytest.fixture(scope="module")
def union_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("union")
    pools = {name: make_pool(name) for name in ("dev1", "dev2")}
    seen = []
    out = root / "models" / "flat42-dev-union"
    _union_command(root, pools, out, seen=seen)
    return out, pools, seen


def test_union_outputs_reload_and_record_provenance(union_run):
    out, pools, seen = union_run
    assert seen == [("dev1", ["pilot"]), ("dev2", ["dev1", "pilot"])]  # one guarded read each
    table, _ = _union(pools)
    pred = load_npz(read_bytes(out / "predictions.npz"))
    assert pred["source_dataset"].tolist() == table.source.tolist()
    assert pred["source_row"].tolist() == table.source_row.tolist()
    assert pred["example_id"].tolist() == table.example_id.tolist()
    assert pred["logits"].shape == (5, len(table.y), 5)
    assert pred["repetitions"].tolist() == [0, 1, 2, 3, 4]
    for r in range(5):
        z = tr.load_ensemble(out, repetition=r).logits(table.x)
        assert z.tobytes() == pred["logits"][r].tobytes()
    config = json.loads((out / "run_config.json").read_text())
    assert config["kind"] == "dev-union" and config["repetitions"] == 5
    assert config["training"] == tr.fitting_record(TINY, tr.UNION_KIND)
    assert [p["dataset_id"] for p in config["dataset"]["pools"]] == ["dev1", "dev2"]
    assert config["dataset"]["row_order"] == tr.UNION_ROW_ORDER
    assert config["architecture"]["parameters_per_member"] == 6977
    assert len(config["checkpoints"]) == 25
    summary = json.loads((out / "summary.json").read_text())
    assert set(summary["reconciliation"]) == {"pools", "combined"}
    assert summary["reconciliation"]["combined"]["train"]["examples"] == 2 * (24 + 20)
    assert summary["union_refit"]["training_rows_by_pool"] == {"dev1": 48, "dev2": 40}
    assert set(summary["unsupported_by_pool"]) == {"dev1", "dev2"}
    assert summary["selection"] is None and summary["pilot_check"] is None
    assert len(summary["selected_epochs"]) == 5 and len(summary["retained_metrics"]) == 5
    histories = json.loads((out / "histories.json").read_text())
    assert len(histories) == 5 and all(h["retained_100_percent_ensemble"] for h in histories)


def _cli(monkeypatch, pools, argv):
    monkeypatch.setattr(tr, "read_validated", _reader(pools))
    monkeypatch.setattr(tr, "SPEC", TINY)
    return tr.main([str(a) for a in argv])


def _argv(tmp_path, out):
    return [
        "dev-union",
        "--pilot",
        tmp_path / "pilot",
        "--dev1",
        tmp_path / "dev1",
        "--dev2",
        tmp_path / "dev2",
        "--out-dir",
        out,
    ]


def test_union_replay_through_the_cli_is_identical(union_run, tmp_path, monkeypatch):
    out, pools, _ = union_run
    replay = tmp_path / "replay"
    argv = [*_argv(tmp_path, replay), "--reproduce-config", out / "run_config.json"]
    assert _cli(monkeypatch, pools, argv) == 0
    report = json.loads((replay / "reproduction.json").read_text())
    assert report["identical"] and report["source_rows_identical"]
    assert report["logits_identical"] and report["selected_epochs_equal"]


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r.update(kind="dev1"),
        lambda r: r.update(repetitions=3),
        lambda r: r["training"].update(patience=25),
        lambda r: r["dataset"]["pools"][1].update(plan_sha256="0" * 64),
        lambda r: r["dataset"]["pools"].reverse(),
        lambda r: r["dataset"].update(pools=r["dataset"]["pools"][:1]),
        lambda r: r["dataset"].update(union=["dev2", "dev1"]),
        lambda r: r["dataset"].pop("union"),
        lambda r: r["dataset"]["pilot"].update(config_id="0" * 64),
        lambda r: r["dataset"]["pilot"].update(plan_sha256="0" * 64),
        lambda r: r["dataset"].update(row_order="pools in caller order"),
    ],
)
def test_incompatible_union_record_is_refused_before_fitting(
    union_run, tmp_path, monkeypatch, change
):
    out, pools, _ = union_run
    record = json.loads((out / "run_config.json").read_text())
    change(record)
    bad = tmp_path / "original" / "run_config.json"
    bad.parent.mkdir()
    bad.write_text(json.dumps(record))

    def never(*args, **kwargs):
        raise AssertionError("fitted despite an incompatible record")

    monkeypatch.setattr(tr, "run_union", never)
    argv = [*_argv(tmp_path, tmp_path / "replay"), "--reproduce-config", bad]
    assert _cli(monkeypatch, pools, argv) == tr.EXIT_ERROR


def test_dev1_record_is_refused_by_a_union_replay(union_run, tmp_path):
    out, pools, _ = union_run
    with pytest.raises(DatasetError, match="reproduced record's kind"):
        tr.check_record(json.loads((out / "run_config.json").read_text()), TINY, "dev1")


@pytest.mark.parametrize(
    "argv",
    [
        ["dev-union", "--dataset", "x", "--pilot", "p", "--dev1", "a", "--dev2", "b"],
        ["dev-union", "--pilot", "p", "--dev1", "a"],
        ["dev1", "--dataset", "x", "--pilot", "p", "--dev2", "b"],
        ["pilot-smoke", "--dev1", "a"],
    ],
)
def test_cli_arguments_belong_to_their_command(argv, tmp_path):
    with pytest.raises(SystemExit) as stop:
        tr.main([*argv, "--out-dir", str(tmp_path / "never")])
    assert stop.value.code == 2 and not (tmp_path / "never").exists()


def test_union_outputs_are_refused_inside_every_source_and_retained_artifact(tmp_path):
    def never(*args):
        raise AssertionError("read before the output location was accepted")

    bundles = {n: tmp_path / f"{n}-v1" for n in ("pilot", "dev1", "dev2")}
    for bundle in bundles.values():
        (bundle / "dataset").mkdir(parents=True)
    retained = tmp_path / "models" / "flat42-dev1.old"
    retained.mkdir(parents=True)
    alias = tmp_path / "dev2-alias"
    alias.symlink_to(bundles["dev2"] / "dataset")
    for out in (
        bundles["dev1"] / "models",
        bundles["dev2"] / "dataset" / "fresh" / "deep",
        alias / "fresh",
        bundles["pilot"] / "x",
        retained / "union",
    ):
        with pytest.raises(DatasetError, match="protected"):
            tr.run_command(
                tr.UNION_KIND,
                bundles["dev1"] / "dataset",
                out,
                pilot=bundles["pilot"] / "dataset",
                dev2=bundles["dev2"] / "dataset",
                reader=never,
                protect=(retained,),
                immutable=tuple(bundles.values()),
            )
        assert not out.exists() and not out.resolve().exists()
    names = [p.name for p in tr.RETAINED_OUTPUTS]
    assert {"flat42-dev1.0Bsb8prD", "flat42-pilot-smoke.NFJnW3JQ"} <= set(names)
    assert tr.IMMUTABLE_DATASETS[-1].name == "dev2-v1.vH246rAT"


def test_historical_dev1_record_still_passes_the_replay_preflight():
    record = tr.Path.home() / "fyp-data/m2/models/flat42-dev1.0Bsb8prD/run_config.json"
    if not record.exists():
        pytest.skip("the retained Dev1 run is not on this machine")
    historical = json.loads(record.read_text())  # read only
    tr.check_record(historical, tr.SPEC, "dev1")
    # A fresh guarded read now also carries the plan hash and declared predecessors; the
    # historical record lacks them and must still match on the Dev1 identity fields.
    fresh = {**historical["dataset"], "plan_sha256": "x" * 64, "declared_predecessors": []}
    tr.check_identity(historical, fresh)
    with pytest.raises(DatasetError, match="manifest_deterministic_sha256"):
        tr.check_identity(historical, {**fresh, "manifest_deterministic_sha256": "0" * 64})


class _Accepted(Exception):
    """Raised by a reader: the output location passed every protection check."""


def test_outputs_inside_an_unlisted_completed_run_are_refused(union_run, tmp_path, monkeypatch):
    from robot_uncertainty.analysis.outputs import tree_digest

    run, _, _ = union_run  # a completed run in neither RETAINED_OUTPUTS nor a replay
    before = tree_digest(run)
    alias = tmp_path / "run-alias"
    alias.symlink_to(run)

    def never(*args, **kwargs):
        raise AssertionError("loaded or fitted inside a completed run")

    monkeypatch.setattr(tr, "run_union", never)
    for kind, out in (
        (tr.UNION_KIND, run / "fresh" / "deep"),
        (tr.UNION_KIND, alias / "fresh"),
        ("dev1", run / "checkpoints" / "new"),
        ("pilot-smoke", alias / "preprocessing" / "x"),
    ):
        with pytest.raises(DatasetError, match="protected trainer run"):
            tr.run_command(
                kind,
                tmp_path / "dev1",
                out,
                pilot=None if kind == "pilot-smoke" else tmp_path / "pilot",
                dev2=tmp_path / "dev2" if kind == tr.UNION_KIND else None,
                reader=never,
                protect=(),
            )
        assert not out.resolve().exists()
    assert tree_digest(run) == before  # the run is byte-identical

    def accepted(*args):
        raise _Accepted

    fresh = tmp_path / "models" / "flat42-dev-union.Ab12Cd34"  # as mktemp -d leaves it
    fresh.mkdir(parents=True)
    with pytest.raises(_Accepted):
        tr.run_command(
            tr.UNION_KIND,
            tmp_path / "dev1",
            fresh,
            pilot=tmp_path / "pilot",
            dev2=tmp_path / "dev2",
            reader=accepted,
            protect=(),
        )
