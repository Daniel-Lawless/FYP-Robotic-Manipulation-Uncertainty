"""M3.3 frozen search manifest, deterministic selection, schedule and stage orchestration
(synthetic scores and tiny fixtures; needs PyTorch for the stage runs)."""

import dataclasses
import itertools
import math

import numpy as np
import pytest
import relational_synthetic as S

from robot_uncertainty.dataset.files import DatasetError, IntegrityError, dumps, loads, read_bytes
from robot_uncertainty.ensemble import relational as rel
from robot_uncertainty.ensemble import search
from robot_uncertainty.ensemble import signals as sig
from robot_uncertainty.stochastic import devplan

# --- manifest ---------------------------------------------------------------------------------


def test_manifest_has_four_anchors_and_eight_unique_random_configurations():
    m = search.create_manifest(20261204)
    configs = search.check_manifest(m)
    assert len(configs) == 12 and len(set(configs)) == 12
    origins = [e["origin"] for e in m["configurations"]]
    assert origins == ["anchor"] * 4 + ["random"] * 8
    anchors = list(configs.values())[:4]
    assert [(c.layer_norm, c.include_count) for c in anchors] == [
        (False, False),
        (False, True),
        (True, False),
        (True, True),
    ]
    assert all(
        dataclasses.replace(c, layer_norm=False, include_count=False) == rel.DEFAULT_CONFIG
        for c in anchors
    )
    for c in list(configs.values())[4:]:
        assert c.embedding_dim in (16, 32, 64) and c.encoder_width == c.head_width in (64, 128)
        assert c.encoder_depth == c.head_depth == 2 and 3e-4 <= c.learning_rate <= 3e-3
        assert c.weight_decay in (0.0, 1e-4) and c.batch_size == 128
    assert m["schedule"]["total"] == 129


def test_frozen_manifest_reproduces_and_replays_from_its_values():
    a, b = dumps(search.create_manifest(7)), dumps(search.create_manifest(7))
    assert a == b and a != dumps(search.create_manifest(8))
    m = loads(a)
    configs = search.check_manifest(m)
    # replay reads the recorded values (learning rates included) without redrawing
    for e, c in zip(m["configurations"], configs.values(), strict=True):
        assert c.as_json() == e["config"] and c.config_id == e["config_id"]


def test_duplicate_draws_are_rejected(monkeypatch):
    unique = [
        dataclasses.replace(rel.DEFAULT_CONFIG, learning_rate=1e-3 + i * 1e-5, embedding_dim=16)
        for i in range(1, 4)
    ]
    draws = iter([rel.DEFAULT_CONFIG] + unique * 3)
    seen = []

    def draw(rng):
        c = next(draws)
        seen.append(c)
        return c

    monkeypatch.setattr(search, "draw_config", draw)
    with pytest.raises(StopIteration):  # only 3 unique non-anchor draws exist
        search.create_manifest(1)
    assert seen[0] == rel.DEFAULT_CONFIG  # the anchor duplicate was rejected, not kept


@pytest.mark.parametrize(
    "edit",
    [
        lambda m: m["configurations"].append(m["configurations"][-1]),
        lambda m: m["configurations"][5].update(config_id="0" * 64),
        lambda m: m["configurations"][5]["config"].update(dropout=0.1),
        lambda m: m["configurations"][6]["config"].update(learning_rate=0.01),
        lambda m: m["configurations"][2]["config"].update(learning_rate=0.002),
        lambda m: m["configurations"][7].update(origin="anchor"),
        lambda m: m["configurations"][8].update(m["configurations"][9] | {"index": 8}),
        lambda m: m.update(format="other"),
        # top-level fields: exact key set, types, accounting and the fixed declarations
        lambda m: m.update(note="extra"),
        lambda m: m.pop("schedule"),
        lambda m: m.pop("methodology"),
        lambda m: m.update(search_seed=True),
        lambda m: m.update(search_seed="3"),
        lambda m: m.update(search_seed=-1),
        lambda m: m.update(search_seed=3.0),
        lambda m: m.update(draws=9),
        lambda m: m.update(draws=8.0),
        lambda m: m.update(rejected_duplicates=-1, draws=7),
        lambda m: m.update(tolerance_nats_per_example=0.01),
        lambda m: m.update(tolerance_nats_per_example=None),
        lambda m: m["seed_derivation"].update(entropy=1),
        lambda m: m["search_space"].update(widths=[64, 256]),
        lambda m: m["methodology"]["screening"].update(members=3),
        lambda m: m["methodology"].update(selection_operator="lowest AUROC"),
        lambda m: m["schedule"].update(total=130),
        lambda m: m["settings"].update(patience=0),
        lambda m: m["settings"].update(patience=True),
        lambda m: m["settings"].update(max_epochs="300"),
        lambda m: m["settings"].update(optimiser="SGD"),
        lambda m: m["settings"].update(extra=1),
    ],
)
def test_malformed_manifests_are_refused(edit):
    m = loads(dumps(search.create_manifest(3)))
    edit(m)
    with pytest.raises((IntegrityError, rel.ConfigError)):
        search.check_manifest(m)


def test_the_scientific_seed_manifest_is_unchanged_and_declares_its_methodology():
    m = search.create_manifest(20261204)
    assert [e["config_id"][:16] for e in m["configurations"]] == [
        "83ce2d9ba38ea4d1",
        "f1c14eb202400253",
        "d459506569929dca",
        "7a82fa7af8367586",
        "e9c6368c78a821f9",
        "02e397e7d0a140cf",
        "71789bf035c3e9b2",
        "3c5fc5660177cadf",
        "d3ec287e729571ca",
        "1bc9c99fd78a7636",
        "239378d8d1afc1b4",
        "b73469e67e1e1321",
    ]
    assert (m["draws"], m["rejected_duplicates"]) == (8, 0)
    assert set(m) == search.MANIFEST_FIELDS and m["methodology"] == search.methodology()
    assert m["settings"] == rt_settings_json()


def rt_settings_json():
    from robot_uncertainty.ensemble import relational_training as rt_

    return loads(dumps(rt_.SPEC.as_json()))


# --- the selection operator -------------------------------------------------------------------


def test_tolerance_is_a_set_rule_not_a_nontransitive_comparator():
    # a ~ b (0.0015 apart) and b ~ c, but not a ~ c: a pairwise "within tolerance, then
    # fewer parameters" comparator would cycle (c < b < a < c); the operator does not.
    scores = {"a": 0.5000, "b": 0.5015, "c": 0.5030}
    params = {"a": 300, "b": 200, "c": 100}
    for order in itertools.permutations(scores):
        rec = search.select_one({k: scores[k] for k in order}, params, order)
        assert rec["chosen"] == "b" and rec["near_tie"] == ["a", "b"]
    assert search.select_one(scores, {"a": 5, "b": 5, "c": 1}, ["b", "a"])["chosen"] == "a"
    with pytest.raises(search.IncompleteSearch):
        search.select_one({"a": math.nan, "b": 0.1}, params, ["a", "b"])
    with pytest.raises(ValueError):
        search.select_one(scores, params, [])


def _configs(combos):
    out = {}
    for i, (ln, count) in enumerate(combos):
        c = dataclasses.replace(
            rel.DEFAULT_CONFIG, layer_norm=ln, include_count=count, learning_rate=1e-3 + i * 1e-6
        )
        out[c.config_id] = c
    return out


def test_shortlist_is_three_distinct_with_the_diversity_rule():
    configs = _configs([(False, False)] * 3 + [(True, True)] * 2)
    ids = list(configs)
    scores = dict(zip(ids, [0.40, 0.41, 0.42, 0.50, 0.60], strict=True))
    rec = search.shortlist(scores, configs)
    assert rec["shortlist"] == [ids[0], ids[1], ids[3]]  # third forced to differ
    assert rec["decisions"][2]["diversity_rule"] == "applied"
    same = _configs([(False, True)] * 4)
    ids = list(same)
    rec = search.shortlist(dict(zip(ids, [0.3, 0.31, 0.32, 0.33], strict=True)), same)
    assert rec["shortlist"] == ids[:3] and "no differing" in rec["decisions"][2]["diversity_rule"]
    with pytest.raises(search.IncompleteSearch):
        search.shortlist(dict(zip(ids[:3], [0.3, 0.31, 0.32], strict=True)), same)


def test_screening_ranks_by_the_probability_ensemble_nll():
    y = np.array([1.0, 0.0] * 50)
    # x: two confident members that disagree (poor individually, good on average)
    good = 4.0 * (2 * y - 1)
    x = [
        np.where(np.arange(100) % 4 < 2, good, -good * 0.2),
        np.where(np.arange(100) % 4 < 2, -good * 0.2, good),
    ]
    w = [0.6 * (2 * y - 1), 0.6 * (2 * y - 1)]
    configs = {"x": None, "w": None}
    scores = search.screening_scores({"x": x, "w": w}, configs, y)
    member = {k: float(np.mean(sig.member_nll(np.stack(v, 1), y))) for k, v in (("x", x), ("w", w))}
    assert scores == {k: sig.ensemble_nll(np.stack(v, 1), y) for k, v in (("x", x), ("w", w))}
    assert (scores["x"] < scores["w"]) != (member["x"] < member["w"])  # the rankings differ
    with pytest.raises(search.IncompleteSearch):
        search.screening_scores({"x": x, "w": w[:1]}, configs, y)


def test_selection_averages_repetition_nlls_not_a_pooled_ensemble():
    rng = np.random.default_rng(0)
    y = (rng.random(80) < 0.7).astype(float)
    reps = {r: [rng.normal(1, 2, 80) for _ in range(5)] for r in range(2)}
    out = search.selection_scores({"a": reps}, ["a"], y)["a"]
    per = [sig.ensemble_nll(np.stack(reps[r], 1), y) for r in range(2)]
    assert out["per_repetition"] == per and out["mean"] == pytest.approx(np.mean(per))
    pooled = sig.ensemble_nll(np.stack(reps[0] + reps[1], 1), y)
    assert out["mean"] != pytest.approx(pooled)
    with pytest.raises(search.IncompleteSearch):
        search.selection_scores({"a": {0: reps[0], 1: reps[1][:4]}}, ["a"], y)


# --- schedule and seeds -------------------------------------------------------------------------


def test_schedule_is_129_fits_without_duplicate_full_data_fits():
    ids = [f"c{i:02d}" for i in range(12)]
    s = search.programme_schedule(ids, ids[:3], "c05")
    stages = [f.stage for f in s]
    assert len(s) == 129 and {k: stages.count(k) for k in set(stages)} == {
        "screening": 24,
        "selection": 30,
        "final": 25,
        "curve": 50,
    }
    curve = [f for f in s if f.stage == "curve"]
    assert {f.training_subset for f in curve} == {525, 1050}
    full = [
        (f.config, f.training_subset, f.repetition, f.member)
        for f in s
        if f.stage in ("final", "curve")
    ]
    assert len(set(full)) == len(full) == 75


def test_seed_phases_are_separated_and_deliberately_paired():
    ids = [f"c{i:02d}" for i in range(12)]
    s = search.programme_schedule(ids, ids[:3], "c05")
    by = {}
    for f in s:
        by.setdefault(f.stage, []).append(f)
    screening = {(f.config, f.member): f.seeds for f in by["screening"]}
    assert all(screening[(c, k)] == screening[(ids[0], k)] for c in ids for k in range(2))
    selection = {(f.config, f.repetition, f.member): f.seeds for f in by["selection"]}
    assert all(
        selection[(c, r, k)] == selection[(ids[0], r, k)]
        for c in ids[:3]
        for r in range(2)
        for k in range(5)
    )
    final = {(f.repetition, f.member): f.seeds for f in by["final"]}
    for f in by["curve"]:
        assert f.seeds == final[(f.repetition, f.member)]  # paired with the final repetitions
    final_values = {v for d in final.values() for v in (d["init_seed"], d["order_seed"])}
    other = {
        v
        for d in [*screening.values(), *selection.values(), rel.model_seeds("acceptance", 0, 0)]
        for v in (d["init_seed"], d["order_seed"])
    }
    assert not final_values & other and len(final_values) == 50
    sel_values = [
        v
        for d in {k[1:]: d for k, d in selection.items()}.values()
        for v in (d["init_seed"], d["order_seed"])
    ]
    assert len(set(sel_values)) == 20  # 2 repetitions x 5 members, both streams distinct


# --- stage orchestration on tiny synthetic data -------------------------------------------------

torch = pytest.importorskip("torch")
from robot_uncertainty.ensemble import flat  # noqa: E402
from robot_uncertainty.ensemble import relational_training as rt  # noqa: E402

TINY = rt.Settings(patience=2, max_epochs=3)


@pytest.fixture
def tiny(monkeypatch, tmp_path):
    flat.configure_runtime()
    spec = S.spec(
        per_split=(("training", 4), ("validation", 2), ("calibration", 2)), subsets=(1, 2, 4)
    )
    monkeypatch.setitem(devplan.SPECS, S.STUDY, spec)
    monkeypatch.setattr(search, "FULL_SUBSET", 4)
    monkeypatch.setattr(search, "CURVE_SUBSETS", (1, 2))
    monkeypatch.setattr(search, "BOOTSTRAP_REPLICATES", 50)
    ds = S.make_dataset(spec, seed=5)
    calls = []
    from robot_uncertainty.stochastic import devset

    real_batch = devset.batch

    def batch(ds_, idx):
        calls.extend(int(i) for i in idx)
        return real_batch(ds_, idx)

    monkeypatch.setattr(devset, "batch", batch)
    ws = search.Workspace(ds, dict(S.IDENTITY), rt.reconcile(ds), {"runtime": "test"}, TINY)
    search.write_manifest(tmp_path / "programme", 11, TINY)
    return {
        "ds": ds,
        "ws": ws,
        "programme": search.Programme.open(tmp_path / "programme"),
        "calls": calls,
    }


def test_stages_run_in_order_freeze_records_and_never_touch_calibration(tiny):
    p, ws = tiny["programme"], tiny["ws"]
    with pytest.raises(search.IncompleteSearch, match="screening"):
        search.run_selection(p, ws)
    with pytest.raises(search.IncompleteSearch, match="screening"):
        search.run_final(p, ws)  # the whole predecessor chain is validated
    screening = search.run_screening(p, ws)
    assert len(screening["shortlist"]["shortlist"]) == 3 and len(screening["scores"]) == 12
    assert sum(len(v) for v in screening["fits"].values()) == 24
    selection = search.run_selection(p, ws)
    assert selection["chosen"]["config_id"] in screening["shortlist"]["shortlist"]
    assert selection["decision"]["chosen"] == selection["chosen"]["config_id"]
    final = search.run_final(p, ws)
    assert len(final["repetitions"]) == 5 and all(
        v["members"] == 5 for v in final["repetitions"].values()
    )
    curve = search.run_curve(p, ws)
    assert set(curve["ensemble_validation_nll"]) == {"1", "2", "4"}
    assert curve["ensemble_validation_nll"]["4"] == [
        final["repetitions"][str(r)]["all"]["ensemble_nll"] for r in range(5)
    ]
    fit_dirs = [d for d in p.root.rglob("fit.json")]
    assert len(fit_dirs) == 129
    # rerunning a stage reuses every fit and reproduces the frozen record exactly
    assert search.run_screening(p, ws) == loads(read_bytes(p.root / "screening" / "result.json"))
    calibration = set(
        np.flatnonzero([m["split"] == "calibration" for m in tiny["ds"].metadata["examples"]])
    )
    assert tiny["calls"] and not set(tiny["calls"]) & calibration
    # curve fits share the final seeds but not the final preprocessing
    a = rt.read_fit(p.root / "curve/fits/subset1/r2m3").identity
    b = rt.read_fit(p.root / "final/fits/r2m3").identity
    assert a["seeds"] == b["seeds"] and a["preprocessing_sha256"] != b["preprocessing_sha256"]
    assert a["experiment"]["training_subset"] == 1 and b["experiment"]["training_subset"] == 4


def test_a_failed_fit_leaves_the_search_incomplete(tiny, monkeypatch):
    p, ws = tiny["programme"], tiny["ws"]
    real = rt.train_member
    count = {"n": 0}

    def flaky(*a, **k):
        count["n"] += 1
        if count["n"] == 5:
            raise ValueError("non-finite training loss at epoch 1")
        return real(*a, **k)

    monkeypatch.setattr(rt, "train_member", flaky)
    with pytest.raises(ValueError):
        search.run_screening(p, ws)
    assert not (p.root / "screening" / "result.json").exists()
    assert list(p.root.rglob("*.failed-0"))
    with pytest.raises(DatasetError, match="recovery"):
        search.run_screening(p, ws)
    with pytest.raises(search.IncompleteSearch):
        search.run_selection(p, ws)
    record = search.run_screening(p, ws, recover=True)  # identical settings and seeds
    assert len(record["scores"]) == 12 and list(p.root.rglob("*.failed-0"))


def test_frozen_records_and_manifests_are_bound(tiny):
    p = tiny["programme"]
    (p.root / "screening").mkdir()
    (p.root / "screening" / "result.json").write_bytes(dumps({"manifest_sha256": "0" * 64}))
    with pytest.raises(IntegrityError, match="another manifest"):
        search.run_selection(p, tiny["ws"])


def test_cli_commands_on_synthetic_data(tiny, tmp_path, monkeypatch, capsys):
    from robot_uncertainty.ensemble import relational_cli as cli

    for v in rt.THREAD_VARIABLES:
        monkeypatch.setenv(v, "1")
    opener = S.opener(tiny["ds"])
    assert cli.main(["manifest", "--out", str(tmp_path / "m2"), "--search-seed", "3"]) == 0
    assert (tmp_path / "m2" / "manifest.json").exists() and len(
        list((tmp_path / "m2").iterdir())
    ) == 1
    assert cli.main(["manifest", "--out", str(tmp_path / "m2"), "--search-seed", "3"]) == 1
    dataset = str(tmp_path / "synthetic-dataset")  # never read: the opener supplies the data
    args = ["fit", "--dataset", dataset, "--out", str(tmp_path / "fit"), "--members", "2"]
    assert cli.main([*args, "--subset", "4", "--max-epochs", "3"], opener=opener) == 0
    fits = [str(tmp_path / "fit" / f"r0m{k}") for k in range(2)]
    out = ["--dataset", dataset]
    assert (
        cli.main(["predict", "--fit", *fits, "--out", str(tmp_path / "pred"), *out], opener=opener)
        == 0
    )
    report = loads(read_bytes(tmp_path / "pred" / "report.json"))
    assert report["stored_logits_identical"] and report["split"] == "validation"
    assert (
        cli.main(
            ["reproduce", "--fit", fits[1], "--out", str(tmp_path / "rep"), *out], opener=opener
        )
        == 0
    )
    assert loads(read_bytes(tmp_path / "rep" / "reproduction.json"))["identical"]
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    assert cli.main([*args[:-2], "--out", str(tmp_path / "x")], opener=opener) == 1
    assert "thread variables" in capsys.readouterr().err


def test_outputs_inside_protected_inputs_are_refused(tmp_path):
    from robot_uncertainty.dataset.cli import PROJECT_ROOT

    for bad in (
        PROJECT_ROOT / "results" / "m3",
        rt.SCIENTIFIC_DATASET / "x",
        rt.PROTECTED[0] / "models",
    ):
        with pytest.raises(DatasetError, match="protected"):
            search.write_manifest(bad, 1)
    with pytest.raises(DatasetError, match="protected"):
        search._check_location(tmp_path / "data" / "out", tmp_path / "data")


# --- validated stage transitions ------------------------------------------------------------


def _overwrite(path, data: bytes):
    path.chmod(0o644)
    path.unlink()
    path.write_bytes(data)


def _edit_record(path, edit):
    record = loads(read_bytes(path))
    edit(record)
    _overwrite(path, dumps(record))


def _through(tiny, stage):
    p, ws = tiny["programme"], tiny["ws"]
    for name, run in (
        ("screening", search.run_screening),
        ("selection", search.run_selection),
        ("final", search.run_final),
    ):
        run(p, ws)
        if name == stage:
            return p, ws
    raise AssertionError(stage)


def _workspace(tiny, runtime=None, settings=TINY):
    ds = tiny["ds"]
    runtime = runtime or {"runtime": "test"}
    return search.Workspace(ds, dict(S.IDENTITY), rt.reconcile(ds), runtime, settings)


def test_executed_settings_must_be_the_declared_settings(tiny):
    with pytest.raises(IntegrityError, match="settings"):
        search.run_screening(tiny["programme"], _workspace(tiny, settings=rt.SPEC))
    assert not (tiny["programme"].root / "screening").exists()


def test_a_missing_predecessor_fit_is_refused_and_never_refitted(tiny):
    p, ws = _through(tiny, "screening")
    victim = sorted((p.root / "screening" / "fits").glob("*/r0m1"))[3]
    victim.rename(victim.with_name("moved-away"))
    with pytest.raises(search.IncompleteSearch, match="missing"):
        search.run_selection(p, ws)
    assert not victim.exists() and not (p.root / "selection").exists()


def test_a_substituted_predecessor_fit_is_refused(tiny):
    p, ws = _through(tiny, "screening")
    a, b = sorted((p.root / "screening" / "fits").glob("*"))[:2]
    (a / "r0m0").rename(p.root / "swap")
    (b / "r0m0").rename(a / "r0m0")  # another configuration's fit in this slot
    with pytest.raises(IntegrityError, match="not the expected fit"):
        search.run_selection(p, ws)
    assert not (p.root / "selection").exists()


def test_a_frozen_score_or_shortlist_that_the_logits_do_not_reproduce_is_refused(tiny):
    p, ws = _through(tiny, "screening")
    path = p.root / "screening" / "result.json"
    first = next(iter(loads(read_bytes(path))["scores"]))
    _edit_record(path, lambda r: r["scores"].update({first: 0.0}))
    with pytest.raises(IntegrityError, match="not reproduced"):
        search.run_selection(p, ws)
    assert not (p.root / "selection").exists()


def test_a_contradictory_selected_configuration_is_refused(tiny):
    p, ws = _through(tiny, "selection")
    path = p.root / "selection" / "result.json"
    record = loads(read_bytes(path))
    other = next(c for c in record["decision"]["eligible"] if c != record["chosen"]["config_id"])
    config = p.configs[other].as_json()
    _edit_record(path, lambda r: r.update(chosen={"config_id": other, "config": config}))
    with pytest.raises(IntegrityError, match="contradicts|not reproduced"):
        search.run_final(p, ws)
    with pytest.raises(IntegrityError, match="contradicts"):
        search._chosen(p, loads(read_bytes(path)))
    _edit_record(path, lambda r: r["decision"].update(chosen=other))  # now self-consistent
    with pytest.raises(IntegrityError, match="not reproduced"):
        search.run_final(p, ws)  # but not what the retained logits decide
    assert not (p.root / "final").exists()


def test_a_changed_trainer_identity_across_stages_is_refused(tiny):
    p, _ = _through(tiny, "final")
    moved = _workspace(tiny, runtime={"runtime": "another machine"})
    for run in (search.run_selection, search.run_final, search.run_curve):
        with pytest.raises(IntegrityError, match="trainer"):
            run(p, moved)
    assert not (p.root / "curve").exists()


def test_curves_compare_the_complete_identity_of_the_reused_final_fits(tiny):
    p, ws = _through(tiny, "final")
    fits = p.root / "final" / "fits"
    (fits / "r1m0").rename(p.root / "swap")
    (fits / "r0m0").rename(fits / "r1m0")  # right configuration and subset, wrong seeds
    (p.root / "swap").rename(fits / "r0m0")
    with pytest.raises(IntegrityError, match="final/fits/r[01]m0 is not the expected fit"):
        search.run_curve(p, ws)
    assert not (p.root / "curve").exists()


def test_a_substituted_existing_prediction_export_is_refused(tiny):
    p, ws = _through(tiny, "selection")
    path = p.root / "final" / "validation_predictions.npz"
    path.parent.mkdir()
    n = len(ws.validation)
    order = np.arange(n)[::-1]  # the right arrays, associated with the wrong rows
    planted = {"example_id": ws.validation.example_id[order], "root_id": ws.validation.root_id}
    planted["scene_count"] = ws.validation.scene_count.astype("<i8")
    from robot_uncertainty.dataset.files import npz_bytes

    path.write_bytes(npz_bytes(planted))
    with pytest.raises(IntegrityError, match="not the export"):
        search.run_final(p, ws)
    assert not (p.root / "final" / "result.json").exists()
    path.unlink()
    search.run_final(p, ws)
    arrays = dict(np.load(path))
    arrays["rep2_u_epi"] = arrays["rep2_u_epi"] + 1e-12  # one value substituted later
    _overwrite(path, npz_bytes(arrays))
    with pytest.raises(IntegrityError, match="rep2_u_epi"):
        search.run_final(p, ws)
    with pytest.raises(IntegrityError, match="rep2_u_epi"):
        search.run_curve(p, ws)
    path.unlink()
    with pytest.raises(search.IncompleteSearch, match="validation_predictions"):
        search.run_curve(p, ws)
    assert not (p.root / "curve").exists()


def test_programme_recovery_under_another_trainer_is_refused(tiny, monkeypatch):
    p, ws = tiny["programme"], tiny["ws"]
    real = rt.train_member
    count = {"n": 0}

    def flaky(*a, **k):
        count["n"] += 1
        if count["n"] == 1:
            raise ValueError("non-finite training loss at epoch 1")
        return real(*a, **k)

    monkeypatch.setattr(rt, "train_member", flaky)
    with pytest.raises(ValueError):
        search.run_screening(p, ws)
    with pytest.raises(DatasetError, match="another identity"):
        search.run_screening(p, _workspace(tiny, runtime={"runtime": "other"}), recover=True)
    failed = list(p.root.rglob("*.failed-0"))
    assert len(failed) == 1 and (failed[0] / rt.ATTEMPT_FILE).exists()
    assert search.run_screening(p, ws, recover=True)["stage"] == "screening"


def test_an_unplanned_extra_fit_in_a_validated_stage_is_refused(tiny):
    import shutil

    p, ws = _through(tiny, "screening")
    group = sorted((p.root / "screening" / "fits").glob("*"))[0]
    shutil.copytree(group / "r0m0", group / "r0m7")
    with pytest.raises(IntegrityError, match="unplanned"):
        search.run_selection(p, ws)
    shutil.rmtree(group / "r0m7")
    (group / "r0m0.failed-0").mkdir()  # a preserved attempt of a planned slot is allowed
    assert search.run_selection(p, ws)["stage"] == "selection"
