"""M2.4.1 checks that need PyTorch (skipped in the lightweight CI)."""

import inspect
import json
import shutil
from fractions import Fraction

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from robot_uncertainty.dataset.files import (  # noqa: E402
    DatasetError,
    load_npz,
    npz_bytes,
    read_bytes,
)
from robot_uncertainty.ensemble import flat  # noqa: E402
from robot_uncertainty.ensemble import signals as sig  # noqa: E402
from robot_uncertainty.ensemble import training as tr  # noqa: E402

SMALL = tr.Settings(patience=5, max_epochs=30)


@pytest.fixture(autouse=True)
def deterministic():
    flat.configure_runtime()


# --- 3. model, seeds and batches ---------------------------------------------------------------


def test_shapes_dtype_parameter_count_and_bce():
    model = flat.make_member(flat.member_seeds(0, 0)["init_seed"])
    assert flat.parameter_count(model) == 6977  # 42*64+64 + 64*64+64 + 64+1
    x = torch.zeros((7, 42), dtype=torch.float64)
    out = flat.logits(model, x)
    assert out.shape == (7,) and out.dtype == torch.float64
    assert flat.logits(model, x[:1]).shape == (1,)
    loss = torch.nn.BCEWithLogitsLoss()(out, torch.ones(7, dtype=torch.float64))
    assert loss.dtype == torch.float64 and torch.isfinite(loss)
    widths = {w: flat.parameter_count(flat.make_member(1, w)) for w in (32, 128)}
    assert widths == {
        32: 42 * 32 + 32 + 32 * 32 + 32 + 33,
        128: 42 * 128 + 128 + 128 * 128 + 128 + 129,
    }


def test_seed_schedule_and_independent_streams():
    seeds = {(r, k): flat.member_seeds(r, k) for r in range(3) for k in range(5)}
    values = [s[name] for s in seeds.values() for name in ("init_seed", "order_seed")]
    assert len(set(values)) == len(values)
    assert seeds[(1, 2)]["spawn_key"] == [0, 1, 2]
    root = np.random.SeedSequence(flat.ENSEMBLE_ENTROPY, spawn_key=(0, 1, 2))
    assert seeds[(1, 2)]["init_seed"] == int(root.spawn(2)[0].generate_state(1, np.uint64)[0])
    a = flat.make_member(seeds[(0, 0)]["init_seed"]).state_dict()
    torch.manual_seed(12345)  # global RNG state must not matter
    torch.rand(100)
    b = flat.make_member(seeds[(0, 0)]["init_seed"]).state_dict()
    c = flat.make_member(seeds[(0, 1)]["init_seed"]).state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a) and not torch.equal(a["0.weight"], c["0.weight"])
    g1 = torch.Generator().manual_seed(seeds[(0, 0)]["order_seed"])
    torch.rand(10)
    g2 = torch.Generator().manual_seed(seeds[(0, 0)]["order_seed"])
    assert torch.equal(torch.randperm(50, generator=g1), torch.randperm(50, generator=g2))


def test_each_example_once_per_epoch_with_a_partial_last_batch():
    batches = flat.epoch_batches(130, 128, torch.Generator().manual_seed(4))
    assert [len(b) for b in batches] == [128, 2]
    assert sorted(torch.cat(batches).tolist()) == list(range(130))


def _problem(n=240, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 42))
    y = (x[:, 0] + 0.5 * x[:, 1] > 0).astype(float)
    return x[: n // 2], y[: n // 2], x[n // 2 :], y[n // 2 :]


def test_same_seed_reproduces_bitwise():
    x, y, xv, yv = _problem()
    seeds = flat.member_seeds(0, 3)
    a = flat.train_member(x, y, xv, yv, seeds, patience=3, max_epochs=15)
    b = flat.train_member(x, y, xv, yv, seeds, patience=3, max_epochs=15)
    assert a.train_loss == b.train_loss and a.validation_loss == b.validation_loss
    assert all(torch.equal(a.state_dict[k], b.state_dict[k]) for k in a.state_dict)


def test_best_state_is_restored():
    x, y, xv, yv = _problem()
    fit = flat.train_member(x, y, xv, yv, flat.member_seeds(0, 0), patience=4, max_epochs=200)
    model = flat.load_member(fit.state_dict)
    with torch.no_grad():
        val = torch.nn.BCEWithLogitsLoss()(
            flat.logits(model, torch.as_tensor(xv)), torch.as_tensor(yv)
        ).item()
    assert val == fit.validation_loss[fit.best_epoch - 1] == fit.best_validation_loss
    assert min(fit.validation_loss) == fit.best_validation_loss
    assert fit.stop_reason == "patience" and fit.epochs_run == fit.best_epoch + 4


# --- 6. learning, the schedule, outputs and reloading -----------------------------------------


def test_small_learnable_problem_beats_the_base_rate():
    x, y, xv, yv = _problem(n=600)
    scaler = flat.Standardiser.fit(x)
    fits = [
        flat.train_member(
            scaler.transform(x),
            y,
            scaler.transform(xv),
            yv,
            flat.member_seeds(0, k),
            patience=10,
            max_epochs=100,
        )
        for k in range(5)
    ]
    z = flat.ensemble_logits([flat.load_member(f.state_dict) for f in fits], scaler.transform(xv))
    nll, base = sig.ensemble_nll(z, yv), sig.constant_nll(float(y.mean()), yv)
    assert z.shape == (300, 5) and nll < 0.5 * base, (nll, base)


def test_dev1_schedule_timing_rule_and_fraction_scalers(synthetic):
    raw = synthetic()
    ticks = iter([0.0, 700.0])
    result = tr.run_dev1(raw, SMALL, clock=lambda: next(ticks))
    sel = result["selection"]
    assert sel["repetitions"] == 3 and len(result["retained"]) == 3  # 700 s >= 600 s
    assert sel["base_rate"]["beats_comparator"] and not sel["grid"]["invoked"]
    assert [sel["learning_curve"][k]["families"] for k in ("1/4", "1/2", "1")] == [10, 20, 40]
    table = result["table"]
    rows = tr.fraction_rows(table, result["families"], Fraction(1, 4))
    np.testing.assert_array_equal(
        result["scalers"][Fraction(1, 4)].mean, table.x[rows].mean(axis=0)
    )
    assert result["logits"].shape == (3, len(table.example_id), 5)
    assert [f.repetition for f in result["retained"]] == [0, 1, 2]


def test_failing_the_comparator_invokes_the_grid(synthetic, monkeypatch):
    # A comparator nothing can beat forces the contingency path deterministically.
    monkeypatch.setattr(tr.sig, "constant_nll", lambda prevalence, y: 0.0)
    result = tr.run_dev1(synthetic(), tr.Settings(patience=2, max_epochs=4), repetitions=2)
    grid = result["selection"]["grid"]
    assert grid["invoked"] and len(grid["mean_validation_nll"]) == 6
    chosen = (grid["selected"]["width"], grid["selected"]["weight_decay"])
    means = {
        tuple(float(v) for v in k.split("/")): m for k, m in grid["mean_validation_nll"].items()
    }
    assert means[chosen] == min(means.values())
    assert {f.width for f in result["retained"]} == {chosen[0]}
    curve = [f for f in result["fits"] if f.fraction != Fraction(1)]
    assert {(f.width, f.weight_decay) for f in curve} == {chosen}  # used across the curve
    assert len(result["retained"]) == 2


def test_delta_uses_rows_common_to_50_and_100_percent_only(synthetic):
    raw = synthetic()
    table = tr.build_table(raw)
    order = tr.ordered_training_families(table, raw["identity"]["split_salt"])
    quarter = set(order[: tr.fraction_size(Fraction(1, 4), len(order))])
    x = raw["flat42"]["x"]
    # Column 12 is constant (0) on the 25% families only, so the 25% scaler alone masks it;
    # one validation row departs from 0 and is unsupported at 25% only.
    x[np.array([f in quarter for f in table.family_id]) & (table.split == "train"), 12] = 0.0
    val_rows = np.flatnonzero(table.split == "validation")
    x[val_rows, 12] = 0.0
    odd = int(val_rows[3])
    x[odd, 12] = 1.0
    result = tr.run_dev1(raw, SMALL, repetitions=2)
    sel, table, scalers = result["selection"], result["table"], result["scalers"]
    quarter_f, half, full = tr.FRACTIONS
    assert scalers[quarter_f].mask[12] and not scalers[half].mask[12]
    eligible = {
        f: set(tr.evaluation_rows(table, scalers[f], "validation").tolist()) for f in tr.FRACTIONS
    }
    assert odd not in eligible[quarter_f] and odd in eligible[half] & eligible[full]
    delta_rows = sorted(eligible[half] & eligible[full])
    decision = sel["delta_decision"]
    assert (
        decision["denominator"]
        == len(delta_rows)
        == sel["three_fraction_common_validation_rows"] + 1
    )
    assert sorted(eligible[quarter_f] & eligible[half] & eligible[full]) == [
        r for r in delta_rows if r != odd
    ]
    assert decision["delta"] == 0.01 and decision["delta_status"] == "confirmed"

    position = {r: i for i, r in enumerate(val_rows)}

    def row_nll(fraction, r):  # mean over repetitions of one row's ensemble NLL
        fits = [f for f in result["fits"] if f.fraction == fraction]
        assert len(fits) == 2
        return np.mean(
            [sig.ensemble_nll(f.validation_logits[[position[r]]], table.y[[r]]) for f in fits]
        )

    diffs = {r: row_nll(half, r) - row_nll(full, r) for r in delta_rows}
    n, contribution = len(delta_rows), diffs[odd]
    without = np.mean([d for r, d in diffs.items() if r != odd])
    stat = decision["nll_50_minus_nll_100"]
    assert contribution != 0
    assert stat == pytest.approx(((n - 1) * without + contribution) / n, rel=1e-12, abs=1e-15)
    curve = sel["learning_curve"]
    three = np.mean(curve["1/2"]["ensemble_validation_nll_three_fraction_common"]) - np.mean(
        curve["1"]["ensemble_validation_nll_three_fraction_common"]
    )
    assert three == pytest.approx(without, rel=1e-12, abs=1e-15) and stat != three
    assert decision["dev2_recommended"] == (stat >= 0.01)


@pytest.fixture(scope="module")
def original_run(tmp_path_factory):
    """One small synthetic dev1 run whose record later replays are checked against."""
    from conftest import make_raw

    root = tmp_path_factory.mktemp("original")
    out = root / "models" / "flat42-dev1"
    tr.run_command(
        "dev1",
        root / "dev1",
        out,
        pilot=root / "pilot",
        reader=lambda d, p: make_raw(),
        settings=SMALL,
        protect=(),
    )
    return out


def test_run_writes_reloadable_outputs_and_records_settings(original_run, raw):
    out = original_run
    pred = load_npz(read_bytes(out / "predictions.npz"))
    np.testing.assert_array_equal(pred["example_id"], raw["flat42"]["example_id"])
    assert "source_dataset" not in pred and "source_row" not in pred  # dev1 format unchanged
    ensemble = tr.load_ensemble(out, repetition=0)
    z = ensemble.logits(raw["flat42"]["x"])
    assert z.dtype == np.float64 and z.tobytes() == pred["logits"][0].tobytes()
    assert ensemble.signals(raw["flat42"]["x"])["u_epi"].tobytes() == pred["u_epi"][0].tobytes()
    summary = json.loads((out / "summary.json").read_text())
    assert summary["reconciliation"]["train"]["examples"] == 80
    config = json.loads((out / "run_config.json").read_text())
    assert config["architecture"]["parameters_per_member"] == 6977
    assert config["fractions"]["family_counts"] == {"1/4": 10, "1/2": 20, "1": 40}
    assert config["training"] == tr.fitting_record(SMALL)  # effective, not nominal, settings
    assert (config["training"]["patience"], config["training"]["max_epochs"]) == (5, 30)


def _cli(monkeypatch, synthetic, argv):
    monkeypatch.setattr(tr, "read_validated", lambda d, p: synthetic())
    monkeypatch.setattr(tr, "SPEC", SMALL)
    return tr.main([str(a) for a in argv])


def test_same_stack_replay_matches_and_a_tampered_original_fails(
    original_run, synthetic, tmp_path, monkeypatch
):
    dev1, pilot = tmp_path / "dev1", tmp_path / "pilot"
    replay = tmp_path / "replay"
    argv = ["dev1", "--dataset", dev1, "--pilot", pilot, "--out-dir", replay]
    record = original_run / "run_config.json"
    assert _cli(monkeypatch, synthetic, [*argv, "--reproduce-config", record]) == 0
    report = json.loads((replay / "reproduction.json").read_text())
    assert report["identical"] and all(
        report[k]
        for k in (
            "selected_configuration_equal",
            "example_ids_identical",
            "selected_epochs_equal",
            "logits_identical",
            "member_order_identical",
            "repetitions_identical",
        )
    )
    for name, tamper, flag in (
        ("logits", lambda a: a.__setitem__((0, 0, 0), a[0, 0, 0] + 1e-9), "logits_identical"),
        ("member_order", lambda a: a.__setitem__(slice(None), a[::-1].copy()), None),
        ("repetitions", lambda a: a.__setitem__(slice(None), a[::-1].copy()), None),
    ):
        flag = flag or f"{name}_identical"
        tampered = tmp_path / f"tampered-{name}"
        shutil.copytree(original_run, tampered)
        pred = load_npz(read_bytes(tampered / "predictions.npz"))
        pred[name] = pred[name].copy()
        before = pred[name].tolist()
        tamper(pred[name])  # this one array alone changes
        assert pred[name].tolist() != before
        (tampered / "predictions.npz").write_bytes(npz_bytes(pred))
        out = tmp_path / f"against-{name}"
        argv[-1] = out
        record = tampered / "run_config.json"
        code = _cli(monkeypatch, synthetic, [*argv, "--reproduce-config", record])
        report = json.loads((out / "reproduction.json").read_text())  # comparison retained
        assert code == tr.EXIT_CHECK_FAILED, name
        assert not report[flag] and not report["identical"], name
        others = [k for k, v in report.items() if k not in (flag, "identical", "original")]
        assert all(report[k] for k in others), (name, report)


def _set(record, path, value):
    *keys, last = path
    for k in keys:
        record = record[k]
    record[last] = value


@pytest.mark.parametrize(
    "path, value",
    [
        (("kind",), "pilot-smoke"),
        (("repetitions",), 4),
        (("repetitions",), 3.0),  # equal to 3 but not an int
        (("training", "patience"), 25),
        (("training", "lr"), 1e-2),
        (("seeds", "ensemble_entropy"), "1"),
        (("representation", "name"), "flat42/v2"),
        (("dataset", "manifest_deterministic_sha256"), "e" * 64),
        (("dataset", "config_id"), "x" * 64),
    ],
)
def test_incompatible_record_is_rejected_before_fitting(
    original_run, synthetic, tmp_path, monkeypatch, path, value
):
    record = json.loads((original_run / "run_config.json").read_text())
    _set(record, path, value)
    bad = tmp_path / "original" / "run_config.json"
    bad.parent.mkdir()
    bad.write_text(json.dumps(record))

    def never(*args, **kwargs):
        raise AssertionError("fitted despite an incompatible record")

    monkeypatch.setattr(tr, "run_dev1", never)
    with pytest.raises(DatasetError, match="reproduced record"):
        tr.run_command(
            "dev1",
            tmp_path / "dev1",
            tmp_path / "replay",
            pilot=tmp_path / "pilot",
            reproduce=bad,
            reader=lambda d, p: synthetic(),
            settings=SMALL,
            protect=(),
        )
    argv = ["dev1", "--dataset", tmp_path / "dev1", "--pilot", tmp_path / "pilot"]
    argv += ["--out-dir", tmp_path / "cli", "--reproduce-config", bad]
    assert _cli(monkeypatch, synthetic, argv) == tr.EXIT_ERROR


def test_pilot_smoke_is_isolated(synthetic, tmp_path):
    seen = []
    out = tmp_path / "pilot-smoke"
    summary = tr.run_command(
        "pilot-smoke",
        tmp_path / "pilot",
        out,
        reader=lambda d, p: seen.append(p) or synthetic(),
        settings=SMALL,
        protect=(),
    )
    assert seen == [{}] and summary["pilot_check"]["passes"]
    assert summary["selection"] is None
    assert sorted(p.name for p in (out / "checkpoints").iterdir()) == ["rep0"]


def test_outputs_inside_inputs_or_nonempty_are_refused(tmp_path):
    from robot_uncertainty.dataset.cli import PROJECT_ROOT

    def never(*args):
        raise AssertionError("read before the output location was accepted")

    dataset, pilot = tmp_path / "dev1", tmp_path / "pilot"
    for out in (dataset / "models", pilot / "m", PROJECT_ROOT / "results" / "flat-test"):
        with pytest.raises(DatasetError, match="protected"):
            tr.run_command("dev1", dataset, out, pilot=pilot, reader=never, protect=())
        assert not out.exists()
    retained = tmp_path / "novelty"
    with pytest.raises(DatasetError, match="protected"):
        tr.run_command(
            "dev1", dataset, retained / "x", pilot=pilot, reader=never, protect=(retained,)
        )
    busy = tmp_path / "busy"
    busy.mkdir()
    (busy / "old").write_text("x")
    with pytest.raises(DatasetError, match="not empty"):
        tr.run_command("dev1", dataset, busy, pilot=pilot, reader=never, protect=())


@pytest.mark.parametrize("forced_miss", [False, True])
def test_pilot_cli_keeps_its_report_and_exits_nonzero_on_a_miss(
    synthetic, tmp_path, monkeypatch, forced_miss
):
    if forced_miss:  # a comparator nothing can beat
        monkeypatch.setattr(tr.sig, "constant_nll", lambda prevalence, y: 0.0)
    out = tmp_path / "pilot-smoke"
    argv = ["pilot-smoke", "--dataset", tmp_path / "pilot", "--out-dir", out]
    code = _cli(monkeypatch, synthetic, argv)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["pilot_check"]["passes"] is not forced_miss
    assert code == (tr.EXIT_CHECK_FAILED if forced_miss else 0)
    assert (out / "checkpoints" / "rep0" / "member4.pt").exists()


def test_pilot_reproduction_is_rejected_before_anything(tmp_path, monkeypatch, synthetic):
    def never(*args):
        raise AssertionError("read or fitted a pilot reproduction")

    out = tmp_path / "pilot-smoke"
    with pytest.raises(DatasetError, match="only a dev1 run"):
        tr.run_command(
            "pilot-smoke", tmp_path / "pilot", out, reproduce=tmp_path / "x.json", reader=never
        )
    assert not out.exists()
    monkeypatch.setattr(tr, "run_pilot_smoke", never)
    argv = ["pilot-smoke", "--dataset", tmp_path / "pilot", "--out-dir", out]
    assert _cli(monkeypatch, synthetic, [*argv, "--reproduce-config", tmp_path / "x.json"]) == 1
    assert not out.exists()


def test_both_dataset_bundles_are_protected_in_both_modes(tmp_path):
    default = inspect.signature(tr.run_command).parameters["immutable"].default
    assert default is tr.IMMUTABLE_DATASETS
    assert [p.name for p in default] == ["pilot-v1.h3TpoT", "dev1-v1.MBZjkR", "dev2-v1.vH246rAT"]

    def never(*args):
        raise AssertionError("read before the output location was accepted")

    pilot_bundle, dev1_bundle = tmp_path / "pilot-v1", tmp_path / "dev1-v1"
    for bundle in (pilot_bundle, dev1_bundle):
        (bundle / "dataset").mkdir(parents=True)
    pilot_alias, dev1_alias = tmp_path / "pilot-alias", tmp_path / "dev1-alias"
    pilot_alias.symlink_to(pilot_bundle)
    dev1_alias.symlink_to(dev1_bundle / "dataset")
    bundles = (pilot_bundle, dev1_bundle)
    for kind, dataset, pilot in (
        ("pilot-smoke", pilot_bundle / "dataset", None),
        ("dev1", dev1_bundle / "dataset", pilot_bundle / "dataset"),
    ):
        for out in (
            dev1_alias / "fresh" / "deep",  # resolved alias, fresh descendants
            pilot_alias / "fresh",
            dev1_bundle / "models",  # beside the generation root, inside the bundle
            pilot_bundle / "dataset" / "x",
        ):
            with pytest.raises(DatasetError, match="protected"):
                tr.run_command(
                    kind, dataset, out, pilot=pilot, reader=never, protect=(), immutable=bundles
                )
            assert not out.exists() and not out.resolve().exists()
    assert sorted(p.name for p in dev1_bundle.iterdir()) == ["dataset"]
    assert sorted(p.name for p in pilot_bundle.iterdir()) == ["dataset"]
