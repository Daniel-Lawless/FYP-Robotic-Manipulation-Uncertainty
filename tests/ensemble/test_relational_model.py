"""M3.3 relational members: tensor contract, masking, invariance, initialisation, fitting,
checkpoints and inference (needs PyTorch)."""

import dataclasses
import json
import math

import numpy as np
import pytest
import relational_synthetic as S

torch = pytest.importorskip("torch")

from robot_uncertainty.dataset.files import (  # noqa: E402
    DatasetError,
    IntegrityError,
    dumps,
    loads,
    npz_bytes,
    read_bytes,
)
from robot_uncertainty.ensemble import flat  # noqa: E402
from robot_uncertainty.ensemble import relational as rel  # noqa: E402
from robot_uncertainty.ensemble import relational_features as rf  # noqa: E402
from robot_uncertainty.ensemble import relational_training as rt  # noqa: E402
from robot_uncertainty.ensemble import signals as sig  # noqa: E402
from robot_uncertainty.stochastic import devplan  # noqa: E402

TIGHT = 1e-12
QUICK = rt.Settings(patience=3, max_epochs=8)


@pytest.fixture(autouse=True)
def deterministic():
    flat.configure_runtime()


@pytest.fixture
def synthetic_spec(monkeypatch):
    spec = S.spec()
    monkeypatch.setitem(devplan.SPECS, S.STUDY, spec)
    return spec


def batch_of(counts, seed=0, pad=0):
    """A mixed-count batch of random standardised-like inputs (B = len(counts))."""
    rng = np.random.default_rng(seed)
    m = max(counts) + pad
    mask = np.arange(m)[None, :] < np.array(counts)[:, None]
    rel_ = np.where(mask[..., None], rng.normal(size=(len(counts), m, 8)), 0.0)
    return rf.Standardised(
        rng.normal(size=(len(counts), 30)), rel_, mask, rng.normal(size=len(counts))
    )


def tensors(x):
    return rel.Tensors.of(x).rows(slice(None))


# --- configuration and architecture ---------------------------------------------------------


def test_provisional_configuration_and_shapes():
    c = rel.DEFAULT_CONFIG
    m = rel.make_member(c, 1)
    assert [layer.in_features for layer in m.encoder if hasattr(layer, "in_features")] == [
        38,
        64,
        64,
    ]
    assert [layer.out_features for layer in m.encoder if hasattr(layer, "out_features")] == [
        64,
        64,
        32,
    ]
    assert (m.projection.in_features, m.projection.out_features) == (32, 32) and m.norm is None
    assert [layer.in_features for layer in m.head if hasattr(layer, "in_features")] == [62, 64, 64]
    assert sum(p.numel() for p in m.parameters()) == rel.parameter_count(c) == 18049
    x = batch_of([0, 1, 4, 2])
    ctx, rels, mask, count = tensors(x)
    assert rels.shape == (4, 4, 8) and mask.shape == (4, 4)
    assert m.embed(ctx, rels, mask).shape == (4, 32)
    out = m(ctx, rels, mask, count)
    assert out.shape == (4,) and out.dtype == torch.float64


@pytest.mark.parametrize(
    "changes",
    [
        dict(encoder_width=16, encoder_depth=1, head_width=128, head_depth=3),
        dict(encoder_width=128, encoder_depth=3, head_width=8, head_depth=1, embedding_dim=16),
        dict(layer_norm=True, include_count=True, embedding_dim=64),
    ],
)
def test_independent_widths_depths_layer_norm_and_count(changes):
    c = dataclasses.replace(rel.DEFAULT_CONFIG, **changes)
    m = rel.make_member(c, 3)
    linears = [layer for layer in m.encoder if isinstance(layer, torch.nn.Linear)]
    assert len(linears) == c.encoder_depth + 1 and linears[-1].out_features == c.embedding_dim
    head = [layer for layer in m.head if isinstance(layer, torch.nn.Linear)]
    assert (
        len(head) == c.head_depth + 1
        and head[0].in_features == 30 + c.embedding_dim + c.include_count
    )
    assert sum(p.numel() for p in m.parameters()) == rel.parameter_count(c)
    if c.layer_norm:
        assert m.norm.eps == 1e-5 and torch.all(m.norm.weight == 1) and torch.all(m.norm.bias == 0)
    assert m(*tensors(batch_of([0, 3, 1]))).shape == (3,)


@pytest.mark.parametrize(
    "bad",
    [
        {"embedding_dim": 0},
        {"encoder_depth": 0},
        {"head_width": 64.0},
        {"layer_norm": 1},
        {"learning_rate": 0.0},
        {"learning_rate": 1},
        {"weight_decay": -1e-4},
        {"activation": "tanh"},
        {"aggregation": "mean"},
        {"layer_norm_eps": math.inf},
    ],
)
def test_malformed_configurations_fail_clearly(bad):
    with pytest.raises(rel.ConfigError):
        dataclasses.replace(rel.DEFAULT_CONFIG, **bad)


def test_config_json_is_strict_and_the_id_canonical():
    j = rel.DEFAULT_CONFIG.as_json()
    assert rel.RelationalConfig.from_json(j) == rel.DEFAULT_CONFIG
    with pytest.raises(rel.ConfigError, match="unknown"):
        rel.RelationalConfig.from_json({**j, "dropout": 0.1})
    with pytest.raises(rel.ConfigError, match="missing"):
        rel.RelationalConfig.from_json({k: v for k, v in j.items() if k != "batch_size"})
    assert rel.RelationalConfig.from_json(json.loads(json.dumps(j))).config_id == (
        rel.DEFAULT_CONFIG.config_id
    )
    other = dataclasses.replace(rel.DEFAULT_CONFIG, learning_rate=0.0010000000000000002)
    assert other.config_id != rel.DEFAULT_CONFIG.config_id


# --- masking and invariance ------------------------------------------------------------------


@pytest.mark.parametrize("count", [0, 1, 4, 5, 8])
def test_counts_d0_to_d8_with_permutation_and_padding_invariance(count):
    m = rel.make_member(dataclasses.replace(rel.DEFAULT_CONFIG, include_count=True), 5)
    x = batch_of([count], seed=count)
    ref = m(*tensors(x)).detach()
    assert torch.isfinite(ref).all()
    perm = np.random.default_rng(count).permutation(count)
    permuted = rf.Standardised(x.context, x.relations[:, perm], x.relation_mask[:, perm], x.count)
    assert torch.allclose(m(*tensors(permuted)), ref, atol=TIGHT, rtol=0)
    for pad, value in ((3, 0.0), (3, 1e3), (2, -55.5)):
        rels = np.concatenate([x.relations, np.full((1, pad, 8), value)], axis=1)
        mask = np.concatenate([x.relation_mask, np.zeros((1, pad), bool)], axis=1)
        padded = rf.Standardised(x.context, rels, mask, x.count)
        assert torch.allclose(m(*tensors(padded)), ref, atol=TIGHT, rtol=0)


def test_d0_sum_is_exactly_zero_and_empty_dimension_works():
    m = rel.make_member(rel.DEFAULT_CONFIG, 2)
    empty = rf.Standardised(
        np.ones((3, 30)), np.zeros((3, 0, 8)), np.zeros((3, 0), bool), np.zeros(3)
    )
    padded = rf.Standardised(
        np.ones((3, 30)), np.full((3, 2, 8), 9.0), np.zeros((3, 2), bool), np.zeros(3)
    )
    for x in (empty, padded):
        ctx, rels, mask, _ = tensors(x)
        h = m.encoder(torch.cat([ctx[:, None].expand(3, rels.shape[1], 30), rels], 2))
        e = m.embed(ctx, rels, mask)
        assert torch.equal(e, m.projection.bias.expand(3, 32))  # sum exactly zero
        assert h.shape == (3, rels.shape[1], 32)
    assert torch.equal(m(*tensors(empty)), m(*tensors(padded)))


def test_mixed_count_batch_rows_are_independent():
    m = rel.make_member(rel.DEFAULT_CONFIG, 4)
    counts = [0, 3, 1, 5, 8, 2]
    x = batch_of(counts, seed=9)
    together = m(*tensors(x))
    for i, c in enumerate(counts):
        alone = rf.Standardised(
            x.context[i : i + 1],
            x.relations[i : i + 1, :c],
            x.relation_mask[i : i + 1, :c],
            x.count[i : i + 1],
        )
        assert torch.allclose(m(*tensors(alone))[0], together[i], atol=TIGHT, rtol=0)


def test_gradients_reach_every_part_and_d0_batches_skip_the_encoder():
    c = dataclasses.replace(rel.DEFAULT_CONFIG, layer_norm=True, include_count=True)
    m = rel.make_member(c, 6)
    m(*tensors(batch_of([2, 0, 3]))).sum().backward()
    for name, p in m.named_parameters():
        assert p.grad is not None and torch.any(p.grad != 0), name
    m.zero_grad(set_to_none=True)
    empty = rf.Standardised(
        np.ones((2, 30)), np.zeros((2, 1, 8)), np.zeros((2, 1), bool), np.zeros(2)
    )
    out = m(*tensors(empty))
    assert torch.isfinite(out).all()
    out.sum().backward()
    assert all(p.grad is None or torch.all(p.grad == 0) for p in m.encoder.parameters())
    assert torch.any(m.head[0].weight.grad != 0)


def test_initialisation_is_explicit_and_members_share_nothing():
    a = rel.make_member(rel.DEFAULT_CONFIG, 11).state_dict()
    torch.manual_seed(999)
    torch.rand(50)
    b = rel.make_member(rel.DEFAULT_CONFIG, 11).state_dict()
    c = rel.make_member(rel.DEFAULT_CONFIG, 12)
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert not torch.equal(a["encoder.0.weight"], c.state_dict()["encoder.0.weight"])
    d = rel.make_member(rel.DEFAULT_CONFIG, 11)
    assert not {id(p) for p in c.parameters()} & {id(p) for p in d.parameters()}
    # one encoder shared over a scene's relations: the same rows give the same embeddings
    x = batch_of([2])
    rels = np.repeat(x.relations[:, :1], 2, axis=1)
    ctx, r, mask, _ = tensors(rf.Standardised(x.context, rels, x.relation_mask, x.count))
    h = d.encoder(torch.cat([ctx[:, None].expand(1, 2, 30), r], 2))
    assert torch.equal(h[0, 0], h[0, 1])


# --- seeds ------------------------------------------------------------------------------------


def test_seed_namespace_fixed_vectors_and_separation():
    s = rel.model_seeds("final", 1, 2)
    root = np.random.SeedSequence(rel.SEED_ENTROPY, spawn_key=(5, 1, 2))
    init, order = root.spawn(2)
    assert s["spawn_key"] == [5, 1, 2]
    assert s["init_seed"] == int(init.generate_state(1, np.uint64)[0])
    assert s["order_seed"] == int(order.generate_state(1, np.uint64)[0])
    assert rel.SEED_ENTROPY == int.from_bytes(
        __import__("hashlib").sha256(b"robot_uncertainty/M3 relational ensemble/v1").digest()[:16],
        "big",
    )
    # frozen vectors (any change to the derivation is a new namespace)
    assert FIXED == {
        (p, r, k): (rel.model_seeds(p, r, k)["init_seed"], rel.model_seeds(p, r, k)["order_seed"])
        for (p, r, k) in FIXED
    }
    values = [
        v
        for p in rel.MODEL_PHASES
        for r in range(5)
        for k in range(5)
        for v in (rel.model_seeds(p, r, k)["init_seed"], rel.model_seeds(p, r, k)["order_seed"])
    ]
    flat_values = [
        v
        for r in range(5)
        for k in range(5)
        for v in (flat.member_seeds(r, k)["init_seed"], flat.member_seeds(r, k)["order_seed"])
    ]
    assert len(set(values)) == len(values) and not set(values) & set(flat_values)
    with pytest.raises(ValueError):
        rel.model_seeds("search_manifest", 0, 0)
    a = rel.stream("search_manifest", 7).integers(1 << 62, size=4)
    b = rel.stream("analysis", 7).integers(1 << 62, size=4)
    assert not np.array_equal(a, b)
    assert np.array_equal(a, rel.stream("search_manifest", 7).integers(1 << 62, size=4))


# Recorded at implementation (a regression lock on the namespace and derivation).
FIXED = {
    ("acceptance", 0, 0): (8593003357371357076, 7110039416978755098),
    ("screening", 0, 1): (6836608714323619307, 17154924133273019010),
    ("selection", 1, 4): (16586613672196596797, 143796193532034514),
    ("final", 4, 4): (17059163211150580679, 11752086841383119601),
}


# --- fitting, checkpoints and inference -------------------------------------------------------


@pytest.fixture
def data(synthetic_spec):
    return rt.SubsetData.build(rt.prepare(S.make_dataset(synthetic_spec, seed=4, base_yaw=-0.6)), 8)


def test_short_fit_reproduces_bitwise(data):
    seeds = rel.model_seeds("acceptance", 0, 0)
    a = rt.train_member(data, rel.DEFAULT_CONFIG, seeds, QUICK)
    b = rt.train_member(data, rel.DEFAULT_CONFIG, seeds, QUICK)
    assert all(np.array_equal(a.state[k], b.state[k]) for k in a.state)
    assert a.fit.validation_loss == b.fit.validation_loss and a.fit.train_loss == b.fit.train_loss
    assert np.array_equal(a.validation_logits, b.validation_logits)
    c = rt.train_member(data, rel.DEFAULT_CONFIG, rel.model_seeds("acceptance", 0, 1), QUICK)
    assert not np.array_equal(a.validation_logits, c.validation_logits)
    assert 1 <= a.fit.best_epoch <= a.fit.epochs_run <= QUICK.max_epochs
    assert a.fit.validation_loss[a.fit.best_epoch - 1] == min(a.fit.validation_loss)


def test_small_learnable_problem_beats_the_base_rate():
    rng = np.random.default_rng(0)
    n = 600
    counts = rng.integers(0, 5, n)
    x = batch_of(counts.tolist(), seed=1)
    # success when the summed first relation feature is below a threshold: needs the encoder
    score = (x.relations[..., 0] * x.relation_mask).sum(1) + 0.5 * x.context[:, 0]
    y = (score < 0).astype(float)

    def pop(s):
        ids = np.array([f"e{i}" for i in range(s.start, s.stop)])
        return rt.Population(np.arange(s.stop - s.start), None, y[s], ids, ids, counts[s])

    tr, va = slice(0, 450), slice(450, n)
    cut = lambda s: rf.Standardised(x.context[s], x.relations[s], x.relation_mask[s], x.count[s])  # noqa: E731
    data = rt.SubsetData(
        450, pop(tr), pop(va), None, rel.Tensors.of(cut(tr)), rel.Tensors.of(cut(va))
    )
    m = rt.train_member(
        data,
        rel.DEFAULT_CONFIG,
        rel.model_seeds("acceptance", 3, 0),
        rt.Settings(patience=10, max_epochs=80),
    )
    nll = sig.ensemble_nll(m.validation_logits[:, None], y[va])
    assert nll < 0.75 * sig.constant_nll(float(y[tr].mean()), y[va])


def test_nonfinite_losses_fail_the_fit(data):
    bad = dataclasses.replace(rel.DEFAULT_CONFIG, learning_rate=1e300)
    with pytest.raises(ValueError, match="non-finite"):
        rt.train_member(data, bad, rel.model_seeds("acceptance", 0, 0), QUICK)


def test_deadline_marks_an_interrupted_probe(data):
    ticks = iter(range(10_000))
    m = rt.train_member(
        data, rel.DEFAULT_CONFIG, rel.model_seeds("acceptance", 0, 0), QUICK,
        deadline=6, clock=lambda: next(ticks),
    )  # fmt: skip
    assert m.fit.interrupted and m.fit.stop_reason == "time_limit"


def _identity(data, seeds, phase="acceptance", member=0, repetition=0):
    return rt.fit_identity(
        phase=phase,
        experiment={"kind": "test", "repetition": repetition, "member": member},
        config=rel.DEFAULT_CONFIG,
        seeds=seeds,
        settings=QUICK,
        data=data,
        dataset=S.IDENTITY,
        trainer={"sources": rt.trainer_sources(), "software": "test"},
    )


def _fit(tmp_path, data, member=0, name=None, **kw):
    seeds = rel.model_seeds("acceptance", 0, member)
    ident = _identity(data, seeds, member=member)
    return rt.run_fit(
        tmp_path / (name or f"m{member}"),
        ident,
        lambda: rt.train_member(data, rel.DEFAULT_CONFIG, seeds, QUICK),
        data,
        **kw,
    )


def test_checkpoint_reload_preserves_predictions_and_signals(tmp_path, data):
    recs = [_fit(tmp_path, data, k) for k in range(3)]
    ens = rt.load_ensemble([r.directory for r in recs])
    z = ens.logits(data.validation.features)
    stored = np.stack([r.validation_logits for r in recs], 1)
    assert np.array_equal(z, stored)
    assert all(
        np.array_equal(sig.signals(z)[k], sig.signals(stored)[k])
        for k in ("p_bar", "u_epi", "u_ale")
    )
    # chunked inference agrees with one pass
    for chunk in (1, 7, 1000):
        assert np.allclose(ens.logits(data.validation.features, chunk), z, atol=TIGHT, rtol=0)
    # reuse only on an identical identity
    again = _fit(tmp_path, data, 0)
    assert again.reused and np.array_equal(again.validation_logits, recs[0].validation_logits)
    seeds = rel.model_seeds("acceptance", 0, 0)
    other = dict(_identity(data, seeds), settings=rt.Settings(patience=4, max_epochs=8).as_json())
    with pytest.raises(DatasetError, match="different fit"):
        rt.run_fit(tmp_path / "m0", other, lambda: None, data)


def test_ensemble_aggregation_properties():
    z = np.random.default_rng(0).normal(size=(20, 1)) * 3
    same = sig.signals(np.repeat(z, 5, axis=1))
    assert np.all(np.abs(same["u_epi"]) <= 1e-12)
    z5 = np.random.default_rng(1).normal(size=(20, 5)) * 3
    perm = sig.signals(z5[:, [3, 1, 4, 0, 2]])
    base = sig.signals(z5)
    for k in ("p_bar", "p_fail", "u_tot", "u_ale", "u_epi"):
        assert np.allclose(perm[k], base[k], atol=1e-15, rtol=0)
    extreme = np.array([[800.0, -800.0, 40.0], [-750.0, -760.0, -745.0], [709.0, 710.0, 711.0]])
    out = rt.signal_arrays(extreme)
    assert all(np.all(np.isfinite(v)) for v in out.values())
    assert np.all(out["u_epi"] >= 0) and out["p_fail"][2] < 1e-300
    assert sig.ensemble_nll(extreme, np.array([1.0, 0.0, 1.0])) < 1.0


def test_malformed_checkpoints_fail_clearly(tmp_path, data):
    import shutil

    rec = _fit(tmp_path, data, 0)
    d = rec.directory

    def flip(b):
        i = len(b) // 2
        return b[:i] + bytes([b[i] ^ 0xFF]) + b[i + 1 :]

    def corrupt(name, edit):
        target = tmp_path / f"bad-{name}-{len(list(tmp_path.iterdir()))}"
        shutil.copytree(d, target)
        (target / name).chmod(0o644)
        edit(target / name)
        return target

    def state(path):
        from robot_uncertainty.dataset.files import load_npz

        a = load_npz(path.read_bytes())
        a["encoder.0.weight"] = a["encoder.0.weight"][:, :37].copy()
        return npz_bytes(a)

    tampered = corrupt("state.npz", lambda p: p.write_bytes(flip(p.read_bytes())))
    with pytest.raises(IntegrityError, match="state.npz"):
        rt.read_fit(tampered)

    def rehash(target, name, data_):
        (target / name).write_bytes(data_)
        record = loads(read_bytes(target / "fit.json"))
        from robot_uncertainty.dataset.files import sha256

        record["files"][name] = sha256(data_)
        (target / "fit.json").chmod(0o644)
        (target / "fit.json").write_bytes(dumps(record))

    shape = corrupt("state.npz", lambda p: None)
    rehash(shape, "state.npz", state(shape / "state.npz"))
    with pytest.raises(rel.ConfigError, match="do not match"):
        rt.read_fit(shape)

    def edit_record(change):
        def go(p):
            record = loads(p.read_bytes())
            change(record)
            p.write_bytes(dumps(record))

        return go

    for change, match in (
        (
            lambda r: r["identity"]["features"].update(version="m3_relational_features/v0"),
            "feature",
        ),
        (lambda r: r["identity"]["config"].update(embedding_dim=16), "config_id"),
        (lambda r: r["identity"].update(preprocessing_sha256="0" * 64), "preprocessing"),
        (lambda r: r["identity"]["config"].update(dropout=0.5), "unknown"),
        (lambda r: r["identity"]["rows"]["validation"].update(n=3), "validation"),
    ):
        with pytest.raises((IntegrityError, rel.ConfigError), match=match):
            rt.read_fit(corrupt("fit.json", edit_record(change)))
    with pytest.raises(IntegrityError, match="not a completed fit"):
        rt.read_fit(tmp_path / "nothing")
    # ensembles refuse mixed associations
    with pytest.raises(IntegrityError, match="repeated"):
        rt.load_ensemble([d, d])


def test_failed_and_interrupted_attempts_are_preserved_and_need_recovery(tmp_path, data):
    seeds = rel.model_seeds("acceptance", 0, 0)
    ident = _identity(data, seeds)

    def boom():
        raise ValueError("non-finite training loss at epoch 1")

    with pytest.raises(ValueError):
        rt.run_fit(tmp_path / "m0", ident, boom, data)
    assert (tmp_path / "m0.failed-0" / "error.json").exists() and not (tmp_path / "m0").exists()
    good = lambda: rt.train_member(data, rel.DEFAULT_CONFIG, seeds, QUICK)  # noqa: E731
    with pytest.raises(DatasetError, match="recovery"):
        rt.run_fit(tmp_path / "m0", ident, good, data)
    (tmp_path / "m0.partial").mkdir()  # an interrupted attempt
    rec = rt.run_fit(tmp_path / "m0", ident, good, data, recover=True)
    assert rec.identity["seeds"] == seeds  # identical seeds, never replacements
    assert (tmp_path / "m0.failed-1").is_dir() and (tmp_path / "m0.failed-0").is_dir()


# --- durable attempt identity -------------------------------------------------------------------


def test_identity_is_published_before_computation_and_bound_to_the_fit(tmp_path, data):
    seeds = rel.model_seeds("acceptance", 0, 0)
    ident = _identity(data, seeds)
    seen = {}

    def compute():
        record = loads(read_bytes(tmp_path / "m0.partial" / rt.ATTEMPT_FILE))
        seen["attempt"] = record
        return rt.train_member(data, rel.DEFAULT_CONFIG, seeds, QUICK)

    rec = rt.run_fit(tmp_path / "m0", ident, compute, data)
    assert seen["attempt"]["identity"] == ident and seen["attempt"]["attempt"] == 0
    assert rec.attempt == seen["attempt"] and seen["attempt"]["earlier_attempts"] == []
    assert rt.ATTEMPT_FILE in loads(read_bytes(rec.directory / "fit.json"))["files"]
    # a tampered attempt record is refused
    (rec.directory / rt.ATTEMPT_FILE).chmod(0o644)
    (rec.directory / rt.ATTEMPT_FILE).write_bytes(dumps({**seen["attempt"], "attempt": 3}))
    with pytest.raises(IntegrityError, match="attempt.json"):
        rt.read_fit(rec.directory)


def test_a_fit_without_an_attempt_record_is_refused_where_one_is_required(tmp_path, data):
    seeds = rel.model_seeds("acceptance", 0, 0)
    (tmp_path / "w").mkdir()
    member = rt.train_member(data, rel.DEFAULT_CONFIG, seeds, QUICK)
    rt.write_fit(tmp_path / "w", _identity(data, seeds), member, data)  # as the probe does
    assert rt.read_fit(tmp_path / "w").attempt is None
    with pytest.raises(IntegrityError, match="attempt.json is missing"):
        rt.read_fit(tmp_path / "w", require_attempt=True)


def _changed(identity, what, data):
    changed = json.loads(json.dumps(identity))
    if what == "seeds":
        changed["seeds"] = rel.model_seeds("acceptance", 0, 1)
    elif what == "settings":
        changed["settings"] = rt.Settings(patience=3, max_epochs=9).as_json()
    elif what == "configuration":
        c = dataclasses.replace(rel.DEFAULT_CONFIG, learning_rate=2e-3)
        changed.update(config=c.as_json(), config_id=c.config_id)
    elif what == "rows":
        changed["rows"]["training"]["example_ids_sha256"] = "0" * 64
    elif what == "trainer":
        changed["trainer"] = {**changed["trainer"], "software": "another"}
    return changed


@pytest.mark.parametrize("what", ["seeds", "settings", "configuration", "rows", "trainer"])
def test_recovery_under_a_changed_identity_is_refused(tmp_path, data, what):
    seeds = rel.model_seeds("acceptance", 0, 0)
    ident = _identity(data, seeds)

    def boom():
        raise ValueError("non-finite training loss at epoch 1")

    with pytest.raises(ValueError):
        rt.run_fit(tmp_path / "m0", ident, boom, data)
    never = lambda: pytest.fail("a refused recovery must not compute")  # noqa: E731
    with pytest.raises(DatasetError, match="another identity"):
        rt.run_fit(tmp_path / "m0", _changed(ident, what, data), never, data, recover=True)
    assert (tmp_path / "m0.failed-0" / rt.ATTEMPT_FILE).exists()
    assert (tmp_path / "m0.failed-0" / rt.ERROR_FILE).exists()
    assert not (tmp_path / "m0").exists() and not (tmp_path / "m0.partial").exists()


def test_an_identified_interrupted_attempt_must_match_and_is_preserved(tmp_path, data):
    seeds = rel.model_seeds("acceptance", 0, 0)
    ident = _identity(data, seeds)
    partial = tmp_path / "m0.partial"  # started (identity published), then killed
    partial.mkdir()
    other = _changed(ident, "seeds", data)
    (partial / rt.ATTEMPT_FILE).write_bytes(
        dumps(
            {"format": rt.ATTEMPT_FORMAT, "attempt": 0, "identity": other, "earlier_attempts": []}
        )
    )
    (partial / "state.npz").write_bytes(b"half-written")
    with pytest.raises(DatasetError, match="another identity"):
        rt.run_fit(tmp_path / "m0", ident, lambda: None, data, recover=True)
    assert (tmp_path / "m0.failed-0" / "state.npz").read_bytes() == b"half-written"
    with pytest.raises(DatasetError, match="another identity"):  # still refused later
        rt.run_fit(tmp_path / "m0", ident, lambda: None, data, recover=True)


def test_failed_identified_and_unidentified_attempts_are_distinguished(tmp_path, data):
    seeds = rel.model_seeds("acceptance", 0, 0)
    ident = _identity(data, seeds)

    def boom():
        raise ValueError("non-finite training loss at epoch 1")

    with pytest.raises(ValueError):
        rt.run_fit(tmp_path / "m0", ident, boom, data)
    (tmp_path / "m0.partial").mkdir()  # interrupted before its identity was published
    (tmp_path / "m0.partial" / f"{rt.ATTEMPT_FILE}.tmp").write_bytes(b"{")
    good = lambda: rt.train_member(data, rel.DEFAULT_CONFIG, seeds, QUICK)  # noqa: E731
    rec = rt.run_fit(tmp_path / "m0", ident, good, data, recover=True)
    earlier = rec.attempt["earlier_attempts"]
    assert rec.attempt["attempt"] == 2 and [e["directory"] for e in earlier] == [
        "m0.failed-0",
        "m0.failed-1",
    ]
    assert earlier[0]["status"].startswith("identified") and "non-finite" in earlier[0]["error"]
    assert earlier[1]["status"].startswith("unidentified") and earlier[1]["error"] is None
    assert rec.identity["seeds"] == seeds


@pytest.mark.parametrize("bad", [0, -1, True, 2.5, "8"])
def test_nonpositive_or_malformed_chunk_sizes_are_refused(data, bad):
    m = rel.make_member(rel.DEFAULT_CONFIG, 1)
    with pytest.raises(ValueError, match="chunk_size"):
        rel.member_logits([m], data.validation_tensors, bad)
    assert rel.member_logits([m], data.validation_tensors, None).shape == (len(data.validation), 1)


def test_the_cli_refuses_a_nonpositive_chunk_size(tmp_path, capsys):
    from robot_uncertainty.ensemble import relational_cli as cli

    with pytest.raises(SystemExit):
        cli.parser().parse_args(
            ["predict", "--fit", "x", "--out", str(tmp_path), "--chunk-size", "0"]
        )
    assert "positive" in capsys.readouterr().err and not any(tmp_path.iterdir())
