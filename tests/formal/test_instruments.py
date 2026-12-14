"""The frozen-model gate, model inputs, derived quantities, geometric reference and the
immutable prediction package."""

import copy
import dataclasses
import json
import math
import os
import shutil
from types import SimpleNamespace as NS

import formal_synthetic as F
import numpy as np
import pytest

from robot_uncertainty.dataset.files import IntegrityError
from robot_uncertainty.ensemble import relational_training as rt
from robot_uncertainty.formal import config, geometry, instruments, population
from robot_uncertainty.stochastic import devplan

G = config.GEOMETRIC


# --- the 25 frozen members ----------------------------------------------------------------------


@pytest.fixture
def members(tmp_path, monkeypatch):
    """A directory with the frozen inventory's shape, whose digests are declared the frozen
    ones, so that each identity check is reached."""
    root = tmp_path / "model"
    records = {}
    for e in range(5):
        for k in range(5):
            d = root / "final" / "fits" / f"r{e}m{k}"
            d.mkdir(parents=True)
            (d / "state.npz").write_bytes(f"state {e} {k}".encode())
            (d / "fit.json").write_bytes(f"fit {e} {k}".encode())
            (d / "preprocessing.npz").write_bytes(b"preprocessing")
            records[d] = NS(
                directory=d,
                identity={
                    "experiment": {"repetition": e, "member": k},
                    "phase": "final",
                    "config_id": "c",
                    "preprocessing_sha256": "p",
                    "training_subset": "t",
                },
            )
    (root / "final" / "result.json").write_bytes(b"result")
    sha = instruments.planning.sha256_bytes
    want = {
        **config.MODEL,
        "final_result_sha256": sha(b"result"),
        "state_inventory_sha256": instruments.member_inventory(root, "state.npz"),
        "fit_inventory_sha256": instruments.member_inventory(root, "fit.json"),
        "config_id": "c",
        "preprocessing_sha256": "p",
        "preprocessing_file_sha256": sha(b"preprocessing"),
        "training_subset": "t",
        "torch": __import__("torch").__version__,
    }
    monkeypatch.setattr(config, "MODEL", want)
    monkeypatch.setattr(rt, "configure_runtime", lambda: {"threads": 1})
    monkeypatch.setattr(rt, "load_ensemble", lambda ds: NS(records=[records[d] for d in ds]))
    return NS(root=root, records=records)


def test_the_frozen_members_load_in_repetition_and_member_order(members):
    model = instruments.load_model(members.root)
    names = [[r.directory.name for r in e.records] for e in model.ensembles]
    assert names == [[f"r{e}m{k}" for k in range(5)] for e in range(5)] and not model.synthetic


def test_missing_additional_or_substituted_members_are_refused(members):
    fits = members.root / "final" / "fits"
    (fits / "r5m0").mkdir()
    with pytest.raises(IntegrityError, match="member inventory differs"):
        instruments.load_model(members.root)
    (fits / "r5m0").rmdir()
    a, b = fits / "r0m0" / "state.npz", fits / "r0m1" / "state.npz"
    x, y = a.read_bytes(), b.read_bytes()
    a.write_bytes(y), b.write_bytes(x)  # both are accepted files, in each other's place
    with pytest.raises(IntegrityError, match="state_inventory_sha256"):
        instruments.load_model(members.root)
    a.write_bytes(x), b.write_bytes(y)
    os.rename(fits / "r4m4", members.root / "gone")
    with pytest.raises(IntegrityError, match="r4m4"):
        instruments.load_model(members.root)


@pytest.mark.parametrize(
    "change, name",
    [
        ({"experiment": {"repetition": 1, "member": 0}}, "repetition"),
        ({"experiment": {"repetition": 0, "member": 3}}, "member"),
        ({"phase": "validation"}, "phase"),
        ({"config_id": "other"}, "configuration"),
        ({"preprocessing_sha256": "other"}, "preprocessing"),
        ({"training_subset": "half"}, "training subset"),
    ],
)
def test_a_member_of_another_identity_is_refused(members, change, name):
    members.records[members.root / "final" / "fits" / "r0m0"].identity.update(change)
    with pytest.raises(IntegrityError, match=name):
        instruments.load_model(members.root)


def test_another_preprocessing_file_is_refused(members):
    (members.root / "final/fits/r2m3/preprocessing.npz").write_bytes(b"other")
    with pytest.raises(IntegrityError, match="preprocessing file"):
        instruments.load_model(members.root)


# --- rows and model inputs ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def loaded(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    F.install_plan(mp)
    d = F.write_plan(tmp_path_factory.mktemp("instruments") / "plan")
    yield population.load(d)
    mp.undo()


class Recording(F.SyntheticModel):
    def member_logits(self, inputs):
        self.inputs = inputs
        return super().member_logits(inputs)


def test_rows_are_every_needed_scene_and_action_once(loaded):
    rows = instruments.plan_rows(loaded, "evaluation")
    keys = {(r["scene_id"], r["slot"]) for r in rows}
    assert len(keys) == len(rows)
    roots = loaded.plan["roots"]
    parents = {r["root_id"] for r in roots if r["role"] == "representative"}
    assert keys >= {(p, s) for p in parents for s in (0, 1)}
    assert keys >= {(c["scene_id"], c["slot"]) for c in loaded.plan["controlled"]}
    calibration = {r["scene_id"] for r in instruments.plan_rows(loaded, "calibration")}
    assert calibration == {r["root_id"] for r in roots if r["role"] == "calibration"}
    assert not calibration & {k[0] for k in keys}
    with pytest.raises(IntegrityError, match="unknown"):
        instruments.plan_rows(loaded, "formal")


def test_inputs_are_canonical_observations_and_headings_only(loaded):
    rows = instruments.plan_rows(loaded, "evaluation")
    model = Recording()
    instruments.predict(rows, loaded.observations, model, {})
    assert set(model.inputs) == {
        "objects", "object_mask", "roots", "action_closing_heading", "action_target_object",
    }  # fmt: skip
    flat = {*model.inputs["objects"], *model.inputs["roots"]}
    forbidden = ("outcome", "label", "perturb", "rollout", "root_id", "snapshot", "count", "seed")
    assert not [k for k in flat if any(f in k for f in forbidden)]
    # Every cardinality from an isolated target to eight distractors, under its own mask.
    sizes = model.inputs["object_mask"].sum(axis=1)
    assert sizes.tolist() == [r["count"] + 1 for r in rows] and set(sizes) >= {1, 9}


def test_predictions_ignore_every_execution_identity(loaded):
    rows = instruments.plan_rows(loaded, "evaluation")[-6:]
    renamed = copy.deepcopy(rows)
    for r in renamed:
        r["parent_root_id"], r["snapshot_id"] = "another", "another"
    a, b = (
        instruments.load_npz(
            instruments.predict(x, loaded.observations, F.SyntheticModel(), {})["predictions.npz"]
        )
        for x in (rows, renamed)
    )
    assert np.array_equal(a["logits"], b["logits"])
    assert np.array_equal(a["reference_clearance"], b["reference_clearance"])


@pytest.mark.parametrize(
    "field, value, message",
    [
        ("observation_digest", "0" * 64, "not the bound one"),
        ("executed_heading", 0.123, "another resolved heading"),
        ("scene_id", "absent", "no canonical observation"),
    ],
)
def test_an_unbound_observation_or_heading_is_refused(loaded, field, value, message):
    rows = copy.deepcopy(instruments.plan_rows(loaded, "evaluation")[:2])
    rows[0][field] = value
    with pytest.raises(IntegrityError, match=message):
        instruments.model_inputs(rows, loaded.observations)


# --- derived quantities -------------------------------------------------------------------------


def test_saturated_members_keep_finite_probabilities_and_nonnegative_disagreement():
    z = np.zeros((3, 5, 5))
    z[0] = 800.0  # unanimous success beyond float resolution
    z[1] = -800.0
    z[2, :, 0], z[2, :, 1:] = 800.0, -800.0
    out, _ = instruments.derived_signals(z)
    assert all(np.isfinite(v).all() for v in out.values())
    assert (out["u_epi"] >= 0).all()
    assert np.allclose(out["log_failure"][0], -800) and np.allclose(out["log_success"][1], -800)
    h = -(0.2 * math.log(0.2) + 0.8 * math.log(0.8))
    assert np.allclose(out["u_epi"][2], h) and np.allclose(out["p_bar"][2], 0.2)


def test_members_are_never_pooled_over_repetitions():
    z = np.random.default_rng(0).normal(size=(4, 5, 5))
    out, _ = instruments.derived_signals(z)
    p = 1 / (1 + np.exp(-z))
    assert np.allclose(out["p_bar"], p.mean(axis=2))
    assert np.allclose(out["logit_variance"], z.var(axis=2))
    with pytest.raises(IntegrityError):
        instruments.derived_signals(z.reshape(4, 25)[:, None])


# --- the geometric reference --------------------------------------------------------------------


def test_the_reference_uses_48_fixed_draws_and_the_frozen_threshold():
    draws = instruments.reference_draws()
    assert len(draws) == 48 == G["draws"] and draws == instruments.reference_draws()
    x = np.full((3, 48), np.inf)
    x[0] = G["threshold_m"]  # not strictly above
    x[1, :12] = G["threshold_m"] - 1e-9
    assert instruments.geometric_success(x).tolist() == [0.001, 0.75, 0.999]


def test_clearances_screen_distant_distractors_and_ignore_the_rest_of_the_scene(loaded):
    rows = {r["count"]: r for r in instruments.plan_rows(loaded, "evaluation")}
    draws = instruments.reference_draws()
    alone = instruments.clearances(
        loaded.observations[rows[0]["scene_id"]], rows[0]["executed_heading"], draws
    )
    assert np.isinf(alone).all()
    pre = loaded.observations[rows[4]["scene_id"]]
    target = pre.object("target").position[:2]
    near = [
        o
        for o in pre.objects
        if o.name == "target"
        or math.hypot(*(np.asarray(o.position[:2]) - target)) <= G["screening_radius_m"]
    ]
    heading = rows[4]["executed_heading"]
    a = instruments.clearances(pre, heading, draws)
    b = instruments.clearances(dataclasses.replace(pre, objects=tuple(near)), heading, draws)
    assert np.array_equal(a, b)


# --- packages -----------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def pristine(loaded, tmp_path_factory):
    """One synthetic evaluation package, generated once and never written: tests copy it."""
    out = tmp_path_factory.mktemp("pristine") / "p"
    instruments.predict_plan(loaded, "evaluation", F.SyntheticModel(), out)
    return out


@pytest.fixture
def package(pristine, tmp_path):
    """An independent, writable copy of the pristine package."""
    out = tmp_path / "p"
    shutil.copytree(pristine, out)
    for f in out.iterdir():
        f.chmod(0o644)
    return out


def test_a_package_reproduces_and_binds_its_plan(loaded, package, tmp_path):
    again = tmp_path / "again"
    a = instruments.load_plan_predictions(loaded, "evaluation", package)
    b = instruments.predict_plan(loaded, "evaluation", F.SyntheticModel(), again)
    assert a.sha256 == b.sha256 and a.meta["synthetic"]
    with pytest.raises(IntegrityError, match="planned candidates"):
        instruments.load_plan_predictions(loaded, "calibration", package)
    with pytest.raises(IntegrityError, match="predictions are missing"):
        a.rows([("nowhere", 0)])
    with pytest.raises(ValueError, match="read-only"):
        a.arrays["logits"][0] = 0


def test_a_misaligned_cache_of_the_right_shape_is_refused(loaded, package):
    rows = instruments.plan_rows(loaded, "evaluation")
    rows[0], rows[1] = rows[1], rows[0]
    with pytest.raises(IntegrityError, match="planned candidates"):
        instruments.load_predictions(package, rows)


def rewrite(package, change=None, meta_change=None):
    """Alter the arrays or metadata and make the recorded file digest agree."""
    meta = json.loads((package / "predictions.json").read_bytes())
    arrays = instruments.load_npz((package / "predictions.npz").read_bytes())
    arrays = {k: np.array(v) for k, v in arrays.items()}
    if change:
        change(arrays)
    data = instruments.npz_bytes(arrays)
    (package / "predictions.npz").write_bytes(data)
    meta["arrays"]["sha256"] = instruments.planning.sha256_bytes(data)
    meta.update(meta_change or {})
    (package / "predictions.json").write_bytes(instruments.planning.canonical_json(meta))


def test_altered_arrays_are_refused_even_with_a_matching_digest(loaded, package):
    def probability(arrays):
        arrays["p_bar"][0, 0] += 1e-12

    rewrite(package, probability)
    with pytest.raises(IntegrityError, match="p_bar"):
        instruments.load_plan_predictions(loaded, "evaluation", package)


@pytest.mark.parametrize(
    "change, message",
    [
        ({"protocol_sha256": "0" * 64}, "another protocol"),
        ({"sources": {}}, "another predictor"),
        ({"synthetic": False}, "not the frozen model"),
        ({"bindings": {"plan_sha256": "0"}}, "another plan"),
    ],
)
def test_foreign_packages_are_refused(loaded, package, change, message):
    rewrite(package, meta_change=change)
    with pytest.raises(IntegrityError, match=message):
        instruments.load_plan_predictions(loaded, "evaluation", package)


def test_a_damaged_package_is_refused(loaded, package):
    data = bytearray((package / "predictions.npz").read_bytes())
    data[200] ^= 1
    (package / "predictions.npz").write_bytes(bytes(data))
    with pytest.raises(IntegrityError, match="recorded ones"):
        instruments.load_predictions(package)


def test_variant_scenes_carry_their_own_observation(loaded):
    """A reduced scene is predicted from its own canonical observation, never by masking the
    parent's object set."""
    rows = {(r["scene_id"], r["slot"]): r for r in instruments.plan_rows(loaded, "evaluation")}
    c = loaded.plan["controlled"][0]
    full, reduced = rows[c["parent_root_id"], c["slot"]], rows[c["scene_id"], c["slot"]]
    assert full["observation_digest"] != reduced["observation_digest"]
    assert reduced["observation_digest"] == devplan.observation_digest(
        loaded.observations[c["scene_id"]]
    )
    assert geometry.angles_agree(full["executed_heading"], reduced["executed_heading"])


# --- semantic validation behind a recomputed arrays digest ----------------------------------------


def setter(key, index, value):
    def change(arrays):
        arrays[key][index] = value

    return change


def retyped(key, dtype):
    def change(arrays):
        arrays[key] = arrays[key].astype(dtype)

    return change


def reshaped(key, shape):
    def change(arrays):
        arrays[key] = np.resize(arrays[key], shape)

    return change


def extra(arrays):
    arrays["unplanned"] = np.zeros(len(arrays["slot"]))


def dropped(arrays):
    del arrays["reference_clearance"]


def flipped(key):
    def change(arrays):
        arrays[key] = arrays[key].copy()
        arrays[key][0] = not arrays[key][0] if arrays[key].dtype == bool else arrays[key][0] + 1

    return change


SEMANTIC = {
    "is_baseline": (flipped("is_baseline"), "rows disagree with the plan in .*is_baseline"),
    "count": (flipped("count"), "count"),
    "parent_count": (flipped("parent_count"), "parent_count"),
    "nan clearance": (setter("reference_clearance", (0, 0), np.nan), "NaN or -inf"),
    "-inf clearance": (setter("reference_clearance", (0, 0), -np.inf), "NaN or -inf"),
    "clearance draws": (reshaped("reference_clearance", (1, 47)), "reference_clearance"),
    "logit shape": (reshaped("logits", (1, 5, 4)), "logits"),
    "probability type": (retyped("p_geometric", "<i8"), "p_geometric"),
    "nonfinite logit": (setter("logits", (0, 0, 0), np.inf), "logits: not finite"),
    "member probability": (setter("member_success", (0, 0, 0), 1.5), "member_success"),
    "geometric probability": (setter("p_geometric", 0, -0.1), "p_geometric"),
    "support type": (retyped("support_any", "<i8"), "support_any"),
    "slot": (setter("slot", 0, 2), "slot"),
    "extra array": (extra, "unplanned"),
    "missing array": (dropped, "reference_clearance"),
}


@pytest.mark.parametrize("name", SEMANTIC)
def test_semantic_mutations_are_refused_although_the_digest_matches(loaded, package, name):
    change, message = SEMANTIC[name]
    rewrite(package, change)
    with pytest.raises(IntegrityError, match=message):
        instruments.load_plan_predictions(loaded, "evaluation", package)


def test_the_planned_role_and_counts_were_not_bound_before_the_corrections(loaded, package):
    """The rows digest covers identities, slots and headings only: a baseline flag or a count
    could change without it, so the comparison with every planned field is what refuses it."""
    rewrite(package, flipped("is_baseline"))
    meta = json.loads((package / "predictions.json").read_bytes())
    arrays = instruments.load_npz((package / "predictions.npz").read_bytes())
    assert instruments.rows_digest(arrays) == meta["rows_sha256"]
    with pytest.raises(IntegrityError, match="is_baseline"):
        instruments.load_plan_predictions(loaded, "evaluation", package)


def test_an_unobstructed_clearance_stays_valid(loaded, package):
    """+inf (no distractor within the screening radius) is a valid clearance, never malformed;
    whether the package then reproduces is the rederivation's question."""
    arrays = {k: np.array(v) for k, v in instruments.load_predictions(package).arrays.items()}
    arrays["reference_clearance"][:] = np.inf
    meta = {"rows": len(arrays["slot"]), "synthetic": True}  # the test model's own support
    assert not instruments.layout_problems(arrays, meta)
    rewrite(package, setter("reference_clearance", (0, 0), np.inf))
    try:
        instruments.load_plan_predictions(loaded, "evaluation", package)
    except IntegrityError as error:
        assert "malformed" not in str(error)


@pytest.mark.parametrize(
    "geometric",
    [
        {"threshold": 0.0},
        {"draws_sha256": "0" * 64},
    ],
)
def test_another_geometric_comparator_or_draw_set_is_refused(loaded, package, geometric):
    meta = json.loads((package / "predictions.json").read_bytes())
    rewrite(package, meta_change={"geometric": {**meta["geometric"], **geometric}})
    with pytest.raises(IntegrityError, match="geometric comparator"):
        instruments.load_plan_predictions(loaded, "evaluation", package)


def production_support(arrays):
    """The accepted feature contract's support diagnostics in place of the test model's."""
    n = len(arrays["slot"])
    for k in [k for k in arrays if k.startswith("support_")]:
        del arrays[k]
    arrays |= {k: np.zeros(shape, bool) for k, shape in instruments.production_support(n).items()}


def scientific(loaded, monkeypatch):
    """loaded as a scientific plan, classified authoritatively (execution.scientific_plan)."""
    plan = copy.deepcopy(loaded.plan)
    plan["configuration"]["spec"]["diagnostic"] = plan["spec"]["diagnostic"] = False
    monkeypatch.setattr(config, "check_configuration", lambda c: dataclasses.replace(
        F.TEST, diagnostic=c["spec"]["diagnostic"]))  # fmt: skip
    return dataclasses.replace(loaded, plan=plan)


def test_a_scientific_plan_needs_the_frozen_members(loaded, package, monkeypatch):
    science = scientific(loaded, monkeypatch)
    monkeypatch.setattr(instruments, "plan_bindings", lambda *_: json.loads(
        (package / "predictions.json").read_bytes())["bindings"])  # fmt: skip
    with pytest.raises(IntegrityError, match="frozen model"):
        instruments.load_plan_predictions(science, "evaluation", package)
    # the frozen model's fields without its member inventory (an M3.4c-era package)
    rewrite(package, production_support, {"synthetic": False, "model": dict(config.MODEL)})
    with pytest.raises(IntegrityError, match="25 member identities"):
        instruments.load_plan_predictions(science, "evaluation", package)
    instruments.load_plan_predictions(loaded, "evaluation", package)  # diagnostic: still read


def test_member_identities_must_reproduce_the_frozen_inventories():
    good = [
        {
            "repetition": e,
            "member": k,
            "directory": f"final/fits/r{e}m{k}",
            "state_file_sha256": "0" * 64,
            "fit_file_sha256": "0" * 64,
            "preprocessing_file_sha256": "0" * 64,
            "config_id": "x",
            "preprocessing_sha256": "0" * 64,
        }
        for e in range(5)
        for k in range(5)
    ]
    for members in ([], good[:24], good[1:] + good[:1], good):
        with pytest.raises(IntegrityError):
            instruments.check_members({**config.MODEL, "members": members})


def test_production_support_diagnostics_follow_the_feature_contract(loaded, package):
    """A package that does not declare itself synthetic carries exactly the accepted feature
    contract's support diagnostics, by name and shape; a synthetic fixture may report its own."""
    instruments.load_plan_predictions(loaded, "evaluation", package)  # synthetic: its own names
    rewrite(package, meta_change={"synthetic": False, "model": dict(config.MODEL)})
    with pytest.raises(IntegrityError, match="feature contract"):
        instruments.load_predictions(package)
    rewrite(package, production_support)
    instruments.load_predictions(package)

    def narrower(arrays):
        arrays["support_context"] = arrays["support_context"][:, :-1]

    rewrite(package, narrower)
    with pytest.raises(IntegrityError, match="feature contract"):
        instruments.load_predictions(package)
