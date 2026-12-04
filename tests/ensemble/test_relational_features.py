"""M3.3 relational features and preprocessing (NumPy only; hand-calculated oracles)."""

import dataclasses
import math

import numpy as np
import pytest
import relational_synthetic as S

from robot_uncertainty.dataset.observations import (
    ObjectRow,
    PreActionAction,
    PreActionObservation,
    resolved_heading,
)
from robot_uncertainty.ensemble import relational_features as rf
from robot_uncertainty.sim.actions import execution_heading, grasp_candidates
from robot_uncertainty.stochastic import devplan, devset

C = {n: i for i, n in enumerate(rf.CONTEXT_NAMES)}
R = {n: i for i, n in enumerate(rf.RELATION_NAMES)}
TIGHT = 1e-12
HALF = [0.052, 0.016]  # the hand half-extent the devset tests use


@pytest.fixture
def synthetic_spec(monkeypatch):
    spec = S.spec()
    monkeypatch.setitem(devplan.SPECS, S.STUDY, spec)
    return spec


def ctx(f, *names):
    return np.array([f.context[0, C[n]] for n in names])


def test_contract_is_frozen():
    assert rf.FEATURE_VERSION == "m3_relational_features/v1"
    assert len(rf.CONTEXT_NAMES) == 30 and len(rf.RELATION_NAMES) == 8
    assert rf.CONTEXT_NAMES[:3] == ("target_base_x", "target_base_y", "target_base_z")
    assert rf.CONTEXT_NAMES[-5:] == (
        "closing2_sin",
        "closing2_cos",
        "heading_sin",
        "heading_cos",
        "wrist_turn",
    )


def test_base_frame_translation_and_yaw_by_hand():
    # base at (1, 2, 0.5) rotated by +90 degrees: R^T maps world (x, y) to (y, -x)
    beta = math.pi / 2
    f = S.features_of(
        target=(1.0, 3.0, 0.6),
        target_yaw=beta + 0.1,
        eef=(1.2, 3.0, 0.9),
        eef_yaw=beta + 0.3,
        base=(1.0, 2.0, 0.5),
        base_yaw=beta,
        heading=beta + 0.1,
    )
    assert np.allclose(ctx(f, "target_base_x", "target_base_y", "target_base_z"), [1.0, 0.0, 0.1])
    # goal (0, 0.18, 0.82) - target (1, 3, 0.6) = (-1, -2.82, 0.22) -> (-2.82, 1, 0.22)
    assert np.allclose(
        ctx(f, "goal_minus_target_base_x", "goal_minus_target_base_y", "goal_minus_target_base_z"),
        [-2.82, 1.0, 0.22],
    )
    assert np.allclose(ctx(f, "eef_minus_target_base_x", "eef_minus_target_base_y"), [0.0, -0.2])
    assert np.allclose(ctx(f, "target_yaw4_sin", "target_yaw4_cos"), [math.sin(0.4), math.cos(0.4)])
    assert np.allclose(ctx(f, "eef_yaw_sin", "eef_yaw_cos"), [math.sin(0.3), math.cos(0.3)])
    assert np.allclose(ctx(f, "closing2_sin", "closing2_cos"), [math.sin(0.2), math.cos(0.2)])
    # theta = execution_heading(beta+0.1, beta+0.1, beta+0.3) = beta + 0.1: wrist turn -0.2
    assert np.allclose(
        ctx(f, "heading_sin", "heading_cos", "wrist_turn"), [math.sin(0.1), math.cos(0.1), -0.2]
    )
    assert np.allclose(
        ctx(f, "joint_0", "joint_6", "gripper_width", "goal_radius"), [0, 0.6, 0.08, 0.05]
    )
    assert np.allclose(ctx(f, "target_size_x", "target_size_y", "target_size_z"), S.TARGET_SIZE)


@pytest.mark.parametrize("theta", [0.0, 0.3, -1.2, 2.9])
def test_action_frame_relations_by_hand(theta):
    t = np.array([0.05, -0.02, 0.86])
    along = t + [0.1 * math.cos(theta), 0.1 * math.sin(theta), 0.01]
    across = t + [-0.07 * math.sin(theta), 0.07 * math.cos(theta), 0.0]
    f = S.features_of(
        target=t,
        target_yaw=theta,
        heading=theta,
        eef_yaw=theta,
        distractors=[(along, theta + 0.2), (across, theta)],
        base_yaw=0.7,
        base=(0.3, -0.1, 0.0),
    )
    assert f.relations.shape == (1, 2, 8) and f.count.tolist() == [2]
    assert np.allclose(f.relations[0, 0, :3], [0.1, 0.0, 0.01], atol=TIGHT)
    assert np.allclose(f.relations[0, 1, :3], [0.0, 0.07, 0.0], atol=TIGHT)
    assert np.allclose(f.relations[0, 0, 6:], [math.sin(0.8), math.cos(0.8)])
    assert np.allclose(f.relations[0, 1, 3:6], S.DISTRACTOR_SIZE)
    # the base frame does not enter the action-frame relations
    g = S.features_of(
        target=t, target_yaw=theta, heading=theta, eef_yaw=theta,
        distractors=[(along, theta + 0.2), (across, theta)],
    )  # fmt: skip
    assert np.allclose(f.relations, g.relations, atol=TIGHT)


def _pre(target_yaw, eef_yaw, distractors=()):
    objects = [ObjectRow("target", "target", [0.01, -0.03, 0.86], target_yaw, S.TARGET_SIZE, False)]
    for i, (p, y) in enumerate(distractors):
        objects.append(ObjectRow(f"d{i}", "distractor", p, y, S.DISTRACTOR_SIZE, False))
    return PreActionObservation(
        objects=tuple(objects),
        goal_position=[0.0, 0.18, 0.82],
        goal_radius=0.05,
        eef_position=[0.0, 0.0, 1.06],
        eef_yaw=eef_yaw,
        gripper_width=0.08,
        joint_positions=np.zeros(7),
        robot_base_position=[-0.46, 0.0, 0.912],
        robot_base_rotation=np.eye(3),
        decision_index=0,
        targets_remaining=1,
        decisions_remaining=1,
        observation_model="exact",
    )


@pytest.mark.parametrize("target_yaw", [0.1, 0.7, -0.77, 2.5, -3.0])
@pytest.mark.parametrize("eef_yaw", [0.0, 1.4, -2.0, 3.1])
def test_both_nominal_alternatives_agree_with_the_action_semantics(target_yaw, eef_yaw):
    pre = _pre(target_yaw, eef_yaw, [([0.08, 0.0, 0.87], 0.2)])
    planned = devplan.actions_from_observation(pre, HALF)
    headings = [c.closing_heading for c in grasp_candidates(pre.object("target"))]
    for slot, a in enumerate(headings):
        theta = resolved_heading(pre, PreActionAction("target", "top", a))
        f = S.features_of(
            target=pre.object("target").position,
            target_yaw=target_yaw,
            eef_yaw=eef_yaw,
            heading=a,
            distractors=[([0.08, 0.0, 0.87], 0.2)],
            base=(-0.46, 0.0, 0.912),
        )
        assert theta == planned[slot]["executed_heading"]
        assert np.allclose(
            ctx(f, "heading_sin", "heading_cos"), [math.sin(theta), math.cos(theta)], atol=TIGHT
        )
        assert ctx(f, "wrist_turn")[0] == pytest.approx(planned[slot]["wrist_turn"], abs=TIGHT)
        assert -math.pi / 2 - 1e-12 <= ctx(f, "wrist_turn")[0] < math.pi / 2


def test_heading_wrap_boundary_on_both_sides():
    eps = 1e-6
    below = S.features_of(target_yaw=math.pi / 2 - eps, heading=math.pi / 2 - eps, eef_yaw=0.0)
    above = S.features_of(target_yaw=math.pi / 2 + eps, heading=math.pi / 2 + eps, eef_yaw=0.0)
    # the resolved heading flips by pi (the other equivalent wrist orientation) ...
    assert ctx(below, "wrist_turn")[0] == pytest.approx(math.pi / 2 - eps, abs=1e-12)
    assert ctx(above, "wrist_turn")[0] == pytest.approx(-math.pi / 2 + eps, abs=1e-12)
    assert ctx(below, "heading_sin")[0] == pytest.approx(1.0, abs=1e-9)
    assert ctx(above, "heading_sin")[0] == pytest.approx(-1.0, abs=1e-9)
    assert execution_heading(math.pi / 2 - eps, math.pi / 2 - eps, 0.0) == pytest.approx(
        math.pi / 2 - eps
    )
    # ... while the closing axis (modulo pi) and the yaw4 terms are continuous
    names = ("closing2_sin", "closing2_cos", "target_yaw4_sin", "target_yaw4_cos")
    assert np.allclose(ctx(below, *names), ctx(above, *names), atol=1e-5)


def test_object_yaw_periodicity_modulo_quarter_turn():
    d = [([0.07, 0.02, 0.87], 0.4), ([-0.05, 0.09, 0.87], -1.0)]
    base = S.features_of(target_yaw=0.3, heading=0.3, eef_yaw=0.5, distractors=d)
    turned = S.features_of(
        target_yaw=0.3 + math.pi / 2,
        heading=0.3,
        eef_yaw=0.5,
        distractors=[(p, y + k * math.pi / 2) for k, (p, y) in zip((1, -3), d, strict=True)],
    )
    assert np.allclose(base.context, turned.context, atol=1e-12)
    assert np.allclose(base.relations, turned.relations, atol=1e-12)


def test_closing_axis_periodicity_modulo_pi_without_collapsing_perpendicular_actions():
    kw = dict(target_yaw=0.2, eef_yaw=-0.4, distractors=[([0.06, 0.03, 0.87], 0.1)])
    a = S.features_of(heading=0.2, **kw)
    a_pi = S.features_of(heading=0.2 + math.pi, **kw)
    perpendicular = S.features_of(heading=0.2 + math.pi / 2, **kw)
    assert np.allclose(a.context, a_pi.context, atol=1e-12)
    assert np.allclose(a.relations, a_pi.relations, atol=1e-12)
    two = [C["closing2_sin"], C["closing2_cos"]]
    assert np.allclose(perpendicular.context[0, two], -a.context[0, two], atol=1e-12)
    assert not np.allclose(perpendicular.relations, a.relations)


def test_target_is_gathered_after_object_permutation():
    d = [([0.07, 0.02, 0.87], 0.4), ([-0.05, 0.09, 0.87], -1.0), ([0.0, -0.1, 0.87], 2.0)]
    kw = dict(target=(0.01, 0.0, 0.86), target_yaw=0.3, heading=0.3, eef_yaw=0.5)
    ref = S.features_of(distractors=d, target_row=0, **kw)
    for row, perm in ((2, [2, 0, 1]), (3, [1, 2, 0])):
        f = S.features_of(distractors=[d[i] for i in perm], target_row=row, **kw)
        assert np.array_equal(f.context, ref.context)
        assert np.allclose(
            np.sort(f.relations[0], axis=0), np.sort(ref.relations[0], axis=0), atol=0
        )


def test_padding_and_padded_values_never_enter():
    kw = dict(target_yaw=0.3, heading=0.3, eef_yaw=0.5, distractors=[([0.07, 0.02, 0.87], 0.4)])
    ref = S.features_of(**kw)
    for pad, value in ((0, 0.0), (3, 0.0), (3, 1e6), (5, -7.5)):
        f = S.features_of(pad=pad, pad_value=value, **kw)
        assert np.array_equal(f.context, ref.context) and np.array_equal(f.relations, ref.relations)
        assert f.count.tolist() == [1]


def test_empty_relations_for_d0():
    f = S.features_of(target_yaw=0.3, heading=0.3, eef_yaw=0.5, pad=2)
    assert f.relations.shape == (1, 0, 8) and f.relation_mask.shape == (1, 0)
    assert f.count.tolist() == [0] and np.all(np.isfinite(f.context))


def test_counts_are_never_clipped():
    d = [([0.05 * math.cos(k), 0.05 * math.sin(k), 0.87], 0.1 * k) for k in range(8)]
    f = S.features_of(distractors=d)
    assert f.count.tolist() == [8] and f.relations.shape == (1, 8, 8)


def test_refusals():
    good = S.scene_inputs(distractors=[([0.07, 0.02, 0.87], 0.4)])
    rf.build_features(good)
    from robot_uncertainty.stochastic.devset import LoadedDataset

    with pytest.raises(rf.FeatureError, match="model-input dictionary"):
        rf.build_features(LoadedDataset(good, {}, {}))
    with pytest.raises(rf.FeatureError, match="model-input dictionary"):
        rf.build_features({**good, "metadata": {}})
    with pytest.raises(rf.FeatureError, match="roots must hold"):
        rf.build_features({**good, "roots": {**good["roots"], "root_id": np.array(["x"])}})
    tilted = S.scene_inputs()
    a = 0.01
    tilted["roots"]["robot_base_rotation"] = np.array(
        [[[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]]]
    )
    with pytest.raises(rf.FeatureError, match="not upright"):
        rf.build_features(tilted)
    wrong = S.scene_inputs(distractors=[([0.07, 0.02, 0.87], 0.4)])
    wrong["action_target_object"] = np.array([1])
    with pytest.raises(rf.FeatureError, match="target role"):
        rf.build_features(wrong)
    padded = S.scene_inputs(pad=2)
    padded["action_target_object"] = np.array([2])
    with pytest.raises(rf.FeatureError, match="padding"):
        rf.build_features(padded)
    overhang = S.scene_inputs(distractors=[([0.07, 0.02, 0.87], 0.4)])
    overhang["objects"]["object_role"][0, 1] = "overhang"
    with pytest.raises(rf.FeatureError, match="not supported"):
        rf.build_features(overhang)
    infinite = S.scene_inputs()
    infinite["roots"]["eef_yaw"] = np.array([math.inf])
    with pytest.raises(rf.FeatureError, match="finite"):
        rf.build_features(infinite)


def test_features_ignore_metadata_and_labels(synthetic_spec):
    ds = S.make_dataset(synthetic_spec, seed=3)
    idx = devset.select(ds, "validation")
    inputs, _ = devset.batch(ds, idx)
    ref = rf.build_features(inputs)
    meta = [dict(m, root_id="x", example_id=f"e{i}", split="training", subset_rank=0, count=99)
            for i, m in enumerate(ds.metadata["examples"])]  # fmt: skip
    changed = dataclasses.replace(
        ds,
        metadata={**ds.metadata, "examples": meta},
        labels={"y": 1 - np.nan_to_num(ds.labels["y"]), "labelled": ds.labels["labelled"]},
    )
    f = rf.build_features(devset.batch(changed, idx)[0])
    assert np.array_equal(f.context, ref.context) and np.array_equal(f.relations, ref.relations)


# --- preprocessing ------------------------------------------------------------------------------


def _manual(features):
    rows = features.relations[features.relation_mask]
    return features.context.mean(0), features.context.std(0), rows.mean(0), rows.std(0)


def test_preprocessing_uses_examples_and_valid_rows_only(synthetic_spec):
    ds = S.make_dataset(synthetic_spec, seed=1, base_yaw=0.4)
    from robot_uncertainty.ensemble import relational_training as rt

    prepared = rt.prepare(ds)
    train = prepared.subset(4)
    p = rf.Preprocessor.fit(train.features)
    c_mean, c_std, r_mean, r_std = _manual(train.features)
    assert np.allclose(p.context.mean, c_mean, atol=0) and np.allclose(p.relation.mean, r_mean)
    assert np.allclose(
        np.where(p.context.constant, 0, p.context.std), np.where(p.context.constant, 0, c_std)
    )
    assert p.relation_observations == int(train.features.count.sum())
    assert p.count.mean[0] == pytest.approx(train.features.count.mean())
    # context once per example: duplicating every relation row changes nothing in context
    doubled = rf.RelationalFeatures(
        train.features.context,
        np.concatenate([train.features.relations] * 2, axis=1),
        np.concatenate([train.features.relation_mask] * 2, axis=1),
        train.features.count * 2,
    )
    q = rf.Preprocessor.fit(doubled)
    assert np.array_equal(q.context.mean, p.context.mean) and np.array_equal(
        q.context.std, p.context.std
    )
    assert np.allclose(q.relation.mean, p.relation.mean, atol=1e-15)
    # padding (extra masked width with garbage-free zeros) leaves every moment unchanged
    wide = rf.RelationalFeatures(
        train.features.context,
        np.concatenate([train.features.relations, np.full((len(train), 3, 8), 0.0)], axis=1),
        np.concatenate([train.features.relation_mask, np.zeros((len(train), 3), bool)], axis=1),
        train.features.count,
    )
    assert rf.Preprocessor.fit(wide).sha256() == p.sha256()


def test_only_the_selected_training_rows_determine_moments(synthetic_spec):
    from robot_uncertainty.ensemble import relational_training as rt

    ds = S.make_dataset(synthetic_spec, seed=2)
    a = rt.SubsetData.build(rt.prepare(ds), 4).preprocessor.sha256()
    # alter every validation and calibration input and label: nothing changes
    other = set(devset.select(ds, "validation")) | set(devset.select(ds, "calibration"))
    rows = sorted({int(ds.inputs["example_root"][i]) for i in other})
    roots = {k: v.copy() for k, v in ds.inputs["roots"].items()}
    roots["joint_positions"][rows] += 5.0
    roots["eef_yaw"][rows] += 1.0
    y = ds.labels["y"].copy()
    y[list(other)] = 1 - y[list(other)]
    changed = dataclasses.replace(
        ds, inputs={**ds.inputs, "roots": roots}, labels={**ds.labels, "y": y}
    )
    prepared = rt.prepare(changed)
    assert rt.SubsetData.build(prepared, 4).preprocessor.sha256() == a
    # ... and the training rows outside the 4-root subset do not enter it either
    outside = [
        i for i in devset.select(ds, "training") if ds.metadata["examples"][i]["subset_rank"] >= 4
    ]
    rows = sorted({int(ds.inputs["example_root"][i]) for i in outside})
    roots = {k: v.copy() for k, v in ds.inputs["roots"].items()}
    roots["joint_positions"][rows] -= 3.0
    changed = dataclasses.replace(ds, inputs={**ds.inputs, "roots": roots})
    prepared = rt.prepare(changed)
    assert rt.SubsetData.build(prepared, 4).preprocessor.sha256() == a
    assert rt.SubsetData.build(prepared, 8).preprocessor.sha256() != (
        rt.SubsetData.build(rt.prepare(ds), 8).preprocessor.sha256()
    )


def test_constant_features_scale_one_and_exact_zero():
    f = rf.RelationalFeatures(
        np.c_[np.full(5, 3.0), np.arange(5.0), np.zeros((5, 28))],
        np.ones((5, 1, 8)),
        np.ones((5, 1), bool),
        np.ones(5, np.int64),
    )
    p = rf.Preprocessor.fit(f)
    assert p.context.constant[0] and not p.context.constant[1] and p.context.scale[0] == 1.0
    z = p.transform(f)
    assert np.all(z.context[:, 0] == 0.0) and np.all(z.relations == 0.0) and np.all(z.count == 0.0)
    assert z.context[:, 1].std() == pytest.approx(1.0)
    probe = rf.RelationalFeatures(
        np.c_[np.full(2, 3.5), np.arange(2.0), np.zeros((2, 28))],
        np.r_[np.ones((1, 2, 8)), np.zeros((1, 2, 8))],
        np.array([[True, True], [False, False]]),
        np.array([2, 0]),
    )
    support = p.support(probe)
    assert support["context"][:, 0].all() and support["relation"].any(axis=1).tolist() == [
        False,
        False,
    ]
    assert support["count"].tolist() == [True, True] and support["any"].all()
    # reported, never clipped: the transformed values are still exact zeros
    assert np.all(p.transform(probe).context[:, 0] == 0.0)


def test_all_d0_training_has_neutral_relation_preprocessing():
    f = rf.RelationalFeatures(
        np.random.default_rng(0).normal(size=(6, 30)),
        np.zeros((6, 0, 8)),
        np.zeros((6, 0), bool),
        np.zeros(6, np.int64),
    )
    p = rf.Preprocessor.fit(f)
    assert p.relation_observations == 0 and not p.relation.observed
    assert (
        np.all(p.relation.mean == 0)
        and np.all(p.relation.scale == 1)
        and not p.relation.constant.any()
    )
    assert "no relationship observations" in p.describe()["relation_condition"]
    probe = S.features_of(distractors=[([0.07, 0.02, 0.87], 0.4)])
    z = p.transform(probe)
    assert np.array_equal(z.relations, probe.relations)  # neutral
    s = p.support(probe)
    assert s["relations_without_training_observations"].tolist() == [True] and s["any"].all()
    assert s["count_outside_training_range"].tolist() == [True]
    restored = rf.Preprocessor.from_arrays(p.to_arrays())
    assert restored.sha256() == p.sha256() and not restored.relation.observed


def test_preprocessing_round_trip_and_version_refusal(synthetic_spec):
    from robot_uncertainty.dataset.files import load_npz
    from robot_uncertainty.ensemble import relational_training as rt

    p = rt.SubsetData.build(rt.prepare(S.make_dataset(synthetic_spec)), 8).preprocessor
    q = rf.Preprocessor.from_arrays(load_npz(p.to_bytes()))
    assert q.sha256() == p.sha256() and q.count_range == p.count_range
    a = p.to_arrays()
    for key, value in (
        ("feature_version", np.array("m3_relational_features/v0", dtype="<U64")),
        ("context_names", a["context_names"][::-1].copy()),
        ("context_mean", a["context_mean"][:29].copy()),
    ):
        with pytest.raises(rf.FeatureError):
            rf.Preprocessor.from_arrays({**a, key: value})
