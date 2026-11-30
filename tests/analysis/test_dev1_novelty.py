import json
import math

import numpy as np
import pytest

from robot_uncertainty.analysis import dev1_novelty as nov
from robot_uncertainty.dataset.files import DatasetError, dumps
from robot_uncertainty.dataset.observations import (
    FLAT42_NAMES,
    ObjectRow,
    PreActionObservation,
    to_arrays,
)

HE = (0.10398971991233079, 0.031635917302881476)  # Dev1's frozen hand half-extents
Y0 = 1.5712849681603749  # the home gripper yaw
T_SIZE, D_SIZE = (0.04, 0.04, 0.08), (0.05, 0.05, 0.11)


def scene(
    t=(0.0, 0.0, 0.84),
    t_yaw=0.0,
    d=(0.2, 0.0, 0.855),
    d_yaw=0.0,
    goal=(-0.3, 0.0, 0.82),
    base=(-0.46, 0.0, 0.912),
    rotation=None,
    order=("target", "distractor"),
    t_size=T_SIZE,
    extra=(),
):
    rows = {
        "target": ObjectRow("target", "target", t, float(t_yaw), t_size, False),
        "distractor": ObjectRow("distractor", "distractor", d, float(d_yaw), D_SIZE, False),
    }
    return PreActionObservation(
        objects=tuple(rows[k] for k in order) + tuple(extra),
        goal_position=goal,
        goal_radius=0.05,
        eef_position=(-0.1, 0.0, 1.0),
        eef_yaw=Y0,
        gripper_width=0.08,
        joint_positions=np.zeros(7),
        robot_base_position=base,
        robot_base_rotation=np.eye(3) if rotation is None else rotation,
        decision_index=0,
        targets_remaining=1,
        decisions_remaining=1,
        observation_model="exact",
    )


def column(values, name):
    return values[nov.FULL_NAMES.index(name)]


# --- the descriptor ------------------------------------------------------------------------


def test_names_and_the_exact_columns_removed_for_geo():
    assert len(nov.FULL_NAMES) == 19 and nov.GEO_NAMES == nov.FULL_NAMES[:16]
    assert nov.FULL_NAMES[16:] == ("count_within_0.12m", "count_within_0.25m", "object_count")
    assert nov.GEO_NAMES[13:] == ("clearance_low", "clearance_high", "neighbour_distance")


def test_role_and_row_order_do_not_matter():
    a = nov.scene_descriptor(scene(order=("target", "distractor")), HE)
    b = nov.scene_descriptor(scene(order=("distractor", "target")), HE)
    assert a.tobytes() == b.tobytes()


def test_candidate_order_does_not_matter(monkeypatch):
    pre = scene(t_yaw=0.3, d=(0.13, 0.05, 0.855), d_yaw=0.7)
    expected = nov.scene_descriptor(pre, HE)
    original = nov.grasp_candidates

    def reversed_candidates(obs):
        first, second = original(obs)
        return second, first

    monkeypatch.setattr(nov, "grasp_candidates", reversed_candidates)
    assert nov.scene_descriptor(pre, HE).tobytes() == expected.tobytes()


@pytest.mark.parametrize("shift", [math.pi / 2, math.pi, -math.pi / 2, 2 * math.pi])
def test_square_yaw_periodicity(shift):
    kwargs = dict(d=(0.13, 0.05, 0.855), d_yaw=0.7)
    a = nov.scene_descriptor(scene(t_yaw=0.3, **kwargs), HE)
    b = nov.scene_descriptor(scene(t_yaw=0.3 + shift, **kwargs), HE)
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)


def test_continuous_across_the_candidate_slot_swap():
    # The candidate slots swap where the canonical yaw crosses +-pi/4.
    kwargs = dict(d=(0.13, 0.05, 0.855), d_yaw=0.7)
    a = nov.scene_descriptor(scene(t_yaw=math.pi / 4 - 1e-9, **kwargs), HE)
    b = nov.scene_descriptor(scene(t_yaw=math.pi / 4 + 1e-9, **kwargs), HE)
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-7)


def test_base_frame_and_world_goal_offsets():
    quarter = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # +90 deg about z
    pre = scene(
        t=(1.0, 3.0, 0.84),
        d=(1.3, 3.0, 0.855),
        goal=(0.5, 3.5, 0.82),
        base=(1.0, 2.0, 0.5),
        rotation=quarter,
    )
    v = nov.scene_descriptor(pre, HE)
    # p - b = (0, 1, 0.34); R.T @ (0, 1, z) = (1, 0, z).
    assert column(v, "target_base_x") == pytest.approx(1.0, abs=1e-15)
    assert column(v, "target_base_y") == pytest.approx(0.0, abs=1e-15)
    assert (column(v, "goal_minus_target_x"), column(v, "goal_minus_target_y")) == (-0.5, 0.5)


def test_own_block_values():
    v = nov.scene_descriptor(scene(t_yaw=math.pi / 8), HE)
    assert list(v[:3]) == list(T_SIZE)
    assert column(v, "target_yaw4_sin") == pytest.approx(1.0)
    assert column(v, "target_yaw4_cos") == pytest.approx(0.0, abs=1e-15)
    assert (column(v, "target_bit"), column(v, "target_placed")) == (1.0, 0.0)
    assert (column(v, "targets_remaining"), column(v, "decisions_remaining")) == (1.0, 1.0)
    assert column(v, "object_count") == 2.0


@pytest.mark.parametrize(
    "distractor, near, far",
    [
        ((0.12, 0.0, 0.955), 1.0, 1.0),  # exactly 0.12 m horizontally, 0.115 m above
        ((0.12 + 1e-9, 0.0, 0.955), 0.0, 1.0),
        ((0.0, -0.25, 0.955), 0.0, 1.0),  # exactly 0.25 m
        ((0.0, -0.25 - 1e-9, 0.955), 0.0, 0.0),
    ],
)
def test_the_two_inclusive_horizontal_radius_boundaries(distractor, near, far):
    v = nov.scene_descriptor(scene(d=distractor, goal=(0.3, 0.3, 0.82)), HE)
    assert column(v, "count_within_0.12m") == near
    assert column(v, "count_within_0.25m") == far
    assert column(v, "neighbour_distance") == math.hypot(*distractor[:2])


@pytest.mark.parametrize(
    "x, low, high",
    [
        # Target at the origin, yaw 0; goal behind it (-x), so the carry sweep moves away.
        # Heading 0/pi: the hand reaches x = HE[0]; heading pi/2: x = HE[1]. Distractor face at
        # x - 0.025.
        (0.2, 0.175 - HE[0], 0.10),  # 0.1434 m clipped to 0.10
        (0.12, 0.0, 0.095 - HE[1]),  # overlap clipped to 0
        (0.5, 0.10, 0.10),  # both clipped at the top
    ],
)
def test_clearance_pair_clipping_and_order(x, low, high):
    v = nov.scene_descriptor(scene(d=(x, 0.0, 0.855)), HE)
    assert column(v, "clearance_low") == pytest.approx(low, abs=1e-12)
    assert column(v, "clearance_high") == pytest.approx(high, abs=1e-12)
    assert column(v, "clearance_low") <= column(v, "clearance_high")


def test_carry_sweep_towards_the_distractor_lowers_clearance():
    # Goal beyond the distractor along +x: the swept hand reaches it, so both are 0.
    v = nov.scene_descriptor(scene(d=(0.2, 0.0, 0.855), goal=(0.4, 0.0, 0.82)), HE)
    assert (column(v, "clearance_low"), column(v, "clearance_high")) == (0.0, 0.0)


@pytest.mark.parametrize(
    "order, extra, match",
    [
        (("target",), (), "exactly one target and one distractor"),
        (
            ("target", "distractor"),
            (ObjectRow("d2", "distractor", (0.3, 0.1, 0.855), 0.0, D_SIZE, False),),
            "exactly one target",
        ),
    ],
)
def test_incompatible_geometry_is_a_clear_error(order, extra, match):
    with pytest.raises(nov.DescriptorError, match=match):
        nov.scene_descriptor(scene(order=order, extra=extra), HE)


def test_descriptor_reads_only_a_pre_action_observation():
    with pytest.raises(TypeError):
        nov.scene_descriptor({"objects": []}, HE)


# --- scaling, masking and unsupported inputs -----------------------------------------------


def test_scaling_is_fitted_on_training_rows_only():
    scaler = nov.fit_scaler(np.array([[0.0], [2.0]]))
    assert (scaler.mean[0], scaler.scale[0]) == (1.0, 1.0)  # population SD of {0, 2} is 1
    z = scaler.transform(np.array([[1e9], [-1e9]]))
    assert z[:, 0].tolist() == [1e9 - 1.0, -1e9 - 1.0]
    assert (scaler.mean[0], scaler.scale[0]) == (1.0, 1.0)


def test_constant_masking_and_unsupported_tolerance():
    train = np.array([[5.0, 1e6, 0.0, 0.0], [5.0, 1e6 + 1e-7, 2e-12, 4e-12]])
    scaler = nov.fit_scaler(train)
    # SDs: 0, 5e-8 (<= 1e-12 * 1e6), 1e-12 (== threshold, masked), 2e-12 (> threshold).
    assert scaler.mask.tolist() == [True, True, True, False]
    assert scaler.scale[:3].tolist() == [1.0, 1.0, 1.0]
    held = np.array(
        [[7.0, 2e6, 1.0, 3e-12], [5.0 + 4e-12, 1e6, 0.0, 0.0], [5.0 + 1e-11, 1e6, 0.0, 0.0]]
    )
    z = scaler.transform(held)
    assert np.all(z[:, :3] == 0.0) and not np.signbit(z[:, :3]).any()
    assert z[0, 3] == pytest.approx((3e-12 - 2e-12) / 2e-12)
    flags = scaler.unsupported(held)
    # Tolerance 1e-12 * max(1, |mu|): 5 -> 5e-12, so 4e-12 is supported and 1e-11 is not.
    assert flags[:, 0].tolist() == [True, False, True]
    assert flags[0].tolist() == [True, True, True, False]


# --- scores ---------------------------------------------------------------------------------


def test_hand_computable_ten_neighbour_mean():
    reference = np.arange(1.0, 13.0)[:, None]  # 1 .. 12
    assert nov.knn_mean_distance(np.array([[0.0]]), reference).tolist() == [5.5]
    # Euclidean, not squared: (3, 4) offsets give distance 5.
    planar = np.tile([3.0, 4.0], (10, 1))
    assert nov.knn_mean_distance(np.zeros((1, 2)), planar).tolist() == [5.0]


def test_training_self_exclusion_removes_identity_only():
    reference = np.array([[0.0], [0.0]] + [[float(i)] for i in range(1, 11)])
    # Query is reference row 0; row 1 is another root at zero distance and must stay.
    with_exclusion = nov.knn_mean_distance(reference[:1], reference, exclude=[0])
    without = nov.knn_mean_distance(reference[:1], reference)
    assert with_exclusion.tolist() == [sum([0.0] + list(range(1, 10))) / 10]  # 4.5
    assert without.tolist() == [sum([0.0, 0.0] + list(range(1, 9))) / 10]  # 3.6


def test_too_few_reference_rows_is_an_error():
    with pytest.raises(ValueError, match="fewer than 10"):
        nov.knn_mean_distance(np.zeros((1, 1)), np.zeros((10, 1)), exclude=[3])


@pytest.mark.parametrize(
    "positive, negative, expected",
    [
        ([1.0, 1.0], [1.0, 1.0, 1.0], 0.5),  # all tied
        ([3.0, 1.0], [2.0], 0.5),
        ([2.0, 2.0], [1.0, 2.0], 0.75),  # half credit for the ties
        ([5.0], [1.0, 2.0], 1.0),
    ],
)
def test_auroc_with_half_credit_for_ties(positive, negative, expected):
    assert nov.auroc(positive, negative) == expected


# --- the pipeline on a synthetic dataset ------------------------------------------------------

SPLITS = ["train"] * 14 + ["validation"] * 2 + ["calibration"] * 4 + ["dev_shift"] * 3


def synthetic_inputs(rng_seed=0, odd_calibration_size=False):
    rng = np.random.default_rng(rng_seed)
    per_root, roots, examples = [], [], []
    for i, split in enumerate(SPLITS):
        size = (0.045, 0.04, 0.08) if odd_calibration_size and i == 16 else T_SIZE
        t = (rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05), 0.84)
        d = (t[0] + 0.15 + 0.1 * rng.random(), t[1] - 0.1 + 0.2 * rng.random(), 0.855)
        per_root.append(
            to_arrays(
                scene(t=t, t_yaw=rng.uniform(-3, 3), d=d, d_yaw=rng.uniform(-3, 3), t_size=size)
            )
        )
        rid = f"root-{i:03d}"
        roots.append({"root_id": rid, "admitted": True, "split": split, "observation_row": i})
        for slot in (0, 1):
            examples.append(
                {
                    "example_id": f"{rid}-a{slot}",
                    "root_id": rid,
                    "slot": slot,
                    "projection_row": 2 * i + slot,
                }
            )
    obs = {}
    for k in per_root[0]:
        if k in nov.OBJECT_ARRAYS:
            obs[k] = np.concatenate([a[k] for a in per_root])
        else:
            obs[k] = np.stack([a[k] for a in per_root])
    obs["root_id"] = np.array([r["root_id"] for r in roots], dtype="<U96")
    obs["object_offset"] = np.arange(0, 2 * len(roots) + 1, 2, dtype="<i8")
    flat = {
        "names": np.array(FLAT42_NAMES, dtype="<U32"),
        "version": np.array(1, dtype="<i8"),
        "x": np.zeros((2 * len(roots), 42)),
        "example_id": np.array([e["example_id"] for e in examples], dtype="<U96"),
    }
    return {
        "flat42": flat,
        "observations": obs,
        "roots": roots,
        "examples": examples,
        "dataset_id": "dev1",
        "config_id": "c" * 64,
        "hand_half_extent": list(HE),
    }


def test_one_row_per_scene_and_train_only_reference():
    analysis = nov.analyse(synthetic_inputs())
    assert analysis["root_ids"] == [f"root-{i:03d}" for i in range(len(SPLITS))]
    assert analysis["inspection"]["split_counts"] == {
        "train": 14,
        "validation": 2,
        "calibration": 4,
        "dev_shift": 3,
    }
    table = nov.per_root_table(analysis).decode().splitlines()
    assert len(table) == 1 + len(SPLITS)
    assert len({line.split(",")[0] for line in table[1:]}) == len(SPLITS)
    geo = analysis["scaling"]["nu_geo"]
    assert geo["names"] == list(nov.GEO_NAMES)
    assert set(geo["masked"]) == {
        "target_size_w",
        "target_size_d",
        "target_size_h",
        "target_bit",
        "target_placed",
        "targets_remaining",
        "decisions_remaining",
    }
    assert "object_count" in analysis["scaling"]["nu_full"]["masked"]
    # Held-out scenes never move the scaling: refit on the training rows alone.
    train = analysis["descriptors"][:14, :16]
    np.testing.assert_array_equal(geo["mean"], train.mean(axis=0))


def test_duplicate_root_ids_are_refused():
    analysis = nov.analyse(synthetic_inputs())
    analysis["root_ids"][1] = analysis["root_ids"][0]
    with pytest.raises(DatasetError, match="duplicate root ids"):
        nov.per_root_table(analysis)


def test_unsupported_rows_are_flagged_kept_and_excluded_from_the_primary_comparison():
    analysis = nov.analyse(synthetic_inputs(odd_calibration_size=True))
    for version in nov.VERSIONS:
        assert analysis["unsupported"][version].tolist() == [i == 16 for i in range(len(SPLITS))]
        report = analysis["scaling"][version]["unsupported_input"]["calibration"]
        assert report == {"rows": 1, "denominator": 4, "dimensions": {"target_size_w": 1}}
        assert analysis["summaries"][version]["calibration"]["n"] == 3
        assert analysis["summaries"][version]["excluded_unsupported"]["calibration"] == 1
    table = nov.per_root_table(analysis).decode().splitlines()
    assert table[17].endswith(",1,1") and len(table) == 1 + len(SPLITS)


def test_misaligned_projection_rows_are_refused():
    inp = synthetic_inputs()
    inp["examples"][0]["projection_row"] = 5
    with pytest.raises(DatasetError, match="projection_row"):
        nov.analyse(inp)


# --- guarded loaders and output protection (no full Dev1 validation) -----------------------


def test_loader_uses_the_guarded_interfaces_with_the_pilot_predecessor(tmp_path, monkeypatch):
    from robot_uncertainty.dataset import config as config_module
    from robot_uncertainty.dataset import validate

    inp = synthetic_inputs()
    dev1, pilot = tmp_path / "dev1", tmp_path / "pilot"
    (dev1 / "dataset").mkdir(parents=True)
    (dev1 / "config.json").write_bytes(b"{}")
    lines = "".join(
        json.dumps({**r, "band": "id", "component": "broad"}) + "\n" for r in inp["roots"]
    )
    (dev1 / "dataset" / "roots.jsonl").write_text(lines)
    (dev1 / "dataset" / "examples.jsonl").write_text(
        "".join(json.dumps({**e, "is_baseline": True}) + "\n" for e in inp["examples"])
    )
    calls = []

    def recorder(name, value):
        def call(out, **kwargs):
            calls.append((name, out, kwargs))
            return value

        return call

    monkeypatch.setattr(validate, "load_flat42", recorder("flat42", inp["flat42"]))
    monkeypatch.setattr(validate, "load_observations", recorder("obs", inp["observations"]))
    monkeypatch.setattr(validate, "open_for_analysis", recorder("open", dev1 / "dataset"))
    monkeypatch.setattr(
        config_module,
        "load_config",
        lambda data: {"dataset_id": "dev1", "config_id": "c" * 64, "hand_half_extent": list(HE)},
    )
    loaded = nov.load_inputs(dev1, {"pilot": pilot})
    assert [c[0] for c in calls] == ["flat42", "obs", "open"]
    for _, out, kwargs in calls:  # diagnostic refusal stays the default
        assert out == dev1 and kwargs == {"predecessor_paths": {"pilot": pilot}}
    assert set(loaded["roots"][0]) == {"root_id", "admitted", "split", "observation_row"}
    assert set(loaded["examples"][0]) == {"example_id", "root_id", "slot", "projection_row"}


def test_outputs_inside_an_input_are_refused_before_loading(tmp_path):
    dev1, pilot = tmp_path / "dev1", tmp_path / "pilot"
    dev1.mkdir()
    pilot.mkdir()

    def never(*args):
        raise AssertionError("loaded before the output location was checked")

    for out in (dev1 / "novelty", pilot / "x" / "novelty"):
        with pytest.raises(DatasetError, match="protected input"):
            nov.run(dev1, pilot, out, loader=never)
        assert not out.exists()
    busy = tmp_path / "busy"
    busy.mkdir()
    (busy / "old.json").write_bytes(dumps({}))
    with pytest.raises(DatasetError, match="not empty"):
        nov.run(dev1, pilot, busy, loader=never)


def test_run_writes_every_output_once(tmp_path):
    out = tmp_path / "novelty"
    report = nov.run(
        tmp_path / "dev1",
        tmp_path / "pilot",
        out,
        loader=lambda dev1, preds: synthetic_inputs(),
        plots=True,
    )
    assert sorted(p.name for p in out.iterdir()) == [
        "descriptors_and_scaling.npz",
        "ecdf_calibration_vs_dev_shift.png",
        "per_root.csv",
        "result.json",
    ]
    stored = json.loads((out / "result.json").read_text())
    assert stored["metadata"]["descriptor_version"] == nov.DESCRIPTOR_VERSION
    assert stored["metadata"]["geo_omits"] == list(nov.FULL_NAMES[16:])
    assert set(report["auroc"]) == {"nu_full", "nu_geo"}
    with pytest.raises(DatasetError):
        nov.run(
            tmp_path / "dev1",
            tmp_path / "pilot",
            out,
            loader=lambda dev1, preds: synthetic_inputs(),
        )
