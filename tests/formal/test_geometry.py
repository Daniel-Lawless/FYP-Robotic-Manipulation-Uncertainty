import math

import numpy as np
import pytest
from formal_synthetic import observation

from robot_uncertainty.dataset.files import IntegrityError
from robot_uncertainty.formal import geometry
from robot_uncertainty.stochastic import plan as planning

TARGET = (0.0, -0.1, 0.0)  # the goal is at (0, 0.18): the path runs along +y


def layout(*others):
    return {"target": TARGET, **{f"distractor_{i}": o for i, o in enumerate(others)}}


def removable(position, heading=0.0):
    mask = geometry.removal_mask(observation(layout((*position, 0.0))), heading)
    return mask["distractors"][0]


def test_mask_boundaries_are_strict():
    up, down = (lambda v: np.nextafter(v, 1)), (lambda v: np.nextafter(v, -1))
    assert not removable((0.16, -0.1))["removable"]
    assert removable((float(up(0.16)), -0.1))["removable"]
    assert not removable((float(down(0.16)), -0.1))["removable"]
    # Behind the target: x = 0, so only y and the 0.10 corridor decide.
    assert not removable((0.0, -0.195))["removable"]  # y outside, path 0.095
    assert removable((0.0, -0.21))["removable"]
    on = removable((0.10, 0.0), heading=0.0)  # path exactly 0.10 with y = 0.10 outside
    assert on["path_distance"] == 0.10 and on["path_margin"] == 0 and not on["removable"]


def test_mask_uses_the_grasp_frame_and_segment_end():
    a = removable((0.12, -0.1), heading=0.0)
    b = removable((0.12, -0.1), heading=math.pi / 2)
    assert not a["removable"] and b["removable"]  # |x| = 0.12 against |y| = 0.12
    assert a["x"] == pytest.approx(0.12) and b["y"] == pytest.approx(-0.12)
    beyond = removable((0.0, 0.33))  # past the goal: distance to the end point, not the line
    assert beyond["path_distance"] == pytest.approx(0.15)


def test_removal_order_is_the_protocol_string():
    import hashlib

    names = [f"distractor_{i}" for i in range(8)]
    key = lambda n: hashlib.sha256(f"m34_eval_v1|removal|m34e1-d8-0000001|{n}".encode()).hexdigest()  # noqa: E731,E501
    got = geometry.removal_order("m34_eval_v1", "m34e1-d8-0000001", reversed(names))
    assert got == sorted(names, key=key)
    with pytest.raises(IntegrityError):
        geometry.removal_order("m34_eval_v1", "a|b", names)


def test_reduced_layout_and_scene_identity():
    full = layout((0.2, 0.1, 0.3), (0.3, 0.1, 0.1), (-0.3, 0.0, 0.2), (0.25, -0.2, 0.0))
    reduced, names = geometry.reduced_layout(full, ["distractor_2", "distractor_0"])
    assert names == {"distractor_1": "distractor_0", "distractor_3": "distractor_1"}
    assert reduced["distractor_0"] is full["distractor_1"] and reduced["target"] is full["target"]
    assert geometry.scene_id("r", full, ["distractor_2", "distractor_0"]) == "r-keep13"
    assert geometry.scene_id("r", full, []) == "r"
    assert geometry.scene_id("r", full, list(full)[1:]) == "r-keepnone"
    for bad in (["distractor_9"], ["distractor_1"] * 2, ["target"]):
        with pytest.raises(IntegrityError):
            geometry.reduced_layout(full, bad)


def test_geometry_hash_ignores_names_order_and_quarter_turns():
    a = layout((0.2, 0.1, 0.25), (0.3, 0.1, 0.5))
    b = layout((0.3, 0.1, 0.5), (0.2, 0.1, 0.25))
    assert geometry.geometry_sha256(a) == geometry.geometry_sha256(b)
    moved = layout((float(np.nextafter(0.2, 1)), 0.1, 0.25), (0.3, 0.1, 0.5))
    assert geometry.geometry_sha256(a) != geometry.geometry_sha256(moved)
    turned = layout((0.2, 0.1, 0.25 + math.pi), (0.3, 0.1, 0.5 - math.pi))
    assert geometry.geometry_sha256(a) == geometry.geometry_sha256(turned)


def test_family_index_matches_the_direct_search():
    rng = np.random.default_rng(3)
    index, stored = geometry.FamilyIndex(), []
    for i in range(300):
        t = (*rng.uniform(-0.01, 0.01, 2), rng.uniform(0, 0.2))
        v = {"target": t, "distractor_0": (0.2 + rng.uniform(0, 0.008), 0.0, 0.1)}
        family = f"f{i % 7}" if i % 5 else None
        want = next(
            (
                k
                for k, f, o in stored
                if (f is None or f != family)
                and planning.near_duplicate({"layout": v}, {"layout": o})
            ),
            None,
        )
        assert index.find(v, family) == want
        index.add(str(i), v, family)
        stored.append((str(i), family, v))
    assert len(index) == 300 and any(index.find(o) for _, _, o in stored)
