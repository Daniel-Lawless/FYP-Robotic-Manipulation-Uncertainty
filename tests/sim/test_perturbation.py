"""The Option C perturbation record and its v1 law (no simulator needed)."""

import dataclasses
import math
import struct
import subprocess
import sys

import numpy as np
import pytest

from robot_uncertainty.sim import perturbation as P
from robot_uncertainty.sim.perturbation import (
    MAX_PLANAR_OFFSET,
    MAX_YAW_OFFSET,
    OPTION_C_TRUNCATION_SIGMA,
    PERTURBATION_LAWS,
    ExecutionPerturbation,
    canonical_encode,
    manual_perturbation,
    sample_perturbation,
    zero_perturbation,
)

KEY = ("pilot", "root-0001", "slot-0", "repeat-0")


def bits(x: float) -> bytes:
    return struct.pack("<d", x)


def rebuild(p: ExecutionPerturbation, **changes) -> ExecutionPerturbation:
    """p with changed fields and a recomputed perturbation_id (a consistent forgery)."""
    values = {f.name: getattr(p, f.name) for f in dataclasses.fields(p)}
    values.pop("perturbation_id")
    return P._new(**{**values, **changes})


def test_the_module_loads_without_the_simulator() -> None:
    code = (
        "import sys; import robot_uncertainty.sim.perturbation as p; "
        "p.sample_perturbation(0.005, 0.05, ('k',)); "
        "print(sorted(m for m in ('mujoco', 'robosuite') if m in sys.modules))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


def test_constants() -> None:
    assert P.PERTURBATION_VERSION == 1 and OPTION_C_TRUNCATION_SIGMA == 3.0
    assert MAX_PLANAR_OFFSET == 0.05 and MAX_YAW_OFFSET == math.pi / 4
    assert PERTURBATION_LAWS == ("deterministic_zero", "manual", "option_c_truncated_gaussian_v1")


def test_canonical_encoding_is_type_and_length_tagged() -> None:
    distinct = [None, False, True, 0, 1, 0.0, -0.0, 1.0, "", "1", (), ("",), ("a", "b"), ("ab",)]
    encoded = [canonical_encode(v) for v in distinct]
    assert len(set(encoded)) == len(encoded)
    assert canonical_encode(("a", ("b",))) != canonical_encode(("a", "b"))
    assert canonical_encode([1, 2.5]) == canonical_encode((1, 2.5))
    assert canonical_encode(0.1) == b"F" + struct.pack("<d", 0.1)
    for bad in (np.float64(1.0), np.int64(1), b"x", {"a": 1}, 1j):
        with pytest.raises(TypeError):
            canonical_encode(bad)


# --- the three laws ------------------------------------------------------------------------


def test_zero_and_manual_perturbations() -> None:
    z = zero_perturbation()
    assert (z.law, z.sigma_xy, z.sigma_yaw, z.truncation_sigma, z.seed_key) == (
        "deterministic_zero", 0.0, 0.0, None, (),
    )  # fmt: skip
    assert all(bits(v) == bits(0.0) for v in (z.dx, z.dy, z.dyaw))
    assert zero_perturbation() == z
    m = manual_perturbation(0, np.float64(-0.003), np.float32(0.5))
    assert (m.law, m.dx, m.dy, m.dyaw) == ("manual", 0.0, -0.003, 0.5)
    assert all(type(v) is float for v in (m.dx, m.dy, m.dyaw))
    signed = manual_perturbation(-0.0, -0.0, -0.0)
    assert all(bits(v) == bits(-0.0) for v in (signed.dx, signed.dy, signed.dyaw))
    assert len({z.perturbation_id, m.perturbation_id, signed.perturbation_id}) == 3
    assert manual_perturbation(0.0, 0.0, MAX_YAW_OFFSET).dyaw == MAX_YAW_OFFSET
    near = manual_perturbation(0.03, 0.0399, 0.0)  # 49.9 mm
    assert math.hypot(near.dx, near.dy) < MAX_PLANAR_OFFSET


@pytest.mark.parametrize(
    "args",
    [
        (0.04, 0.04, 0.0),  # 56.6 mm
        (0.0, 0.0, MAX_YAW_OFFSET + 1e-12),
        (0.0, 0.0, -MAX_YAW_OFFSET - 1e-12),
        (math.nan, 0.0, 0.0),
        (0.0, math.inf, 0.0),
        (True, 0.0, 0.0),
        (0.0, np.bool_(False), 0.0),
        ("0.01", 0.0, 0.0),
        (None, 0.0, 0.0),
    ],
)
def test_manual_offsets_are_checked(args) -> None:
    with pytest.raises(ValueError):
        manual_perturbation(*args)


def test_fixed_seed_draws_are_deterministic_and_pinned() -> None:
    a, b = (
        sample_perturbation(0.005, 0.05, ("a", "1")),
        sample_perturbation(0.005, 0.05, ("a", "1")),
    )
    assert a == b and a.perturbation_id == b.perturbation_id
    assert (a.law, a.truncation_sigma, a.seed_key) == (
        "option_c_truncated_gaussian_v1", 3.0, ("a", "1"),
    )  # fmt: skip
    # The v1 stream under the pinned NumPy (1.26.4): a change here is a new law version.
    assert (a.dx, a.dy, a.dyaw) == (
        -0.011039559792922529,
        -0.0004254587474941428,
        0.003242357935367791,
    )
    others = {
        sample_perturbation(0.005, 0.05, k).perturbation_id
        for k in (("a", "2"), ("a1",), ("a", "1", ""), ("1", "a"))
    }
    assert a.perturbation_id not in others and len(others) == 4
    # The scales are part of the stream's entropy, not only multipliers.
    c = sample_perturbation(0.010, 0.05, ("a", "1"))
    assert c.dx != 2 * a.dx


def test_truncation_bounds_and_isotropy() -> None:
    sxy, syaw, n = 0.01, 0.1, 3000
    draws = np.array([P._draw_option_c_v1(sxy, syaw, ("stat", str(i))) for i in range(n)])
    radius = np.hypot(draws[:, 0], draws[:, 1]) / sxy
    z = draws[:, 2] / syaw
    assert radius.max() <= 3.0 + 1e-12 and np.abs(z).max() <= 3.0 + 1e-12
    assert radius.max() > 2.5 and np.abs(z).max() > 2.5  # the tails are reached
    # Truncated moments: E r^2 = 2 - 9 e^-4.5 / (1 - e^-4.5) = 1.899 (per axis 0.949);
    # Var z = 1 - 6 phi(3) / (2 Phi(3) - 1) = 0.973.
    assert abs(np.mean(radius**2) / 2 - 0.949) < 0.06
    assert abs(np.var(z) - 0.973) < 0.07
    assert abs(np.mean(draws[:, 0])) < 0.1 * sxy and abs(np.mean(z)) < 0.1
    angle = np.arctan2(draws[:, 1], draws[:, 0])
    counts = np.histogram(angle, bins=4, range=(-math.pi, math.pi))[0]
    assert np.all(np.abs(counts / n - 0.25) < 0.04)  # no preferred direction


def test_zero_scales_give_canonical_zero_offsets() -> None:
    yaw_only = sample_perturbation(0.0, 0.05, KEY)
    xy_only = sample_perturbation(0.005, 0, KEY)
    assert bits(yaw_only.dx) == bits(yaw_only.dy) == bits(0.0) and yaw_only.dyaw != 0.0
    assert bits(xy_only.dyaw) == bits(0.0) and xy_only.dx != 0.0
    assert bits(xy_only.sigma_yaw) == bits(0.0)
    for p, field in ((yaw_only, "dx"), (yaw_only, "dy"), (xy_only, "dyaw")):
        for value in (-0.0, 1e-12, -1e-300):
            with pytest.raises(ValueError, match="draw"):
                rebuild(p, **{field: value})


# --- validation before any random number ---------------------------------------------------


@pytest.fixture
def no_rng(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a random number generator was created")

    monkeypatch.setattr(P.np.random, "SeedSequence", refuse)
    monkeypatch.setattr(P.np.random, "default_rng", refuse)


@pytest.mark.parametrize(
    "sigma_xy, sigma_yaw, seed_key",
    [
        (0.0167, 0.0, KEY),  # 3 sigma = 50.1 mm
        (0.02, 0.0, KEY),
        (0.0, math.pi / 12 + 1e-9, KEY),  # 3 sigma past pi / 4
        (0.0, 1.0, KEY),
        (math.nan, 0.0, KEY),
        (0.0, math.inf, KEY),
        (1e308, 0.0, KEY),  # 3 sigma overflows to inf
        (True, 0.0, KEY),
        (np.bool_(True), 0.0, KEY),
        (-0.001, 0.0, KEY),
        (0.0, -0.01, KEY),
        (-0.0, 0.01, KEY),  # a zero scale must be +0.0
        ("0.01", 0.0, KEY),
        (0.005, 0.05, ()),
        (0.005, 0.05, ["a"]),
        (0.005, 0.05, ("a", 1)),
        (0.005, 0.05, "abc"),
        (0.005, 0.05, ("\ud800",)),
    ],
)
def test_invalid_laws_are_refused_before_any_draw(no_rng, sigma_xy, sigma_yaw, seed_key) -> None:
    with pytest.raises(ValueError):
        sample_perturbation(sigma_xy, sigma_yaw, seed_key)


def test_the_largest_supported_scales_are_accepted() -> None:
    p = sample_perturbation(0.016, math.pi / 12 - 1e-12, KEY)
    assert math.hypot(p.dx, p.dy) <= 0.048 and abs(p.dyaw) <= math.pi / 4


# --- the record ----------------------------------------------------------------------------


def test_records_are_immutable_and_their_ids_checked() -> None:
    p = sample_perturbation(0.005, 0.05, KEY)
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.dx = 0.0
    values = {f.name: getattr(p, f.name) for f in dataclasses.fields(p)}
    with pytest.raises(ValueError, match="perturbation_id"):
        ExecutionPerturbation(**{**values, "perturbation_id": "0" * 64})
    with pytest.raises(ValueError, match="draw"):  # an Option C offset is also re-drawn
        ExecutionPerturbation(**{**values, "dyaw": -p.dyaw})
    m = manual_perturbation(0.01, 0.0, 0.1)
    values = {f.name: getattr(m, f.name) for f in dataclasses.fields(m)}
    with pytest.raises(ValueError, match="perturbation_id"):
        ExecutionPerturbation(**{**values, "dyaw": -0.1})


def test_unsupported_truncation_is_refused() -> None:
    p = sample_perturbation(0.005, 0.05, KEY)
    for value in (2.0, 3.0000000000000004, None, 3):
        with pytest.raises(ValueError):
            rebuild(p, truncation_sigma=value)


def test_a_supported_but_seed_inconsistent_offset_is_refused() -> None:
    p = sample_perturbation(0.005, 0.05, KEY)
    other = sample_perturbation(0.005, 0.05, ("another",))
    for changes in (
        {"dx": p.dx + 1e-6},
        {"dyaw": 0.0},
        {"dx": other.dx, "dy": other.dy, "dyaw": other.dyaw},  # another key's valid draw
        {"seed_key": ("another", "key")},
        {"sigma_xy": 0.006},
    ):
        with pytest.raises(ValueError, match="draw"):
            rebuild(p, **changes)


def test_manual_and_sampled_provenance_stay_separate() -> None:
    s = sample_perturbation(0.005, 0.05, KEY)
    m = manual_perturbation(s.dx, s.dy, s.dyaw)
    assert (m.dx, m.dy, m.dyaw) == (s.dx, s.dy, s.dyaw) and m.perturbation_id != s.perturbation_id
    for changes in (
        {"seed_key": KEY},
        {"sigma_xy": 0.005},
        {"sigma_yaw": 0.05},
        {"truncation_sigma": 3.0},
        {"sigma_xy": -0.0},
    ):
        with pytest.raises(ValueError):
            rebuild(m, **changes)
    with pytest.raises(ValueError, match="seed_key"):
        rebuild(s, seed_key=())
    z = zero_perturbation()
    for changes in ({"dx": -0.0}, {"dyaw": 1e-9}, {"seed_key": ("k",)}):
        with pytest.raises(ValueError):
            rebuild(z, **changes)
    relabelled = rebuild(z, law="manual")  # a valid record, but a different one
    assert relabelled.perturbation_id != z.perturbation_id


@pytest.mark.parametrize(
    "changes",
    [
        {"version": 2},
        {"version": True},
        {"law": "gaussian"},
        {"law": None},
        {"dx": np.float64(0.0)},
        {"dx": 0},
        {"dx": math.nan},
        {"dy": True},
        {"seed_key": []},
        {"seed_key": None},
        {"truncation_sigma": np.float64(3.0)},
    ],
)
def test_wrong_types_are_refused(changes) -> None:
    z = zero_perturbation()
    values = {f.name: getattr(z, f.name) for f in dataclasses.fields(z)}
    # The id is checked last: these fail on their own field, whatever the id.
    with pytest.raises(ValueError) as caught:
        ExecutionPerturbation(**{**values, **changes})
    assert "perturbation_id" not in str(caught.value)
