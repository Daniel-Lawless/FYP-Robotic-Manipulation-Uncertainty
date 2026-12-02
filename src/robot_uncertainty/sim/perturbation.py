"""Option C execution perturbation: an explicit, versioned offset of the commanded grasp.

An ExecutionPerturbation is a planar offset (dx, dy) of the commanded grasp point and a
wrist-yaw offset dyaw of the commanded closing heading, both in the world frame, applied
once by primitives.top_grasp after the nominal grasp is resolved from the observation
(see top_grasp). It changes what the robot is commanded to do, not what it observes or
how the outcome is judged; the achieved motion is whatever the controller, its
tolerances and the contacts make of the command.

Laws (PERTURBATION_LAWS):
- "deterministic_zero": no offset; scales 0, no truncation, no seed. Behaves exactly as
  no perturbation at all (top_grasp's zero-preserving application), but is a recorded,
  identified choice.
- "manual": an explicit offset, for tests and diagnostics; scales 0, no truncation, no
  seed (it carries no sampled provenance).
- "option_c_truncated_gaussian_v1": (dx, dy) = sigma_xy * (u, v) with (u, v) standard
  bivariate normal conditioned on hypot(u, v) <= 3 (radial truncation, isotropic), and
  dyaw = sigma_yaw * z with z standard normal conditioned on |z| <= 3, the two drawn
  independently by rejection from one stream derived from (law, scales, truncation,
  seed_key) alone (_draw_option_c_v1). A zero scale gives an exact +0.0 offset on that
  axis without drawing. The law's whole support must lie inside the hard bounds:
  3 sigma_xy <= MAX_PLANAR_OFFSET and 3 sigma_yaw <= MAX_YAW_OFFSET, checked before any
  draw. Nothing about the scene, the robot or the outcome enters the draw, and a draw is
  never repeated or rejected for being hard to execute.

Reconstruction: the v1 draw depends on NumPy's PCG64 bit generator, SeedSequence and
Generator.standard_normal (ziggurat) stream as pinned in data/validation/requirements-
lock.txt and recorded in replay.ExecutionIdentity.versions. Validation recomputes the
draw and requires the stored offsets bit for bit, so a record decoded under a NumPy whose
stream differs is refused rather than silently reinterpreted.

This module imports only the standard library and NumPy (no MuJoCo, robosuite or other
simulation module), so perturbations can be planned and checked anywhere.
"""

from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass, fields

import numpy as np

PERTURBATION_VERSION = 1
OPTION_C_TRUNCATION_SIGMA = 3.0
MAX_PLANAR_OFFSET = 0.05  # metres, hypot(dx, dy)
MAX_YAW_OFFSET = math.pi / 4  # radians, |dyaw|
PERTURBATION_LAWS = ("deterministic_zero", "manual", "option_c_truncated_gaussian_v1")
DOMAIN_TAG = b"robot_uncertainty/option_c_perturbation/v1"
_OPTION_C = "option_c_truncated_gaussian_v1"
_POSITIVE_ZERO = struct.pack("<d", 0.0)


# --- canonical encoding ---------------------------------------------------------------------


def canonical_encode(value) -> bytes:
    """Unambiguous bytes of a value: a one-byte type tag, then for variable-length values a
    big-endian u64 length, then the content. None "N"; bool "B" + one byte; int "I" + its
    decimal digits; float "F" + IEEE-754 binary64 little-endian (exact bits, signed zeros
    and all); str "S" + UTF-8; tuple or list "T" + the item count, then each item. Anything
    else is a TypeError."""
    if value is None:
        return b"N"
    if type(value) is bool:
        return b"B" + (b"\x01" if value else b"\x00")
    if type(value) is int:
        digits = str(value).encode("ascii")
        return b"I" + len(digits).to_bytes(8, "big") + digits
    if type(value) is float:
        return b"F" + struct.pack("<d", value)
    if type(value) is str:
        text = value.encode("utf-8")  # UnicodeEncodeError (a ValueError) for lone surrogates
        return b"S" + len(text).to_bytes(8, "big") + text
    if type(value) in (tuple, list):
        return b"T" + len(value).to_bytes(8, "big") + b"".join(canonical_encode(v) for v in value)
    raise TypeError(f"cannot canonically encode a {type(value).__name__}")


def _digest(*parts) -> bytes:
    return hashlib.sha256(DOMAIN_TAG + canonical_encode(parts)).digest()


# --- the v1 draw ----------------------------------------------------------------------------


def _draw_option_c_v1(
    sigma_xy: float, sigma_yaw: float, seed_key: tuple[str, ...]
) -> tuple[float, float, float]:
    """(dx, dy, dyaw) of option_c_truncated_gaussian_v1; pure and deterministic.

    entropy = the first 16 bytes, big-endian, of sha256(DOMAIN_TAG + canonical_encode((law,
    sigma_xy, sigma_yaw, OPTION_C_TRUNCATION_SIGMA, seed_key))), seeding
    np.random.default_rng(np.random.SeedSequence(entropy)) (PCG64). The planar pair is
    drawn first (pairs of standard normals until hypot <= 3), then the yaw (standard
    normals until |z| <= 3); a zero scale skips its draws and gives +0.0. Callers validate
    the arguments first (see sample_perturbation)."""
    digest = _digest(_OPTION_C, sigma_xy, sigma_yaw, OPTION_C_TRUNCATION_SIGMA, seed_key)
    rng = np.random.default_rng(np.random.SeedSequence(int.from_bytes(digest[:16], "big")))
    dx = dy = dyaw = 0.0
    if sigma_xy != 0.0:
        while True:
            u, v = (float(n) for n in rng.standard_normal(2))
            if math.hypot(u, v) <= OPTION_C_TRUNCATION_SIGMA:
                break
        dx, dy = float(sigma_xy * u), float(sigma_xy * v)
    if sigma_yaw != 0.0:
        while True:
            z = float(rng.standard_normal())
            if abs(z) <= OPTION_C_TRUNCATION_SIGMA:
                break
        dyaw = float(sigma_yaw * z)
    return dx, dy, dyaw


# --- the record -----------------------------------------------------------------------------


def _is_positive_zero(value: float) -> bool:
    return struct.pack("<d", value) == _POSITIVE_ZERO


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"perturbation: {message}")


def _check_scales(sigma_xy: float, sigma_yaw: float) -> None:
    """Scale checks shared by the record and the sampler (exact floats assumed)."""
    for name, value in (("sigma_xy", sigma_xy), ("sigma_yaw", sigma_yaw)):
        _check(value >= 0.0, f"{name} must not be negative, not {value!r}")
        _check(value != 0.0 or _is_positive_zero(value), f"a zero {name} must be +0.0")


def _check_support(sigma_xy: float, sigma_yaw: float) -> None:
    """The whole truncated law lies inside the hard bounds."""
    xy, yaw = OPTION_C_TRUNCATION_SIGMA * sigma_xy, OPTION_C_TRUNCATION_SIGMA * sigma_yaw
    _check(
        math.isfinite(xy) and xy <= MAX_PLANAR_OFFSET,
        f"3 sigma_xy = {xy!r} m exceeds the planar bound {MAX_PLANAR_OFFSET} m",
    )
    _check(
        math.isfinite(yaw) and yaw <= MAX_YAW_OFFSET,
        f"3 sigma_yaw = {yaw!r} rad exceeds the yaw bound {MAX_YAW_OFFSET!r} rad",
    )


def _check_seed_key(seed_key) -> None:
    _check(
        type(seed_key) is tuple and all(type(k) is str for k in seed_key),
        f"seed_key must be a tuple of str, not {seed_key!r}",
    )
    for key in seed_key:
        try:
            key.encode("utf-8")
        except UnicodeEncodeError as error:
            raise ValueError(f"perturbation: seed_key item {key!r} is not UTF-8") from error


def _perturbation_id(values: dict) -> str:
    return hashlib.sha256(
        DOMAIN_TAG + canonical_encode(("perturbation_id", [[k, values[k]] for k in values]))
    ).hexdigest()


@dataclass(frozen=True, slots=True)
class ExecutionPerturbation:
    """One execution's grasp-command perturbation (see the module docstring).

    Every number is an exact Python float; perturbation_id is the SHA-256 of every other
    field, by name and in order (canonical_encode). Construction validates everything,
    including that an Option C offset is the law's draw for its seed_key, bit for bit
    (ValueError)."""

    version: int
    law: str
    sigma_xy: float  # scale of the underlying planar Gaussian, per axis, metres
    sigma_yaw: float  # scale of the underlying yaw Gaussian, radians
    truncation_sigma: float | None
    seed_key: tuple[str, ...]
    dx: float  # metres, world frame
    dy: float
    dyaw: float  # radians, added to the nominal closing heading
    perturbation_id: str

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        _check(
            type(self.version) is int and self.version == PERTURBATION_VERSION,
            f"version must be {PERTURBATION_VERSION}, not {self.version!r}",
        )
        _check(
            type(self.law) is str and self.law in PERTURBATION_LAWS,
            f"law must be one of {PERTURBATION_LAWS}, not {self.law!r}",
        )
        for name in ("sigma_xy", "sigma_yaw", "dx", "dy", "dyaw"):
            value = getattr(self, name)
            _check(type(value) is float, f"{name} must be a float, not {value!r}")
            _check(math.isfinite(value), f"{name} must be finite, not {value!r}")
        _check(
            self.truncation_sigma is None or type(self.truncation_sigma) is float,
            f"truncation_sigma must be None or a float, not {self.truncation_sigma!r}",
        )
        _check_seed_key(self.seed_key)
        _check_scales(self.sigma_xy, self.sigma_yaw)
        _check(
            math.hypot(self.dx, self.dy) <= MAX_PLANAR_OFFSET,
            f"planar offset {math.hypot(self.dx, self.dy)!r} m exceeds {MAX_PLANAR_OFFSET} m",
        )
        _check(
            abs(self.dyaw) <= MAX_YAW_OFFSET,
            f"yaw offset {self.dyaw!r} rad exceeds {MAX_YAW_OFFSET!r} rad",
        )
        if self.law == _OPTION_C:
            _check(
                self.truncation_sigma == OPTION_C_TRUNCATION_SIGMA,
                f"{_OPTION_C} has truncation_sigma {OPTION_C_TRUNCATION_SIGMA}",
            )
            _check(len(self.seed_key) >= 1, f"{_OPTION_C} needs a seed_key")
            _check_support(self.sigma_xy, self.sigma_yaw)
            drawn = _draw_option_c_v1(self.sigma_xy, self.sigma_yaw, self.seed_key)
            _check(
                all(
                    struct.pack("<d", a) == struct.pack("<d", b)
                    for a, b in zip((self.dx, self.dy, self.dyaw), drawn, strict=True)
                ),
                f"(dx, dy, dyaw) is not the {_OPTION_C} draw for its seed_key",
            )
        else:
            _check(
                _is_positive_zero(self.sigma_xy) and _is_positive_zero(self.sigma_yaw),
                f"{self.law} has zero scales",
            )
            _check(self.truncation_sigma is None, f"{self.law} has no truncation")
            _check(self.seed_key == (), f"{self.law} has no seed_key")
            if self.law == "deterministic_zero":
                _check(
                    all(_is_positive_zero(v) for v in (self.dx, self.dy, self.dyaw)),
                    "deterministic_zero has offsets of exactly +0.0",
                )
        values = {f.name: getattr(self, f.name) for f in fields(self)}
        values.pop("perturbation_id")
        _check(
            self.perturbation_id == _perturbation_id(values),
            "perturbation_id does not match the perturbation",
        )


def _new(**values) -> ExecutionPerturbation:
    return ExecutionPerturbation(**values, perturbation_id=_perturbation_id(values))


def _real(value, what: str) -> float:
    """A finite real number given as input, as an exact float; bools are refused."""
    _check(
        not isinstance(value, (bool, np.bool_))
        and isinstance(value, (int, float, np.integer, np.floating)),
        f"{what} must be a real number, not {value!r}",
    )
    number = float(value)
    _check(math.isfinite(number), f"{what} must be finite, not {number!r}")
    return number


def zero_perturbation() -> ExecutionPerturbation:
    """The explicit no-offset perturbation."""
    return _new(
        version=PERTURBATION_VERSION,
        law="deterministic_zero",
        sigma_xy=0.0,
        sigma_yaw=0.0,
        truncation_sigma=None,
        seed_key=(),
        dx=0.0,
        dy=0.0,
        dyaw=0.0,
    )


def manual_perturbation(dx: float, dy: float, dyaw: float) -> ExecutionPerturbation:
    """An explicit offset (metres, metres, radians; within the hard bounds), kept exactly
    (a -0.0 stays -0.0 and is applied as no offset)."""
    return _new(
        version=PERTURBATION_VERSION,
        law="manual",
        sigma_xy=0.0,
        sigma_yaw=0.0,
        truncation_sigma=None,
        seed_key=(),
        dx=_real(dx, "dx"),
        dy=_real(dy, "dy"),
        dyaw=_real(dyaw, "dyaw"),
    )


def sample_perturbation(
    sigma_xy: float, sigma_yaw: float, seed_key: tuple[str, ...]
) -> ExecutionPerturbation:
    """The option_c_truncated_gaussian_v1 draw for (sigma_xy, sigma_yaw, seed_key).

    Every argument and the law's whole support are checked before any random number is
    drawn (ValueError). A zero scale must be +0.0 (a -0.0 scale is refused, so equal laws
    have equal ids). seed_key is a non-empty tuple of str naming the execution, e.g.
    (dataset id, root id, action slot, repeat index); it alone, with the law and the
    scales, decides the draw."""
    sigma_xy, sigma_yaw = _real(sigma_xy, "sigma_xy"), _real(sigma_yaw, "sigma_yaw")
    _check_scales(sigma_xy, sigma_yaw)
    _check_support(sigma_xy, sigma_yaw)
    _check_seed_key(seed_key)
    _check(len(seed_key) >= 1, f"{_OPTION_C} needs a seed_key")
    dx, dy, dyaw = _draw_option_c_v1(sigma_xy, sigma_yaw, seed_key)
    return _new(
        version=PERTURBATION_VERSION,
        law=_OPTION_C,
        sigma_xy=sigma_xy,
        sigma_yaw=sigma_yaw,
        truncation_sigma=OPTION_C_TRUNCATION_SIGMA,
        seed_key=seed_key,
        dx=dx,
        dy=dy,
        dyaw=dyaw,
    )
