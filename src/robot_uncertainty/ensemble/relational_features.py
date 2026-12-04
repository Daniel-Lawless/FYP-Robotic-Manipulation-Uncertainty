"""M3.3 relational features (version m3_relational_features/v1) and their preprocessing.

The constructor reads only the approved model-input dictionary that devset.batch returns
(objects, object_mask, roots, action_closing_heading, action_target_object). It never sees
a LoadedDataset, labels or metadata, so ids, names, splits, perturbations, seeds, slots and
outcomes cannot enter a feature. Object roles and the target index are used only to select
rows; storage order, names and indices never become numbers.

Per example (notation of notes/M3_3_specification.md): the 30-dimensional context c, one
8-dimensional relation row r_i per real distractor (variable count, compacted to the front
and masked), and the observed distractor count n (never clipped). theta is
actions.execution_heading(a, psi_t, psi_e): the nominal resolved gripper yaw from the
pre-action observation, not the realised perturbed heading. The robot base must be
upright (its z axis the world z axis); its yaw beta is then atan2(R[1,0], R[0,0]).

Preprocessing is fitted on the labelled training rows of one training subset only:
context moments once per example, relation moments over valid distractor rows, count
moments once per example; population SD; the historical constant-feature convention
(constant: not sigma > 1e-12 max(1, |mu|); scale one and an exact zero output). A fitted
subset with no relation rows gets neutral relation preprocessing (mean 0, scale 1), and
that condition is recorded and reported at inference. Departures from constant-feature
training support are reported, never excluded or clipped.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from robot_uncertainty.dataset.files import npz_bytes, sha256
from robot_uncertainty.sim.actions import execution_heading

FEATURE_VERSION = "m3_relational_features/v1"
CONTEXT_NAMES = (
    "target_base_x",
    "target_base_y",
    "target_base_z",
    "target_size_x",
    "target_size_y",
    "target_size_z",
    "target_yaw4_sin",
    "target_yaw4_cos",
    "goal_minus_target_base_x",
    "goal_minus_target_base_y",
    "goal_minus_target_base_z",
    "goal_radius",
    "eef_minus_target_base_x",
    "eef_minus_target_base_y",
    "eef_minus_target_base_z",
    "eef_yaw_sin",
    "eef_yaw_cos",
    "gripper_width",
    *(f"joint_{j}" for j in range(7)),
    "closing2_sin",
    "closing2_cos",
    "heading_sin",
    "heading_cos",
    "wrist_turn",
)
RELATION_NAMES = (
    "distractor_action_x",
    "distractor_action_y",
    "distractor_action_z",
    "distractor_size_x",
    "distractor_size_y",
    "distractor_size_z",
    "distractor_yaw4_sin",
    "distractor_yaw4_cos",
)
COUNT_NAME = "distractor_count"
N_CONTEXT, N_RELATION = len(CONTEXT_NAMES), len(RELATION_NAMES)
assert (N_CONTEXT, N_RELATION) == (30, 8)

# The approved model-input dictionary (devset.batch), exactly.
INPUT_KEYS = frozenset(
    {"objects", "object_mask", "roots", "action_closing_heading", "action_target_object"}
)
OBJECT_KEYS = frozenset(
    {"object_role", "object_position", "object_yaw", "object_size", "object_placed"}
)
ROOT_KEYS = frozenset(
    {
        "goal_position",
        "goal_radius",
        "eef_position",
        "eef_yaw",
        "gripper_width",
        "joint_positions",
        "robot_base_position",
        "robot_base_rotation",
        "decision_index",
        "targets_remaining",
        "decisions_remaining",
    }
)
# Read by this version; the rest (placed flags, task counters) stay in the raw dataset.
UPRIGHT_TOLERANCE = 1e-9
CONSTANT_RELATIVE = 1e-12  # the historical flat.MASK_RELATIVE convention
SUPPORT_RELATIVE = 1e-12  # flat.UNSUPPORTED_RELATIVE


class FeatureError(ValueError):
    """The model inputs violate the feature contract (refused, never repaired)."""


@dataclass(frozen=True)
class RelationalFeatures:
    """context (B, 30); relations (B, M, 8) with real distractors first and exact zeros
    elsewhere; relation_mask (B, M); count (B,) the number of real distractors. M is the
    largest count in the batch, possibly zero."""

    context: np.ndarray
    relations: np.ndarray
    relation_mask: np.ndarray
    count: np.ndarray

    def __len__(self) -> int:
        return len(self.context)

    def take(self, indices) -> RelationalFeatures:
        i = np.asarray(indices, dtype=np.int64)
        return RelationalFeatures(
            self.context[i], self.relations[i], self.relation_mask[i], self.count[i]
        )


def _array(value, what: str, dtype=np.float64) -> np.ndarray:
    if not isinstance(value, np.ndarray):
        raise FeatureError(f"{what} must be an ndarray")
    return np.asarray(value, dtype=dtype)


def base_yaw(rotation: np.ndarray) -> np.ndarray:
    """beta per example from (B, 3, 3) base rotations, refusing any base that is not
    upright (z axis = world z within UPRIGHT_TOLERANCE): a tilted base is never read as
    its yaw alone."""
    r = np.asarray(rotation, dtype=np.float64)
    tilt = np.maximum.reduce(
        [
            np.abs(r[:, 2, 2] - 1.0),
            np.abs(r[:, 0, 2]),
            np.abs(r[:, 1, 2]),
            np.abs(r[:, 2, 0]),
            np.abs(r[:, 2, 1]),
        ]
    )
    if np.any(tilt > UPRIGHT_TOLERANCE):
        raise FeatureError(
            f"robot base is not upright (max deviation {float(tilt.max()):.3g}); feature "
            f"version {FEATURE_VERSION} supports only the upright tabletop base"
        )
    return np.arctan2(r[:, 1, 0], r[:, 0, 0])


def build_features(inputs: dict) -> RelationalFeatures:
    """The m3_relational_features/v1 representation of a devset.batch input dictionary."""
    if type(inputs) is not dict or set(inputs) != INPUT_KEYS:
        raise FeatureError(
            f"features take exactly the model-input dictionary {sorted(INPUT_KEYS)}, "
            f"not {type(inputs).__name__}"
            + (f" with {sorted(inputs)}" if isinstance(inputs, dict) else "")
        )
    objects, roots = inputs["objects"], inputs["roots"]
    if type(objects) is not dict or set(objects) != OBJECT_KEYS:
        raise FeatureError(f"objects must hold exactly {sorted(OBJECT_KEYS)}")
    if type(roots) is not dict or set(roots) != ROOT_KEYS:
        raise FeatureError(f"roots must hold exactly {sorted(ROOT_KEYS)}")
    mask = _array(inputs["object_mask"], "object_mask", bool)
    if mask.ndim != 2:
        raise FeatureError("object_mask must be (B, N)")
    b, n = mask.shape
    role = np.asarray(objects["object_role"])
    pos = _array(objects["object_position"], "object_position")
    yaw = _array(objects["object_yaw"], "object_yaw")
    size = _array(objects["object_size"], "object_size")
    shapes = {
        "object_role": (role.shape, (b, n)),
        "object_position": (pos.shape, (b, n, 3)),
        "object_yaw": (yaw.shape, (b, n)),
        "object_size": (size.shape, (b, n, 3)),
    }
    expected_roots = {
        "goal_position": (b, 3),
        "goal_radius": (b,),
        "eef_position": (b, 3),
        "eef_yaw": (b,),
        "gripper_width": (b,),
        "joint_positions": (b, 7),
        "robot_base_position": (b, 3),
        "robot_base_rotation": (b, 3, 3),
    }
    r = {k: _array(roots[k], k) for k in expected_roots}
    shapes.update({k: (r[k].shape, s) for k, s in expected_roots.items()})
    a = _array(inputs["action_closing_heading"], "action_closing_heading")
    t = np.asarray(inputs["action_target_object"])
    shapes.update(
        {"action_closing_heading": (a.shape, (b,)), "action_target_object": (t.shape, (b,))}
    )
    bad = {k: got for k, (got, want) in shapes.items() if got != want}
    if bad:
        raise FeatureError(f"input shapes {bad} do not match B={b}, N={n}")
    if t.dtype.kind not in "iu":
        raise FeatureError("action_target_object must be integer row indices")
    rows = np.arange(b)
    if np.any((t < 0) | (t >= max(n, 1))) or (n == 0 and b > 0):
        raise FeatureError("action_target_object is outside the scene's object rows")
    t = t.astype(np.int64)
    is_target = mask & (role == "target")
    if not np.all(mask[rows, t]) or not np.all(role[rows, t] == "target"):
        raise FeatureError("the action's target row is padding or not the target role")
    if np.any(is_target.sum(axis=1) != 1):
        raise FeatureError("every scene must hold exactly one target")
    distractor = mask & (role == "distractor")
    other = mask & ~is_target & ~distractor
    if np.any(other):
        raise FeatureError(
            f"roles {sorted(set(role[other].tolist()))} are not supported by {FEATURE_VERSION}"
        )
    # Only real rows are read: padding never enters any arithmetic.
    pos = np.where(mask[..., None], pos, 0.0)
    yaw = np.where(mask, yaw, 0.0)
    size = np.where(mask[..., None], size, 0.0)
    real = [pos, yaw, size, *r.values(), a]
    if not all(np.all(np.isfinite(x)) for x in real):
        raise FeatureError("model inputs must be finite")

    beta = base_yaw(r["robot_base_rotation"])
    rot = r["robot_base_rotation"]
    p_b = r["robot_base_position"]
    p_t, psi_t, size_t = pos[rows, t], yaw[rows, t], size[rows, t]
    p_e, psi_e, p_g = r["eef_position"], r["eef_yaw"], r["goal_position"]
    theta = np.array(
        [execution_heading(float(a[i]), float(psi_t[i]), float(psi_e[i])) for i in range(b)],
        dtype=np.float64,
    ).reshape(b)

    def to_base(v):  # R_b^T v, per example
        return np.einsum("bji,bj->bi", rot, v)

    context = np.concatenate(
        [
            to_base(p_t - p_b),
            size_t,
            np.stack([np.sin(4 * (psi_t - beta)), np.cos(4 * (psi_t - beta))], 1),
            to_base(p_g - p_t),
            r["goal_radius"][:, None],
            to_base(p_e - p_t),
            np.stack([np.sin(psi_e - beta), np.cos(psi_e - beta)], 1),
            r["gripper_width"][:, None],
            r["joint_positions"],
            np.stack([np.sin(2 * (a - beta)), np.cos(2 * (a - beta))], 1),
            np.stack([np.sin(theta - beta), np.cos(theta - beta)], 1),
            (theta - psi_e)[:, None],
        ],
        axis=1,
    ).reshape(b, N_CONTEXT)

    count = distractor.sum(axis=1).astype(np.int64)
    m = int(count.max()) if b else 0
    order = np.argsort(~distractor, axis=1, kind="stable")[:, :m]  # real distractors first
    d = np.take_along_axis(pos, order[..., None], 1) - p_t[:, None, :]
    c, s = np.cos(theta)[:, None], np.sin(theta)[:, None]
    psi_i = np.take_along_axis(yaw, order, 1)
    relations = np.concatenate(
        [
            np.stack(
                [c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1], d[..., 2]], -1
            ),
            np.take_along_axis(size, order[..., None], 1),
            np.stack(
                [np.sin(4 * (psi_i - theta[:, None])), np.cos(4 * (psi_i - theta[:, None]))], -1
            ),
        ],
        axis=-1,
    ).reshape(b, m, N_RELATION)
    relation_mask = np.arange(m)[None, :] < count[:, None]
    relations = np.where(relation_mask[..., None], relations, 0.0)
    return RelationalFeatures(context, relations, relation_mask, count)


# --- preprocessing ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Moments:
    """Column moments with the constant-feature convention; observed=False is the neutral
    no-observation case (mean 0, scale 1, nothing constant)."""

    mean: np.ndarray
    std: np.ndarray
    scale: np.ndarray
    constant: np.ndarray
    observed: bool = True

    @classmethod
    def fit(cls, x: np.ndarray, width: int) -> Moments:
        x = np.asarray(x, dtype=np.float64).reshape(-1, width)
        if not np.all(np.isfinite(x)):
            raise FeatureError("training features must be finite")
        if len(x) == 0:
            zero = np.zeros(width)
            return cls(zero, zero.copy(), np.ones(width), np.zeros(width, bool), False)
        mean, std = x.mean(axis=0), x.std(axis=0, ddof=0)
        constant = ~(std > CONSTANT_RELATIVE * np.maximum(1.0, np.abs(mean)))
        return cls(mean, std, np.where(constant, 1.0, std), constant, True)

    def transform(self, x: np.ndarray) -> np.ndarray:
        z = (np.asarray(x, dtype=np.float64) - self.mean) / self.scale
        z[..., self.constant] = 0.0
        return z

    def departures(self, x: np.ndarray) -> np.ndarray:
        """True where a constant column's raw value departs from its training value."""
        tolerance = SUPPORT_RELATIVE * np.maximum(1.0, np.abs(self.mean))
        return (np.abs(np.asarray(x, dtype=np.float64) - self.mean) > tolerance) & self.constant


@dataclass(frozen=True)
class Standardised:
    """Model-ready arrays: context (B, 30), relations (B, M, 8) with exact zeros on padding,
    relation_mask (B, M) and count (B,) standardised (used only by include_count models)."""

    context: np.ndarray
    relations: np.ndarray
    relation_mask: np.ndarray
    count: np.ndarray

    def __len__(self) -> int:
        return len(self.context)


@dataclass(frozen=True)
class Preprocessor:
    context: Moments
    relation: Moments
    count: Moments
    training_examples: int
    relation_observations: int
    count_range: tuple[int, int]  # observed training counts (reporting only)

    @classmethod
    def fit(cls, features: RelationalFeatures) -> Preprocessor:
        """Fit on the features of the labelled training rows of one subset only."""
        if len(features) == 0:
            raise FeatureError("cannot fit preprocessing on an empty training population")
        rows = features.relations[features.relation_mask]
        return cls(
            Moments.fit(features.context, N_CONTEXT),
            Moments.fit(rows, N_RELATION),
            Moments.fit(features.count.astype(np.float64), 1),
            len(features),
            int(len(rows)),
            (int(features.count.min()), int(features.count.max())),
        )

    def transform(self, features: RelationalFeatures) -> Standardised:
        mask = features.relation_mask
        relations = self.relation.transform(features.relations)
        relations = np.where(mask[..., None], relations, 0.0)
        count = self.count.transform(features.count.astype(np.float64)[:, None])[:, 0]
        return Standardised(self.context.transform(features.context), relations, mask, count)

    def support(self, features: RelationalFeatures) -> dict:
        """Per-example departures from constant-feature training support (reported only)."""
        context = self.context.departures(features.context)
        relation = self.relation.departures(features.relations) & features.relation_mask[..., None]
        count = self.count.departures(features.count.astype(np.float64)[:, None])[:, 0]
        unobserved = (
            features.count > 0
            if not self.relation.observed
            else np.zeros(len(features), dtype=bool)
        )
        lo, hi = self.count_range
        return {
            "context": context,
            "relation": relation.any(axis=1),
            "count": count,
            "relations_without_training_observations": unobserved,
            "any": context.any(axis=1) | relation.any(axis=(1, 2)) | count | unobserved,
            "count_outside_training_range": (features.count < lo) | (features.count > hi),
        }

    def describe(self) -> dict:
        def names(moments, labels):
            return [n for n, c in zip(labels, moments.constant, strict=True) if c]

        return {
            "feature_version": FEATURE_VERSION,
            "training_examples": self.training_examples,
            "relation_observations": self.relation_observations,
            "relation_condition": "observed"
            if self.relation.observed
            else "no relationship observations (neutral mean 0, scale 1)",
            "constant_context": names(self.context, CONTEXT_NAMES),
            "constant_relation": names(self.relation, RELATION_NAMES),
            "constant_count": bool(self.count.constant[0]),
            "training_count_range": list(self.count_range),
            "sha256": self.sha256(),
        }

    def to_arrays(self) -> dict[str, np.ndarray]:
        out = {
            "feature_version": np.array(FEATURE_VERSION, dtype="<U64"),
            "context_names": np.array(CONTEXT_NAMES, dtype="<U64"),
            "relation_names": np.array(RELATION_NAMES, dtype="<U64"),
            "count_name": np.array(COUNT_NAME, dtype="<U64"),
            "training_examples": np.array(self.training_examples, dtype="<i8"),
            "relation_observations": np.array(self.relation_observations, dtype="<i8"),
            "training_count_range": np.array(self.count_range, dtype="<i8"),
        }
        for part in ("context", "relation", "count"):
            m = getattr(self, part)
            out[f"{part}_mean"] = m.mean.astype("<f8")
            out[f"{part}_std"] = m.std.astype("<f8")
            out[f"{part}_scale"] = m.scale.astype("<f8")
            out[f"{part}_constant"] = m.constant.astype(bool)
            out[f"{part}_observed"] = np.array(m.observed, dtype=bool)
        return out

    def to_bytes(self) -> bytes:
        return npz_bytes(self.to_arrays())

    def sha256(self) -> str:
        """Digest of the canonical content (independent of npz container metadata)."""
        parts = []
        for k, v in sorted(self.to_arrays().items()):
            parts.append(
                k.encode() + b"\0" + v.dtype.str.encode() + str(v.shape).encode() + v.tobytes()
            )
        return sha256(b"\1".join(parts))

    @classmethod
    def from_arrays(cls, a: dict) -> Preprocessor:
        if (
            str(a["feature_version"]) != FEATURE_VERSION
            or tuple(str(n) for n in a["context_names"]) != CONTEXT_NAMES
            or tuple(str(n) for n in a["relation_names"]) != RELATION_NAMES
            or str(a["count_name"]) != COUNT_NAME
        ):
            raise FeatureError(f"preprocessing is not {FEATURE_VERSION} in this feature order")
        widths = {"context": N_CONTEXT, "relation": N_RELATION, "count": 1}
        parts = {}
        for part, w in widths.items():
            arrays = [np.array(a[f"{part}_{k}"]) for k in ("mean", "std", "scale")]
            constant = np.array(a[f"{part}_constant"], dtype=bool)
            if any(x.shape != (w,) for x in [*arrays, constant]):
                raise FeatureError(f"{part} preprocessing has the wrong width")
            parts[part] = Moments(
                *[x.astype(np.float64) for x in arrays], constant, bool(a[f"{part}_observed"])
            )
        lo, hi = (int(v) for v in a["training_count_range"])
        return cls(
            parts["context"],
            parts["relation"],
            parts["count"],
            int(a["training_examples"]),
            int(a["relation_observations"]),
            (lo, hi),
        )
