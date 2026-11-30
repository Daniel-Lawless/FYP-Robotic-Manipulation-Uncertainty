"""Dev1 scene-level nearest-neighbour novelty diagnostic (descriptive, ensemble independent).

A fixed geometric reference for later uncertainty analysis (proposal 3.2 and 3.5,
spec 7.5): every admitted root gets one whole-scene descriptor from its structured
pre-action observation and the frozen hand geometry, columns are standardised on the
training split only, and nu is the mean Euclidean distance to the ten nearest training
scenes. It validates no shift, establishes no failure risk and does not separate novelty
from difficulty (spec 7.6).

Information boundary. scene_descriptor reads one PreActionObservation and the hand
half-extents, nothing else. Root ids are used only for alignment, self-exclusion and
export; the split only for fitting, choosing the reference pool and reporting. Outcomes,
execution records, plan geometry, band, component, draws, seeds, stored separation,
baseline labels and flat42 never enter the descriptor (flat42 is only inspected).
"""

from __future__ import annotations

import argparse
import math
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from robot_uncertainty.dataset.files import DatasetError, create_new, dumps, npz_bytes
from robot_uncertainty.dataset.observations import (
    FLAT42_NAMES,
    OBJECT_ARRAYS,
    PER_ROOT_ARRAYS,
    TASK_FIELDS,
    PreActionObservation,
    from_arrays,
)
from robot_uncertainty.sim.actions import execution_heading, grasp_candidates
from robot_uncertainty.sim.layouts import hand_clearance
from robot_uncertainty.sim.scene import BlockSpec, Placement

# --- the frozen descriptor (approved by the owner before any score was computed) -------------

DESCRIPTOR_VERSION = "dev1-scene-nn-novelty-v1"
CLEARANCE_CLIP_M = (0.0, 0.10)
RADII_M = (0.12, 0.25)
K_NEIGHBOURS = 10
MASK_RELATIVE = 1e-12  # spec 5.3: constant if s <= 1e-12 * max(1, |mu|)
# unsupported_input (spec 5.3): a masked coordinate of an evaluated scene is unsupported if
# |x - mu| > UNSUPPORTED_RELATIVE * max(1, |mu|), the mask's own scale (owner's choice).
UNSUPPORTED_RELATIVE = 1e-12

# (name, unit, definition), in descriptor order. nu_geo uses the first 16, nu_full all 19.
COORDINATES = (
    ("target_size_w", "m", "observed target size[0]"),
    ("target_size_d", "m", "observed target size[1]"),
    ("target_size_h", "m", "observed target size[2]"),
    ("target_yaw4_sin", "1", "sin(4 * observed target yaw), yaw in radians"),
    ("target_yaw4_cos", "1", "cos(4 * observed target yaw)"),
    ("target_bit", "1", "1 (the described object is the target)"),
    ("target_placed", "1", "observed placed flag of the target (0 or 1)"),
    ("target_base_x", "m", "(R_base.T @ (target_position - base_position))[0]"),
    ("target_base_y", "m", "(R_base.T @ (target_position - base_position))[1]"),
    ("goal_minus_target_x", "m", "goal_position[0] - target_position[0] (world)"),
    ("goal_minus_target_y", "m", "goal_position[1] - target_position[1] (world)"),
    ("targets_remaining", "1", "root context targets_remaining"),
    ("decisions_remaining", "1", "root context decisions_remaining"),
    (
        "clearance_low",
        "m",
        "smaller of the two candidates' clip(min(c_grasp, c_carry), 0, 0.10)",
    ),
    (
        "clearance_high",
        "m",
        "larger of the two candidates' clip(min(c_grasp, c_carry), 0, 0.10)",
    ),
    ("neighbour_distance", "m", "horizontal Euclidean target-distractor centre distance"),
    ("count_within_0.12m", "1", "other object centres at horizontal distance <= 0.12 m"),
    ("count_within_0.25m", "1", "other object centres at horizontal distance <= 0.25 m"),
    ("object_count", "1", "number of object bodies including the target"),
)
FULL_NAMES = tuple(c[0] for c in COORDINATES)
GEO_NAMES = FULL_NAMES[:16]
VERSIONS = {"nu_full": FULL_NAMES, "nu_geo": GEO_NAMES}
CLEARANCE_DEFINITION = (
    "For each of the target's two grasp candidates (actions.grasp_candidates on the observed "
    "target yaw), theta = actions.execution_heading(closing_heading, target yaw, observed "
    "end-effector yaw). c_grasp = layouts.hand_clearance(D, d, t.xy, t.xy, theta, HE) and "
    "c_carry = layouts.hand_clearance(D, d, t.xy, goal.xy, theta, HE) (spec 4.7), with D the "
    "distractor's observed size, d its observed (x, y, yaw) and HE the configuration's frozen "
    "hand_half_extent. Values in metres, sorted ascending so the candidate slot never enters."
)
OMISSIONS = (
    "no outcome, success, failure stage, execution record, learned prediction, plan geometry, "
    "band, generator component, draws, proposal index, quota/reserve status, seed, stored "
    "footprint separation or baseline/alternative label",
    "no action slot, heading, wrist turn or preferred-action feature",
    "no separate clearance copy in the own block; no distractor yaw coordinate (it enters "
    "through the footprint clearance)",
    "one neighbour rank only (one distractor); no side approaches and no overhang (M2 has none)",
    "flat42 is inspected and contributes no coordinate",
)


class DescriptorError(ValueError):
    """The scene does not fit the frozen descriptor (exactly one target and one distractor)."""


def scene_descriptor(pre: PreActionObservation, hand_half_extent) -> np.ndarray:
    """The 19 nu_full coordinates of one scene (nu_geo is the first 16), from one pre-action
    observation and the frozen hand half-extents only."""
    if type(pre) is not PreActionObservation:
        raise TypeError("scene_descriptor takes a PreActionObservation")
    targets, distractors = pre.with_role("target"), pre.with_role("distractor")
    if len(targets) != 1 or len(distractors) != 1 or len(pre.objects) != 2:
        raise DescriptorError(
            "the Dev1 descriptor needs exactly one target and one distractor and nothing else; "
            f"found roles {[o.role for o in pre.objects]}"
        )
    t, d = targets[0], distractors[0]
    he = tuple(float(v) for v in hand_half_extent)
    if len(he) != 2 or not all(math.isfinite(v) and v > 0 for v in he):
        raise DescriptorError("hand_half_extent must be two positive finite values")
    base = pre.robot_base_rotation.T @ (t.position - pre.robot_base_position)
    spec = BlockSpec("distractor", size=tuple(float(v) for v in d.size))
    place = Placement(float(d.position[0]), float(d.position[1]), d.yaw)
    txy, gxy = t.position[:2], pre.goal_position[:2]
    clearances = []
    for candidate in grasp_candidates(t):
        heading = execution_heading(candidate.closing_heading, t.yaw, pre.eef_yaw)
        c_grasp = hand_clearance(spec, place, txy, txy, heading, he)
        c_carry = hand_clearance(spec, place, txy, gxy, heading, he)
        clearances.append(float(np.clip(min(c_grasp, c_carry), *CLEARANCE_CLIP_M)))
    others = [o for o in pre.objects if o is not t]
    distances = [
        math.hypot(o.position[0] - t.position[0], o.position[1] - t.position[1]) for o in others
    ]
    values = [
        *t.size,
        math.sin(4 * t.yaw),
        math.cos(4 * t.yaw),
        1.0,
        float(t.placed),
        base[0],
        base[1],
        pre.goal_position[0] - t.position[0],
        pre.goal_position[1] - t.position[1],
        float(pre.targets_remaining),
        float(pre.decisions_remaining),
        *sorted(clearances),
        math.hypot(d.position[0] - t.position[0], d.position[1] - t.position[1]),
        float(sum(r <= RADII_M[0] for r in distances)),
        float(sum(r <= RADII_M[1] for r in distances)),
        float(len(pre.objects)),
    ]
    out = np.array(values, dtype=np.float64)
    assert out.shape == (len(FULL_NAMES),)
    return out


# --- the structured observations (schema 5.3, 6) -------------------------------------------


def root_observations(arrays: dict) -> list[tuple[str, PreActionObservation]]:
    """Every root of an assembled observations.npz, in storage order: object rows sliced by
    object_offset and per-root fields restored through the existing schema (from_arrays)."""
    root_id, offsets = arrays["root_id"], arrays["object_offset"]
    n = len(root_id)
    objects = len(arrays["object_name"])
    if offsets.shape != (n + 1,) or offsets[0] != 0 or offsets[-1] != objects:
        raise DatasetError("object_offset does not partition the object rows")
    if np.any(np.diff(offsets) < 0):
        raise DatasetError("object_offset is not non-decreasing")
    out = []
    for i in range(n):
        a, b = int(offsets[i]), int(offsets[i + 1])
        root = {k: arrays[k][a:b] for k in OBJECT_ARRAYS}
        for k in (*PER_ROOT_ARRAYS, *TASK_FIELDS, "observation_model"):
            root[k] = arrays[k][i : i + 1].reshape(arrays[k].shape[1:])
        out.append((str(root_id[i]), from_arrays(root)))
    return out


# --- scaling (spec 5.3) and scores -----------------------------------------------------------


@dataclass(frozen=True)
class Scaler:
    mean: np.ndarray
    scale: np.ndarray  # effective: s, or 1 where masked
    mask: np.ndarray  # True: constant in training, transformed to exact zero
    std: np.ndarray  # population (ddof=0) training standard deviation

    def transform(self, x: np.ndarray) -> np.ndarray:
        z = (np.asarray(x, dtype=np.float64) - self.mean) / self.scale
        z[:, self.mask] = 0.0
        return z

    def unsupported(self, x: np.ndarray) -> np.ndarray:
        """(rows, dims) True where a masked coordinate departs from its training value."""
        tolerance = UNSUPPORTED_RELATIVE * np.maximum(1.0, np.abs(self.mean))
        return (np.abs(np.asarray(x, dtype=np.float64) - self.mean) > tolerance) & self.mask


def fit_scaler(train: np.ndarray) -> Scaler:
    """Column means and population standard deviations of the training rows only."""
    train = np.asarray(train, dtype=np.float64)
    if train.ndim != 2 or len(train) == 0 or not np.all(np.isfinite(train)):
        raise ValueError("training descriptors must be a non-empty finite 2-D array")
    mean = train.mean(axis=0)
    std = train.std(axis=0, ddof=0)
    mask = ~(std > MASK_RELATIVE * np.maximum(1.0, np.abs(mean)))
    return Scaler(mean, np.where(mask, 1.0, std), mask, std)


def knn_mean_distance(queries: np.ndarray, reference: np.ndarray, exclude=None, k=K_NEIGHBOURS):
    """Mean of the k smallest Euclidean distances from each query to the reference rows,
    equally weighted. exclude[i] is the reference index of query i's own root (or -1): only
    that one row is skipped, so zero distances to other roots are kept."""
    queries, reference = np.asarray(queries, float), np.asarray(reference, float)
    exclude = np.full(len(queries), -1) if exclude is None else np.asarray(exclude)
    available = len(reference) - np.where(exclude >= 0, 1, 0)
    if np.any(available < k):
        raise ValueError(f"fewer than {k} reference rows for some query")
    out = np.empty(len(queries))
    for i, q in enumerate(queries):
        d = np.sqrt(np.sum((reference - q) ** 2, axis=1))
        if exclude[i] >= 0:
            d[exclude[i]] = np.inf
        out[i] = np.mean(np.sort(d)[:k])
    return out


def auroc(positive, negative) -> float:
    """P(positive > negative) + 0.5 P(tie) over every pair (Mann-Whitney)."""
    p, n = np.asarray(positive, float)[:, None], np.asarray(negative, float)[None, :]
    if p.size == 0 or n.size == 0:
        raise ValueError("AUROC needs both populations")
    return float(((p > n).sum() + 0.5 * (p == n).sum()) / (p.size * n.size))


def describe(values) -> dict:
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        return {"n": 0}
    q1, median, q3 = np.percentile(v, [25, 50, 75])  # linear interpolation
    return {
        "n": int(v.size),
        "mean": float(v.mean()),
        "sd_population": float(v.std(ddof=0)),
        "median": float(median),
        "q1": float(q1),
        "q3": float(q3),
        "min": float(v.min()),
        "max": float(v.max()),
    }


# --- guarded inputs -------------------------------------------------------------------------


def load_inputs(dev1: Path, predecessor_paths: dict) -> dict:
    """Dev1 through the public guarded loaders only (full validation, diagnostic data
    refused). Of roots.jsonl and examples.jsonl only ids, split, rows and slots are kept."""
    from robot_uncertainty.dataset import validate
    from robot_uncertainty.dataset.config import load_config
    from robot_uncertainty.dataset.files import loads_lines, read_bytes

    flat = validate.load_flat42(dev1, predecessor_paths=predecessor_paths)
    observations = validate.load_observations(dev1, predecessor_paths=predecessor_paths)
    directory = validate.open_for_analysis(dev1, predecessor_paths=predecessor_paths)
    config = load_config(read_bytes(Path(dev1) / "config.json"))
    roots = [
        {k: r[k] for k in ("root_id", "admitted", "split", "observation_row")}
        for r in loads_lines(read_bytes(directory / "roots.jsonl"))
    ]
    examples = [
        {k: e[k] for k in ("example_id", "root_id", "slot", "projection_row")}
        for e in loads_lines(read_bytes(directory / "examples.jsonl"))
    ]
    return {
        "flat42": flat,
        "observations": observations,
        "roots": roots,
        "examples": examples,
        "dataset_id": config["dataset_id"],
        "config_id": config["config_id"],
        "hand_half_extent": [float(v) for v in config["hand_half_extent"]],
    }


def inspect_inputs(inp: dict) -> dict:
    """The guarded-load facts and every alignment check; raises on any disagreement."""
    flat, obs = inp["flat42"], inp["observations"]
    x, eid = flat["x"], flat["example_id"]
    names = tuple(str(n) for n in flat["names"])
    problems = []
    if names != FLAT42_NAMES:
        problems.append("flat42 names differ from FLAT42_NAMES")
    if x.shape != (len(eid), len(FLAT42_NAMES)) or x.dtype != np.float64:
        problems.append(f"flat42 x is {x.dtype} {x.shape}")
    if len(set(eid.tolist())) != len(eid):
        problems.append("flat42 example ids repeat")
    root_ids = [str(r) for r in obs["root_id"]]
    row_of = {r: i for i, r in enumerate(root_ids)}
    if len(row_of) != len(root_ids):
        problems.append("observation root ids repeat")
    admitted = [r for r in inp["roots"] if r["admitted"]]
    if {r["root_id"] for r in admitted} != set(row_of):
        problems.append("admitted roots and observation roots differ")
    if any(row_of.get(r["root_id"]) != r["observation_row"] for r in admitted):
        problems.append("observation_row disagrees with the observation table")
    example_row = {str(e): i for i, e in enumerate(eid)}
    per_root = Counter(e["root_id"] for e in inp["examples"])
    slots = {}
    for e in inp["examples"]:
        slots.setdefault(e["root_id"], []).append(e["slot"])
        if example_row.get(e["example_id"]) != e["projection_row"]:
            problems.append(f"{e['example_id']}: projection_row disagrees with flat42")
    if set(per_root) != set(row_of) or any(sorted(s) != [0, 1] for s in slots.values()):
        problems.append("not exactly two action examples (slots 0 and 1) per admitted root")
    if len(inp["examples"]) != len(eid):
        problems.append("examples.jsonl and flat42 have different row counts")
    offsets = obs["object_offset"]
    if problems:
        raise DatasetError("; ".join(problems[:10]))
    role_sets = Counter(
        tuple(sorted(obs["object_role"][offsets[i] : offsets[i + 1]].tolist()))
        for i in range(len(root_ids))
    )
    return {
        "flat42": {
            "version": int(flat["version"]),
            "names_agree_with_FLAT42_NAMES": True,
            "shape": list(x.shape),
            "dtype": x.dtype.str,
            "all_finite": bool(np.all(np.isfinite(x))),
            "example_ids_unique": True,
            "example_alignment": "every examples.jsonl projection_row indexes its example_id",
        },
        "observations": {
            "arrays": {k: [list(v.shape), v.dtype.str] for k, v in sorted(obs.items())},
            "roots": len(root_ids),
            "object_rows": int(offsets[-1]),
            "objects_per_root": {str(k): v for k, v in Counter(np.diff(offsets).tolist()).items()},
            "role_sets": {"+".join(k): v for k, v in role_sets.items()},
            "task_fields": {
                k: {str(a): b for a, b in Counter(obs[k].tolist()).items()} for k in TASK_FIELDS
            },
            "observation_row_agreement": True,
        },
        "examples": {
            "rows": len(inp["examples"]),
            "per_root": {str(k): v for k, v in Counter(per_root.values()).items()},
            "slots": {str(k): v for k, v in Counter(e["slot"] for e in inp["examples"]).items()},
        },
        "split_counts": dict(Counter(r["split"] for r in admitted)),
    }


# --- the analysis ---------------------------------------------------------------------------

PRIMARY = ("calibration", "dev_shift")  # dev_shift is the positive class


def analyse(inp: dict) -> dict:
    """Descriptors, train-only scaling, both nu versions, the per-root table and the
    calibration/dev-shift comparison. Validation and training scores are exported only."""
    inspection = inspect_inputs(inp)
    split_of = {r["root_id"]: r["split"] for r in inp["roots"] if r["admitted"]}
    rows = root_observations(inp["observations"])
    ids = [rid for rid, _ in rows]
    if len(set(ids)) != len(ids):
        raise DatasetError("root ids repeat; one row per scene is required")
    splits = np.array([split_of[rid] for rid in ids])
    full = np.stack([scene_descriptor(pre, inp["hand_half_extent"]) for _, pre in rows])
    train = np.flatnonzero(splits == "train")
    result = {"scaling": {}, "scores": {}, "unsupported": {}, "summaries": {}, "auroc": {}}
    for version, names in VERSIONS.items():
        x = full[:, : len(names)]
        scaler = fit_scaler(x[train])
        z = scaler.transform(x)
        flags = scaler.unsupported(x)
        exclude = np.full(len(ids), -1)
        exclude[train] = np.arange(len(train))  # each training query skips its own root only
        scores = knn_mean_distance(z, z[train], exclude)
        result["scores"][version] = scores
        result["unsupported"][version] = flags.any(axis=1)
        masked = np.flatnonzero(scaler.mask)
        result["scaling"][version] = {
            "names": list(names),
            "mean": scaler.mean.tolist(),
            "std_population": scaler.std.tolist(),
            "effective_scale": scaler.scale.tolist(),
            "mask": scaler.mask.tolist(),
            "masked": [names[j] for j in masked],
            "masked_training_values": {names[j]: sorted(set(x[train, j].tolist())) for j in masked},
            "effective_dimensions": int((~scaler.mask).sum()),
            "unsupported_input": {
                split: {
                    "rows": int(flags[splits == split].any(axis=1).sum()),
                    "denominator": int((splits == split).sum()),
                    "dimensions": {
                        names[j]: int(flags[splits == split, j].sum())
                        for j in masked
                        if flags[splits == split, j].any()
                    },
                }
                for split in sorted(set(splits.tolist()))
            },
        }
        kept = ~result["unsupported"][version]
        result["summaries"][version] = {
            split: describe(scores[(splits == split) & kept]) for split in PRIMARY
        }
        result["summaries"][version]["excluded_unsupported"] = {
            split: int(((splits == split) & ~kept).sum()) for split in PRIMARY
        }
        result["auroc"][version] = auroc(
            scores[(splits == "dev_shift") & kept], scores[(splits == "calibration") & kept]
        )
    radius = {}
    for j, name in ((16, "count_within_0.12m"), (17, "count_within_0.25m"), (18, "object_count")):
        radius[name] = {
            split: {str(int(k)): v for k, v in sorted(Counter(full[splits == split, j]).items())}
            for split in ("train", *PRIMARY)
        }
    return {
        "inspection": inspection,
        "root_ids": ids,
        "splits": splits,
        "descriptors": full,
        "radius_counts": radius,
        **result,
    }


def per_root_table(analysis: dict) -> bytes:
    """One CSV row per admitted root; root ids are verified unique so both action rows of a
    scene later join to the same scene score."""
    ids = analysis["root_ids"]
    if len(set(ids)) != len(ids):
        raise DatasetError("duplicate root ids in the per-root table")
    lines = ["root_id,split,nu_full,nu_geo,unsupported_full,unsupported_geo"]
    for i, rid in enumerate(ids):
        lines.append(
            f"{rid},{analysis['splits'][i]},{analysis['scores']['nu_full'][i]!r},"
            f"{analysis['scores']['nu_geo'][i]!r},"
            f"{int(analysis['unsupported']['nu_full'][i])},"
            f"{int(analysis['unsupported']['nu_geo'][i])}"
        )
    return ("\n".join(lines) + "\n").encode()


def metadata() -> dict:
    return {
        "descriptor_version": DESCRIPTOR_VERSION,
        "coordinates": [
            {"index": i, "name": n, "unit": u, "definition": d}
            for i, (n, u, d) in enumerate(COORDINATES)
        ],
        "nu_geo": list(GEO_NAMES),
        "nu_full": list(FULL_NAMES),
        "geo_omits": list(FULL_NAMES[16:]),
        "clearance": CLEARANCE_DEFINITION,
        "clearance_clip_m": list(CLEARANCE_CLIP_M),
        "radius_counts": "horizontal centre distance, inclusive (<=), radii "
        f"{list(RADII_M)} m (owner's choice)",
        "omissions": list(OMISSIONS),
        "scaling": "training split only: mean and population SD (ddof=0); spec 5.3 mask "
        f"s <= {MASK_RELATIVE} * max(1, |mu|) gives scale 1 and an exact zero in every split",
        "unsupported_input": f"masked coordinate with |x - mu| > {UNSUPPORTED_RELATIVE} * "
        "max(1, |mu|) (owner's choice); such rows are kept and flagged in the export and "
        "excluded from the primary calibration/dev_shift comparison",
        "score": f"mean of the {K_NEIGHBOURS} smallest Euclidean distances (equal weights) to "
        "training scenes in the scaled space; training queries skip only their own root",
        "auroc": "one scene-level AUROC per version, dev_shift positive, larger = more novel, "
        "ties count one half; descriptive, no threshold or test",
        "interpretation": "separation between these two development populations in this "
        "representation only; it does not validate the shift, establish failure risk, isolate "
        "novelty from difficulty or show that a future ensemble measures novelty",
    }


def write_plot(path: Path, analysis: dict) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    splits = analysis["splits"]
    for ax, version in zip(axes, VERSIONS, strict=True):
        scores, kept = analysis["scores"][version], ~analysis["unsupported"][version]
        for split, colour in (("calibration", "tab:blue"), ("dev_shift", "tab:red")):
            v = np.sort(scores[(splits == split) & kept])
            ax.step(
                v,
                np.arange(1, len(v) + 1) / len(v),
                where="post",
                color=colour,
                label=f"{split} (n={len(v)})",
            )
        ax.set_title(f"{version}: AUROC {analysis['auroc'][version]:.3f}")
        ax.set_xlabel("mean distance to 10 nearest training scenes (standardised)")
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right")
    axes[0].set_ylabel("empirical CDF")
    fig.suptitle(f"Dev1 scene novelty ({DESCRIPTOR_VERSION}): calibration vs dev_shift")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return {"ecdf": str(path)}


def run(dev1: Path, pilot: Path, out_dir: Path, *, loader=load_inputs, plots: bool = True):
    """Validate the output location against both datasets first, then load through the
    guarded interfaces, analyse and write the results."""
    from robot_uncertainty.analysis.outputs import prepare_output_dir

    dev1, pilot = Path(dev1), Path(pilot)
    out_dir = prepare_output_dir(out_dir, [dev1, pilot])
    inp = loader(dev1, {"pilot": pilot})
    analysis = analyse(inp)
    create_new(out_dir / "per_root.csv", per_root_table(analysis))
    arrays = {
        "root_id": np.array(analysis["root_ids"], dtype="<U96"),
        "split": np.array(analysis["splits"], dtype="<U16"),
        "full_names": np.array(FULL_NAMES, dtype="<U32"),
        "descriptor_full": analysis["descriptors"].astype("<f8"),
    }
    for version in VERSIONS:
        s = analysis["scaling"][version]
        arrays[f"{version}_mean"] = np.array(s["mean"], dtype="<f8")
        arrays[f"{version}_effective_scale"] = np.array(s["effective_scale"], dtype="<f8")
        arrays[f"{version}_mask"] = np.array(s["mask"], dtype=bool)
    create_new(out_dir / "descriptors_and_scaling.npz", npz_bytes(arrays))
    plot = write_plot(out_dir / "ecdf_calibration_vs_dev_shift.png", analysis) if plots else {}
    report = {
        "inputs": {
            "dev1": str(dev1),
            "pilot_predecessor": str(pilot),
            "dataset_id": inp["dataset_id"],
            "config_id": inp["config_id"],
            "hand_half_extent": inp["hand_half_extent"],
            "allow_diagnostic": False,
        },
        "metadata": metadata(),
        "inspection": analysis["inspection"],
        "scaling": analysis["scaling"],
        "radius_counts": analysis["radius_counts"],
        "summaries": analysis["summaries"],
        "auroc": analysis["auroc"],
        "outputs": {
            "per_root": str(out_dir / "per_root.csv"),
            "descriptors_and_scaling": str(out_dir / "descriptors_and_scaling.npz"),
            **plot,
        },
    }
    create_new(out_dir / "result.json", dumps(report))
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="analyse_dev1_novelty",
        description="Scene-level nearest-neighbour novelty diagnostic on finalised Dev1.",
    )
    parser.add_argument("dev1", type=Path, help="the Dev1 generation root")
    parser.add_argument("--pilot", type=Path, required=True, help="the pilot generation root")
    parser.add_argument("--out-dir", type=Path, required=True, help="a fresh external directory")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args(argv)
    try:
        report = run(args.dev1, args.pilot, args.out_dir, plots=not args.no_plots)
    except (DatasetError, OSError, ValueError) as error:
        print(f"error: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    print(dumps({"auroc": report["auroc"], "summaries": report["summaries"]}).decode())
    print(f"results: {args.out_dir}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
