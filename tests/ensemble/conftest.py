import numpy as np
import pytest

from robot_uncertainty.dataset.observations import FLAT42_NAMES

SPLIT_OF = {"t": "train", "v": "validation", "c": "calibration", "d": "dev_shift"}


def make_raw(
    splits="t" * 40 + "v" * 12 + "c" * 6 + "d" * 4,
    *,
    seed=0,
    technical=(),
    inadmissible=(),
    learnable=True,
):
    """A synthetic validated dataset in read_validated's form: one root (= family) per split
    letter, two actions each. Columns 6-11 are constant (block sizes); success is learnable
    from column 0 when learnable."""
    rng = np.random.default_rng(seed)
    roots, examples, outcomes, rows, ids = [], [], [], [], []
    for i, letter in enumerate(splits):
        rid = f"syn-{i:04d}"
        admitted = i not in inadmissible
        roots.append(
            {"root_id": rid, "family_id": rid, "split": SPLIT_OF[letter], "admitted": admitted}
        )
        if not admitted:
            continue
        for slot in (0, 1):
            eid = f"{rid}/a{slot}"
            x = rng.normal(size=42)
            x[6:12] = [0.04, 0.04, 0.08, 0.05, 0.05, 0.11]
            success = x[0] > 0 if learnable else rng.random() < 0.5
            if (i, slot) in technical:
                status, y = "technical", None
            else:
                status, y = ("success", 1) if success else ("failure", 0)
            examples.append(
                {"example_id": eid, "root_id": rid, "slot": slot, "projection_row": len(rows)}
            )
            outcomes.append(
                {"example_id": eid, "root_id": rid, "slot": slot, "status": status, "y": y}
            )
            rows.append(x)
            ids.append(eid)
    return {
        "flat42": {
            "names": np.array(FLAT42_NAMES, dtype="<U32"),
            "version": np.array(1, dtype="<i8"),
            "x": np.array(rows, dtype=np.float64),
            "example_id": np.array(ids, dtype="<U96"),
        },
        "examples": examples,
        "outcomes": outcomes,
        "roots": roots,
        "identity": {
            "path": "synthetic",
            "dataset_id": "synthetic",
            "config_id": "c" * 64,
            "role": "development",
            "split_salt": "m2-split-v1",
            "manifest_deterministic_sha256": "d" * 64,
            "predecessors": [],
        },
    }


@pytest.fixture
def raw():
    return make_raw()


@pytest.fixture
def synthetic():
    return make_raw
