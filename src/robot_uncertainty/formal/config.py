"""The frozen scientific configuration of the formal evaluation (protocol section numbers in
comments) and the identities it binds. Creating and inspecting it generates no root, runs no
execution and reads no outcome.

There are exactly two specifications: FORMAL (the scientific one) and SMOKE (the bounded
diagnostic of Appendix C10 phase C, with its own namespaces, never scientific). A plan names its
specification and must equal it field by field; there is no default to fall back to.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass

from robot_uncertainty.dataset.files import IntegrityError
from robot_uncertainty.stochastic import plan as planning

PROTOCOL_ID = "M3.4b-FINAL-PROTOCOL-V1"
PROTOCOL_SHA256 = "63bd1b3b8f43460deace1c2cb0e62e5ccdebba7aabe2972974f4b6402310bcc0"
CONFIG_VERSION = 1

# --- populations and namespaces (sections 9, 10) ------------------------------------------------


@dataclass(frozen=True)
class Namespace:
    """One study's geometry, perturbation and root-id namespace. The field names are those
    stochastic.plan's entropy, seed_key, draw and selection_hash read."""

    study: str
    root_prefix: str
    entropy_label: str
    noise_label: str = "s1_5mm_3deg"
    sigma_xy: float = planning.STUDY.sigma_xy
    sigma_yaw: float = planning.STUDY.sigma_yaw


@dataclass(frozen=True)
class FormalSpec:
    """The population, controlled comparisons, audits and repeats of one formal plan."""

    evaluation: Namespace
    calibration: Namespace
    representative: tuple[tuple[int, int], ...]  # (count, parent roots), ascending count
    calibration_roots: tuple[tuple[int, int], ...]
    controlled_counts: tuple[int, ...]  # reduced to reduced_count distractors
    reduced_count: int
    placebo_count: int
    placebo_removed: int
    audits: int  # predetermined audited roots per block and count
    representative_repeats: tuple[int, ...]  # counts given representative repeats
    calibration_repeats: tuple[int, ...]
    second_repeats: tuple[int, ...]
    controlled_repeats: tuple[int, ...]
    repeats_per_count: int
    placebo_repeats: tuple[tuple[str, int], ...]  # (scene, rollout) per repeated root, in order
    diagnostic: bool
    # Diagnostic only: admit a parent of a controlled or placebo count only when both its
    # actions are geometrically eligible, so that one root exercises every scene type.
    require_eligible: bool = False
    max_proposals: int = planning.MAX_PROPOSALS
    component: str = "broad"
    rollouts: int = 2

    @property
    def study(self) -> str:
        """The plan's study: that of the representative, controlled and placebo families."""
        return self.evaluation.study

    def namespace(self, study: str) -> Namespace:
        for n in (self.evaluation, self.calibration):
            if n.study == study:
                return n
        raise IntegrityError(f"{study!r} is not a namespace of {self.study}")

    def as_json(self) -> dict:
        return json.loads(json.dumps({"study": self.study, **dataclasses.asdict(self)}))


FORMAL = FormalSpec(
    evaluation=Namespace("m34_eval_v1", "m34e1", "robot_uncertainty/m34_eval_v1/geometry"),
    calibration=Namespace("m34_oodcal_v1", "m34c1", "robot_uncertainty/m34_oodcal_v1/geometry"),
    representative=tuple((d, 300) for d in range(5)) + ((5, 150), (6, 1000), (7, 1000), (8, 1000)),
    calibration_roots=((6, 500), (7, 500), (8, 500)),
    controlled_counts=(6, 7, 8),
    reduced_count=4,
    placebo_count=4,
    placebo_removed=2,
    audits=10,
    representative_repeats=tuple(range(9)),
    calibration_repeats=(6, 7, 8),
    second_repeats=(6, 7, 8),
    controlled_repeats=(6, 7, 8),
    repeats_per_count=2,
    placebo_repeats=(
        ("full", 1),
        ("full", 1),
        ("reduced", 0),
        ("reduced", 0),
        ("reduced", 1),
        ("reduced", 1),
    ),
    diagnostic=False,
)
SMOKE = FormalSpec(
    evaluation=Namespace(
        "m34_smoke_eval_v1", "m34s1", "robot_uncertainty/m34_smoke_eval_v1/geometry (diagnostic)"
    ),
    calibration=Namespace(
        "m34_smoke_oodcal_v1",
        "m34sc1",
        "robot_uncertainty/m34_smoke_oodcal_v1/geometry (diagnostic)",
    ),
    representative=((4, 1), (6, 1), (7, 1), (8, 1)),
    calibration_roots=((6, 1),),
    controlled_counts=(6, 7, 8),
    reduced_count=4,
    placebo_count=4,
    placebo_removed=2,
    audits=1,
    representative_repeats=(6,),
    calibration_repeats=(6,),
    second_repeats=(7,),
    controlled_repeats=(8,),
    repeats_per_count=1,
    placebo_repeats=(("reduced", 1),),
    diagnostic=True,
    require_eligible=True,
    max_proposals=20_000,
)
SPECS = {s.study: s for s in (FORMAL, SMOKE)}

ID_COUNTS, BUFFER_COUNTS, OOD_COUNTS = (0, 1, 2, 3, 4), (5,), (6, 7, 8)
SCIENTIFIC_CEILING, OPERATIONAL_REPEATS = 32_100, 84  # section 13

# --- geometrically removable distractors (section 11.1), metres, all strict ---------------------

REMOVAL_BOX = (0.16, 0.09)
REMOVAL_CORRIDOR = 0.10

# --- the frozen instruments (section 5, A4) -----------------------------------------------------

REPETITIONS = MEMBERS = 5
MODEL = {
    "config_id": "d3ec287e729571cac2a931bb1e6a9301444d611c8fdebb75a811a42ff55c8823",
    "preprocessing_sha256": "9d4ff185fe4c21ca7d4a13c20a036fb16cc2a4ed55dbcf802b1870bd386d8ee9",
    "preprocessing_file_sha256": "c0fb05d0465264dd532e2b252976f7c300f519c00581775d8b8181d01540824b",
    "state_inventory_sha256": "e8112d183546d11ef031b82d9b84c7d0f18ce164bb806589f48eb44cba96e73e",
    "fit_inventory_sha256": "0c47d861eed39df1fafbb0d0109d62ec36e96f468516d394ada3a92a9ae1e054",
    "final_result_sha256": "5b89230a86f860e662c5cfc4fcd446196fffe3e0a1c890325ae1d6349838554c",
    "validation_predictions_sha256": (
        "07b918e899cb951afd07e256f776fa221e74c421c3ac9662d912fc405e08703e"
    ),
    "torch": "2.14.1+cpu",
    "training_subset": 2100,
}
CALIBRATION_SOFTWARE = {"python": "3.12.3", "numpy": "1.26.4", "scipy": "1.17.1"}  # section 15
GEOMETRIC = {  # section 29.2
    "threshold_m": -0.0195,
    "draws": 48,
    "draw_keys": ["geo-baseline", "k=<k>"],
    "sigma_xy_m": 0.005,
    "sigma_yaw_deg": 3.0,
    "screening_radius_m": 0.22,
    "hand_half_extent_m": [0.10398971991233079, 0.031635917302881476],
    "clip": 0.001,
}

# --- physical identities (A2) -------------------------------------------------------------------

DEVELOPMENT = {
    "plan_sha256": "39fc8a0b96f32fff358e40a820f66937537fe29681b7592b1ae443202cec2051",
    "predecessor_geometry_sha256": (
        "462d54a6463f7804c79022365731cd261a89c49b01ac37f0fd5a5220707fb78b"
    ),
    "identities_sha256": "8da7cef7359287cec3eeba8069069c620196eb8c6ca598480c632cc0654cb9e1",
    "physical_sha256": "3b6ac759aad76cbf9da657f6410ce896ab4d4d339e5763b957bf21ad96c42dd7",
    "manifest_sha256": "ae14cbde780386c419c5a3979a8464ea8da36cc57fff1714d5c790bccdffdf2f",
    "evaluation_id": "b0032d3f0e0818e2ecfc8b164e1d86732e5d566e409f6f24c65e469ee93117d0",
    "calibration_roots_per_count": 450,
}
COMPATIBILITY_IDS = {
    0: "acb4d4be692183a9314a0cad9b5a9a2742580dca31c54b9732c1b6c6f691f583",
    1: "57aed96dad60948a194ee9ab905290309ec83adf2d55aa21400f2b0d167b8dd4",
    2: "b28e823c8c61b59fbda76cfb5c72bb4bd9c5f6d181b71f6a1a85a865e1877186",
    3: "0c86adee82aa0c1ce085d1a429566a16818f9c12157953c1111d6bb77fa6133d",
    4: "95b53962bb45f45a95f2e87943bbc14eafa08b6bcb8b6a0dd6bddc15d77cb0f4",
}

# --- statistics (sections 14 to 17, 19 to 27, 30) -----------------------------------------------

SEEDS = {
    "folds": 340301,
    "marginal_h2b": 340302,
    "shared_bootstrap": 340303,
    "descriptive": 340304,
    "ties": 340305,
    "acceptance": 340306,
}
CALIBRATION = {
    "folds": 5,
    "inner_folds": 4,
    "logit_clip": 12.0,
    "disagreement_scale": 1e-4,
    "knots": [-8.0, -4.0, 0.0, 4.0, 8.0],
    "ridge": [1e-4, 1e-3, 1e-2, 1e-1],
    "optimiser": {"method": "L-BFGS-B", "maxiter": 2000, "gtol": 1e-8, "ftol": 1e-12, "maxls": 50},
    "gradient_tolerance": 1e-6,
    "probability_clip": 1e-6,
    "tie_tolerance": 1e-10,
    "minimum_class": 50,
    "minimum_gain": 30,
    "missing_cap": [1, 200],  # executions and, separately, incomplete roots
}
BUDGETS = (0.05, 0.10, 0.20)
ANALYSIS = {
    "superiority_indifference": 0.001,
    "bootstrap_replicates": 19_999,
    "primary_budget": 0.10,
    "minimum_informative_roots": 20,
    "families": {"A": {"alpha": 0.01, "simultaneous": 0.005}, "B": {"alpha": 0.04,
                 "simultaneous": 0.02}},
    "family_weight": {"A": 0.2, "B": 0.8},
    "endpoints": {  # family, null, meaningful distance from the null
        "H1c": ["A", 0.5, 0.06],
        "H2a-c": ["A", 0.0, 0.0025],
        "H3": ["B", 0.0, 0.005],
        "H4": ["B", 0.0, 0.010],
    },
    "precision_level": 0.05,
    # Engineering choice: the protocol fixes the descriptive streams' seeds, not their size.
    "descriptive_replicates": 1_999,
}  # fmt: skip
DISK = {"launch": 30 * 2**30, "prefer": 50 * 2**30, "warn": 20 * 2**30}  # section 32.3
BLOCKS = ("representative", "calibration", "full-second", "controlled", "placebo")


# --- hashes -------------------------------------------------------------------------------------


def joined(*fields) -> str:
    """Immutable textual fields joined with '|'; a field containing '|' is refused."""
    text = [str(f) for f in fields]
    if any("|" in t for t in text):
        raise IntegrityError(f"a hashed field contains '|': {text}")
    return "|".join(text)


def select_hash(first, purpose: str, *key) -> int:
    """Section 30.1: the first 8 SHA-256 bytes, big-endian, of first|purpose|key."""
    return int.from_bytes(hashlib.sha256(joined(first, purpose, *key).encode()).digest()[:8], "big")


def ranked(names, first, purpose: str, *prefix) -> list[str]:
    """Identifiers by (selection hash, identifier)."""
    return sorted(names, key=lambda n: (select_hash(first, purpose, *prefix, n), n))


# --- the complete configuration -----------------------------------------------------------------


def scientific_configuration(spec: FormalSpec = FORMAL) -> dict:
    """Everything above as one JSON value: what a formal package records and checks."""
    if spec.study not in SPECS or SPECS[spec.study] != spec:
        raise IntegrityError(f"{spec.study!r} is not a formal specification of this code")
    return json.loads(
        json.dumps(
            {
                "config_version": CONFIG_VERSION,
                "protocol": {"id": PROTOCOL_ID, "sha256": PROTOCOL_SHA256},
                "spec": spec.as_json(),
                "regimes": {"id": ID_COUNTS, "buffer": BUFFER_COUNTS, "ood": OOD_COUNTS},
                "inventory": {"ceiling": SCIENTIFIC_CEILING, "repeats": OPERATIONAL_REPEATS},
                "removal": {"box_m": REMOVAL_BOX, "corridor_m": REMOVAL_CORRIDOR},
                "model": MODEL,
                "geometric": GEOMETRIC,
                "development": DEVELOPMENT,
                "compatibility_ids": {str(k): v for k, v in COMPATIBILITY_IDS.items()},
                "seeds": SEEDS,
                "calibration": CALIBRATION,
                "budgets": BUDGETS,
                "analysis": ANALYSIS,
                "blocks": BLOCKS,
            }
        )
    )


def configuration_sha256(spec: FormalSpec = FORMAL) -> str:
    return planning.sha256_bytes(planning.canonical_json(scientific_configuration(spec)))


def check_configuration(value) -> FormalSpec:
    """The specification of a recorded configuration, which must be this code's exactly: a
    missing, additional or changed field is refused and named."""
    if type(value) is not dict or type(value.get("spec")) is not dict:
        raise IntegrityError("not a formal configuration")
    if value.get("config_version") != CONFIG_VERSION:
        raise IntegrityError(f"configuration version {value.get('config_version')!r}")
    study = value["spec"].get("study")
    spec = SPECS.get(study) if type(study) is str else None
    if spec is None:
        raise IntegrityError(f"unknown formal study {value['spec'].get('study')!r}")
    want = scientific_configuration(spec)
    bad = sorted(k for k in want.keys() | value.keys() if want.get(k) != value.get(k))
    if bad:
        raise IntegrityError(f"the configuration differs from this code's in {bad}")
    return spec


def check_protocol(path) -> str:
    """The protocol document is the approved one."""
    from robot_uncertainty.dataset.files import read_bytes

    digest = planning.sha256_bytes(read_bytes(path))
    if digest != PROTOCOL_SHA256:
        raise IntegrityError(f"{path} is not {PROTOCOL_ID}: sha256 {digest}")
    return digest
