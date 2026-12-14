"""Scientific compatibility of the formal execution with the accepted development producer
(protocol section 7.1).

The resolved physical contract is everything in an execution identity that can affect a physical
execution: semantic versions, configuration files, library versions, rehashed dependencies, the
runtime and every source the development producer had, except the few named in CHANGED. Each of
those is listed with the reason its change is not physical. Sources the producer did not have
may only lie in NEW_PACKAGES, which the simulator never imports. Anything else refuses the run:
there is no flag to accept it.
"""

from __future__ import annotations

from pathlib import Path

from robot_uncertainty.dataset.files import IntegrityError, loads, loads_lines, read_bytes
from robot_uncertainty.formal import config
from robot_uncertainty.stochastic import plan as planning

PREFIX = "src/robot_uncertainty/"
CHANGED = {
    "stochastic/run.py": "dispatches the formal stages C, R and K; every input it passes to R4 "
    "(snapshot bytes, action_id, perturbation bits, evaluation_id) is checked against the plan",
    "stochastic/validate.py": "schedules and validates the formal stages; executes nothing",
    "ensemble/flat.py": "M2 flat-model helper (accepted M3.3 change); not used in execution",
}
NEW_PACKAGES = ("analysis/", "ensemble/", "formal/")
# sha256 of contract() for the development producer's identities (A2 identities.jsonl), all five
# of which share it.
RECORD_VERSION = 1
DEVELOPMENT_CONTRACT_SHA256 = "0298ef77c64fd74f8b3943292b81a9278e2e5be85dd885968ff17ac0bcc5e62f"
FIELDS = ("semantic_versions", "configuration", "versions", "dependencies", "runtime")


def _rows(value) -> list:
    return [list(x) for x in value]


def contract(identity, known_sources: set[str] | None = None) -> dict:
    """The resolved physical contract. known_sources: the producer's source paths (default:
    every source outside NEW_PACKAGES, plus the producer's own files there)."""
    known = KNOWN if known_sources is None else known_sources
    excluded = {PREFIX + p for p in CHANGED}
    return {
        **{f: _rows(getattr(identity, f)) for f in FIELDS},
        "sources": sorted([p, h] for p, h in identity.sources if p in known and p not in excluded),
    }


def contract_sha256(identity) -> str:
    return planning.sha256_bytes(planning.canonical_json(contract(identity)))


def problems(identity) -> list[str]:
    """Why an identity is not physically compatible with the development producer."""
    out = []
    paths = {p for p, _ in identity.sources}
    missing = sorted(KNOWN - paths)
    if missing:
        out.append(f"sources of the development producer are gone: {missing}")
    unexplained = sorted(
        p for p in paths - KNOWN if not p.removeprefix(PREFIX).startswith(NEW_PACKAGES)
    )
    if unexplained:
        out.append(f"new sources outside {NEW_PACKAGES}: {unexplained}")
    if contract_sha256(identity) != DEVELOPMENT_CONTRACT_SHA256:
        out.append("the resolved physical contract is not the development producer's")
    return out


def record(identity, development_identities: Path, plan: dict | None = None) -> dict:
    """The explicit compatibility record: every field compared with the retained development
    identities, every changed or new source with its justification, the resolved physical
    configurations and the count-specific environment identities."""
    from robot_uncertainty.formal import population
    from robot_uncertainty.stochastic import devplan

    data = read_bytes(Path(development_identities))
    if planning.sha256_bytes(data) != config.DEVELOPMENT["identities_sha256"]:
        raise IntegrityError(f"{development_identities} is not the development identity record")
    rows = loads_lines(data)
    ours = dict(identity.sources)
    differences = []
    for row in rows:
        theirs = dict(map(tuple, row["sources"]))
        for f in FIELDS:
            if _rows(getattr(identity, f)) != row[f]:
                differences.append({"field": f, "development": row["identity_id"]})
        for p in sorted(p for p in theirs if ours.get(p) != theirs[p]):
            note = CHANGED.get(p.removeprefix(PREFIX))
            entry = {"source": p, "physical": note is None, "justification": note}
            if entry not in differences:
                differences.append(entry)
    new = sorted(set(ours) - set(dict(map(tuple, rows[0]["sources"]))))
    dev = devplan.physical_configuration(devplan.M3_DEV)
    formal = population.physical_configuration(config.FORMAL)
    out = {
        "record_version": RECORD_VERSION,
        "development_identities": {
            "file": str(Path(development_identities).resolve()),
            "sha256": planning.sha256_bytes(data),
        },
        "plan_identity": None if plan is None else plan["plan_identity"],
        "problems": problems(identity),
        "implementation_id": identity.implementation_id,
        "identity_status": identity.status,
        "contract_sha256": contract_sha256(identity),
        "development_contract_sha256": DEVELOPMENT_CONTRACT_SHA256,
        "differences": differences,
        "new_sources": new,
        "development_physical_sha256": planning.sha256_bytes(planning.canonical_json(dev)),
        "configuration_differences": _differences(dev, formal),
    }
    allowed = {
        "noise.rollouts_per_root", "noise.seed_key", "noise.shared_by_variants",
        "population.counts",
    }  # fmt: skip
    extra = sorted({d["field"] for d in out["configuration_differences"]} - allowed)
    if extra:
        out["problems"].append(f"physical configuration differs in {extra}")
    if out["development_physical_sha256"] != config.DEVELOPMENT["physical_sha256"]:
        out["development_physical_note"] = (
            "the development plan digests its physical configuration with another serialisation; "
            "the resolved fields are compared above"
        )
    if plan is not None:
        ids = {int(k): v for k, v in plan["compatibility_ids"].items()}
        wrong = sorted(c for c, v in config.COMPATIBILITY_IDS.items() if c in ids and ids[c] != v)
        out["count_compatibility"] = {
            str(c): {
                "id": v,
                "development": config.COMPATIBILITY_IDS.get(c),
                "identical": None
                if c not in config.COMPATIBILITY_IDS
                else v == config.COMPATIBILITY_IDS[c],
            }
            for c, v in sorted(ids.items())
        }
        if wrong:
            out["problems"].append(f"environment identities differ at counts {wrong}")
    out["compatible"] = not out["problems"]
    return out


def verify_record(path: Path, identity, plan: dict) -> dict:
    """A retained record of this plan, recomputed now from the current implementation, the plan
    and the development identities it names, byte for byte. A substituted, edited or stale
    record, or one of another plan or implementation, is refused."""
    raw = read_bytes(Path(path))
    try:
        retained = loads(raw)
    except ValueError as error:
        raise IntegrityError(f"{path} is not a compatibility record") from error
    if not isinstance(retained, dict) or retained.get("record_version") != RECORD_VERSION:
        raise IntegrityError(f"{path} is not a compatibility record of this version")
    if retained.get("plan_identity") != plan["plan_identity"]:
        raise IntegrityError("the compatibility record is of another plan")
    again = record(identity, Path(retained["development_identities"]["file"]), plan)
    if planning.canonical_json(again) != raw:
        raise IntegrityError("the compatibility record is not reproduced by this implementation")
    return again


def _differences(a, b, where: str = "") -> list[dict]:
    if isinstance(a, dict) and isinstance(b, dict):
        return [
            d
            for k in sorted(a.keys() | b.keys())
            for d in _differences(a.get(k), b.get(k), f"{where}.{k}" if where else k)
        ]
    return [] if a == b else [{"field": where, "development": a, "formal": b}]


# Every source of the development producer (54 files), relative to src/robot_uncertainty.
KNOWN = {
    PREFIX + p
    for p in """
__init__.py analysis/__init__.py analysis/dev1_novelty.py analysis/outputs.py
analysis/pilot_audit.py analysis/pilot_plots.py analysis/regeneration.py dataset/__init__.py
dataset/checks.py dataset/cli.py dataset/config.py dataset/evidence.py dataset/execution.py
dataset/files.py dataset/observations.py dataset/planning.py dataset/storage.py
dataset/validate.py ensemble/__init__.py ensemble/flat.py ensemble/signals.py
ensemble/training.py intervention/__init__.py policies/__init__.py rl/__init__.py
sim/__init__.py sim/actions.py sim/contact_params.py sim/contacts.py sim/continuation.py
sim/decision.py sim/distractor_trials.py sim/layouts.py sim/lift.py sim/outcome.py
sim/perturbation.py sim/pick_place.py sim/primitives.py sim/replay.py sim/scene.py
sim/tabletop.py stochastic/__init__.py stochastic/__main__.py stochastic/acceptance.py
stochastic/analyse.py stochastic/combined.py stochastic/devplan.py stochastic/devset.py
stochastic/diagnostics.py stochastic/plan.py stochastic/run.py stochastic/validate.py
utils/__init__.py utils/datasets.py
""".split()
}
