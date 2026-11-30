import copy
import math
import os

import numpy as np
import pytest

from robot_uncertainty.analysis import pilot_audit as pa
from robot_uncertainty.dataset import storage
from robot_uncertainty.dataset.config import COMPONENTS, QUOTA_BANDS, make_config
from robot_uncertainty.dataset.files import DatasetError, dumps, loads, read_bytes

Y0 = 1.5712849681603749  # the home gripper yaw
LAYOUT = {"target": [0.0, -0.05, 0.3], "distractor": [0.08, -0.05, 0.3]}
OUTCOME = {
    "S": dict(status="success", y=1, technical_cause="", failure_stage="", flags=[]),
    "F": dict(
        status="failure",
        y=0,
        technical_cause="",
        failure_stage="placement",
        flags=["placement_failure"],
    ),
    "X": dict(
        status="failure",
        y=0,
        technical_cause="",
        failure_stage="scene",
        flags=["displaced", "toppled"],
    ),
    "A": dict(
        status="abort",
        y=0,
        technical_cause="",
        failure_stage="grasp",
        flags=["grasp_miss", "grasp_timeout"],
    ),
    "T": dict(
        status="technical", y=None, technical_cause="execution_failed", failure_stage="", flags=[]
    ),
}


def R(
    base="S",
    alt="S",
    *,
    admitted=True,
    base_slot=1,
    split=None,
    sep=None,
    tie=False,
    layout=None,
    obs=None,
    headings=(1.0, 2.5),
):
    """One root: the baseline and alternative outcome codes (S/F/X/A/T)."""
    return dict(
        base=base,
        alt=alt,
        admitted=admitted,
        base_slot=base_slot,
        split=split,
        sep=sep,
        tie=tie,
        layout=layout,
        obs=obs,
        headings=headings,
    )


def observation(target=(0.0, -0.05, 0.3), distractor=(0.08, -0.05, 0.3)):
    return {
        "objects": {
            "target": {
                "role": "target",
                "position": np.array([target[0], target[1], 0.84]),
                "yaw": target[2],
                "size": np.array([0.04, 0.04, 0.08]),
            },
            "distractor": {
                "role": "distractor",
                "position": np.array([distractor[0], distractor[1], 0.855]),
                "yaw": distractor[2],
                "size": np.array([0.05, 0.05, 0.11]),
            },
        },
        "goal_position": np.array([0.0, 0.18, 0.8]),
        "eef_yaw": Y0,
    }


def build(cells, rejections=(), validated=False, verification=None, history=None):
    """A synthetic, internally consistent audit input. Accounting comes from the
    generator's own storage.walk, as assembly computes it."""
    quotas = {}
    for (component, band), cell in cells.items():
        quotas.setdefault(component, {})[band] = len(cell["slots"])
    config = make_config("audittest", quotas=quotas, pool_code=150, role="development")
    planned, proposals, specs = [], [], {}
    index = {c: 0 for c in COMPONENTS}
    draws = {
        "broad": {},
        "grasp": {"axis_slot": 0, "side": 1, "gap": 0.03, "lateral": 0.0, "yaw_jitter": 0.0},
        "transport": {"fraction": 0.5, "lateral": 0.01, "yaw": 0.0},
    }
    for component in COMPONENTS:
        for band in QUOTA_BANDS:
            cell = cells.get((component, band))
            if not cell:
                continue
            members = [("quota", s) for s in cell["slots"]]
            members += [("reserve", s) for s in cell.get("reserves", [])]
            for role, spec in members:
                i = index[component]
                index[component] += 1
                rid = f"audittest-{component}-{i:06d}"
                layout = copy.deepcopy(spec["layout"] or LAYOUT)
                sep = spec["sep"] if spec["sep"] is not None else (0.05 if band == "id" else 0.01)
                planned.append(
                    dict(
                        root_id=rid,
                        family_id=rid,
                        component=component,
                        band=band,
                        index=i,
                        slot_role=role,
                        split=spec["split"] or ("train" if band == "id" else "dev_shift"),
                        layout=layout,
                        constructor_poses={},
                        constructor_digest="0" * 64,
                        separation=sep,
                    )
                )
                proposals.append(
                    dict(
                        component=component,
                        index=i,
                        reason="accepted",
                        band=band,
                        root_id=rid,
                        layout=layout,
                        draws=draws[component],
                        duplicate_of=None,
                        separation=sep,
                    )
                )
                specs[rid] = spec
    for component, reason, duplicate_of in rejections:
        i = index[component]
        index[component] += 1
        ref = next((p for p in planned if p["root_id"] == duplicate_of), None)
        layout = copy.deepcopy(ref["layout"]) if ref else copy.deepcopy(LAYOUT)
        if reason == "near_duplicate" and duplicate_of and duplicate_of.endswith("near"):
            layout["target"][0] += 0.001
        proposals.append(
            dict(
                component=component,
                index=i,
                reason=reason,
                band=None,
                root_id=None,
                layout=layout,
                draws={},
                duplicate_of=duplicate_of,
                separation=None,
            )
        )
    walk = storage.walk(config, planned, lambda cand, slot: specs[cand["root_id"]]["admitted"])
    by_id = {p["root_id"]: p for p in planned}
    roots, examples, outcomes, observations, timing = [], [], [], {}, []
    for attempt in walk.attempts:
        rid = attempt["root_id"]
        spec, p = specs[rid], by_id[rid]
        roots.append(
            {
                **{
                    k: p[k]
                    for k in (
                        "root_id",
                        "family_id",
                        "component",
                        "band",
                        "split",
                        "slot_role",
                        "layout",
                        "separation",
                    )
                },
                "quota_slot": attempt["quota_slot"],
                "admitted": spec["admitted"],
                "inadmissible": [] if spec["admitted"] else ["blocks interpenetrate"],
                "legacy_tie": spec["tie"] if spec["admitted"] else None,
            }
        )
        if not spec["admitted"]:
            timing.append({"root_id": rid, "construction_seconds": 0.1, "slots": []})
            continue
        codes = {spec["base_slot"]: spec["base"], 1 - spec["base_slot"]: spec["alt"]}
        slots = []
        for slot in (0, 1):
            is_base = slot == spec["base_slot"]
            examples.append(
                dict(
                    root_id=rid,
                    slot=slot,
                    example_id=f"{rid}/a{slot}",
                    is_baseline=is_base,
                    wrist_turn=0.1 if is_base else 1.2,
                    closing_heading=0.0,
                    executed_heading=spec["headings"][0 if is_base else 1],
                )
            )
            outcomes.append(
                dict(root_id=rid, slot=slot, example_id=f"{rid}/a{slot}", **OUTCOME[codes[slot]])
            )
            seconds = {"execution_seconds": 2.0, "codec_seconds": 0.04}
            if codes[slot] != "T":
                seconds["record_execution_seconds"] = 1.9
            slots.append(seconds)
        timing.append({"root_id": rid, "construction_seconds": 0.1, "slots": slots})
        observations[rid] = spec["obs"] or observation()
    return pa.AuditInput(
        config=config,
        provenance={},
        proposals=proposals,
        planned=planned,
        accounting={"cells": walk.accounting},
        roots=roots,
        examples=examples,
        outcomes=outcomes,
        observations=observations,
        timing=timing,
        validated=validated,
        verification=verification,
        history=history,
    )


def gates(inp):
    return {g["gate"]: g for g in pa.audit(inp)["report"]["gates"]}


# --- accounting -----------------------------------------------------------------------------


def test_proposal_and_admission_denominators_with_unused_reserves():
    cells = {
        ("broad", "id"): {
            "slots": [R(), R(admitted=False), R(), R()],
            "reserves": [R(admitted=False), R(), R()],
        }
    }
    inp = build(
        cells,
        rejections=[
            ("broad", "overlap", None),
            ("broad", "overlap", None),
            ("broad", "quota_full", None),
            ("broad", "near_duplicate", "audittest-broad-000000"),
        ],
    )
    report = pa.audit(inp)["report"]
    p = report["proposals"]["by_component"]["broad"]
    assert (p["proposals"], p["accepted"], p["rejected"]) == (11, 7, 4)
    assert p["geometric_rejections"] == 2 and p["quota_full"] == 1
    assert p["duplicate_rejections"] == {"exact": 1}
    assert p["proportion_by_reason"]["overlap"] == pytest.approx(2 / 11)
    a = report["admission"]
    cell = a["cells"]["broad/id"]
    # 4 slots; slot 2 fails, then reserve 1 fails, then reserve 2 fills it; reserve 3 unused.
    assert (cell["slots"], cell["fulfilled"], cell["short"]) == (4, 4, 0)
    assert (cell["attempts"], cell["admitted"], cell["inadmissible"]) == (6, 4, 2)
    assert (cell["reserves_planned"], cell["reserves_attempted"], cell["unused_reserves"]) == (
        3,
        2,
        1,
    )
    assert cell["inadmissible_rate"] == pytest.approx(2 / 6)
    assert a["attempted_roots"] == 6  # the unused reserve is not an attempt
    assert a["chain_lengths"] == {"1": 3, "3": 1}
    assert len(a["replacement_chains"]) == 1 and a["replacement_chains"][0]["fulfilled"]


def test_a_shortfall_is_reported_when_reserves_run_out():
    inp = build(
        {("grasp", "id"): {"slots": [R(), R(admitted=False)], "reserves": [R(admitted=False)]}}
    )
    cell = pa.audit(inp)["report"]["admission"]["cells"]["grasp/id"]
    assert (cell["short"], cell["shortfall_rate"]) == (1, 0.5)


# --- outcomes -------------------------------------------------------------------------------


def test_technical_failures_are_missing_labels_not_failures():
    inp = build({("broad", "id"): {"slots": [R("T", "S"), R("F", "S"), R("S", "S")]}})
    o = pa.audit(inp)["report"]["outcomes"]["overall"]
    assert (o["attempts"], o["labelled"], o["technical"], o["missing_labels"]) == (6, 5, 1, 1)
    assert o["failed_labelled"] == 1 and o["failure_prevalence"] == pytest.approx(1 / 5)
    assert o["technical_by_cause"] == {"execution_failed": 1}


def test_incomplete_pairs_keep_their_valid_labels_but_leave_the_pair_statistics():
    inp = build({("broad", "id"): {"slots": [R("T", "F"), R("F", "S"), R("S", "S")]}})
    report = pa.audit(inp)["report"]
    assert report["outcomes"]["overall"]["failed_labelled"] == 2  # the incomplete pair's F
    pairs = report["pairs"]["overall"]
    assert (pairs["complete_pairs"], pairs["incomplete_pairs"]) == (2, 1)
    assert pairs["incomplete_causes"] == {"baseline=execution_failed": 1}
    assert pairs["categories"] == {"00": 0, "01": 1, "10": 0, "11": 1}
    assert report["oracle"]["all"]["n"] == 2


def test_the_baseline_is_found_by_designation_not_by_slot():
    first = pa.audit(build({("broad", "id"): {"slots": [R("F", "S", base_slot=0)]}}))
    second = pa.audit(build({("broad", "id"): {"slots": [R("F", "S", base_slot=1)]}}))
    for result in (first, second):
        assert result["report"]["pairs"]["overall"]["categories"]["01"] == 1


def test_all_four_pair_categories_and_switch_counts():
    inp = build({("broad", "id"): {"slots": [R("F", "F"), R("F", "S"), R("S", "F"), R("S", "S")]}})
    p = pa.audit(inp)["report"]["pairs"]["overall"]
    assert p["categories"] == {"00": 1, "01": 1, "10": 1, "11": 1}
    assert (p["beneficial_switches"], p["harmful_switches"], p["neutral_switches"]) == (1, 1, 2)
    assert p["discordant_proportion"] == 0.5
    assert (p["baseline_success"], p["alternative_success"], p["best_of_two_success"]) == (
        0.5,
        0.5,
        0.75,
    )


# --- oracle arithmetic (spec 10.2) -----------------------------------------------------------


def pairs_of(n_pos, n_neutral, n_neg, neutral_success=True):
    rows = [dict(complete=True, y_base=0, y_alt=1)] * n_pos
    rows += [dict(complete=True, y_base=int(neutral_success), y_alt=int(neutral_success))] * (
        n_neutral
    )
    rows += [dict(complete=True, y_base=1, y_alt=0)] * n_neg
    return rows


def test_random_and_oracle_gains_use_exact_k():
    o = pa.oracle(pairs_of(3, 15, 2))
    assert (o["n"], o["n_positive"], o["n_neutral"], o["n_negative"]) == (20, 3, 15, 2)
    mean_gain = (3 - 2) / 20
    for budget, k in (("0.05", 1), ("0.10", 2), ("0.20", 4)):
        b = o["budgets"][budget]
        assert b["k"] == k
        assert b["random_gain_pp"] == pytest.approx(100 * (k / 20) * mean_gain)
        assert b["at_most_k_gain_pp"] == pytest.approx(100 * min(k, 3) / 20)
        assert b["exactly_k_gain_pp"] == pytest.approx(100 * min(k, 3) / 20)
        assert b["exactly_k_forced_harms"] == 0
        assert b["exactly_k_success"] == pytest.approx(o["baseline_success"] + min(k, 3) / 20)
    assert o["best_of_two_gain_pp"] == pytest.approx(100 * 3 / 20)


def test_exactly_k_counts_forced_harmful_switches():
    o = pa.oracle(pairs_of(1, 0, 9))
    b = o["budgets"]["0.20"]  # k = 2 > N+ + N0 = 1
    assert b["k"] == 2 and b["exactly_k_forced_harms"] == 1
    assert b["exactly_k_gain_pp"] == pytest.approx(0.0)
    assert b["at_most_k_gain_pp"] == pytest.approx(10.0)


def test_k_is_exact_where_floating_point_would_round_down():
    o = pa.oracle(pairs_of(5, 25, 0))  # n = 30: 0.1 * 30 is 3.0000000000000004
    assert o["budgets"]["0.10"]["k"] == 3
    o = pa.oracle(pairs_of(1, 69, 0))  # n = 70
    assert o["budgets"]["0.10"]["k"] == 7 and o["budgets"]["0.05"]["k"] == 3


def test_empty_populations_are_not_estimable():
    assert pa.oracle([]) == {"n": 0, "estimable": False, "budgets": {}}
    assert pa.ratio(0, 0) is None
    inp = build({("broad", "id"): {"slots": [R("T", "T")]}})
    g = gates(inp)
    assert g["ID failure prevalence"]["status"] == pa.NOT_ESTIMABLE
    assert g["ID discordant pairs"]["status"] == pa.NOT_ESTIMABLE
    assert g["ID exactly-k oracle headroom at 10%"]["status"] == pa.NOT_ESTIMABLE


# --- gates ----------------------------------------------------------------------------------


def roots_with(n, failures=0, discordant=0):
    """n ID roots: `failures` single-failure roots ("F","F" pairs count 2), discordant roots."""
    out = [R("F", "S") for _ in range(discordant)]
    out += [R("F", "F") for _ in range(failures // 2)]
    out += [R("S", "S") for _ in range(n - len(out))]
    return out


@pytest.mark.parametrize(
    "failures, status", [(3, pa.PASS), (2, pa.FAIL), (13, pa.PASS), (14, pa.FAIL)]
)
def test_prevalence_boundaries_are_inclusive(failures, status):
    slots = [R("F", "S")] * (failures % 2) + [R("F", "F")] * (failures // 2)
    slots += [R("S", "S")] * (10 - len(slots))
    g = gates(build({("broad", "id"): {"slots": slots}}))["ID failure prevalence"]
    assert (g["numerator"], g["denominator"], g["status"]) == (failures, 20, status)


@pytest.mark.parametrize("discordant, status", [(2, pa.PASS), (1, pa.FAIL)])
def test_id_discordance_boundary(discordant, status):
    g = gates(build({("broad", "id"): {"slots": roots_with(20, discordant=discordant)}}))
    assert g["ID discordant pairs"]["status"] == status


@pytest.mark.parametrize("positive, status, pp", [(1, pa.PASS, 5.0), (0, pa.FAIL, 0.0)])
def test_headroom_boundary_in_percentage_points(positive, status, pp):
    slots = [R("F", "S")] * positive + [R("S", "S")] * (20 - positive)
    g = gates(build({("broad", "id"): {"slots": slots}}))["ID exactly-k oracle headroom at 10%"]
    assert g["status"] == status and g["observed"] == pytest.approx(pp)


@pytest.mark.parametrize("technical, status", [(1, pa.PASS), (2, pa.FAIL)])
def test_technical_stop_rule_boundary(technical, status):
    slots = [R("T", "S")] * technical + [R("S", "S")] * (25 - technical)  # 50 executions
    g = gates(build({("broad", "id"): {"slots": slots}}))["technical failure rate"]
    assert g["status"] == status and g["denominator"] == 50


def test_dominant_stage_counts_earliest_stages_not_flags():
    slots = [R("X", "S")] * 9 + [R("F", "S")] + [R("S", "S")] * 10
    g = gates(build({("broad", "id"): {"slots": slots}}))["dominant ID failure stage"]
    assert g["observed"] == pytest.approx(0.9) and g["status"] == pa.PASS  # 90% is not > 90%
    slots = [R("X", "S")] * 10 + [R("S", "S")] * 10
    g = gates(build({("broad", "id"): {"slots": slots}}))["dominant ID failure stage"]
    assert g["status"] == pa.FAIL


def test_grasp_discordance_is_judged_on_grasp_id_pairs_only():
    cells = {
        ("grasp", "id"): {"slots": [R("F", "S"), R("S", "F"), R("S", "S"), R("S", "S")]},
        ("grasp", "ood"): {"slots": [R("S", "S")] * 8},
    }
    g = gates(build(cells))["grasp-ID discordant pairs"]
    assert g["status"] == pa.PASS and g["observed"] == 0.5
    assert (g["numerator"], g["denominator"]) == (2, 4)
    assert g["descriptive"]["grasp pooled"] == pytest.approx(2 / 12)  # below 25%: descriptive
    assert g["descriptive"]["grasp OOD"] == 0.0


def test_oracle_headroom_is_judged_on_id_pairs_only():
    cells = {
        ("broad", "id"): {"slots": [R("F", "S")] + [R("S", "S")] * 9},  # n = 10, k = 1
        ("broad", "ood"): {"slots": [R("S", "S")] * 30},
    }
    g = gates(build(cells))["ID exactly-k oracle headroom at 10%"]
    assert g["status"] == pa.PASS and g["observed"] == pytest.approx(10.0)
    assert g["descriptive"]["pooled pp"] == pytest.approx(2.5)  # 1 of 40: below 5 points
    assert g["descriptive"]["OOD pp"] == pytest.approx(0.0)


def test_inadmissibility_uses_attempts_and_shortfall_is_a_separate_gate():
    # 9 slots, one inadmissible and replaced: 1/10 attempts (passes at exactly 10%), while
    # 1/9 slots would fail; nothing is short.
    cells = {("broad", "id"): {"slots": [R(admitted=False)] + [R()] * 8, "reserves": [R()]}}
    g = gates(build(cells))
    assert g["cell initial inadmissibility"]["observed"] == pytest.approx(0.1)
    assert g["cell initial inadmissibility"]["status"] == pa.PASS
    assert g["cell quota shortfall"]["status"] == pa.PASS
    # Inadmissibility fails while the replaced slot leaves no shortfall.
    cells = {("broad", "id"): {"slots": [R(admitted=False), R(), R(), R()], "reserves": [R()]}}
    g = gates(build(cells))
    assert g["cell initial inadmissibility"]["status"] == pa.FAIL
    assert g["cell quota shortfall"]["status"] == pa.PASS
    # A shortfall above 10% fails on its own gate (unused reserves are never attempts).
    cells = {
        ("broad", "id"): {"slots": [R(admitted=False)] + [R()] * 4, "reserves": [R(admitted=False)]}
    }
    g = gates(build(cells))
    assert g["cell quota shortfall"]["observed"] == pytest.approx(0.2)
    assert g["cell quota shortfall"]["status"] == pa.FAIL


def healthy():
    return {
        ("broad", "id"): {
            "slots": [R()] * 5 + [R("F", "S"), R("A", "S"), R("X", "X"), R("S", "F"), R("F", "F")]
        },
        ("grasp", "id"): {"slots": [R("A", "S"), R("S", "A"), R("S", "S"), R("A", "S")]},
    }


VERIFIED = {
    "path": "verification",
    "problems": [],
    "plan_regenerated": True,
    "items": [],
    "report": {"statement": "files cannot prove independent execution"},
    "counts": {
        "selected": 2,
        "executed": 2,
        "comparable": 2,
        "approved": 1,
        "approved_provenance_only": 1,
        "matched_incomplete": 0,
        "mismatch": 0,
        "unresolved": 0,
        "missing_evidence": 0,
    },
}
REVIEWED = {
    "evidence_version": 1,
    "dataset_id": "audittest",
    "config_id": "x",
    "path": "h.json",
    "generation_logs": ["execute.log"],
    "logs_available": {"execute.log": True},
    "fatal_integrity_errors": [],
    "operator_conclusion": "no fatal error in the logs",
    "reviewed_at": "2026-12-01",
}


def precedence(cells, **evidence):
    report = pa.audit(build(cells, validated=True, **evidence))["report"]
    return report["recommendation"]


def test_every_required_gate_passing_is_the_only_route_to_proceed():
    rec = precedence(healthy(), verification=VERIFIED, history=REVIEWED)
    assert rec["recommendation"] == "proceed" and not rec["unresolved_gates"]
    report = pa.audit(build(healthy(), validated=True, verification=VERIFIED, history=REVIEWED))[
        "report"
    ]
    assert {g["status"] for g in report["gates"]} == {pa.PASS}


def test_current_validation_without_history_is_not_implementation_validity():
    rec = precedence(healthy(), verification=VERIFIED)
    assert rec["recommendation"] == "insufficient_implementation"
    assert "historical fatal integrity errors" in rec["unresolved_gates"]
    g = gates(build(healthy(), validated=True, verification=VERIFIED))
    assert g["current dataset validation"]["status"] == pa.PASS
    assert g["historical fatal integrity errors"]["status"] == pa.NOT_ESTIMABLE


def test_a_known_historical_fatal_error_remains_an_investigation():
    fatal = {**REVIEWED, "fatal_integrity_errors": ["DecisionMismatch on pilot-grasp-000004"]}
    rec = precedence(healthy(), verification=VERIFIED, history=fatal)
    assert rec["recommendation"] == "investigate"
    assert rec["known_stop_failures"] == ["historical fatal integrity errors"]
    cells = healthy()
    cells[("broad", "id")]["slots"][0] = R("T", "S")  # technical rate above 2%
    rec = precedence(cells, verification=VERIFIED, history=REVIEWED)
    assert rec["recommendation"] == "investigate"


def test_design_failures_wait_for_implementation_evidence_but_are_always_reported():
    flat = {("broad", "id"): {"slots": [R()] * 10}}  # 0% failure prevalence
    rec = precedence(flat)  # no verification, no history
    assert rec["recommendation"] == "insufficient_implementation"
    assert "ID failure prevalence" in rec["known_design_failures"]
    rec = precedence(flat, verification=VERIFIED, history=REVIEWED)
    assert rec["recommendation"] == "revise"
    assert "ID failure prevalence" in rec["known_design_failures"]


@pytest.mark.parametrize(
    "change, status",
    [
        ({"mismatch": 1, "approved": 0}, pa.FAIL),
        ({"unresolved": 1, "approved": 0}, pa.NOT_ESTIMABLE),
        ({"missing_evidence": 1, "approved": 0}, pa.NOT_ESTIMABLE),
        ({"approved": 0, "approved_provenance_only": 0, "matched_incomplete": 2}, pa.NOT_ESTIMABLE),
    ],
)
def test_execution_regeneration_gate_from_the_verification_counts(change, status):
    evidence = copy.deepcopy(VERIFIED)
    evidence["counts"].update(change)
    g = gates(build(healthy(), validated=True, verification=evidence))
    assert g["execution regeneration of audit-selected actions"]["status"] == status
    evidence = copy.deepcopy(VERIFIED)
    evidence["problems"] = ["the report was made from other dataset files"]
    g = gates(build(healthy(), validated=True, verification=evidence))
    assert g["execution regeneration of audit-selected actions"]["status"] == pa.FAIL


def test_unvalidated_input_cannot_pass_the_integrity_gates():
    g = gates(build(healthy()))
    assert g["current dataset validation"]["status"] == pa.NOT_ESTIMABLE
    assert g["stored projection consistency"]["status"] == pa.NOT_ESTIMABLE
    assert g["independent plan regeneration"]["status"] == pa.NOT_ESTIMABLE


def history_file(tmp_path, config, **changes):
    (tmp_path / "execute.log").write_text("generation log")
    record = {
        "evidence_version": 1,
        "dataset_id": config["dataset_id"],
        "config_id": config["config_id"],
        "generation_logs": ["execute.log"],
        "fatal_integrity_errors": [],
        "operator_conclusion": "reviewed: none",
        "reviewed_at": "2026-12-01",
        **changes,
    }
    path = tmp_path / "history.json"
    path.write_bytes(dumps(record))
    return path


def test_history_evidence_is_checked_against_the_dataset(tmp_path):
    config = build(healthy()).config
    loaded = pa.load_history(history_file(tmp_path, config), config)
    assert loaded["logs_available"] == {"execute.log": True}
    missing = pa.load_history(history_file(tmp_path, config, generation_logs=["gone.log"]), config)
    g = gates(build(healthy(), validated=True, history=missing))
    assert g["historical fatal integrity errors"]["status"] == pa.NOT_ESTIMABLE
    with pytest.raises(pa.AuditError, match="another dataset"):
        pa.load_history(history_file(tmp_path, config, config_id="0" * 64), config)
    with pytest.raises(pa.AuditError, match="log references"):
        pa.load_history(history_file(tmp_path, config, generation_logs=[]), config)


def test_the_ood_revision_criterion_is_reported_never_applied():
    cells = {
        **healthy(),
        ("grasp", "ood"): {"slots": [R(), R(admitted=False), R(), R()], "reserves": [R()]},
    }
    inp = build(cells)
    before = copy.deepcopy(inp.config)
    report = pa.audit(inp)["report"]
    revision = report["ood_revision"]
    cell = next(c for c in revision["cells"] if c["cell"] == "grasp/ood")
    assert cell["inadmissible_rate"] == pytest.approx(1 / 5) and cell["triggered"]
    assert revision["criterion_met"] and inp.config == before
    g = {x["gate"]: x for x in report["gates"]}["cell initial inadmissibility"]
    assert g["status"] == pa.FAIL


# --- geometry ---------------------------------------------------------------------------------


def test_geometry_uses_periodic_relative_yaw_and_approximate_clearances():
    layout = {"target": [0.0, 0.0, 0.0], "distractor": [0.055, 0.055, math.pi / 2 + 0.1]}
    obs = observation(target=(0.0, 0.0, 0.0), distractor=(0.055, 0.055, 0.0))
    inp = build(
        {("grasp", "id"): {"slots": [R(layout=layout, obs=obs, headings=(0.0, math.pi / 2))]}}
    )
    row = pa.audit(inp)["geometry_rows"][0]
    assert row["relative_yaw"] == pytest.approx(0.1)  # modulo the square's pi/2
    # The review's counterexample: both static hand rectangles overlap the distractor.
    assert row["baseline_grasp_clearance"] == pytest.approx(-0.0016359, abs=1e-6)
    assert row["alternative_grasp_clearance"] == pytest.approx(-0.0016359, abs=1e-6)
    # axis_slot 0 at target yaw 0 is heading 0; from the home yaw (~pi/2) that needs a ~pi/2
    # wrist turn, so the obstructed axis is the alternative's, not the baseline's.
    assert row["axis_role"] == "alternative"


def test_populations_are_kept_apart():
    inp = build({("broad", "id"): {"slots": [R(), R(admitted=False)], "reserves": [R(), R()]}})
    summary = pa.audit(inp)["report"]["geometry"]
    assert summary["accepted_quota_roots"]["broad|id"]["roots"] == 2
    assert summary["planned_reserve_roots"]["broad|id"]["roots"] == 2
    assert summary["admitted_roots"]["broad|id"]["roots"] == 2  # one quota + one reserve


# --- invalid inputs ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "damage",
    [
        lambda i: i.accounting["cells"]["broad/id"].update(admitted=99),
        lambda i: i.examples[0].update(is_baseline=not i.examples[0]["is_baseline"]),
        lambda i: next(o for o in i.outcomes if o["status"] == "technical").update(y=0),
        lambda i: i.observations.pop(next(iter(i.observations))),
        lambda i: i.proposals.pop(0),
        lambda i: i.outcomes[0].update(status="success", y=0),
    ],
    ids=[
        "accounting",
        "two_baselines",
        "labelled_technical",
        "observation",
        "proposal",
        "label_status",
    ],
)
def test_contradictory_inputs_are_refused(damage):
    inp = build({("broad", "id"): {"slots": [R("T", "S"), R(), R()]}})
    damage(inp)
    with pytest.raises(pa.AuditError):
        pa.audit(inp)


# --- output and non-modification -------------------------------------------------------------


def snapshot_tree(path):
    return {
        os.path.relpath(os.path.join(d, n), path): read_bytes(os.path.join(d, n))
        for d, _, names in os.walk(path)
        for n in names
    }


def test_the_audit_writes_only_to_its_own_directory(tmp_path):
    dataset = tmp_path / "pilot"
    (dataset / "dataset").mkdir(parents=True)
    (dataset / "dataset" / "roots.jsonl").write_bytes(b"{}\n")
    before = snapshot_tree(dataset)
    inp = build(healthy(), validated=True)
    with pytest.raises(DatasetError, match="protected input"):
        pa.run_audit(dataset, dataset / "audit", loader=lambda path, **kw: inp, plots=False)
    (tmp_path / "busy").mkdir()
    (tmp_path / "busy" / "x").write_bytes(b"x")
    with pytest.raises(DatasetError, match="not empty"):
        pa.run_audit(dataset, tmp_path / "busy", loader=lambda path, **kw: inp, plots=False)
    report = pa.run_audit(dataset, tmp_path / "audit", loader=lambda path, **kw: inp, plots=False)
    assert snapshot_tree(dataset) == before
    stored = loads(read_bytes(tmp_path / "audit" / "audit.json"))
    assert stored["recommendation"] == report["recommendation"]
    assert "# Pilot audit: audittest" in (tmp_path / "audit" / "audit.md").read_text()


def test_plots_are_written_when_matplotlib_is_available(tmp_path):
    pytest.importorskip("matplotlib")
    inp = build({**healthy(), ("broad", "ood"): {"slots": [R("F", "S"), R()]}}, validated=True)
    report = pa.run_audit(tmp_path / "pilot", tmp_path / "audit", loader=lambda path, **kw: inp)
    assert set(report["plots"]) == {
        "separation_by_band",
        "relative_positions",
        "wrist_turns",
        "failure_prevalence",
        "paired_outcomes",
        "oracle_headroom",
    }
    assert all(os.path.getsize(p) > 0 for p in report["plots"].values())


@pytest.mark.parametrize("where", ["dataset", "verification", "predecessor", "alias"])
def test_outputs_never_go_inside_any_supplied_input(tmp_path, where):
    from robot_uncertainty.analysis.outputs import prepare_output_dir

    inputs = {name: tmp_path / name for name in ("dataset", "verification", "predecessor")}
    for path in inputs.values():
        (path / "sub").mkdir(parents=True)
        (path / "sub" / "file").write_bytes(b"x")
    os.symlink(inputs["dataset"], tmp_path / "alias")
    target = (
        (tmp_path / where / "sub" / "out") if where != "alias" else (tmp_path / "alias" / "out")
    )
    before = {name: snapshot_tree(path) for name, path in inputs.items()}
    with pytest.raises(DatasetError, match="protected input"):
        prepare_output_dir(target, list(inputs.values()))
    assert {name: snapshot_tree(path) for name, path in inputs.items()} == before
    assert not os.path.lexists(target)
    fresh = prepare_output_dir(tmp_path / "elsewhere" / "audit", list(inputs.values()))
    assert fresh.is_dir()


def test_run_audit_protects_its_verification_and_predecessor_inputs(tmp_path):
    inp = build(healthy(), validated=True)
    (tmp_path / "v").mkdir()
    (tmp_path / "pre").mkdir()
    for out in (tmp_path / "v" / "audit", tmp_path / "pre" / "audit"):
        with pytest.raises(DatasetError, match="protected input"):
            pa.run_audit(
                tmp_path / "pilot",
                out,
                loader=lambda path, **kw: inp,
                plots=False,
                verification=tmp_path / "v",
                predecessor_paths={"pre": tmp_path / "pre"},
            )
        assert not out.exists()


def test_zero_selected_actions_are_not_estimable():
    zero = copy.deepcopy(VERIFIED)
    zero["counts"] = {k: 0 for k in zero["counts"]}
    g = gates(build(healthy(), validated=True, verification=zero))
    assert g["execution regeneration of audit-selected actions"]["status"] == pa.NOT_ESTIMABLE
