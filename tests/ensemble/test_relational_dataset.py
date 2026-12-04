"""M3.3 guarded dataset integration: bindings, accounting, labelled filtering, repeats,
diagnostic-bundle refusal and the explicit acceptance path."""

import sys
from pathlib import Path

import numpy as np
import pytest
import relational_synthetic as S

from robot_uncertainty.dataset.files import DatasetError
from robot_uncertainty.ensemble import relational_training as rt
from robot_uncertainty.stochastic import devplan

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stochastic"))
import dev_synthetic as D  # noqa: E402


def _accounting():
    subsets = {str(n): {"roots_by_count": {str(d): n for d in range(5)}} for n in (525, 1050, 2100)}
    return {
        "splits": {s: {"examples": n} for s, n in rt.EXPECTED_EXAMPLES.items()},
        "training_subsets": subsets,
        "repeats": {"rows": 60, "supervised": 0},
    }


def test_scientific_expectations_are_enforced():
    identity = {**S.IDENTITY, **rt.EXPECTED}
    rt.check_scientific(identity, _accounting())
    for key, value in (
        ("plan_sha256", "0" * 64),
        ("run_id", "1" * 64),
        ("manifest_sha256", "2" * 64),
        ("diagnostic", True),
        ("study", "m3_dev_v1_acceptance"),
    ):
        with pytest.raises(DatasetError, match=key):
            rt.check_scientific({**identity, key: value}, _accounting())
    bad = _accounting()
    bad["splits"]["validation"]["examples"] = 4499
    with pytest.raises(DatasetError, match="validation"):
        rt.check_scientific(identity, bad)
    bad = _accounting()
    bad["training_subsets"]["1050"]["roots_by_count"]["3"] = 1049
    with pytest.raises(DatasetError, match="1050"):
        rt.check_scientific(identity, bad)
    bad = _accounting()
    bad["repeats"]["supervised"] = 1
    with pytest.raises(DatasetError, match="repeats"):
        rt.check_scientific(identity, bad)


def test_technical_rows_are_excluded_not_zeroed_and_pairs_kept(monkeypatch):
    spec = S.spec()
    monkeypatch.setitem(devplan.SPECS, S.STUDY, spec)
    ds = S.make_dataset(spec, technical={("syn-d2-tra-0003", 1), ("syn-d0-val-0001", 0)})
    acc = rt.reconcile(ds)
    assert acc["splits"]["training"]["excluded_unlabelled"] == 1
    assert acc["splits"]["validation"]["excluded_unlabelled"] == 1
    assert "status" not in acc["splits"]["calibration"]
    assert "success_prevalence" not in acc["splits"]["calibration"]
    prepared = rt.prepare(ds)
    ids = set(prepared.training.example_id) | set(prepared.validation.example_id)
    assert "syn-d2-tra-0003/a1" not in ids and "syn-d0-val-0001/a0" not in ids
    assert "syn-d2-tra-0003/a0" in ids and "syn-d0-val-0001/a1" in ids  # incomplete pairs kept
    assert np.all((prepared.training.y == 0) | (prepared.training.y == 1))
    assert len(prepared.training) == 5 * 8 * 2 - 1 and len(prepared.validation) == 5 * 3 * 2 - 1
    # nested subsets by frozen rank, unchanged by labelling
    a, b = prepared.subset(2), prepared.subset(4)
    assert set(a.example_id) <= set(b.example_id) <= set(prepared.training.example_id)
    assert all(ds.metadata["examples"][i]["subset_rank"] < 2 for i in a.indices)


def test_bundle_integration_refusal_and_acceptance_path(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")  # noqa: F841
    from robot_uncertainty.ensemble import flat
    from robot_uncertainty.ensemble import relational as rel

    flat.configure_runtime()
    _, _, _, bundle, _ = D.run_to_bundle(tmp_path, monkeypatch)  # a diagnostic bundle
    with pytest.raises(DatasetError, match="diagnostic"):
        rt.open_scientific(bundle)  # the production guard (purpose "training") refuses it
    ds, identity, accounting = rt.open_acceptance(bundle)
    assert identity["diagnostic"] is True and accounting["repeats"]["supervised"] == 0
    prepared = rt.prepare(ds)
    assert set(prepared.training.scene_count.tolist()) <= {0, 1, 2, 3, 4}
    data = rt.SubsetData.build(prepared, max(prepared.subsets))
    member = rt.train_member(
        data, rel.DEFAULT_CONFIG, rel.model_seeds("acceptance", 0, 0), rt.Settings(2, 2)
    )
    assert np.all(np.isfinite(member.validation_logits))
    with pytest.raises(DatasetError, match="study"):
        rt.check_scientific(identity, accounting)
