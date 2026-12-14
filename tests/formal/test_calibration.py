"""Calibration and intervention fitting on synthetic populations. The production thresholds,
grids and tolerances are used throughout."""

import dataclasses

import formal_synthetic as F
import numpy as np
import pytest

from robot_uncertainty.dataset.files import IntegrityError
from robot_uncertainty.ensemble.signals import sigmoid, softplus
from robot_uncertainty.formal import calibration as K
from robot_uncertainty.formal import config


@pytest.fixture(scope="module")
def noise():
    """Disagreement without information: the augmented fits can only add variance."""
    data = F.population_data(seed=1)
    return data, *K.calibrate(data)


def test_folds_are_grouped_stratified_and_stable_under_missingness():
    data = F.population_data()
    everything = np.ones(len(data.root_ids), bool)
    outer = K.assign_folds(data, everything, 5, "fold-outer")
    for count in (6, 7, 8):
        assert np.bincount(outer[data.counts == count]).tolist() == [26] * 5
        names = [r for r, c in zip(data.root_ids, data.counts, strict=True) if c == count]
        order = sorted(
            names, key=lambda n: (config.select_hash(340301, "fold-outer", data.study, n), n)
        )
        assert [outer[data.root_ids.index(n)] for n in order[:7]] == [0, 1, 2, 3, 4, 0, 1]
    inner = K.assign_folds(data, outer != 2, 4, "fold-inner-2")
    assert np.all((inner == -1) == (outer == 2)) and set(inner[outer != 2]) == {0, 1, 2, 3}
    y = data.y.copy()
    y[5, 1] = np.nan
    record, arrays = K.calibrate(dataclasses.replace(data, y=y))
    assert np.array_equal(arrays["outer_fold"], outer)
    assert record["accounting"]["excluded_roots"] == [data.root_ids[5]]
    assert sum(record["fold_sizes"]) == len(data.root_ids) - 1
    assert np.isnan(arrays["rep0_h3_held_out"][5]).all()


def test_missing_caps_use_both_denominators():
    data = F.population_data(per_count=500)
    for roots, allowed in ((7, True), (8, False)):  # 7 of 1,500 complete pairs
        y = data.y.copy()
        y[:roots, 0] = np.nan
        a = K.missing_accounting(dataclasses.replace(data, y=y))
        assert (a["planned_executions"], a["planned_roots"]) == (3000, 1500)
        assert a["within_cap"] is allowed
    with pytest.raises(K.CalibrationSuspended):
        K.calibrate(dataclasses.replace(data, y=y))


def test_spline_offset_and_fitting_maximum():
    x = np.array([-9.0, -5.0, 1.0, 12.0])
    assert K.SPLINE[:3] == ["x", "(x+8)+", "(x+4)+"] and len(K.SPLINE) == 6
    assert np.column_stack(K.risk_spline(x)).tolist() == [
        [-9, 0, 0, 0, 0, 0], [-5, 3, 0, 0, 0, 0], [1, 9, 5, 1, 0, 0], [12, 20, 16, 12, 8, 4],
    ]  # fmt: skip
    z, names = K.design("marginal", True, x, np.array([0.0, 1.0, 2.0, 9.0]), 2.0)
    assert names[-2:] == ["u", "xu"]
    assert z[:, -2].tolist() == [0, 1, 2, 2] and z[:, -1].tolist() == [0, -5, 2, 24]
    b, a = np.array([1.0, 2.0]), np.array([-1.0, 5.0])
    z, names = K.design("paired", True, np.stack([b, a], 1), np.ones((2, 2)), 1.0)
    assert len(names) == 17 and z[:, names.index("xB*xA")].tolist() == [-1, 10]
    assert z[:, names.index("xu[A]")].tolist() == a.tolist()
    assert K.risk_logit(np.array([-700.0]), np.array([0.0])) == 12.0


def test_extreme_held_out_disagreement_changes_no_fit(noise):
    data, record, arrays = noise
    held = arrays["outer_fold"] == 0
    u = data.disagreement.copy()
    u[held] = np.log(2)
    again, _ = K.calibrate(dataclasses.replace(data, disagreement=u))
    for e in range(5):
        old, new = record["repetitions"][e], again["repetitions"][e]
        for a, b in zip(
            old["prediction"]["candidates"], new["prediction"]["candidates"], strict=True
        ):
            if a["kind"] != "raw":
                assert a["folds"][0] == b["folds"][0]  # fitted without fold 0
                fitted = K.log_disagreement(data.disagreement[:, e])[~held]
                assert a["folds"][0]["u_max"] == fitted.max()
        assert old["intervention"]["nested"][0] == new["intervention"]["nested"][0]


def test_held_out_labels_never_reach_their_own_scores(noise):
    data, record, arrays = noise
    held = arrays["outer_fold"] == 3
    y = data.y.copy()
    y[held] = 1 - y[held]
    again, changed = K.calibrate(dataclasses.replace(data, y=y))
    for e in range(5):
        for key in (f"rep{e}_h3_held_out", f"rep{e}_h4_held_out"):
            assert np.array_equal(arrays[key][held], changed[key][held], equal_nan=True)
            assert not np.array_equal(arrays[key][~held], changed[key][~held], equal_nan=True)
        assert (
            record["repetitions"][e]["intervention"]["nested"][3]
            == again["repetitions"][e]["intervention"]["nested"][3]
        )


def test_gradient_and_optimum_against_independent_references():
    rng = np.random.default_rng(4)
    z, offset = rng.normal(size=(200, 5)), rng.normal(size=200)
    f = (rng.random(200) < sigmoid(offset + z[:, 0])).astype(float)
    theta, step = rng.normal(size=6), 1e-6
    _, gradient = K.objective(theta, z, offset, f, 1e-2)
    for i in range(6):
        e = np.eye(6)[i] * step
        numeric = (
            K.objective(theta + e, z, offset, f, 1e-2)[0]
            - K.objective(theta - e, z, offset, f, 1e-2)[0]
        ) / (2 * step)
        assert gradient[i] == pytest.approx(numeric, abs=1e-7)
    # Newton's method on the same objective, written out independently.
    s = (z - z.mean(0)) / z.std(0)
    design, penalty = np.column_stack([np.ones(200), s]), 1e-2 * np.diag([0.0] + [1.0] * 5)
    beta = np.zeros(6)
    for _ in range(50):
        p = 1 / (1 + np.exp(-(offset + design @ beta)))
        hessian = design.T @ (design * (p * (1 - p))[:, None]) / 200 + penalty
        beta -= np.linalg.solve(hessian, design.T @ (p - f) / 200 + penalty @ beta)
    fit = K.fit_logistic(z, list("abcde"), offset, f, 1e-2)
    assert fit["valid"] and fit["gradient_norm"] <= 1e-6
    assert np.allclose([fit["alpha"], *fit["gamma"]], beta, atol=1e-4)
    eta = K.linear_predictor(fit, z, list("abcde"), offset)
    value = np.mean(softplus(eta) - f * eta) + 0.005 * np.sum(np.square(fit["gamma"]))
    theta = np.r_[fit["alpha"], fit["gamma"]]
    assert value == pytest.approx(K.objective(theta, s, offset, f, 1e-2)[0])


def test_constant_columns_and_single_class():
    rng = np.random.default_rng(5)
    z = np.column_stack([rng.normal(size=80), np.full(80, 3.0)])
    f = (rng.random(80) < 0.4).astype(float)
    fit = K.fit_logistic(z, ["a", "b"], np.zeros(80), f, 1e-3)
    assert fit["keep"] == [True, False] and len(fit["gamma"]) == 1
    assert not K.fit_logistic(z, ["a", "b"], np.zeros(80), np.ones(80), 1e-3)["valid"]


def candidate(kind="marginal", augmented=False, ridge=1e-3, loss=0.2, valid=True):
    return dict(kind=kind, augmented=augmented, ridge=ridge, loss=loss, valid=valid, reason=None)


def test_ties_and_the_raw_option():
    raw = candidate("raw", ridge=None, loss=0.2)
    c = [raw, candidate(ridge=1e-4, loss=0.2 - 5e-11), candidate(ridge=1e-1, loss=0.2 - 9e-11)]
    assert K.select_lowest(c) == 0  # every loss within 1e-10 of the minimum: raw first
    assert K.select_lowest(c[1:]) == 1  # then the larger ridge
    assert K.select_lowest([raw, candidate(loss=0.2 - 3e-10)]) == 1
    assert K.select_lowest([raw, candidate(loss=0.1, valid=False)]) == 0
    assert K.select_lowest([candidate(valid=False)]) is None
    # Ties are relative to the minimum, not chained from one loss to the next.
    chain = [
        candidate("raw", ridge=None, loss=1.6e-10),
        candidate(loss=0.8e-10),
        candidate(loss=0.0),
    ]
    assert K.select_lowest(chain) == 1


def test_strong_raw_predictions_stay_raw():
    """Labels exactly calibrated to the raw ensemble: corrections only add noise."""
    data = F.population_data(per_count=200, seed=8)
    rng = np.random.default_rng(0)
    p = np.exp(data.log_success[:, 0])
    y = (rng.random(p.shape) < p).astype(float)
    record, _ = K.calibrate(dataclasses.replace(data, y=y))
    kinds = [r["prediction"]["risk_only"]["kind"] for r in record["repetitions"]]
    assert "raw" in kinds
    for r in record["repetitions"]:
        assert r["prediction"]["augmented"]["kind"] == "marginal"  # raw never enters this family
        assert r["prediction"]["augmented"]["augmented"]


def test_worse_augmented_procedures_survive_selection(noise):
    """No improvement gate, explicit or implicit: the augmented family keeps its own best
    candidate although risk-only has the lower held-out loss in both H3 and H4."""
    _, record, _ = noise
    worse = {"prediction": 0, "intervention": 0}
    for r in record["repetitions"]:
        p, i = r["prediction"], r["intervention"]
        for purpose, part in (("prediction", p), ("intervention", i)):
            risk = [c["loss"] for c in part["candidates"] if c["valid"] and not c["augmented"]]
            aug = [c["loss"] for c in part["candidates"] if c["valid"] and c["augmented"]]
            assert not part["augmented_is_risk_only"] and part["augmented_reason"] is None
            assert part["augmented"]["augmented"] and part["augmented"]["valid"]
            assert part["augmented"] != part["risk_only"]
            chosen = (p["choice"] if purpose == "prediction" else i["choices"][-1])["augmented"]
            assert part["candidates"][chosen]["loss"] == pytest.approx(min(aug), abs=1e-10)
            worse[purpose] += min(aug) > min(risk)
    assert worse["prediction"] >= 1 and worse["intervention"] >= 1


def test_historical_gate_applies_to_id_only():
    noise = F.population_data("id", 100, seed=1)
    record, _ = K.calibrate(noise)
    gated = [
        r["prediction"] for r in record["repetitions"] if r["prediction"]["augmented_is_risk_only"]
    ]
    assert len(gated) >= 4
    for p in gated:
        assert p["augmented"] == p["risk_only"] and "gate" in p["augmented_reason"]
        c = p["choice"]["comparison"]
        assert c["gated"] and c["mean_loss_reduction"] <= c["standard_error"]
    # The same labels and predictions under the primary strategy deploy every augmented fit.
    ungated, _ = K.calibrate(dataclasses.replace(noise, name="ood"))
    assert not any(r["prediction"]["augmented_is_risk_only"] for r in ungated["repetitions"])
    useful, _ = K.calibrate(F.population_data("id", 160, seed=2, informative=2.5))
    assert not any(r["prediction"]["augmented_is_risk_only"] for r in useful["repetitions"])
    assert not all(r["intervention"]["augmented_is_risk_only"] for r in useful["repetitions"])


def test_one_standard_error_simplicity_is_id_only():
    rng = np.random.default_rng(0)
    base = rng.normal(1, 0.1, 400)
    losses = [base, base - 0.001 + rng.normal(0, 0.1, 400)]
    c = [candidate("raw", ridge=None), candidate("paired", loss=None)]
    for x, v in zip(c, losses, strict=True):
        x["loss"] = float(v.mean())
    if c[1]["loss"] >= c[0]["loss"]:
        losses[1] = losses[1] - (c[1]["loss"] - c[0]["loss"]) - 1e-4
        c[1]["loss"] = float(losses[1].mean())
    assert K.select_lowest(c) == 1 and K.select_within_one_error(c, losses) == 0


def test_absent_disagreement_variation_is_exact_risk_only():
    data = F.population_data(seed=3)
    record, _ = K.calibrate(
        dataclasses.replace(data, disagreement=np.full_like(data.disagreement, 0.01))
    )
    for r in record["repetitions"]:
        for part in (r["prediction"], r["intervention"]):
            assert part["augmented_is_risk_only"] and part["augmented"] == part["risk_only"]
        assert K.NO_VARIATION in r["prediction"]["augmented_reason"]
        paired = [c for c in r["intervention"]["candidates"] if c["kind"] == "paired"]
        assert any(c["valid"] for c in paired if not c["augmented"])  # risk-only keeps its family
        cut = r["intervention"]["cutoffs"]
        assert cut["augmented"] == cut["risk_only"]


def test_paired_support_thresholds_and_symmetric_removal():
    def labels(bs, bf, gain, harm):
        """bs/bf are the concordant pairs; gain and harm the discordant ones."""
        return np.array([[1, 1]] * bs + [[0, 0]] * bf + [[0, 1]] * gain + [[1, 0]] * harm, float)

    assert K.paired_feasibility(labels(20, 20, 30, 30))["feasible"]  # exactly 50 of each class
    assert K.paired_feasibility(labels(19, 20, 30, 30))["short"] == [
        "alternative_success", "baseline_success",
    ]  # fmt: skip
    assert K.paired_feasibility(labels(50, 50, 29, 30))["short"] == ["beneficial"]
    assert K.paired_feasibility(labels(50, 50, 30, 29))["short"] == ["harmful"]
    data = F.population_data(per_count=60, seed=2)  # too few gains in the fitting folds
    record, _ = K.calibrate(data)
    for r in record["repetitions"]:
        i = r["intervention"]
        assert not i["paired_feasibility"]["feasible"]
        paired = [c for c in i["candidates"] if c["kind"] == "paired"]
        assert len(paired) == 8 and not any(c["valid"] for c in paired)
        assert i["risk_only"]["kind"] != "paired" and i["augmented"]["augmented"]


def fail_fits(monkeypatch, when):
    """fit_procedure reports a numerical failure whenever when(shape, augmented, ridge, rows)."""
    real = K.fit_procedure

    def fit(shape, augmented, ridge, x, u, f):
        p = real(shape, augmented, ridge, x, u, f)
        if when(shape, augmented, ridge, len(x)):
            p = {**p, "valid": False, "reason": "gradient norm 1"}
        return p

    monkeypatch.setattr(K, "fit_procedure", fit)


def test_failed_final_risk_only_fit(monkeypatch):
    data = F.population_data(per_count=160, seed=2, informative=2.5)
    record, _ = K.calibrate(data)
    n = len(data.root_ids)
    fail_fits(monkeypatch, lambda s, a, r, rows: s == "marginal" and not a and rows == n)
    again, _ = K.calibrate(data)
    fitted = 0
    for old, new in zip(record["repetitions"], again["repetitions"], strict=True):
        p = new["prediction"]
        assert p["risk_only"] == {"kind": "raw"}
        if old["prediction"]["risk_only"]["kind"] != "raw":
            fitted += 1
            assert "final risk-only fit" in p["risk_only_reason"]
        assert p["augmented"] == old["prediction"]["augmented"]  # remains eligible
    assert fitted
    gated, _ = K.calibrate(dataclasses.replace(F.population_data("id", 160, 2, 2.5)))
    assert not gated["repetitions"][0]["prediction"]["augmented_is_risk_only"]
    fail_fits(monkeypatch, lambda s, a, r, rows: s == "marginal" and not a and rows == 800)
    suppressed, _ = K.calibrate(F.population_data("id", 160, 2, 2.5))
    for r in suppressed["repetitions"]:
        if r["prediction"]["risk_only_reason"]:
            assert r["prediction"]["augmented_is_risk_only"]
            assert r["prediction"]["augmented"] == {"kind": "raw"}


def test_failed_augmented_fits_fall_back_exactly(monkeypatch, noise):
    data, record, _ = noise
    n = len(data.root_ids)
    fail_fits(monkeypatch, lambda s, a, r, rows: s == "marginal" and a and rows == n)
    again, _ = K.calibrate(data)
    for r in again["repetitions"]:
        p = r["prediction"]
        assert p["augmented_is_risk_only"] and p["augmented"] == p["risk_only"]
        assert "final augmented fit" in p["augmented_reason"]
    # One fold failing at one ridge removes that candidate only.
    fail_fits(monkeypatch, lambda s, a, r, rows: s == "marginal" and a and r == 1e-1 and rows < n)
    partial, _ = K.calibrate(data)
    for r in partial["repetitions"]:
        bad = [c for c in r["prediction"]["candidates"] if not c["valid"]]
        assert [(c["augmented"], c["ridge"]) for c in bad] == [(True, 1e-1)]


def test_paired_failures_are_symmetric(monkeypatch, noise):
    data, record, _ = noise
    n = len(data.root_ids)
    # The augmented comparator fails in the folds at one ridge: both lose that ridge.
    fail_fits(monkeypatch, lambda s, a, r, rows: s == "paired" and a and r == 1e-2 and rows < n)
    again, _ = K.calibrate(data)

    def invalid(r):
        return {
            (c["kind"], c["augmented"], c["ridge"])
            for c in r["intervention"]["candidates"]
            if not c["valid"]
        }

    for old, new in zip(record["repetitions"], again["repetitions"], strict=True):
        # A genuine failure of the gradient criterion is symmetric as well.
        assert {(k, not a, r) for k, a, r in invalid(old)} == invalid(old)
        assert invalid(new) == invalid(old) | {("paired", False, 1e-2), ("paired", True, 1e-2)}
        risk = new["intervention"]["candidates"]
        assert any(
            "symmetric" in c["reason"] for c in risk if not c["valid"] and not c["augmented"]
        )


def test_failed_final_paired_fit_removes_the_family(monkeypatch):
    data = F.population_data(per_count=200, seed=6)
    record, _ = K.calibrate(data)
    paired = [
        e
        for e, r in enumerate(record["repetitions"])
        if "paired"
        in (r["intervention"]["risk_only"]["kind"], r["intervention"]["augmented"]["kind"])
    ]
    assert paired
    n = len(data.root_ids)
    fail_fits(monkeypatch, lambda s, a, r, rows: s == "paired" and rows == n)
    again, _ = K.calibrate(data)
    for e in paired:
        i = again["repetitions"][e]["intervention"]
        assert len(i["choices"]) == 2 and i["choices"][0]["failed_final"]
        assert i["choices"][1]["paired_removed"]
        assert "paired" not in (i["risk_only"]["kind"], i["augmented"]["kind"])
        assert i["augmented"]["augmented"]  # the marginal augmented procedure, not a fallback


def test_online_cutoffs_fill_the_calibration_budget():
    s = np.r_[np.full(30, 0.5), np.linspace(0.6, 0.9, 10), np.linspace(-1, 0.4, 160)]
    for c in K.online_cutoffs(s):
        k = {0.05: 10, 0.10: 20, 0.20: 40}[c["budget"]]
        assert c["k"] == k and c["above"] + c["fraction"] * c["tied"] == pytest.approx(k)
    assert K.online_cutoffs(s)[1]["cutoff"] == 0.5
    assert K.online_cutoffs(s)[1]["fraction"] == pytest.approx(1 / 3)
    assert [K.exact_budget(b, n) for n in (3000, 1500, 150, 300) for b in config.BUDGETS] == [
        150, 300, 600, 75, 150, 300, 7, 15, 30, 15, 30, 60,
    ]  # fmt: skip


@pytest.fixture(scope="module")
def package_files():
    populations = {"ood": F.population_data(seed=1), "id": F.population_data("id", 100, seed=1)}
    bindings = {"plan_identity": "p", "synthetic": True, "populations": {}}
    return populations, bindings, K.build_package(populations, bindings)


def test_package_round_trip_and_reproducibility(package_files, tmp_path):
    populations, bindings, files = package_files
    assert K.build_package(populations, bindings) == files
    digest = K.write_package(tmp_path / "cal", files)
    package = K.load_package(tmp_path / "cal")
    assert package.sha256 == digest
    data = populations["ood"]
    f = package.failure(
        "ood", "prediction", "augmented", data.log_success, data.log_failure, data.disagreement
    )
    assert f.shape == (390, 5, 2) and f.min() >= 1e-6 and f.max() <= 1 - 1e-6
    proc = package.procedure("ood", "prediction", "augmented", 0)
    assert np.array_equal(
        f[:, 0], K.failure_probabilities(proc, data.x[:, 0], data.u[:, 0], data.raw[:, 0])
    )
    # A held-out row is reconstructed from the retained fold fit.
    c = package.content["strategies"]["ood"]["repetitions"][0]["prediction"]["candidates"][5]
    fold = {**c["folds"][2], "kind": "marginal", "augmented": True}
    held = package.arrays["ood_outer_fold"] == 2
    again = K.failure_probabilities(fold, data.x[held, 0], data.u[held, 0], data.raw[held, 0])
    assert np.array_equal(again, package.arrays["ood_rep0_h3_held_out"][held, :, 5])


def test_package_refuses_changes(package_files, tmp_path):
    _, _, files = package_files
    for i, (name, change) in enumerate(
        [
            (K.ARRAYS_FILE, lambda b: b[:-30] + b"x" + b[-29:]),
            (K.PACKAGE_FILE, lambda b: b.replace(b'"inner_folds": 4', b'"inner_folds": 3')),
            (K.PACKAGE_FILE, lambda b: b.replace(config.PROTOCOL_SHA256.encode(), b"0" * 64)),
        ]
    ):
        changed = {**files, name: change(files[name])}
        assert changed[name] != files[name]
        K.write_package(tmp_path / str(i), changed)
        with pytest.raises(IntegrityError):
            K.load_package(tmp_path / str(i))
    populations, _, _ = package_files
    with pytest.raises(IntegrityError, match="lack synthetic"):
        K.build_package(populations, {"plan_identity": "p"})
    with pytest.raises(IntegrityError, match="ood and id"):
        K.build_package({"ood": populations["ood"]}, {})


def test_a_population_too_small_for_the_frozen_folds_is_refused_before_fitting(monkeypatch):
    """Fewer than five roots of a count can leave a held-out fold empty: the protocol defines
    no selection for that, so calibration refuses rather than improvising one."""
    monkeypatch.setattr(K, "fit_logistic", None)  # never reached
    with pytest.raises(IntegrityError, match="too small for the frozen cross-validation"):
        K.calibrate(F.population_data("ood", per_count=4))


# --- M3.4c corrections, C7 ------------------------------------------------------------------


def test_action_specific_constant_disagreement_is_a_paired_failure_and_symmetric():
    """Constant per action, the constants differing: the pooled signal varies, so a marginal
    augmented procedure exists and the paired augmented design's lack of column variation is a
    failure of that ridge, removing its risk-only partner too."""
    data = F.population_data(per_count=200, seed=6)
    u = np.empty_like(data.disagreement)
    u[..., 0], u[..., 1] = 0.01, 0.03
    record, _ = K.calibrate(dataclasses.replace(data, disagreement=u))
    for r in record["repetitions"]:
        i = r["intervention"]
        assert i["disagreement_signal_absent"] is False
        paired = [c for c in i["candidates"] if c["kind"] == "paired"]
        assert paired and not any(c["valid"] for c in paired)
        risk = [c for c in paired if not c["augmented"]]
        assert all(c["reason"] == f"symmetric removal: {K.NO_VARIATION}" for c in risk)
        assert i["augmented"]["kind"] == "marginal" and i["augmented"]["augmented"]


def test_one_folds_missing_variation_cannot_mask_anothers_numerical_failure(monkeypatch, noise):
    data, record, _ = noise
    n = len(data.root_ids)
    real, calls = K.fit_procedure, {"n": 0}

    def fit(shape, augmented, ridge, x, u, f):
        p = real(shape, augmented, ridge, x, u, f)
        if shape == "paired" and augmented and ridge == 1e-2 and len(x) < n:
            fold, calls["n"] = calls["n"] % 5, calls["n"] + 1
            if fold == 0:
                p = {**p, "valid": False, "reason": K.NO_VARIATION}
            elif fold == 1:
                p = {**p, "valid": False, "reason": "gradient norm 1"}
        return p

    monkeypatch.setattr(K, "fit_procedure", fit)
    again, _ = K.calibrate(data)
    checked = 0
    for r in again["repetitions"]:
        c = {(c["augmented"], c["ridge"]): c for c in r["intervention"]["candidates"]
             if c["kind"] == "paired"}  # fmt: skip
        if not r["intervention"]["paired_feasibility"]["feasible"]:
            continue
        assert c[True, 1e-2]["reason"] == "gradient norm 1"
        assert c[False, 1e-2]["reason"] == "symmetric removal: gradient norm 1"
        checked += 1
    assert checked


class Diverged:
    def __init__(self, k):
        self.x, self.success, self.nit, self.message = np.full(k, np.nan), True, 3, "converged"


def test_a_nonfinite_optimiser_result_is_an_invalid_serialisable_candidate(monkeypatch):
    import scipy.optimize

    monkeypatch.setattr(scipy.optimize, "minimize", lambda f, x0, **_: Diverged(len(x0)))
    rng = np.random.default_rng(1)
    z, f = rng.normal(size=(80, 2)), (rng.random(80) < 0.4).astype(float)
    fit = K.fit_logistic(z, ["a", "b"], np.zeros(80), f, 1e-3)
    assert not fit["valid"] and fit["reason"] == "nonfinite parameters"
    assert fit["alpha"] is None and fit["gamma"] == [None, None]
    K.planning.canonical_json(fit)  # strict JSON: no NaN reaches the package
    record, _ = K.calibrate(F.population_data(per_count=60, seed=2))
    K.planning.canonical_json(record)
    for r in record["repetitions"]:
        assert r["prediction"]["risk_only"] == {"kind": "raw"}  # the exact fallback


def test_missing_nested_support_is_refused_although_every_outer_fold_has_roots():
    n = 60
    outer = np.arange(n) % K.C["folds"]
    inner = np.stack(
        [np.where(outer != j, np.arange(n) % K.C["inner_folds"], -1) for j in range(K.C["folds"])]
    )
    K.check_support("ood", outer, inner)
    inner[2][inner[2] == 1] = 0
    with pytest.raises(IntegrityError, match="inner fold 1 of outer fold 2"):
        K.check_support("ood", outer, inner)


def test_support_lost_through_complete_pair_filtering_is_refused(monkeypatch):
    """Every planned fold is populated; removing incomplete roots empties one."""
    data = F.population_data(per_count=10, seed=4)
    planned = K.assign_folds(data, np.ones(len(data.root_ids), bool), K.C["folds"], "fold-outer")
    y = data.y.copy()
    y[planned == 0, 1] = np.nan
    monkeypatch.setitem(K.C, "missing_cap", [1, 1])  # admit the deliberate missingness
    monkeypatch.setattr(K, "fit_logistic", None)  # never reached
    with pytest.raises(IntegrityError, match="no complete roots in outer fold 0"):
        K.calibrate(dataclasses.replace(data, y=y))


def test_scientific_fitting_needs_the_accepted_optimiser_environment(monkeypatch):
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        monkeypatch.setenv(k, "1")
    K.check_software()
    real = K.software()
    monkeypatch.setattr(K, "software", lambda: {**real, "scipy": "1.16.0"})
    with pytest.raises(IntegrityError, match="scipy"):
        K.check_software()
    monkeypatch.undo()
    monkeypatch.setenv("OMP_NUM_THREADS", "4")  # software() reads the environment itself
    with pytest.raises(IntegrityError, match="threads"):
        K.check_software()
