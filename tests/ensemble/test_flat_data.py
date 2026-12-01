"""Torch-free M2.4.1 checks: table, fractions, scaling, signals, stopping and scores."""

import copy
import hashlib
import math
from fractions import Fraction

import numpy as np
import pytest

from robot_uncertainty.dataset.files import DatasetError
from robot_uncertainty.ensemble import flat
from robot_uncertainty.ensemble import signals as sig
from robot_uncertainty.ensemble import training as tr

LN2 = math.log(2)

# --- 1. the supervised table -----------------------------------------------------------------


def test_joins_use_ids_not_row_order(raw):
    shuffled = copy.deepcopy(raw)
    rng = np.random.default_rng(7)
    for key in ("examples", "outcomes", "roots"):
        rng.shuffle(shuffled[key])
    a, b = tr.build_table(raw), tr.build_table(shuffled)
    for name in ("x", "y", "example_id", "root_id", "family_id", "split", "slot"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
    assert a.report == b.report


def test_outcome_coding_and_technical_rows(synthetic):
    raw = synthetic(technical=[(0, 1)])
    raw["outcomes"][2].update(status="abort", y=0)  # root 1, slot 0
    table = tr.build_table(raw)
    assert math.isnan(table.y[1]) and table.y[0] in (0.0, 1.0)  # valid sibling kept
    assert table.y[2] == 0.0 and not table.labelled[1]
    report = table.report["train"]
    assert (report["technical"], report["labelled"], report["incomplete_pairs"]) == (1, 79, 1)
    assert report["status"]["abort"] == 1


@pytest.mark.parametrize(
    "status, y",
    [
        ("success", 0),
        ("failure", 1),
        ("abort", None),
        ("technical", 1),
        ("timeout", 0),
    ],
)
def test_inconsistent_status_label_pairs_are_refused(raw, status, y):
    raw["outcomes"][0].update(status=status, y=y)
    with pytest.raises(DatasetError, match="status"):
        tr.build_table(raw)


@pytest.mark.parametrize(
    "damage, match",
    [
        (lambda r: r["outcomes"].pop(3), "different example ids"),
        (lambda r: r["examples"][2].update(projection_row=3), "projection_row"),
        (lambda r: r["roots"][0].update(admitted=False), "inadmissible"),
        (lambda r: r["roots"][1].update(family_id="syn-0000"), "spans several splits"),
        (lambda r: r["outcomes"][0].update(slot=1), "root/slot"),
    ],
)
def test_missing_or_inconsistent_associations_are_refused(raw, damage, match):
    damage(raw)
    if match == "spans several splits":
        raw["roots"][1]["split"] = "validation"
        raw["roots"][1]["family_id"] = "syn-0000"
    with pytest.raises(DatasetError, match=match):
        tr.build_table(raw)


def test_inadmissible_roots_contribute_no_examples(synthetic):
    table = tr.build_table(synthetic(inadmissible=[3]))
    assert "syn-0003" not in set(table.root_id.tolist())
    assert table.report["train"]["inadmissible_roots"] == 1
    assert table.report["train"]["examples"] == 78


def test_only_the_42_stored_floats_are_inputs(raw):
    table = tr.build_table(raw)
    assert table.x.shape[1] == 42 and table.x.dtype == np.float64
    np.testing.assert_array_equal(table.x, raw["flat42"]["x"])


# --- 2. fractions and standardisation ----------------------------------------------------------


@pytest.mark.parametrize(
    "n, sizes", [(1448, [362, 724, 1448]), (7, [2, 4, 7]), (1, [1, 1, 1]), (6, [2, 3, 6])]
)
def test_fraction_sizes(n, sizes):
    assert [tr.fraction_size(f, n) for f in tr.FRACTIONS] == sizes


def test_fractions_are_nested_family_prefixes_by_salted_hash(raw):
    table = tr.build_table(raw)
    order = tr.ordered_training_families(table, "m2-split-v1")

    def u(family):
        digest = hashlib.sha256(f"m2-split-v1:{family}".encode()).digest()[:8]
        return int.from_bytes(digest, "big") / 2**64

    assert order == sorted({f"syn-{i:04d}" for i in range(40)}, key=lambda f: (u(f), f))
    rows = {f: set(tr.fraction_rows(table, order, f).tolist()) for f in tr.FRACTIONS}
    assert rows[Fraction(1, 4)] < rows[Fraction(1, 2)] < rows[Fraction(1)]
    families = {f: set(table.family_id[list(r)].tolist()) for f, r in rows.items()}
    assert families[Fraction(1, 4)] == set(order[:10])
    for f, r in rows.items():  # both actions of every chosen family
        assert len(r) == 2 * len(families[f])


def test_scaler_uses_training_rows_only_and_keeps_42_columns():
    train = np.zeros((4, 42))
    train[:, 0] = [0.0, 1.0, 2.0, 3.0]
    train[:, 1] = 5.0
    scaler = flat.Standardiser.fit(train)
    held_out = np.zeros((2, 42))
    held_out[:, 0] = [1e12, -1e12]
    held_out[:, 1] = [5.0, 9.0]
    z = scaler.transform(held_out)
    assert z.shape == (2, 42)
    assert scaler.mean[0] == 1.5 and scaler.std[0] == math.sqrt(1.25)
    assert z[0, 0] == (1e12 - 1.5) / math.sqrt(1.25)
    assert scaler.mask[1] and scaler.scale[1] == 1.0
    assert np.all(z[:, 1] == 0.0) and not np.signbit(z[:, 1]).any()
    flags = scaler.unsupported(held_out)
    assert flags[:, 1].tolist() == [False, True] and not flags[:, 0].any()
    assert scaler.masked_training_values["distractor_pos_x"] == [0.0]


def test_mask_threshold_and_raw_unsupported_tolerance():
    train = np.zeros((2, 42))
    train[:, 0] = [1e6, 1e6 + 1e-7]  # SD 5e-8 <= 1e-12 * 1e6: masked
    train[:, 1] = [0.0, 2e-12]  # SD 1e-12, equal to the threshold: masked
    train[:, 2] = [0.0, 4e-12]  # SD 2e-12: kept
    scaler = flat.Standardiser.fit(train)
    assert scaler.mask[:3].tolist() == [True, True, False]
    mu = scaler.mean[0]
    x = np.zeros((2, 42))
    x[:, 0] = [mu + 0.9e-6, mu + 1.1e-6]  # tolerance 1e-12 * |mu| = 1e-6
    x[:, 1] = scaler.mean[1]
    assert scaler.unsupported(x)[:, 0].tolist() == [False, True]


def test_scaler_save_and_load_are_equivalent(raw):
    table = tr.build_table(raw)
    scaler = flat.Standardiser.fit(table.x[table.split == "train"])
    loaded = flat.Standardiser.from_arrays(scaler.to_arrays())
    assert loaded.transform(table.x).tobytes() == scaler.transform(table.x).tobytes()
    assert loaded.masked_training_values == scaler.masked_training_values
    assert np.array_equal(loaded.mask, scaler.mask) and loaded.mask[6:12].all()


# --- 4 and 5. stopping, losses, signals and scores ---------------------------------------------


def test_early_stopping_ties_patience_and_best_epoch():
    stop = flat.EarlyStopping(patience=3, max_epochs=300)
    losses = [1.0, 0.8, 0.8, 0.9, 0.7, 0.7, 0.75, 0.76]
    improved = []
    for epoch, loss in enumerate(losses, 1):
        improved.append(stop.update(epoch, loss))
        if stop.stop_reason:
            break
    assert improved == [True, True, False, False, True, False, False, False]
    assert (stop.best_epoch, stop.best, stop.stop_reason, epoch) == (5, 0.7, "patience", 8)
    capped = flat.EarlyStopping(patience=25, max_epochs=2)
    capped.update(1, 1.0)
    capped.update(2, 0.5)
    assert (capped.stop_reason, capped.best_epoch) == ("max_epochs", 2)


def test_ensemble_nll_is_not_the_mean_member_nll():
    z, y = np.array([[2.0, -2.0]]), np.array([1.0])
    assert sig.ensemble_nll(z, y) == pytest.approx(LN2, abs=1e-15)  # p_bar = 1/2
    softplus = [math.log1p(math.exp(-2.0)), 2.0 + math.log1p(math.exp(-2.0))]
    assert sig.member_nll(z, y).tolist() == pytest.approx(softplus, abs=1e-15)
    assert np.mean(sig.member_nll(z, y)) == pytest.approx(1.1269280110429727, abs=1e-15)


def test_training_prevalence_comparator():
    y = np.array([1.0, 1.0, 1.0, 0.0])
    assert sig.constant_nll(0.75, y) == pytest.approx(
        -(3 * math.log(0.75) + math.log(0.25)) / 4, abs=1e-15
    )


def test_identical_zero_logits():
    s = sig.signals(np.zeros((3, 5)))
    assert s["u_tot"] == pytest.approx([LN2] * 3, abs=1e-15)
    assert s["u_ale"] == pytest.approx([LN2] * 3, abs=1e-15)
    assert s["u_epi"].tolist() == [0.0] * 3
    assert s["sd"].tolist() == [0.0] * 3 and s["p_bar"] == pytest.approx([0.5] * 3)


def test_confident_divergent_members_disagree():
    s = sig.signals(np.array([[12.0, -12.0, 12.0, -12.0]]))
    assert s["p_bar"][0] == pytest.approx(0.5)
    assert s["u_tot"][0] == pytest.approx(LN2)
    assert s["u_ale"][0] < 1e-4 and s["u_epi"][0] == pytest.approx(LN2, abs=1e-4)
    assert s["sd"][0] == pytest.approx(0.5, abs=1e-5)
    assert s["max_fail"][0] == pytest.approx(1.0, abs=1e-5)
    assert s["r1"][0] == pytest.approx(s["p_fail"][0] + s["sd"][0])


def test_saturated_logits_and_exact_endpoints():
    s = sig.signals(np.array([[800.0] * 5, [-800.0] * 5, [800.0, -800.0, 0.0, 0.0, 0.0]]))
    for name in ("p_bar", "p_fail", "u_tot", "u_ale", "u_epi", "sd"):
        assert np.all(np.isfinite(s[name])), name
    assert s["p_bar"][:2].tolist() == [1.0, 0.0] and s["u_tot"][:2].tolist() == [0.0, 0.0]
    assert s["p_bar"][2] == pytest.approx(0.5)
    assert sig.bernoulli_entropy(np.array([0.0, 1.0, 0.5])).tolist() == [0.0, 0.0, LN2]
    with pytest.raises(ValueError, match="finite"):
        sig.signals(np.array([[np.inf, 0.0]]))


def test_member_permutation_invariance_and_complements():
    rng = np.random.default_rng(3)
    z = rng.normal(scale=3, size=(50, 5))
    a, b = sig.signals(z), sig.signals(z[:, [3, 0, 4, 1, 2]])
    for name in ("p_bar", "p_fail", "u_tot", "u_ale", "u_epi", "sd", "max_fail", "r1"):
        np.testing.assert_allclose(a[name], b[name], rtol=0, atol=1e-15)
    p = 1 / (1 + np.exp(-z))
    np.testing.assert_allclose(a["p_bar"] + a["p_fail"], 1.0, rtol=0, atol=1e-15)
    np.testing.assert_allclose(a["sd"], p.std(axis=1, ddof=0), rtol=0, atol=1e-15)
    np.testing.assert_allclose(a["max_fail"], (1 - p).max(axis=1), rtol=0, atol=1e-15)


def test_negative_roundoff_rule():
    clipped, count = sig.clip_negative_disagreement(np.array([0.2, -5e-13, -1e-12, 0.0]))
    assert clipped.tolist() == [0.2, 0.0, 0.0, 0.0] and count == 2
    with pytest.raises(ValueError, match="U_epi below"):
        sig.clip_negative_disagreement(np.array([-2e-12]))


@pytest.mark.parametrize(
    "p_fail, y, auroc, ap",
    [
        ([0.9, 0.8, 0.3, 0.1], [0, 1, 0, 1], 0.75, 0.5 * 1.0 + 0.5 * (2 / 3)),
        ([0.5, 0.5, 0.5], [0, 1, 0], 0.5, 2 / 3),  # one tie group: precision 2/3 at recall 1
        ([0.2, 0.1], [1, 1], None, None),  # no failures: both undefined
    ],
)
def test_failure_auroc_and_average_precision(p_fail, y, auroc, ap):
    y = np.array(y, dtype=float)
    assert sig.failure_auroc(p_fail, y) == (auroc if auroc is None else pytest.approx(auroc))
    assert sig.failure_average_precision(p_fail, y) == (ap if ap is None else pytest.approx(ap))


def test_grid_selection_prefers_the_default_on_exact_ties():
    assert tr.select_config({(64, 0.0): 0.5, (32, 0.0): 0.5, (128, 0.0): 0.6}) == (64, 0.0)
    assert tr.select_config({(64, 0.0): 0.7, (128, 1e-4): 0.5, (32, 1e-4): 0.5}) == (32, 1e-4)
    assert tr.select_config({(64, 0.0): 0.7, (128, 0.0): 0.4}) == (128, 0.0)


def test_empty_evaluation_population_is_explicit(raw):
    table = tr.build_table(raw)
    scaler = flat.Standardiser.fit(table.x[table.split == "train"])
    with pytest.raises(ValueError, match="empty supported labelled test population"):
        tr.evaluation_rows(table, scaler, "test")
