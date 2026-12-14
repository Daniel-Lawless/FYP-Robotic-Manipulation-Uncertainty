"""Downstream calibration of the frozen ensembles (protocol sections 14 to 17 and 23.7).

Two strategies, never mixed:
- "ood", primary, on the independent OOD calibration families. The risk-only and augmented
  procedures are selected independently, each by its own held-out loss. No comparison between
  them can exclude an augmented procedure: an augmented candidate that is worse than risk-only
  is selected, deployed and reported. Exact risk-only fallback happens only for the recorded
  numerical reasons (no valid candidate, a failed final fit, no disagreement variation).
- "id", secondary, on the development calibration split, with the historical improvement gates.

H3 selects marginal failure probabilities by held-out root log loss. H4 selects switching scores
by held-out root gain loss; a marginal procedure inside H4 is itself selected on inner folds of
the outer training roots, so no held-out root influences its own score.

Everything fitted is recorded: the package is the only input of the evaluation, and nothing here
reads an evaluation outcome or prediction.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from robot_uncertainty.dataset.files import IntegrityError, load_npz, loads, npz_bytes, read_bytes
from robot_uncertainty.ensemble.signals import sigmoid, softplus
from robot_uncertainty.formal import config
from robot_uncertainty.formal.config import REPETITIONS
from robot_uncertainty.stochastic import plan as planning

PACKAGE_VERSION = 1
PACKAGE_FILE, ARRAYS_FILE = "calibration.json", "calibration.npz"
C = config.CALIBRATION
BASELINE, ALTERNATIVE = 0, 1  # column order of every (root, action) array
CONSTANT = 1e-12  # the accepted constant-feature convention


class CalibrationSuspended(RuntimeError):
    """A missingness cap is exceeded. Nothing is fitted and nothing is substituted."""


# --- the calibration population -----------------------------------------------------------------


@dataclass(frozen=True)
class CalibrationData:
    """One population: columns (root, repetition, action) of the frozen predictions and (root,
    action) outcomes, NaN where a committed measurement is unresolved."""

    name: str  # "ood" or "id"
    study: str
    root_ids: tuple[str, ...]
    counts: np.ndarray
    log_success: np.ndarray
    log_failure: np.ndarray
    disagreement: np.ndarray
    y: np.ndarray

    @property
    def complete(self) -> np.ndarray:
        return ~np.isnan(self.y).any(axis=1)

    @property
    def x(self) -> np.ndarray:
        return risk_logit(self.log_success, self.log_failure)

    @property
    def u(self) -> np.ndarray:
        return log_disagreement(self.disagreement)

    @property
    def raw(self) -> np.ndarray:
        return clip_probability(np.exp(self.log_failure))


def paired_rows(predictions, root_ids=None) -> tuple[list[str], np.ndarray]:
    """(roots, rows (n, 2)) of a package's full scenes: the physical baseline action first, then
    the alternative. root_ids fixes the order; the default is the package's own."""
    a = predictions.arrays
    rows: dict[str, dict[bool, int]] = {}
    for i, (scene, parent, base) in enumerate(
        zip(
            a["scene_id"].tolist(),
            a["parent_root_id"].tolist(),
            a["is_baseline"].tolist(),
            strict=True,
        )
    ):
        if scene == parent:
            here = rows.setdefault(scene, {})
            if base in here:
                raise IntegrityError(f"{scene}: two actions with the same baseline designation")
            here[base] = i
    names = list(rows) if root_ids is None else list(root_ids)
    bad = [r for r in names if set(rows.get(r, ())) != {True, False}]
    if bad:
        raise IntegrityError(f"{len(bad)} roots without both nominal predictions: {bad[:3]}")
    return names, np.array([[rows[r][True], rows[r][False]] for r in names], dtype=np.int64)


def calibration_data(
    name: str, study: str, predictions, outcomes: Mapping[tuple[str, int], int | None]
) -> CalibrationData:
    """outcomes maps every planned (root, slot) to its label, or None where a committed
    execution is unresolved. A planned measurement that is absent is an integrity failure."""
    if name not in ("ood", "id"):
        raise IntegrityError(f"unknown calibration population {name!r}")
    roots, rows = paired_rows(predictions)
    a = predictions.arrays
    keys = {(a["scene_id"][i].item(), int(a["slot"][i])) for i in rows.ravel()}
    if set(outcomes) != keys or len(rows) * 2 != len(a["slot"]):
        raise IntegrityError("calibration outcomes are not exactly the predicted candidates'")
    labels = [[outcomes[a["scene_id"][i].item(), int(a["slot"][i])] for i in pair] for pair in rows]
    if any(v not in (None, 0, 1) for pair in labels for v in pair):
        raise IntegrityError("calibration labels must be 0, 1 or unresolved")
    by_action = lambda v: np.moveaxis(v[rows], 1, 2)  # noqa: E731 (n, 2, rep) -> (n, rep, 2)
    return CalibrationData(
        name,
        study,
        tuple(roots),
        a["count"][rows[:, 0]].astype(np.int64),
        by_action(a["log_success"]),
        by_action(a["log_failure"]),
        by_action(a["u_epi"]),
        np.array([[np.nan if v is None else float(v) for v in pair] for pair in labels]),
    )


def missing_accounting(data: CalibrationData) -> dict:
    """Both fractions of section 14.3 with their own denominators; each must be within the cap."""
    over, under = C["missing_cap"]
    missing, incomplete = int(np.isnan(data.y).sum()), int((~data.complete).sum())
    planned, roots = data.y.size, len(data.root_ids)
    return {
        "planned_executions": planned,
        "missing_executions": missing,
        "planned_roots": roots,
        "incomplete_roots": incomplete,
        "excluded_roots": [r for r, ok in zip(data.root_ids, data.complete, strict=True) if not ok],
        "within_cap": missing * under <= planned * over and incomplete * under <= roots * over,
    }


# --- folds --------------------------------------------------------------------------------------


def assign_folds(data: CalibrationData, roots: np.ndarray, folds: int, purpose: str) -> np.ndarray:
    """Fold per root (-1 outside roots): rank by fold hash within count, modulo folds. Uses the
    planned roots, so an excluded pair never moves a surviving one."""
    out = np.full(len(data.root_ids), -1)
    for count in np.unique(data.counts):
        here = np.flatnonzero(roots & (data.counts == count))
        names = {data.root_ids[i]: i for i in here}
        order = config.ranked(names, config.SEEDS["folds"], purpose, data.study)
        for rank, name in enumerate(order):
            out[names[name]] = rank % folds
    return out


# --- features -----------------------------------------------------------------------------------


def risk_logit(log_success, log_failure) -> np.ndarray:
    return np.clip(log_failure - log_success, -C["logit_clip"], C["logit_clip"])


def log_disagreement(u) -> np.ndarray:
    return np.log1p(np.asarray(u) / C["disagreement_scale"])


def clip_probability(f) -> np.ndarray:
    return np.clip(f, C["probability_clip"], 1.0 - C["probability_clip"])


def risk_spline(x) -> list[np.ndarray]:
    return [x, *(np.maximum(x - k, 0.0) for k in C["knots"])]


SPLINE = ["x", *(f"(x{-k:+g})+" for k in C["knots"])]


def design(shape: str, augmented: bool, x, u, u_max: float) -> tuple[np.ndarray, list[str]]:
    """The unstandardised features and their names. x and u are (rows,) for the marginal shape
    and (roots, 2), baseline first, for the paired one. u is clipped at the fitting population's
    maximum before any interaction is formed."""
    u = np.minimum(u, u_max)
    if shape == "marginal":
        columns, names = risk_spline(x), list(SPLINE)
        if augmented:
            columns, names = [*columns, u, x * u], [*names, "u", "xu"]
    else:
        b, a = x[:, BASELINE], x[:, ALTERNATIVE]
        columns = [*risk_spline(b), *risk_spline(a), b * a]
        names = [f"{n}[B]" for n in SPLINE] + [f"{n}[A]" for n in SPLINE] + ["xB*xA"]
        if augmented:
            ub, ua = u[:, BASELINE], u[:, ALTERNATIVE]
            columns += [ub, ua, b * ub, a * ua]
            names += ["u[B]", "u[A]", "xu[B]", "xu[A]"]
    return np.column_stack(columns), names


def _constant(column) -> bool:
    return bool(np.std(column) <= CONSTANT * max(1.0, abs(float(np.mean(column)))))


# --- one logistic correction --------------------------------------------------------------------


def objective(theta, z, offset, f, ridge) -> tuple[float, np.ndarray]:
    """Mean failure log loss with a fixed offset plus ridge/2 |gamma|^2 (free intercept), and
    its gradient. theta is (alpha, gamma)."""
    eta = offset + theta[0] + z @ theta[1:]
    residual = sigmoid(eta) - f
    value = np.mean(softplus(eta) - f * eta) + 0.5 * ridge * (theta[1:] @ theta[1:])
    gradient = np.concatenate([[residual.mean()], z.T @ residual / len(f) + ridge * theta[1:]])
    return float(value), gradient


def fit_logistic(features, names, offset, f, ridge: float) -> dict:
    """The fit record: standardisation, coefficients, optimiser status, and valid with its
    reason. A record is never used unless valid."""
    from scipy.optimize import minimize

    record = {"valid": False, "reason": None, "ridge": ridge, "rows": len(f), "names": names}
    f = np.asarray(f, dtype=np.float64)
    if not (np.isfinite(features).all() and np.isfinite(offset).all()):
        return {**record, "reason": "nonfinite features"}
    if len(np.unique(f)) < 2:
        return {**record, "reason": "one outcome class"}
    mean, scale = features.mean(axis=0), features.std(axis=0)
    keep = scale > CONSTANT * np.maximum(1.0, np.abs(mean))
    z = (features[:, keep] - mean[keep]) / scale[keep]
    settings = {k: v for k, v in C["optimiser"].items() if k != "method"}
    try:
        result = minimize(
            objective,
            np.zeros(z.shape[1] + 1),
            args=(z, offset, f, ridge),
            jac=True,
            method=C["optimiser"]["method"],
            options=settings,
        )
        _, gradient = objective(result.x, z, offset, f, ridge)
    except (ArithmeticError, ValueError, np.linalg.LinAlgError) as error:
        return {**record, "reason": f"optimiser: {error}"}
    norm = float(np.abs(gradient).max())
    finite = [float(v) if np.isfinite(v) else None for v in result.x]  # strict JSON: no NaN
    record |= {
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "keep": keep.tolist(),
        "alpha": finite[0],
        "gamma": finite[1:],
        "gradient_norm": norm if np.isfinite(norm) else None,
        "iterations": int(result.nit),
        "message": str(result.message),
    }
    if not result.success:
        return {**record, "reason": "optimiser did not terminate successfully"}
    if not np.isfinite(result.x).all() or not np.isfinite(norm):
        return {**record, "reason": "nonfinite parameters"}
    if norm > C["gradient_tolerance"]:
        return {**record, "reason": f"gradient norm {norm:.3g}"}
    return {**record, "valid": True}


def linear_predictor(fit: dict, features, names, offset) -> np.ndarray:
    if not fit["valid"] or names != fit["names"]:
        raise IntegrityError("not a valid fit of this design")
    keep = np.array(fit["keep"])
    mean, scale = np.array(fit["mean"]), np.array(fit["scale"])
    z = (features[:, keep] - mean[keep]) / scale[keep]
    return offset + fit["alpha"] + z @ np.array(fit["gamma"])


# --- procedures ---------------------------------------------------------------------------------
# A procedure is a JSON value: {"kind": "raw"}, {"kind": "marginal", "augmented", "ridge",
# "u_max", "fits": [fit]} or {"kind": "paired", ..., "fits": [baseline head, alternative head]}.


def fit_procedure(shape: str, augmented: bool, ridge: float, x, u, f) -> dict:
    """Fit on complete roots: x, u and f are (roots, 2). "valid" and "reason" summarise the
    heads; a fit that raised no error can still be invalid."""
    u_max = float(u.max())
    out = {"kind": shape, "augmented": augmented, "ridge": ridge, "u_max": u_max, "fits": []}
    if augmented and all(_constant(column) for column in (u.T if shape == "paired" else [u])):
        return {**out, "valid": False, "reason": NO_VARIATION}
    if shape == "marginal":
        features, names = design(shape, augmented, x.ravel(), u.ravel(), u_max)
        out["fits"] = [fit_logistic(features, names, x.ravel(), f.ravel(), ridge)]
    else:
        if any(_constant(column) for column in x.T):
            return {**out, "valid": False, "reason": "constant risk predictor"}
        features, names = design(shape, augmented, x, u, u_max)
        out["fits"] = [
            fit_logistic(features, names, x[:, a], f[:, a], ridge) for a in (BASELINE, ALTERNATIVE)
        ]
    reasons = [r["reason"] for r in out["fits"] if not r["valid"]]
    return {**out, "valid": not reasons, "reason": reasons[0] if reasons else None}


NO_VARIATION = "no usable disagreement variation"


def failure_probabilities(procedure: dict, x, u, raw) -> np.ndarray:
    """The clipped failure probability of both actions, (roots, 2). raw is the clipped ensemble
    failure probability."""
    if procedure["kind"] == "raw":
        return raw
    if not procedure["valid"]:
        raise IntegrityError("an invalid procedure cannot be deployed")
    shape, augmented, u_max = procedure["kind"], procedure["augmented"], procedure["u_max"]
    if shape == "marginal":
        features, names = design(shape, augmented, x.ravel(), u.ravel(), u_max)
        eta = linear_predictor(procedure["fits"][0], features, names, x.ravel()).reshape(x.shape)
    else:
        features, names = design(shape, augmented, x, u, u_max)
        eta = np.column_stack(
            [
                linear_predictor(procedure["fits"][a], features, names, x[:, a])
                for a in (BASELINE, ALTERNATIVE)
            ]
        )
    f = clip_probability(sigmoid(eta))
    if not np.isfinite(f).all():
        raise IntegrityError("nonfinite calibrated probability")
    return f


def switching_score(f) -> np.ndarray:
    """Predicted gain of the alternative: its predicted success minus the baseline's."""
    return f[:, BASELINE] - f[:, ALTERNATIVE]


def log_loss(f, failure) -> np.ndarray:
    return -(failure * np.log(f) + (1.0 - failure) * np.log1p(-f))


# --- selection ----------------------------------------------------------------------------------

SIMPLICITY = {"raw": 0, "marginal": 1, "paired": 2}


def _preference(candidate: dict, order: int) -> tuple:
    """Raw before marginal before paired, larger ridge, canonical order."""
    return SIMPLICITY[candidate["kind"]], -(candidate["ridge"] or 0.0), order


def select_lowest(candidates: list[dict]) -> int | None:
    """Position of the valid candidate with the lowest loss; losses within the tolerance of the
    minimum are tied and follow _preference."""
    valid = [i for i, c in enumerate(candidates) if c["valid"]]
    if not valid:
        return None
    least = min(candidates[i]["loss"] for i in valid)
    tied = [i for i in valid if candidates[i]["loss"] - least <= C["tie_tolerance"]]
    return min(tied, key=lambda i: _preference(candidates[i], i))


def paired_gain(reference, candidate) -> tuple[float, float]:
    """(mean, standard error) over roots of the loss reduction from reference to candidate."""
    d = np.asarray(reference) - np.asarray(candidate)
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))


def select_within_one_error(candidates: list[dict], losses: list, among=None) -> int | None:
    """The historical ID rule: the simplest candidate whose paired excess loss over the best is
    at most one standard error."""
    among = [i for i, c in enumerate(candidates) if c["valid"]] if among is None else among
    if not among:
        return None
    best = among[select_lowest([candidates[i] for i in among])]
    near = []
    for i in among:
        excess, error = paired_gain(losses[i], losses[best])
        if i == best or excess <= error:
            near.append(i)
    return min(near, key=lambda i: _preference(candidates[i], i))


@dataclass
class _Table:
    """Candidates of one family of comparisons with their held-out values per root."""

    candidates: list[dict]
    losses: list[np.ndarray]
    held_out: list[np.ndarray]


def marginal_table(x, u, raw, f, folds, number: int) -> _Table:
    """Held-out performance of the nine marginal candidates on the roots with folds >= 0 (all
    complete): raw, four risk-only and four augmented."""
    use = folds >= 0
    specs = [("raw", False, None)]
    specs += [("marginal", a, r) for a in (False, True) for r in C["ridge"]]
    out = _Table([], [], [])
    for kind, augmented, ridge in specs:
        held = np.full(x.shape, np.nan)
        records = []
        if kind == "raw":
            held[use] = raw[use]
        else:
            for j in range(number):
                fitting, test = use & (folds != j), folds == j
                p = fit_procedure("marginal", augmented, ridge, x[fitting], u[fitting], f[fitting])
                records.append({"fold": j, "roots": int(fitting.sum()), **_summary(p)})
                if p["valid"]:
                    held[test] = failure_probabilities(p, x[test], u[test], raw[test])
        valid = all(r["valid"] for r in records)
        loss = log_loss(held[use], f[use]).mean(axis=1) if valid else np.full(use.sum(), np.nan)
        out.candidates.append(
            {
                "kind": kind,
                "augmented": augmented,
                "ridge": ridge,
                "valid": valid,
                "reason": next((r["reason"] for r in records if not r["valid"]), None),
                "loss": float(loss.mean()) if valid else None,
                "folds": records,
            }
        )
        out.losses.append(loss)
        out.held_out.append(held)
    return out


def _summary(procedure: dict) -> dict:
    """What a cross-validation fit leaves in the package: everything that reconstructs it."""
    return {k: procedure[k] for k in ("valid", "reason", "u_max", "fits")}


RISK = {"kind": "raw"}


def choose_marginal(table: _Table, gated: bool) -> dict:
    """Positions of the selected risk-only and augmented candidates. Ungated, they are two
    independent selections; nothing compares them. Gated (ID), the augmented one needs a held-out
    improvement above one standard error."""
    risk = [i for i, c in enumerate(table.candidates) if not c["augmented"]]
    augmented = [i for i, c in enumerate(table.candidates) if c["augmented"]]
    chosen = risk[select_lowest([table.candidates[i] for i in risk])]
    position = select_lowest([table.candidates[i] for i in augmented])
    best = None if position is None else augmented[position]
    out = {"risk_only": chosen, "augmented": best, "reason": None, "comparison": None}
    if best is None:
        reasons = {table.candidates[i]["reason"] for i in augmented}
        out["reason"] = f"no valid augmented candidate: {sorted(map(str, reasons))}"
        return out
    gain, error = paired_gain(table.losses[chosen], table.losses[best])
    out["comparison"] = {"mean_loss_reduction": gain, "standard_error": error, "gated": gated}
    if gated and not gain > error:
        out["augmented"], out["reason"] = None, "improvement gate: gain within one standard error"
    return out


def deploy_marginal(table: _Table, choice: dict, gated: bool, x, u, f) -> dict:
    """The selected procedures refitted on every given root, with the section 16 fallbacks. An
    unusable augmented procedure is None with its reason; the caller decides what that means."""
    candidate = table.candidates[choice["risk_only"]]
    risk, risk_reason = RISK, None
    if candidate["kind"] != "raw":
        risk = fit_procedure("marginal", False, candidate["ridge"], x, u, f)
        if not risk["valid"]:
            risk_reason = f"final risk-only fit: {risk['reason']}; raw used"
            risk = RISK
    augmented, reason = None, choice["reason"]
    if choice["augmented"] is not None:
        if gated and risk_reason is not None:
            reason = "historical ID rule: the final risk-only fit failed"
        else:
            ridge = table.candidates[choice["augmented"]]["ridge"]
            augmented = fit_procedure("marginal", True, ridge, x, u, f)
            if not augmented["valid"]:
                reason = f"final augmented fit: {augmented['reason']}"
                augmented = None
    return {
        "risk_only": risk,
        "risk_only_reason": risk_reason,
        "augmented": augmented,
        "augmented_reason": reason,
    }


# --- intervention -------------------------------------------------------------------------------


def paired_feasibility(y) -> dict:
    """Section 17.5's outcome support on complete roots' (baseline, alternative) labels."""
    gain = y[:, ALTERNATIVE] - y[:, BASELINE]
    counts = {
        "baseline_success": int(y[:, BASELINE].sum()),
        "baseline_failure": int((1 - y[:, BASELINE]).sum()),
        "alternative_success": int(y[:, ALTERNATIVE].sum()),
        "alternative_failure": int((1 - y[:, ALTERNATIVE]).sum()),
        "beneficial": int((gain == 1).sum()),
        "harmful": int((gain == -1).sum()),
    }
    need = {
        k: C["minimum_gain" if k in ("beneficial", "harmful") else "minimum_class"] for k in counts
    }
    return {
        "counts": counts,
        "short": sorted(k for k in counts if counts[k] < need[k]),
        "feasible": all(counts[k] >= need[k] for k in counts),
    }  # fmt: skip


def _gain_table(data, rep, outer, inner, gated, record) -> tuple[_Table, np.ndarray]:
    """Held-out gain losses of every H4 candidate, risk-only ones first in canonical order."""
    use = outer >= 0
    x, u, raw = data.x[:, rep], data.u[:, rep], data.raw[:, rep]
    y = np.nan_to_num(data.y)
    f = 1.0 - y
    gain = y[:, ALTERNATIVE] - y[:, BASELINE]
    n = len(use)
    folds = range(C["folds"])

    marginal = {False: np.full(n, np.nan), True: np.full(n, np.nan)}
    reasons: dict[bool, str | None] = {False: None, True: None}
    record["nested"] = []
    for j in folds:
        fitting, test = use & (outer != j), outer == j
        table = marginal_table(x, u, raw, f, np.where(fitting, inner[j], -1), C["inner_folds"])
        choice = choose_marginal(table, gated)
        deployed = deploy_marginal(table, choice, gated, x[fitting], u[fitting], f[fitting])
        risk = failure_probabilities(deployed["risk_only"], x[test], u[test], raw[test])
        marginal[False][test] = switching_score(risk)
        if deployed["augmented"] is not None:
            p = failure_probabilities(deployed["augmented"], x[test], u[test], raw[test])
            marginal[True][test] = switching_score(p)
        elif gated:  # the gated procedure is the exact risk-only predictor
            marginal[True][test] = switching_score(risk)
        else:
            reasons[True] = f"outer fold {j}: {deployed['augmented_reason']}"
        record["nested"].append(
            {"outer_fold": j, "candidates": table.candidates, "choice": choice, **deployed}
        )

    feasibility = [{"fold": j, **paired_feasibility(y[use & (outer != j)])} for j in folds] + [
        {"fold": "full", **paired_feasibility(y[use])}
    ]
    feasible = all(r["feasible"] for r in feasibility)
    record["paired_feasibility"] = {"feasible": feasible, "fitting_sets": feasibility}

    specs = [("raw", False, None), ("marginal", False, None)]
    specs += [("paired", False, r) for r in C["ridge"]]
    specs += [("marginal", True, None)] + [("paired", True, r) for r in C["ridge"]]
    held: list[np.ndarray] = []
    out = []
    for kind, augmented, ridge in specs:
        score, reason, fits = np.full(n, np.nan), None, []
        if kind == "raw":
            score[use] = switching_score(raw[use])
        elif kind == "marginal":
            score, reason = marginal[augmented], reasons[augmented]
        elif not feasible:
            reason = "paired outcome support"
        else:
            for j in folds:
                fitting, test = use & (outer != j), outer == j
                p = fit_procedure("paired", augmented, ridge, x[fitting], u[fitting], f[fitting])
                fits.append({"fold": j, **_summary(p)})
                if p["valid"]:
                    score[test] = switching_score(
                        failure_probabilities(p, x[test], u[test], raw[test])
                    )
            # every fold's reason counts: no variation in one fold cannot mask a numerical
            # failure in another
            failures = [r["reason"] for r in fits if not r["valid"]]
            reason = next((r for r in failures if r != NO_VARIATION), None) or (
                failures[0] if failures else None
            )
        out.append(
            {
                "kind": kind,
                "augmented": augmented,
                "ridge": ridge,
                "valid": reason is None,
                "reason": reason,
                "loss": None,
                "folds": fits,
            }
        )
        held.append(score)
    # A paired ridge is available to both comparators or to neither. Only a genuinely absent
    # disagreement signal (constant over every complete root and both actions) leaves no
    # augmented procedure of any kind and so removes nothing; a paired design without column
    # variation while the pooled signal varies (constant per action, the constants differing)
    # is a structural failure of that paired fit like any other.
    absent = _constant(u[use].ravel())
    record["disagreement_signal_absent"] = bool(absent)
    for ridge in C["ridge"]:
        pair = [c for c in out if c["kind"] == "paired" and c["ridge"] == ridge]
        failed = [
            c for c in pair if not c["valid"] and not (c["reason"] == NO_VARIATION and absent)
        ]
        for c in pair:
            if failed and c["valid"]:
                c["valid"], c["reason"] = False, f"symmetric removal: {failed[0]['reason']}"
    losses = []
    for c, score in zip(out, held, strict=True):
        loss = (gain[use] - score[use]) ** 2
        losses.append(loss)
        c["loss"] = float(loss.mean()) if c["valid"] else None
    return _Table(out, losses, held), use


def _choose_policies(table: _Table, gated: bool, without_paired: bool) -> dict:
    """Positions of the selected risk-only and augmented policies."""
    candidates = [
        {**c, "valid": c["valid"] and not (without_paired and c["kind"] == "paired")}
        for c in table.candidates
    ]
    risk = [i for i, c in enumerate(candidates) if c["valid"] and not c["augmented"]]
    augmented = [i for i, c in enumerate(candidates) if c["valid"] and c["augmented"]]
    out = {"reason": None, "comparison": None, "paired_removed": without_paired}
    if not gated:
        out["risk_only"] = risk[select_lowest([candidates[i] for i in risk])]
        position = select_lowest([candidates[i] for i in augmented])
        out["augmented"] = None if position is None else augmented[position]
        if position is None:
            out["reason"] = "no valid augmented policy"
    else:
        out["risk_only"] = select_within_one_error(candidates, table.losses, risk)
        base = table.losses[out["risk_only"]]
        gains = {i: paired_gain(base, table.losses[i]) for i in augmented}
        qualified = [i for i, (gain, error) in gains.items() if gain > error]
        out["qualified"] = qualified
        out["augmented"] = select_within_one_error(candidates, table.losses, qualified)
        if not qualified:
            out["reason"] = "improvement gate: no gain above one standard error"
    if out["augmented"] is not None:
        gain, error = paired_gain(table.losses[out["risk_only"]], table.losses[out["augmented"]])
        out["comparison"] = {"mean_loss_reduction": gain, "standard_error": error, "gated": gated}
    return out


def online_cutoffs(scores) -> list[dict]:
    """Section 23.7: per budget the held-out score of rank k and the fraction of its tied group
    that fills the calibration budget exactly."""
    s = np.sort(np.asarray(scores, dtype=np.float64))[::-1]
    out = []
    for budget in config.BUDGETS:
        k = exact_budget(budget, len(s))
        if k == 0:
            out.append({"budget": budget, "k": 0, "n": len(s), "cutoff": None, "fraction": 0.0})
            continue
        cutoff = s[k - 1]
        above, tied = int((s > cutoff).sum()), int((s == cutoff).sum())
        out.append(
            {
                "budget": budget,
                "k": k,
                "n": len(s),
                "cutoff": float(cutoff),
                "above": above,
                "tied": tied,
                "fraction": (k - above) / tied,
            }
        )
    return out


def exact_budget(budget: float, n: int) -> int:
    """floor(budget n) for the declared decimal budgets, without binary rounding."""
    return round(budget * 100) * n // 100


# --- one repetition and one strategy ------------------------------------------------------------


def _calibrate_repetition(data: CalibrationData, rep: int, outer, inner, gated: bool):
    use = outer >= 0
    x, u, raw = data.x[:, rep], data.u[:, rep], data.raw[:, rep]
    f = 1.0 - np.nan_to_num(data.y)
    table = marginal_table(x, u, raw, f, outer, C["folds"])
    choice = choose_marginal(table, gated)
    deployed = deploy_marginal(table, choice, gated, x[use], u[use], f[use])
    prediction = {
        "candidates": table.candidates,
        "choice": choice,
        "risk_only": deployed["risk_only"],
        "risk_only_reason": deployed["risk_only_reason"],
        "augmented": deployed["augmented"] or deployed["risk_only"],
        "augmented_is_risk_only": deployed["augmented"] is None,
        "augmented_reason": deployed["augmented_reason"],
    }

    record: dict = {}
    gains, _ = _gain_table(data, rep, outer, inner, gated, record)

    def final(position: int) -> dict | None:
        """A selected policy on the complete calibration population, None if unusable."""
        c = gains.candidates[position]
        if c["kind"] == "raw":
            return RISK
        if c["kind"] == "marginal":
            return deployed["augmented"] if c["augmented"] else deployed["risk_only"]
        p = fit_procedure("paired", c["augmented"], c["ridge"], x[use], u[use], f[use])
        return p if p["valid"] else None

    choices = []
    for without_paired in (False, True):
        policy = _choose_policies(gains, gated, without_paired)
        choices.append(policy)
        procedures = {
            side: None if policy[side] is None else final(policy[side])
            for side in ("risk_only", "augmented")
        }
        failed = [
            side
            for side in procedures
            if policy[side] is not None
            and gains.candidates[policy[side]]["kind"] == "paired"
            and procedures[side] is None
        ]
        if not failed:
            break
        policy["failed_final"] = failed
    reason = policy["reason"]
    augmented, position = procedures["augmented"], policy["augmented"]
    if augmented is None:
        reason = reason or f"final augmented policy unusable: {deployed['augmented_reason']}"
        position = policy["risk_only"]
    intervention = {
        "candidates": gains.candidates,
        "choices": choices,
        **record,
        "risk_only": procedures["risk_only"],
        "augmented": augmented or procedures["risk_only"],
        "augmented_is_risk_only": augmented is None,
        "augmented_reason": reason,
        "cutoffs": {
            "risk_only": online_cutoffs(gains.held_out[policy["risk_only"]][use]),
            "augmented": online_cutoffs(gains.held_out[position][use]),
        },
    }
    arrays = {
        "h3_held_out": np.stack(table.held_out, axis=-1),  # (root, action, candidate)
        "h4_held_out": np.stack(gains.held_out, axis=-1),  # (root, candidate)
    }
    return {"prediction": prediction, "intervention": intervention}, arrays


def check_support(name: str, outer: np.ndarray, inner: np.ndarray) -> None:
    """The frozen cross-validation needs complete roots in every held-out fold, outer and
    nested. The formal populations (1,500 and 2,250 roots, missingness within the cap) always
    have them; a smaller population is refused rather than given a selection rule the protocol
    does not define."""
    empty = [f"outer fold {j}" for j in range(C["folds"]) if not (outer == j).any()]
    empty += [
        f"inner fold {k} of outer fold {j}"
        for j in range(C["folds"])
        for k in range(C["inner_folds"])
        if not (inner[j] == k).any()
    ]
    if empty:
        raise IntegrityError(
            f"{name} calibration population too small for the frozen cross-validation: "
            f"no complete roots in {', '.join(empty[:3])}" + (" ..." if len(empty) > 3 else "")
        )


def calibrate(data: CalibrationData) -> tuple[dict, dict]:
    """(record, arrays) of the strategy named by the population: "ood" ungated, "id" gated."""
    gated = data.name == "id"
    accounting = missing_accounting(data)
    if not accounting["within_cap"]:
        raise CalibrationSuspended(
            f"{data.name} calibration suspended: {accounting['missing_executions']} missing "
            f"executions, {accounting['incomplete_roots']} incomplete roots"
        )
    if data.log_success.shape[1] != REPETITIONS:
        raise IntegrityError(f"{data.log_success.shape[1]} repetitions, not {REPETITIONS}")
    everything = np.ones(len(data.root_ids), dtype=bool)
    outer_planned = assign_folds(data, everything, C["folds"], "fold-outer")
    inner_planned = np.stack(
        [
            assign_folds(data, outer_planned != j, C["inner_folds"], f"fold-inner-{j}")
            for j in range(C["folds"])
        ]
    )
    outer = np.where(data.complete, outer_planned, -1)
    inner = np.where(data.complete, inner_planned, -1)
    check_support(data.name, outer, inner)
    arrays = {
        "root_id": np.array(data.root_ids),
        "count": data.counts,
        "y": data.y,
        "outer_fold": outer_planned,
        "inner_fold": inner_planned,
        "log_success": data.log_success,
        "log_failure": data.log_failure,
        "disagreement": data.disagreement,
    }
    repetitions = []
    for rep in range(REPETITIONS):
        record, values = _calibrate_repetition(data, rep, outer, inner, gated)
        repetitions.append(record)
        arrays |= {f"rep{rep}_{k}": v for k, v in values.items()}
    return {
        "population": data.name,
        "study": data.study,
        "gated": gated,
        "accounting": accounting,
        "fold_sizes": np.bincount(outer[outer >= 0], minlength=C["folds"]).tolist(),
        "repetitions": repetitions,
    }, arrays


# --- the immutable package ----------------------------------------------------------------------


def software() -> dict:
    import platform

    import scipy

    root = Path(__file__).resolve().parents[1]
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "threads": {
            k: os.environ.get(k)
            for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        },
        "sources": {
            p: planning.sha256_bytes((root / p).read_bytes())
            for p in ("formal/calibration.py", "formal/config.py", "ensemble/signals.py")
        },
    }


def check_software() -> None:
    """Before scientific fitting or deployment: the accepted numerical environment (protocol
    15: the exact SciPy version frozen with the implementation) and single-threaded BLAS."""
    found = software()
    wrong = {k: found[k] for k, v in config.CALIBRATION_SOFTWARE.items() if found[k] != v}
    if any(v != "1" for v in found["threads"].values()):
        wrong["threads"] = found["threads"]
    if wrong:
        raise IntegrityError(f"not the accepted calibration environment: {wrong}")


@dataclass(frozen=True)
class Package:
    content: dict
    arrays: dict
    sha256: str

    def procedure(self, strategy: str, purpose: str, comparator: str, rep: int) -> dict:
        return self.content["strategies"][strategy]["repetitions"][rep][purpose][comparator]

    def failure(self, strategy, purpose, comparator, log_success, log_failure, u) -> np.ndarray:
        """Deployed clipped failure probabilities, (roots, repetitions, 2). Inputs are the frozen
        predictions in the same shape."""
        x, v = risk_logit(log_success, log_failure), log_disagreement(u)
        raw = clip_probability(np.exp(log_failure))
        return np.stack(
            [
                failure_probabilities(
                    self.procedure(strategy, purpose, comparator, e), x[:, e], v[:, e], raw[:, e]
                )
                for e in range(x.shape[1])
            ],
            axis=1,
        )


def package_bindings(loaded, ood_predictions, id_predictions, ood_evidence, id_evidence) -> dict:
    """What a calibration package is bound to. Anything not from a scientific run and the frozen
    model marks it synthetic, which the scientific stages refuse."""
    model = ood_predictions.meta["model"]
    if id_predictions.meta["model"] != model:
        raise IntegrityError("the two calibration populations have different predictors")
    return {
        "plan_sha256": loaded.sha256,
        "plan_identity": loaded.plan["plan_identity"],
        "model": model,
        "synthetic": bool(
            ood_predictions.meta["synthetic"]
            or id_predictions.meta["synthetic"]
            or ood_evidence.get("mode") != "scientific"
        ),
        "populations": {
            "ood": {"predictions_sha256": ood_predictions.sha256, "evidence": ood_evidence},
            "id": {"predictions_sha256": id_predictions.sha256, "evidence": id_evidence},
        },
    }


def build_package(populations: dict[str, CalibrationData], bindings: dict) -> dict[str, bytes]:
    """Fit both strategies and return the package's two files. bindings identify the plan, the
    predictions and the execution evidence, and say whether anything is synthetic."""
    if set(populations) != {"ood", "id"} or any(d.name != k for k, d in populations.items()):
        raise IntegrityError("a calibration package holds exactly the ood and id strategies")
    for key in ("plan_identity", "synthetic", "populations"):
        if key not in bindings:
            raise IntegrityError(f"calibration bindings lack {key}")
    strategies, arrays = {}, {}
    for name, data in populations.items():
        strategies[name], values = calibrate(data)
        arrays |= {f"{name}_{k}": v for k, v in values.items()}
    data = npz_bytes(arrays)
    content = {
        "package_version": PACKAGE_VERSION,
        "protocol_sha256": config.PROTOCOL_SHA256,
        "settings": config.CALIBRATION,
        "budgets": list(config.BUDGETS),
        "bindings": bindings,
        "software": software(),
        "strategies": strategies,
        "arrays": {"file": ARRAYS_FILE, "sha256": planning.sha256_bytes(data)},
    }
    return {PACKAGE_FILE: planning.canonical_json(content), ARRAYS_FILE: data}


def write_package(out: Path, files: dict[str, bytes]) -> str:
    out = Path(out)
    out.mkdir(parents=True)
    for name, data in files.items():
        (out / name).write_bytes(data)
        os.chmod(out / name, 0o444)
    return planning.sha256_bytes(files[PACKAGE_FILE])


# --- the calibration freeze (protocol 33 step 4) ----------------------------------------------
# FREEZE.json, written next to the package once it is fitted, binds the package digest to what
# it was fitted from and with. Its own digest is the identity the owner accepts and a scientific
# Stage R names explicitly.

FREEZE_FILE, FREEZE_VERSION = "FREEZE.json", 1


def _digest(value) -> str:
    return planning.sha256_bytes(planning.canonical_json(value))


STAGE_C_KEYS = ("run_id", "mode", "executions_sha256", "implementation_id")


def stage_c_identity(run_c: Path) -> dict:
    """The complete, validated Stage C run itself (not what a package says about it)."""
    from robot_uncertainty.stochastic import run as running
    from robot_uncertainty.stochastic import validate

    run, view, _ = running.load_run_verified(Path(run_c))
    if run["stage"] != "C":
        raise IntegrityError(f"{run_c} is not a Stage C run")
    v = validate.validate_aggregate(Path(run_c), run, view)
    if v["repeats"]["approved"] != v["repeats"]["planned"]:
        raise IntegrityError("Stage C has operational repeats without an identical comparison")
    return {
        "directory": str(Path(run_c).resolve()),
        "run_id": run["run_id"],
        "mode": run["mode"],
        "executions_sha256": v["aggregate"]["executions_sha256"],
        "implementation_id": run["implementation_id"],
        "plan_sha256": run["plan_sha256"],
    }


def freeze_content(directory: Path, loaded, run_c: Path, ood_dir: Path, id_dir: Path) -> dict:
    package = load_package(directory)
    b = package.content["bindings"]
    ood, own = b["populations"]["ood"], b["populations"]["id"]
    stage_c = stage_c_identity(run_c)
    if stage_c["plan_sha256"] != loaded.sha256:
        raise IntegrityError(f"{run_c} is not Stage C of this plan")
    return {
        "freeze_version": FREEZE_VERSION,
        "package_sha256": package.sha256,
        "arrays_sha256": package.content["arrays"]["sha256"],
        "procedures_sha256": _digest(package.content["strategies"]),
        "settings_sha256": _digest([config.CALIBRATION, list(config.BUDGETS)]),
        "software": package.content["software"],
        "plan": {"plan_sha256": loaded.sha256, "plan_identity": loaded.plan["plan_identity"]},
        "stage_c": {k: stage_c[k] for k in ("directory", *STAGE_C_KEYS)},
        "predictions": {
            "ood": {"directory": str(Path(ood_dir).resolve()), "sha256": ood["predictions_sha256"]},
            "id": {"directory": str(Path(id_dir).resolve()), "sha256": own["predictions_sha256"]},
        },
        "development": {k: own["evidence"].get(k) for k in ("manifest_sha256", "study")},
        "model_sha256": _digest(b["model"]),
        "synthetic": b["synthetic"],
    }


def write_freeze(directory: Path, loaded, run_c: Path, ood_dir: Path, id_dir: Path) -> str:
    data = planning.canonical_json(freeze_content(directory, loaded, run_c, ood_dir, id_dir))
    path = Path(directory) / FREEZE_FILE
    path.write_bytes(data)
    os.chmod(path, 0o444)
    return planning.sha256_bytes(data)


def verify_freeze(directory: Path, plan: dict, scientific: bool) -> dict:
    """The freeze, its package and everything it binds, verified again: the package digest and
    its deployed procedures, settings and calibration implementation; the plan; the complete
    validated Stage C run and both prediction packages, unchanged; the frozen model; the accepted
    development dataset; and a synthetic declaration that the evidence itself implies. Returns
    the freeze with its digest."""
    from robot_uncertainty.formal import instruments

    directory = Path(directory)
    package = load_package(directory)
    if not (directory / FREEZE_FILE).exists():
        raise IntegrityError(f"{directory} has no calibration freeze")
    raw = read_bytes(directory / FREEZE_FILE)
    f = loads(raw)
    b = package.content["bindings"]
    stage_c = stage_c_identity(Path(f["stage_c"]["directory"]))
    evidence = b["populations"]["ood"]["evidence"]  # what the package itself records
    predictions = {
        k: instruments.load_predictions(Path(f["predictions"][k]["directory"]))
        for k in ("ood", "id")
    }
    implied = bool(
        any(p.meta["synthetic"] for p in predictions.values())
        or stage_c["mode"] != "scientific"
        or f["development"]["manifest_sha256"] != config.DEVELOPMENT["manifest_sha256"]
    )
    checks = {
        "version": f.get("freeze_version") == FREEZE_VERSION,
        "package": f["package_sha256"] == package.sha256
        and f["arrays_sha256"] == package.content["arrays"]["sha256"],
        "procedures": f["procedures_sha256"] == _digest(package.content["strategies"]),
        "settings": f["settings_sha256"] == _digest([config.CALIBRATION, list(config.BUDGETS)]),
        "software": f["software"] == package.content["software"],
        "plan": f["plan"]["plan_identity"] == plan["plan_identity"] == b["plan_identity"],
        "stage C": stage_c["plan_sha256"] == f["plan"]["plan_sha256"] == b["plan_sha256"]
        and all(f["stage_c"][k] == stage_c[k] for k in STAGE_C_KEYS)
        and all(evidence.get(k, stage_c[k]) == stage_c[k] for k in STAGE_C_KEYS),
        "predictions": all(
            predictions[k].sha256
            == f["predictions"][k]["sha256"]
            == b["populations"][k]["predictions_sha256"]
            for k in ("ood", "id")
        )
        and all(p.meta["model"] == b["model"] for p in predictions.values()),
        "model": f["model_sha256"] == _digest(b["model"]),
        "synthetic": f["synthetic"] == b["synthetic"] == implied,
    }
    if scientific:
        model = {k: b["model"].get(k) for k in config.MODEL}
        checks |= {
            "scientific": not f["synthetic"],
            "package evidence": all(k in evidence for k in STAGE_C_KEYS),
            "frozen model": model == config.MODEL,
            "development dataset": f["development"]["manifest_sha256"]
            == config.DEVELOPMENT["manifest_sha256"],
            "calibration implementation": f["software"]["sources"] == software()["sources"],
        }
    bad = sorted(k for k, ok in checks.items() if not ok)
    if bad:
        raise IntegrityError(f"{directory}: the calibration freeze does not verify: {bad}")
    if scientific:
        check_software()
    return {**f, "sha256": planning.sha256_bytes(raw)}


def load_package(directory: Path) -> Package:
    """The package, its files unchanged, its settings this code's, and its selected procedures
    and cutoffs usable. Nothing is fitted."""
    directory = Path(directory)
    if sorted(set(os.listdir(directory)) - {FREEZE_FILE}) != [PACKAGE_FILE, ARRAYS_FILE]:
        raise IntegrityError(f"{directory} does not hold exactly one calibration package")
    raw = read_bytes(directory / PACKAGE_FILE)
    content = loads(raw)
    data = read_bytes(directory / ARRAYS_FILE)
    checks = {
        "version": content.get("package_version") == PACKAGE_VERSION,
        "protocol": content.get("protocol_sha256") == config.PROTOCOL_SHA256,
        "settings": content.get("settings") == config.CALIBRATION,
        "budgets": content.get("budgets") == list(config.BUDGETS),
        "arrays": planning.sha256_bytes(data) == content["arrays"]["sha256"],
        "strategies": set(content["strategies"]) == {"ood", "id"}
        and all(len(s["repetitions"]) == REPETITIONS for s in content["strategies"].values()),
    }
    bad = sorted(k for k, ok in checks.items() if not ok)
    if bad:
        raise IntegrityError(f"{directory}: the calibration package does not verify: {bad}")
    for s in content["strategies"].values():
        for r in s["repetitions"]:
            for purpose in ("prediction", "intervention"):
                for side in ("risk_only", "augmented"):
                    p = r[purpose][side]
                    if p["kind"] != "raw" and not p["valid"]:
                        raise IntegrityError(f"{directory}: an invalid procedure is deployed")
    return Package(content, load_npz(data), planning.sha256_bytes(raw))
