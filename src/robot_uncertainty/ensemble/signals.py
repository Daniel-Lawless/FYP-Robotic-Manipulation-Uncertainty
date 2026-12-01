"""Ensemble signal and score arithmetic (spec 8.2), shared by every architecture.

NumPy only and independent of any projection: inputs are raw member success logits z of
shape (n_examples, n_members) and, for scores, labels y in {0, 1}. Everything is float64
and natural logarithms. p_k = sigmoid(z_k); probabilities are never formed by averaging
logits. Disagreement measures variation among independently initialised and ordered
predictors; it is not a posterior uncertainty.
"""

from __future__ import annotations

import math

import numpy as np

NEGATIVE_EPI_ERROR = -1e-12  # U_epi below this is an error; above it, negatives become 0


def softplus(x):
    x = np.asarray(x, dtype=np.float64)
    return np.maximum(x, 0.0) + np.log1p(np.exp(-np.abs(x)))


def sigmoid(x):
    x = np.asarray(x, dtype=np.float64)
    e = np.exp(-np.abs(x))
    return np.where(x >= 0, 1.0 / (1.0 + e), e / (1.0 + e))


def log_sigmoid(x):
    return -softplus(-np.asarray(x, dtype=np.float64))


def _logits(z) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 2 or z.shape[1] == 0:
        raise ValueError(f"logits must be (n_examples, n_members), not {z.shape}")
    if not np.all(np.isfinite(z)):
        raise ValueError("logits must be finite")
    return z


def _log_mean_exp(a: np.ndarray) -> np.ndarray:
    """log(mean(exp(a))) along axis 1, stable."""
    m = a.max(axis=1, keepdims=True)
    return (m + np.log(np.mean(np.exp(a - m), axis=1, keepdims=True)))[:, 0]


def bernoulli_entropy(p):
    """H(p) = -p ln p - (1-p) ln(1-p) in nats, with 0 ln 0 = 0 (exact endpoints)."""
    p = np.asarray(p, dtype=np.float64)
    if np.any((p < 0) | (p > 1)) or not np.all(np.isfinite(p)):
        raise ValueError("probabilities must lie in [0, 1]")
    q = 1.0 - p
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(p > 0, -p * np.log(np.where(p > 0, p, 1.0)), 0.0)
        b = np.where(q > 0, -q * np.log(np.where(q > 0, q, 1.0)), 0.0)
    return a + b


def clip_negative_disagreement(u_epi) -> tuple[np.ndarray, int]:
    """Spec 8.2: U_epi below -1e-12 is an error; other negatives are roundoff, set to 0 and
    counted."""
    u_epi = np.asarray(u_epi, dtype=np.float64)
    if np.any(u_epi < NEGATIVE_EPI_ERROR):
        raise ValueError(f"U_epi below {NEGATIVE_EPI_ERROR}: {u_epi.min()!r}")
    negative = u_epi < 0
    return np.where(negative, 0.0, u_epi), int(negative.sum())


def log_mean_probabilities(z) -> tuple[np.ndarray, np.ndarray]:
    """(ln p_bar, ln P_fail) per row: log of the mean member success and failure
    probabilities via logsumexp of log-sigmoids, accurate under saturation."""
    z = _logits(z)
    return _log_mean_exp(log_sigmoid(z)), _log_mean_exp(log_sigmoid(-z))


def signals(z) -> dict:
    """Per-row ensemble signals from member logits (spec 8.2).

    p_bar = mean_k sigmoid(z_k); P_fail = 1 - p_bar, computed as mean_k sigmoid(-z_k)
    (the same quantity without cancellation); U_tot = H(p_bar); U_ale = mean_k of
    sigmoid(z)softplus(-z) + sigmoid(-z)softplus(z); U_epi = U_tot - U_ale (values below
    -1e-12 raise, other negatives become 0 and are counted); sd = population SD of the p_k;
    max_fail = max_k (1 - p_k); r1 = P_fail + sd (a score, not a probability).
    """
    z = _logits(z)
    p, q = sigmoid(z), sigmoid(-z)
    log_p, log_q = log_mean_probabilities(z)
    p_bar, p_fail = np.exp(log_p), np.exp(log_q)
    u_tot = -(p_bar * log_p) - (p_fail * log_q)  # finite logs, so endpoints give 0 * finite
    u_ale = np.mean(p * softplus(-z) + q * softplus(z), axis=1)
    u_epi, corrections = clip_negative_disagreement(u_tot - u_ale)
    sd = p.std(axis=1, ddof=0)
    return {
        "p_bar": p_bar,
        "p_fail": p_fail,
        "u_tot": u_tot,
        "u_ale": u_ale,
        "u_epi": u_epi,
        "sd": sd,
        "max_fail": q.max(axis=1),
        "r1": p_fail + sd,
        "u_epi_negative_corrections": corrections,
    }


# --- scores on labelled rows -----------------------------------------------------------------


def _labels(y) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)
    if y.ndim != 1 or not np.all((y == 0) | (y == 1)):
        raise ValueError("labels must be a 1-D array of 0 and 1")
    if y.size == 0:
        raise ValueError("empty evaluation population")
    return y


def member_nll(z, y) -> np.ndarray:
    """Mean binary cross-entropy of each member's own logits, shape (n_members,)."""
    z, y = _logits(z), _labels(y)
    return np.mean(y[:, None] * softplus(-z) + (1 - y[:, None]) * softplus(z), axis=0)


def ensemble_nll(z, y) -> float:
    """Mean negative log-likelihood of the mean member probability p_bar. This is not the
    mean of the member losses (member_nll), which scores each member separately."""
    z, y = _logits(z), _labels(y)
    log_p, log_q = log_mean_probabilities(z)
    return float(-np.mean(y * log_p + (1 - y) * log_q))


def constant_nll(prevalence: float, y) -> float:
    """NLL of predicting success with one fixed probability for every row."""
    y = _labels(y)
    if not 0 < prevalence < 1:
        return math.inf if np.any(y != prevalence) else 0.0
    return float(-np.mean(y * math.log(prevalence) + (1 - y) * math.log1p(-prevalence)))


def brier(p, y) -> float:
    return float(np.mean((np.asarray(p, dtype=np.float64) - _labels(y)) ** 2))


def failure_auroc(p_fail, y) -> float | None:
    """AUROC with failure (y = 0) positive and P_fail as the score; ties count one half.
    None when either class is absent (undefined)."""
    y = _labels(y)
    s = np.asarray(p_fail, dtype=np.float64)
    pos, neg = s[y == 0], s[y == 1]
    if pos.size == 0 or neg.size == 0:
        return None
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    values = np.concatenate([pos, neg])[order]
    ranks = np.empty(len(values))
    i = 0
    while i < len(values):  # midranks for ties
        j = i
        while j + 1 < len(values) and values[j + 1] == values[i]:
            j += 1
        ranks[i : j + 1] = (i + j) / 2 + 1
        i = j + 1
    rank_of = np.empty(len(values))
    rank_of[order] = ranks
    u = rank_of[: pos.size].sum() - pos.size * (pos.size + 1) / 2
    return float(u / (pos.size * neg.size))


def failure_average_precision(p_fail, y) -> float | None:
    """Average precision (the chosen AUPRC convention): failures positive, rows ranked by
    P_fail descending with tied scores entering together; AP = sum over distinct thresholds
    of (recall step) x precision. None without failures (undefined)."""
    y = _labels(y)
    s = np.asarray(p_fail, dtype=np.float64)
    positive = y == 0
    if not positive.any():
        return None
    order = np.argsort(-s, kind="mergesort")
    s, positive = s[order], positive[order]
    last = np.r_[np.flatnonzero(s[1:] != s[:-1]), len(s) - 1]  # end of each tie group
    tp = np.cumsum(positive)[last]
    precision = tp / (last + 1)
    recall = tp / positive.sum()
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))
