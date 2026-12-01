"""M2.4.1 flattened-MLP ensemble: preprocessing, members, seeds, stopping and inference.

Inputs are flat42 v1 rows only (spec 5.2). PyTorch is imported lazily, so preprocessing,
seeds and the stopping rule work without it, and importing this module changes no
process-wide setting; configure_runtime() does that for the scientific entry points.
"""

from __future__ import annotations

import copy
import hashlib
import math
from dataclasses import dataclass, field

import numpy as np

from robot_uncertainty.dataset.config import FLAT42_VERSION
from robot_uncertainty.dataset.observations import FLAT42_NAMES

N_FEATURES = len(FLAT42_NAMES)
N_MEMBERS = 5
ARCH_FLAT = 0  # architecture code in the seed key; 0 is reserved for the flat model
# Master entropy: the first 16 SHA-256 bytes of this ASCII string, big-endian.
ENTROPY_LABEL = b"robot_uncertainty/M2 ensemble/v1"
ENSEMBLE_ENTROPY = int.from_bytes(hashlib.sha256(ENTROPY_LABEL).digest()[:16], "big")
MASK_RELATIVE = 1e-12  # spec 5.3
UNSUPPORTED_RELATIVE = 1e-12  # raw |x - mu| > 1e-12 * max(1, |mu|) on a masked column
ADAM_BETAS = (0.9, 0.999)
ADAM_EPS = 1e-8


# --- standardisation (spec 5.3) --------------------------------------------------------------


@dataclass(frozen=True)
class Standardiser:
    """Training-only column scaling of the 42 flat42 coordinates. Masked (constant)
    columns get scale one and an exact zero; all 42 columns stay in the input."""

    mean: np.ndarray
    std: np.ndarray  # raw population SD (ddof=0)
    scale: np.ndarray  # effective: std, or 1 where masked
    mask: np.ndarray
    masked_training_values: dict  # column name -> sorted distinct training values
    names: tuple = FLAT42_NAMES
    version: int = FLAT42_VERSION

    @classmethod
    def fit(cls, x_train) -> Standardiser:
        x = np.asarray(x_train, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != N_FEATURES or len(x) == 0:
            raise ValueError(f"training inputs must be (n > 0, {N_FEATURES}), not {x.shape}")
        if not np.all(np.isfinite(x)):
            raise ValueError("training inputs must be finite")
        mean, std = x.mean(axis=0), x.std(axis=0, ddof=0)
        mask = ~(std > MASK_RELATIVE * np.maximum(1.0, np.abs(mean)))
        values = {FLAT42_NAMES[j]: sorted(set(x[:, j].tolist())) for j in np.flatnonzero(mask)}
        return cls(mean, std, np.where(mask, 1.0, std), mask, values)

    def transform(self, x) -> np.ndarray:
        z = (np.asarray(x, dtype=np.float64) - self.mean) / self.scale
        z[:, self.mask] = 0.0
        return z

    def unsupported(self, x) -> np.ndarray:
        """(n, 42) True where a masked column's raw value departs from training."""
        tolerance = UNSUPPORTED_RELATIVE * np.maximum(1.0, np.abs(self.mean))
        return (np.abs(np.asarray(x, dtype=np.float64) - self.mean) > tolerance) & self.mask

    def to_arrays(self) -> dict[str, np.ndarray]:
        masked = [n for n, m in zip(self.names, self.mask, strict=True) if m]
        width = max((len(self.masked_training_values[n]) for n in masked), default=0)
        values = np.full((len(masked), width), np.nan)
        for i, n in enumerate(masked):
            values[i, : len(self.masked_training_values[n])] = self.masked_training_values[n]
        return {
            "mean": self.mean.astype("<f8"),
            "std": self.std.astype("<f8"),
            "scale": self.scale.astype("<f8"),
            "mask": self.mask.astype(bool),
            "names": np.array(self.names, dtype="<U32"),
            "version": np.array(self.version, dtype="<i8"),
            "masked_names": np.array(masked, dtype="<U32").reshape(len(masked)),
            "masked_training_values": values,  # NaN-padded rows, one per masked column
        }

    @classmethod
    def from_arrays(cls, a: dict) -> Standardiser:
        names = tuple(str(n) for n in a["names"])
        if names != FLAT42_NAMES or int(a["version"]) != FLAT42_VERSION:
            raise ValueError("preprocessing is for another projection or feature order")
        values = {
            str(n): [float(v) for v in row if not np.isnan(v)]
            for n, row in zip(a["masked_names"], a["masked_training_values"], strict=True)
        }
        return cls(
            np.array(a["mean"], np.float64),
            np.array(a["std"], np.float64),
            np.array(a["scale"], np.float64),
            np.array(a["mask"], bool),
            values,
        )


# --- seeds -----------------------------------------------------------------------------------


def member_seeds(repetition: int, member: int, architecture: int = ARCH_FLAT) -> dict:
    """SeedSequence(ENSEMBLE_ENTROPY, spawn_key=(architecture, repetition, member)), spawned
    into two children in fixed order: child 0 seeds initialisation, child 1 the minibatch
    order. Each seed is the child's first uint64 state word."""
    root = np.random.SeedSequence(ENSEMBLE_ENTROPY, spawn_key=(architecture, repetition, member))
    init, order = root.spawn(2)
    return {
        "spawn_key": [architecture, repetition, member],
        "init_seed": int(init.generate_state(1, np.uint64)[0]),
        "order_seed": int(order.generate_state(1, np.uint64)[0]),
    }


# --- early stopping --------------------------------------------------------------------------


@dataclass
class EarlyStopping:
    """Strict decrease (min_delta 0) keeps the earliest of exactly tied best epochs; stop
    after `patience` consecutive non-improving epochs or at `max_epochs`."""

    patience: int = 25
    max_epochs: int = 300
    best: float = math.inf
    best_epoch: int = 0
    bad: int = 0
    stop_reason: str | None = None

    def update(self, epoch: int, loss: float) -> bool:
        """Record one completed epoch's validation loss; True when it is the new best."""
        if not math.isfinite(loss):
            raise ValueError(f"non-finite validation loss at epoch {epoch}")
        improved = loss < self.best
        if improved:
            self.best, self.best_epoch, self.bad = loss, epoch, 0
        else:
            self.bad += 1
        if self.bad >= self.patience:
            self.stop_reason = "patience"
        elif epoch >= self.max_epochs:
            self.stop_reason = "max_epochs"
        return improved


# --- the model (PyTorch, imported lazily) ----------------------------------------------------


def _torch():
    import torch

    return torch


def configure_runtime() -> dict:
    """Deterministic single-thread CPU execution. Process-wide, so only the scientific
    entry points call it; returns the settings for the run record."""
    torch = _torch()
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:  # can only be set before inter-op work has started
        pass
    return {
        "device": "cpu",
        "dtype": "float64",
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "num_threads": torch.get_num_threads(),
        "num_interop_threads": torch.get_num_interop_threads(),
        "torch": str(torch.__version__),
    }


def make_member(init_seed: int, width: int = 64):
    """Linear(42, w), ReLU, Linear(w, w), ReLU, Linear(w, 1), float64 on CPU. Parameters
    are drawn from an explicit generator in PyTorch's default Linear scheme (weights
    kaiming_uniform with a = sqrt(5), biases U(-1/sqrt(fan_in), 1/sqrt(fan_in))), layer by
    layer, weight before bias, so no global RNG state is read or consumed."""
    torch = _torch()
    nn = torch.nn
    model = nn.Sequential(
        nn.Linear(N_FEATURES, width, dtype=torch.float64),
        nn.ReLU(),
        nn.Linear(width, width, dtype=torch.float64),
        nn.ReLU(),
        nn.Linear(width, 1, dtype=torch.float64),
    )
    generator = torch.Generator(device="cpu").manual_seed(init_seed)
    with torch.no_grad():
        for layer in model:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_uniform_(layer.weight, a=math.sqrt(5), generator=generator)
                bound = 1 / math.sqrt(layer.in_features)
                nn.init.uniform_(layer.bias, -bound, bound, generator=generator)
    return model


def logits(model, x):
    """One raw success logit per row, shape (n,), for x of shape (n, 42); a single-row
    batch gives shape (1,)."""
    return model(x)[:, 0]


def epoch_batches(n: int, batch_size: int, generator) -> list:
    """One epoch's minibatches: a fresh permutation of all n rows from the explicit order
    generator, split in order, the partial last batch included."""
    return list(_torch().randperm(n, generator=generator).split(batch_size))


def parameter_count(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@dataclass
class MemberFit:
    state_dict: dict
    best_epoch: int
    epochs_run: int
    stop_reason: str
    best_validation_loss: float
    train_loss: list = field(default_factory=list)  # example-weighted mean per epoch
    validation_loss: list = field(default_factory=list)
    seeds: dict = field(default_factory=dict)


def train_member(
    x_train,
    y_train,
    x_val,
    y_val,
    seeds: dict,
    *,
    width: int = 64,
    weight_decay: float = 0.0,
    batch_size: int = 128,
    lr: float = 1e-3,
    patience: int = 25,
    max_epochs: int = 300,
) -> MemberFit:
    """Fit one member from scratch: BCEWithLogits on y, Adam, every training example once per
    epoch in a fresh permutation (the partial last batch included), validation BCE after each
    epoch without gradients, and the best epoch's weights restored."""
    torch = _torch()
    x = torch.as_tensor(np.asarray(x_train, np.float64))
    y = torch.as_tensor(np.asarray(y_train, np.float64))
    xv = torch.as_tensor(np.asarray(x_val, np.float64))
    yv = torch.as_tensor(np.asarray(y_val, np.float64))
    if len(x) == 0 or len(xv) == 0:
        raise ValueError("empty training or validation population")
    model = make_member(seeds["init_seed"], width)
    optimiser = torch.optim.Adam(
        model.parameters(), lr=lr, betas=ADAM_BETAS, eps=ADAM_EPS, weight_decay=weight_decay
    )
    loss_fn = torch.nn.BCEWithLogitsLoss()
    order = torch.Generator(device="cpu").manual_seed(seeds["order_seed"])
    stopping = EarlyStopping(patience=patience, max_epochs=max_epochs)
    best_state = copy.deepcopy(model.state_dict())
    fit = MemberFit({}, 0, 0, "", math.inf, seeds=dict(seeds))
    for epoch in range(1, max_epochs + 1):
        model.train()
        total = 0.0
        for batch in epoch_batches(len(x), batch_size, order):
            optimiser.zero_grad()
            loss = loss_fn(logits(model, x[batch]), y[batch])
            loss.backward()
            optimiser.step()
            total += loss.item() * len(batch)
        model.eval()
        with torch.no_grad():
            val = loss_fn(logits(model, xv), yv).item()
        fit.train_loss.append(total / len(x))
        fit.validation_loss.append(val)
        if stopping.update(epoch, val):
            best_state = copy.deepcopy(model.state_dict())
        if stopping.stop_reason:
            break
    model.load_state_dict(best_state)
    fit.state_dict = {k: v.detach().clone() for k, v in model.state_dict().items()}
    fit.best_epoch, fit.epochs_run = stopping.best_epoch, epoch
    fit.stop_reason, fit.best_validation_loss = stopping.stop_reason, stopping.best
    return fit


def load_member(state_dict: dict, width: int = 64):
    """A member rebuilt from a saved state_dict, frozen for inference."""
    model = make_member(0, width)
    model.load_state_dict(state_dict)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def ensemble_logits(models, x_standardised) -> np.ndarray:
    """Raw member logits, shape (n_examples, n_members), columns in member order."""
    torch = _torch()
    x = torch.as_tensor(np.asarray(x_standardised, np.float64))
    with torch.no_grad():
        return np.stack([logits(m, x).numpy() for m in models], axis=1).astype(np.float64)
