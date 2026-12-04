"""The optimisation loop shared by the flat (M2.4.1) and relational (M3.3) members.

Architecture-agnostic: the caller supplies the model, a minibatch loss over training-row
indices and a full validation loss. The loop is the one flat.train_member always ran
(BCE-style mean loss per minibatch, Adam, every training row once per epoch in a fresh
permutation from an explicit order generator with the partial last batch, validation after
every epoch without gradients, strict-improvement early stopping with the earliest exact
tie kept, best state restored). Two options exist only for the relational trainer and are
off by default, so the flat member is unchanged bit for bit: a non-finite training-loss
check and a wall-clock deadline enforced at batch boundaries.
"""

from __future__ import annotations

import copy
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from robot_uncertainty.ensemble.flat import ADAM_BETAS, ADAM_EPS, EarlyStopping, epoch_batches

STOP_TIME_LIMIT = "time_limit"  # a deadline interrupted the fit: never a converged member


class NonFiniteLoss(ValueError):
    """A training minibatch loss was not finite (the fit fails; nothing is retried)."""


@dataclass
class FitResult:
    state_dict: dict
    best_epoch: int
    epochs_run: int  # completed epochs (each with a validation loss)
    stop_reason: str  # "patience", "max_epochs" or STOP_TIME_LIMIT
    best_validation_loss: float
    train_loss: list = field(default_factory=list)  # example-weighted mean per epoch
    validation_loss: list = field(default_factory=list)
    train_seconds: list = field(default_factory=list)  # per completed epoch
    validation_seconds: list = field(default_factory=list)
    interrupted_batches: int = 0  # minibatches of an epoch cut short by the deadline

    @property
    def interrupted(self) -> bool:
        return self.stop_reason == STOP_TIME_LIMIT


def fit_model(
    model,
    *,
    n_train: int,
    batch_loss: Callable,
    validation_loss: Callable,
    order_seed: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    patience: int,
    max_epochs: int,
    check_finite_training: bool = False,
    deadline: float | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> FitResult:
    """Fit model in place and return the restored best state with its history.

    batch_loss(indices) returns the mean training loss tensor of those training rows;
    validation_loss() returns the full validation loss as a float (called under no_grad).
    A deadline (in clock() units) is checked before every minibatch; reaching it stops the
    fit with STOP_TIME_LIMIT, keeping only completed epochs (the best of them, or the
    initial weights if none completed)."""
    import torch

    if n_train <= 0:
        raise ValueError("empty training population")
    optimiser = torch.optim.Adam(
        model.parameters(), lr=lr, betas=ADAM_BETAS, eps=ADAM_EPS, weight_decay=weight_decay
    )
    order = torch.Generator(device="cpu").manual_seed(order_seed)
    stopping = EarlyStopping(patience=patience, max_epochs=max_epochs)
    best_state = copy.deepcopy(model.state_dict())
    fit = FitResult({}, 0, 0, "", math.inf)
    epochs = 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        total, started, done = 0.0, clock(), 0
        for batch in epoch_batches(n_train, batch_size, order):
            if deadline is not None and clock() >= deadline:
                stopping.stop_reason = STOP_TIME_LIMIT
                fit.interrupted_batches = done
                break
            optimiser.zero_grad()
            loss = batch_loss(batch)
            if check_finite_training and not torch.isfinite(loss):
                raise NonFiniteLoss(f"non-finite training loss at epoch {epoch}")
            loss.backward()
            optimiser.step()
            total += loss.item() * len(batch)
            done += 1
        if stopping.stop_reason == STOP_TIME_LIMIT:
            break
        trained = clock()
        model.eval()
        with torch.no_grad():
            val = validation_loss()
        fit.train_seconds.append(trained - started)
        fit.validation_seconds.append(clock() - trained)
        fit.train_loss.append(total / n_train)
        fit.validation_loss.append(val)
        epochs = epoch
        if stopping.update(epoch, val):
            best_state = copy.deepcopy(model.state_dict())
        if stopping.stop_reason:
            break
    model.load_state_dict(best_state)
    fit.state_dict = {k: v.detach().clone() for k, v in model.state_dict().items()}
    fit.best_epoch, fit.epochs_run = stopping.best_epoch, epochs
    fit.stop_reason, fit.best_validation_loss = stopping.stop_reason, stopping.best
    return fit
