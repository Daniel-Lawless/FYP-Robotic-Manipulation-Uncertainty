"""M3.3 relational ensemble members: configuration, seeds, network and inference.

One member (notes/M3_3_specification.md section 4):

    h_i = g([c, r_i]),   s = sum_i m_i h_i,   v = W s + b,
    z = LayerNorm(v) if enabled else v,   logit = rho([c, z, n~ if enabled]).

g and rho are ReLU MLPs whose width and depth (hidden layers) are set independently; the
encoder output is linear. Padded relation rows are zeroed before the encoder and its
outputs are masked again (MLP biases would otherwise contribute on padding), so the sum is
over real distractors only, exactly zero for D = 0, and invariant to their order. No
maximum distractor count is built in. Each member owns all of its parameters.

PyTorch is imported lazily; nothing here changes process-wide state (the command entry
point does, through flat.configure_runtime).
"""

from __future__ import annotations

import functools
import hashlib
import math
from dataclasses import asdict, dataclass, fields

import numpy as np

from robot_uncertainty.dataset.files import dumps, sha256
from robot_uncertainty.ensemble.relational_features import N_CONTEXT, N_RELATION, Standardised

CONFIG_SCHEMA = "m3_relational_config/v1"
ACTIVATIONS = ("relu",)
AGGREGATIONS = ("sum",)


class ConfigError(ValueError):
    """A malformed or unknown configuration (refused before anything is built)."""


@dataclass(frozen=True)
class RelationalConfig:
    """Architecture and optimiser settings of one member; the defaults are the provisional
    configuration (encoder 38-64-64-32, projection 32-32, head 62-64-64-1)."""

    embedding_dim: int = 32
    encoder_width: int = 64
    encoder_depth: int = 2
    head_width: int = 64
    head_depth: int = 2
    layer_norm: bool = False
    layer_norm_eps: float = 1e-5
    include_count: bool = False
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    batch_size: int = 128
    activation: str = "relu"
    aggregation: str = "sum"

    def __post_init__(self):
        for name in ("embedding_dim", "encoder_width", "head_width", "batch_size"):
            v = getattr(self, name)
            if type(v) is not int or v < 1:
                raise ConfigError(f"{name} must be a positive int, not {v!r}")
        for name in ("encoder_depth", "head_depth"):
            v = getattr(self, name)
            if type(v) is not int or v < 1:
                raise ConfigError(f"{name} (hidden layers) must be an int >= 1, not {v!r}")
        for name in ("layer_norm", "include_count"):
            if type(getattr(self, name)) is not bool:
                raise ConfigError(f"{name} must be a bool")
        for name, low in (("learning_rate", 0.0), ("layer_norm_eps", 0.0)):
            v = getattr(self, name)
            if type(v) is not float or not math.isfinite(v) or v <= low:
                raise ConfigError(f"{name} must be a positive finite float, not {v!r}")
        wd = self.weight_decay
        if type(wd) is not float or not math.isfinite(wd) or wd < 0:
            raise ConfigError(f"weight_decay must be a finite float >= 0, not {wd!r}")
        if self.activation not in ACTIVATIONS or self.aggregation not in AGGREGATIONS:
            raise ConfigError(f"activation {ACTIVATIONS} and aggregation {AGGREGATIONS} only")

    @property
    def encoder_input(self) -> int:
        return N_CONTEXT + N_RELATION

    @property
    def head_input(self) -> int:
        return N_CONTEXT + self.embedding_dim + int(self.include_count)

    def as_json(self) -> dict:
        return asdict(self)

    @property
    def config_id(self) -> str:
        """sha256 of the canonical JSON of every field under the config schema."""
        return sha256(dumps({"schema": CONFIG_SCHEMA, **self.as_json()}))

    @classmethod
    def from_json(cls, value) -> RelationalConfig:
        """Strict: a dict holding exactly the known fields (missing fields refused too)."""
        names = {f.name for f in fields(cls)}
        if type(value) is not dict:
            raise ConfigError("a configuration must be a JSON object")
        unknown, missing = set(value) - names, names - set(value)
        if unknown or missing:
            raise ConfigError(
                f"configuration fields: unknown {sorted(unknown)}, missing {sorted(missing)}"
            )
        return cls(**value)


DEFAULT_CONFIG = RelationalConfig()


# --- seeds -----------------------------------------------------------------------------------

# A new namespace, separate from the flat model's (flat.ENTROPY_LABEL): the master entropy is
# the first 16 SHA-256 bytes of this ASCII label, big-endian.
SEED_LABEL = b"robot_uncertainty/M3 relational ensemble/v1"
SEED_ENTROPY = int.from_bytes(hashlib.sha256(SEED_LABEL).digest()[:16], "big")
# Domain codes: the first spawn-key element. Model phases never share a key with each other,
# with manifest sampling or with analysis resampling.
DOMAINS = {
    "search_manifest": 1,
    "acceptance": 2,
    "screening": 3,
    "selection": 4,
    "final": 5,
    "analysis": 6,
}
MODEL_PHASES = ("acceptance", "screening", "selection", "final")


def model_seeds(phase: str, repetition: int, member: int) -> dict:
    """SeedSequence(SEED_ENTROPY, spawn_key=(domain, repetition, member)), spawned into two
    children: child 0 seeds initialisation, child 1 the minibatch order; each seed is the
    child's first uint64 state word. The configuration and training fraction are
    deliberately not in the key (screening configurations share one member schedule,
    selection configurations one repetition/member schedule, and learning-curve fractions
    reuse the final repetitions' seeds); they are recorded in the experiment identity."""
    if phase not in MODEL_PHASES:
        raise ValueError(f"model seed phase must be one of {MODEL_PHASES}, not {phase!r}")
    for v in (repetition, member):
        if type(v) is not int or v < 0:
            raise ValueError("repetition and member must be non-negative ints")
    key = (DOMAINS[phase], repetition, member)
    init, order = np.random.SeedSequence(SEED_ENTROPY, spawn_key=key).spawn(2)
    return {
        "namespace": SEED_LABEL.decode(),
        "phase": phase,
        "spawn_key": list(key),
        "init_seed": int(init.generate_state(1, np.uint64)[0]),
        "order_seed": int(order.generate_state(1, np.uint64)[0]),
    }


def stream(domain: str, *key: int) -> np.random.Generator:
    """A NumPy generator for non-model randomness (manifest sampling, bootstrap)."""
    if domain not in ("search_manifest", "analysis"):
        raise ValueError(f"{domain!r} is not a non-model domain")
    seq = np.random.SeedSequence(SEED_ENTROPY, spawn_key=(DOMAINS[domain], *key))
    return np.random.Generator(np.random.PCG64(seq))


def seed_record() -> dict:
    return {
        "namespace": SEED_LABEL.decode(),
        "entropy": str(SEED_ENTROPY),
        "entropy_derivation": "int.from_bytes(sha256(namespace)[:16], 'big')",
        "domains": dict(DOMAINS),
        "model_key": "SeedSequence(entropy, spawn_key=(domain, repetition, member)).spawn(2): "
        "child 0 initialisation, child 1 minibatch order; seed = first uint64 state word",
        "non_model_key": "PCG64(SeedSequence(entropy, spawn_key=(domain, *key)))",
    }


# --- the network -----------------------------------------------------------------------------


def _torch():
    import torch

    return torch


def _mlp(nn, torch, n_in: int, width: int, depth: int, n_out: int):
    layers, width_in = [], n_in
    for _ in range(depth):
        layers += [nn.Linear(width_in, width, dtype=torch.float64), nn.ReLU()]
        width_in = width
    layers.append(nn.Linear(width_in, n_out, dtype=torch.float64))
    return nn.Sequential(*layers)


@functools.cache
def _member_class():
    torch = _torch()
    nn = torch.nn

    class RelationalMember(nn.Module):
        def __init__(self, config: RelationalConfig):
            super().__init__()
            self.config = config
            e = config.embedding_dim
            self.encoder = _mlp(
                nn, torch, config.encoder_input, config.encoder_width, config.encoder_depth, e
            )
            self.projection = nn.Linear(e, e, dtype=torch.float64)
            self.norm = (
                nn.LayerNorm(e, eps=config.layer_norm_eps, dtype=torch.float64)
                if config.layer_norm
                else None
            )
            self.head = _mlp(nn, torch, config.head_input, config.head_width, config.head_depth, 1)

        def embed(self, context, relations, mask):
            """(B, E): the projected (and normalised) masked relation sum."""
            b, m, _ = relations.shape
            keep = mask[..., None]
            x = torch.cat([context[:, None, :].expand(b, m, context.shape[1]), relations], 2)
            x = torch.where(keep, x, torch.zeros((), dtype=x.dtype))  # (B, M, 38)
            h = torch.where(keep, self.encoder(x), torch.zeros((), dtype=x.dtype))  # (B, M, E)
            v = self.projection(h.sum(dim=1))  # (B, E)
            return self.norm(v) if self.norm is not None else v

        def forward(self, context, relations, mask, count):
            parts = [context, self.embed(context, relations, mask)]
            if self.config.include_count:
                parts.append(count[:, None])
            return self.head(torch.cat(parts, 1))[:, 0]  # (B,) success logits

    return RelationalMember


def make_member(config: RelationalConfig, init_seed: int):
    """A float64 CPU member initialised from an explicit generator: every Linear in module
    registration order (encoder, projection, head) as flat.make_member does (weights
    kaiming_uniform a = sqrt(5), biases U(+-1/sqrt(fan_in)), weight before bias); affine
    LayerNorm weight one, bias zero. Refuses if any parameter was left uninitialised."""
    torch = _torch()
    nn = torch.nn
    model = _member_class()(config)
    generator = torch.Generator(device="cpu").manual_seed(init_seed)
    done = set()
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_uniform_(module.weight, a=math.sqrt(5), generator=generator)
                bound = 1 / math.sqrt(module.in_features)
                nn.init.uniform_(module.bias, -bound, bound, generator=generator)
                done |= {id(module.weight), id(module.bias)}
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
                done |= {id(module.weight), id(module.bias)}
    missing = [n for n, p in model.named_parameters() if id(p) not in done]
    if missing:
        raise RuntimeError(f"parameters not deliberately initialised: {missing}")
    return model


def parameter_count(config: RelationalConfig) -> int:
    """Trainable parameters of one member, from the configuration alone."""

    def mlp(n_in, width, depth, n_out):
        total, w_in = 0, n_in
        for _ in range(depth):
            total += w_in * width + width
            w_in = width
        return total + w_in * n_out + n_out

    e = config.embedding_dim
    return (
        mlp(config.encoder_input, config.encoder_width, config.encoder_depth, e)
        + e * e
        + e
        + (2 * e if config.layer_norm else 0)
        + mlp(config.head_input, config.head_width, config.head_depth, 1)
    )


def state_arrays(model) -> dict[str, np.ndarray]:
    return {k: v.detach().numpy().astype("<f8").copy() for k, v in model.state_dict().items()}


def load_member(config: RelationalConfig, arrays: dict):
    """A member rebuilt from saved parameter arrays, frozen for inference. Refuses a state
    whose names or shapes are not this configuration's."""
    torch = _torch()
    model = make_member(config, 0)
    expected = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    got = {k: tuple(np.shape(v)) for k, v in arrays.items()}
    if expected != got:
        raise ConfigError(f"checkpoint parameters {got} do not match the configuration {expected}")
    model.load_state_dict(
        {k: torch.as_tensor(np.asarray(v, np.float64)) for k, v in arrays.items()}
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


@dataclass
class Tensors:
    """A standardised population as float64/bool tensors, built once and indexed by rows."""

    context: object
    relations: object
    mask: object
    count: object

    @classmethod
    def of(cls, x: Standardised) -> Tensors:
        torch = _torch()
        return cls(
            torch.as_tensor(np.ascontiguousarray(x.context, np.float64)),
            torch.as_tensor(np.ascontiguousarray(x.relations, np.float64)),
            torch.as_tensor(np.ascontiguousarray(x.relation_mask, bool)),
            torch.as_tensor(np.ascontiguousarray(x.count, np.float64)),
        )

    def __len__(self) -> int:
        return len(self.context)

    def rows(self, i):
        return self.context[i], self.relations[i], self.mask[i], self.count[i]


def member_logits(models, x: Standardised | Tensors, chunk_size: int | None = None) -> np.ndarray:
    """Raw member success logits, (B, K) in member order. chunk_size None is one pass; a
    chunk size must be a positive int (rows are computed independently, so chunks agree
    with one pass up to floating-point rounding of the batched products)."""
    if chunk_size is not None and (
        type(chunk_size) not in (int, np.int64) or isinstance(chunk_size, bool) or chunk_size < 1
    ):
        raise ValueError(f"chunk_size must be a positive int or None, not {chunk_size!r}")
    torch = _torch()
    t = x if isinstance(x, Tensors) else Tensors.of(x)
    n = len(t)
    step = n if chunk_size is None else int(chunk_size)
    out = np.empty((n, len(models)), dtype=np.float64)
    with torch.no_grad():
        for lo in range(0, n, max(step, 1)):
            rows = t.rows(slice(lo, lo + step))
            for k, m in enumerate(models):
                out[lo : lo + step, k] = m(*rows).numpy()
    return out
