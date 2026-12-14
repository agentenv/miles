"""Deterministic, shard-independent initialization of the PRM-V6 parameters.

Every PRM-V6 parameter is drawn from its own CPU ``np.random.Generator(PCG64)`` seeded with 128-bit blake2b entropy
keyed by the parameter's place in the *global* model: ``(base_seed, layer, "reader")`` for a layer's dense reader and
``(base_seed, layer, bank, slot)`` for one row of a sparse table. Using 128-bit ``PCG64`` avoids the 32-bit seed
truncation of ATen's CPU ``mt19937`` ``torch.Generator``, eliminating birthday-paradox duplicate rows across 154M slots.
Consequences:

- the global default RNG is never consumed, so building a PRM-V6 module does not move the initialization of any
  other module, and every TP / DP / EP rank draws the same values for the same parameter;
- a sparse table row is the same bits under any slot stripe width or bank placement, and no two rows (of any bank,
  layer or stripe) share a stream;
- values are drawn on the CPU and copied, so they do not depend on the device the parameter lives on.
"""

import hashlib
import math

import numpy as np
import torch

# The base seed when the caller has no run seed; ``get_kimi_k3_spec`` sets the run's ``--seed`` on the config.
DEFAULT_PRM_INIT_SEED = 1234
# Key of a sparse table that every mounted layer shares (not owned by one layer).
SHARED_TABLE_LAYER = "shared"
# Local rows drawn on the CPU before one copy to the parameter: bounds the host buffer.
_ROWS_PER_COPY = 4096


def prm_init_seed(*key: object) -> int:
    """A 128-bit seed that depends only on ``key`` (stable across processes, unlike ``hash()``)."""
    digest = hashlib.blake2b("|".join(["prm_v6", *map(str, key)]).encode(), digest_size=16).digest()
    return int.from_bytes(digest, "little")


def prm_init_generator(*key: object) -> np.random.Generator:
    """A 128-bit PCG64 CPU generator seeded from ``key``."""
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(prm_init_seed(*key))))


def _generator_from_seed(seed: int) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed)))


@torch.no_grad()
def fill_normal_(param: torch.Tensor, std: float, generator: np.random.Generator) -> None:
    """``param ~ Normal(0, std)`` drawn from ``generator`` on the CPU."""
    values = generator.standard_normal(size=tuple(param.shape), dtype=np.float32)
    values *= float(std)
    param.copy_(torch.from_numpy(values))


@torch.no_grad()
def fill_xavier_uniform_(param: torch.Tensor, generator: np.random.Generator) -> None:
    """``nn.init.xavier_uniform_`` of a 2D ``[fan_out, fan_in]`` weight, drawn from ``generator`` on the CPU."""
    fan_out, fan_in = param.shape
    bound = math.sqrt(6.0 / (fan_in + fan_out))
    values = generator.uniform(-bound, bound, size=tuple(param.shape)).astype(np.float32, copy=False)
    param.copy_(torch.from_numpy(values))


@torch.no_grad()
def fill_bank_slot_rows_(
    param: torch.Tensor,
    *,
    std: float,
    base_seed: int,
    layer: object,
    bank_id: int,
    stripe_rank: int,
    stripe_width: int,
) -> None:
    """Fill ``param`` ``[num_local_slots, H]``, this rank's slot stripe of global bank ``bank_id``.

    Local row ``r`` is global slot ``stripe_rank + r * stripe_width``; its values come from the 128-bit PCG64
    generator of ``(base_seed, layer, bank_id, global_slot)``. Only this rank's rows are drawn, at most
    ``_ROWS_PER_COPY`` at a time, so neither the host buffer nor the work grows with the stripe width.
    """
    num_rows, hidden_size = param.shape
    scale = np.float32(std)
    for first in range(0, num_rows, _ROWS_PER_COPY):
        rows = min(_ROWS_PER_COPY, num_rows - first)
        values = np.empty((rows, hidden_size), dtype=np.float32)
        for offset in range(rows):
            global_slot = stripe_rank + (first + offset) * stripe_width
            rng = prm_init_generator(base_seed, layer, "bank", bank_id, "slot", global_slot)
            rng.standard_normal(size=hidden_size, dtype=np.float32, out=values[offset])
        values *= scale
        param[first : first + rows].copy_(torch.from_numpy(values))
