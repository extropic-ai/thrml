"""Pack the chain axis, not the node axis, for batched pairwise Ising sweeps."""

from typing import TypeAlias

import jax
import jax.numpy as jnp
from jax.custom_batching import custom_vmap
from jaxtyping import Array, Bool, Float32, Key, PyTree, UInt32

from thrml.block_sampling import (
    BlockSamplingProgram,
    SamplingSchedule,
    _State,
    _validate_sampling_state,
)
from thrml.models.discrete_ebm import DiscreteEBMInteraction
from thrml.models.ising import IsingSamplingProgram
from thrml.observers import AbstractObserver, ObserveCarry
from thrml.pgm import SpinNode

from .jax import JaxBackend

_LANES = 8
_NeighborColumn: TypeAlias = tuple[Array, Float32[Array, "sites 1"]]
_Tables: TypeAlias = list[tuple[Float32[Array, "sites 1"], list[_NeighborColumn]]]
_Words: TypeAlias = UInt32[Array, "sites groups"]


def _neighbor_tables(compiled: BlockSamplingProgram) -> _Tables:
    """
    Return a list with one entry per free block:

        node_biases, neighbors = tables[c]     # block c, with N spins
        indices, weights = neighbors[d]        # neighbor slot d, across all N spins

    node_biases[i, 0] is the bias of spin i. neighbors is a list of length D,
    the maximum degree in this block. Each (indices, weights) tuple contains
    arrays of shape (N,) and (N, 1): indices[i] is a zero-based position
    within the opposite block (not the full node list), and weights[i, 0]
    is the coupling between spin i and the neighbor at that position.

    For nodes [A, B, C] with biases [1, 2, 3], edges [(A, B), (C, B)] with
    weights [4, 5], blocks [A, C] and [B], the return value is:

        [
            ([[1], [3]], [([0, 0], [[4], [5]])]),  # [A, C]: one neighbor each, both [B][0]
            ([[2]], [([0], [[4]]), ([1], [[5]])]),  # [B]: two neighbors, [A, C][0] and [A, C][1]
        ]
    """
    blocks = compiled.gibbs_spec.free_blocks
    tables: _Tables = []
    for c, block in enumerate(blocks):
        # Global indices enumerate block 0 first, then block 1.
        neighbor_block_start = len(blocks[0]) if c == 0 else 0
        node_biases = jnp.zeros(len(block), dtype=jnp.float32)
        neighbors: list[_NeighborColumn] = []
        for term, active, neighbor_indices in zip(
            compiled.per_block_interactions[c],
            compiled.per_block_interaction_active[c],
            compiled.per_block_interaction_global_slices[c],
        ):
            if (
                not isinstance(term, DiscreteEBMInteraction)
                or term.weights.dtype != jnp.float32
            ):
                raise ValueError(
                    "PackedIsingBackend requires float32 Ising interactions."
                )
            weights = jnp.where(active, term.weights, 0.0)
            if not neighbor_indices:
                node_biases = node_biases + weights.sum(axis=-1)
                continue
            if weights.shape[1] > 32:
                raise ValueError(
                    "PackedIsingBackend supports at most 32 pairwise neighbors per site."
                )
            (global_indices,) = neighbor_indices
            local = jnp.asarray(
                jnp.where(active, global_indices - neighbor_block_start, 0)
            )
            neighbors.extend(
                (local[:, d], weights[:, d, None]) for d in range(weights.shape[1])
            )
        tables.append((node_biases[:, None], neighbors))
    return tables


def _packed_sweeps(
    sweep_keys: Key[Array, "chains sweeps"],
    states: list[Bool[Array, "chains sites"]],
    tables: _Tables,
) -> list[Bool[Array, "chains sites"]]:
    """Run two-block Gibbs sweeps for chains that share the neighbor tables.

    ``states[c][k, i]`` is chain k's initial spin at site i of block c.
    Pack it into bit ``k % 8`` of ``words[c][i, k // 8]`` before the scan.
    The scan runs over the sweep axis. At iteration t, its input is
    ``sweep_keys[:, t]`` (one key per chain) and its carry is the packed spins.
    One iteration updates block 0 from block 1, then block 1 from the new block 0.
    """
    batch = len(sweep_keys)
    groups = (batch + _LANES - 1) // _LANES
    bits = jnp.arange(_LANES, dtype=jnp.uint32)
    padding = ((0, groups * _LANES - batch), (0, 0))

    def pack(x: Bool[Array, "chains sites"]) -> _Words:
        """Pack different chains' bits at the same site into one word per group.

        Imagine a three-bit word. At one site, chains 0, 1, 2 hold [0, 1, 1]:

            chain 0: 0 << 0 = 0b000
            chain 1: 1 << 1 = 0b010
            chain 2: 1 << 2 = 0b100
                         sum: 0b110

        Chain 0 occupies the rightmost bit. We sum along the lane axis, no two lanes
        set the same bit, so there is no carry and addition gives the same word as bitwise OR.
        """
        padded = jnp.pad(x, padding)
        lanes = padded.reshape(groups, _LANES, x.shape[-1]).astype(jnp.uint32)
        return (lanes << bits[:, None]).sum(axis=1, dtype=jnp.uint32).T

    def uniform_draws(key: Array, n: int) -> Array:
        draw_key, _ = jax.random.split(key)
        return jax.random.uniform(draw_key, (n,), dtype=jnp.float32)

    def sweep(words: list[_Words], keys_t: Array) -> tuple[list[_Words], None]:
        """Update both blocks, building each site's new word one lane at a time.

        Take the neighbor word 0b110 from the pack example. Suppose the site
        we're updating has bias 0 and just this neighbor, with weight +1.
        Start its output word at 0b000. For example, with the uniforms below:

            lane   neighbor & mask   field   uniform < p_plus   output so far
              0    0b110 & 0b001=0     -1      0.05 < 0.12 yes      0b001
              1    0b110 & 0b010=2     +1      0.95 < 0.88 no       0b001
              2    0b110 & 0b100=4     +1      0.40 < 0.88 yes      0b101
        """
        words = words.copy()
        block_keys = jax.vmap(jax.random.split)(keys_t)
        for c, (node_biases, columns) in enumerate(tables):
            n = node_biases.shape[0]
            uniforms = jax.vmap(uniform_draws, in_axes=(0, None))(block_keys[:, c], n)
            uniforms = jnp.pad(uniforms, padding).reshape(groups, _LANES, n)
            neighbors = [(words[1 - c][idx], weight) for idx, weight in columns]
            next_words = jnp.zeros((n, groups), jnp.uint32)
            for lane in range(min(batch, _LANES)):
                lane_mask = 1 << lane
                field = node_biases
                for word, weight in neighbors:
                    spin_is_plus = (word & lane_mask) != 0
                    field = field + jnp.where(spin_is_plus, weight, -weight)
                p_plus = jax.nn.sigmoid(2 * field)
                draw = uniforms[:, lane, :].T < p_plus
                next_words = next_words | (draw.astype(jnp.uint32) << lane)
            words[c] = next_words
        return words, None

    words, _ = jax.lax.scan(
        sweep, [pack(s) for s in states], jnp.swapaxes(sweep_keys, 0, 1)
    )
    return [
        ((w[..., None] >> bits) & 1).reshape(len(w), -1)[:, :batch].T.astype(bool)
        for w in words
    ]


@custom_vmap
def _run_chain(
    sweep_keys: Array,
    states: list[Array],
    tables: _Tables,
) -> list[Array]:
    out = _packed_sweeps(sweep_keys[None], [s[None] for s in states], tables)
    return [s[0] for s in out]


@_run_chain.def_vmap
def _batch_chains(
    size: int,
    mapped: list[PyTree[bool]],
    keys: Array,
    states: list[Array],
    tables: _Tables,
) -> tuple[list[Bool[Array, "chains sites"]], list[bool]]:
    key_axis, state_axes, table_axes = mapped
    if any(jax.tree.leaves(table_axes)):
        raise ValueError(
            "Packed chains must share one model; map over chain keys and states, not parameters."
        )

    def expand(x: Array, batched: bool) -> Array:
        return x if batched else jnp.broadcast_to(x, (size, *x.shape))

    out = _packed_sweeps(
        expand(keys, key_axis), jax.tree.map(expand, states, state_axes), tables
    )
    return out, [True] * len(out)


class PackedIsingBackend(JaxBackend):
    """
    JAX backend for batched chains sharing a two-color Ising model with float32 params.

    We pack across chains: for each neighbor, we load one uint32 for eight chains.
    Its low eight bits hold that neighbor's spin in each chain, one bit per chain.
    There is no separate step to distribute the bits: chain k tests bit k directly.
    If it is set, the chain adds the shared float32 coupling to its own field;
    otherwise it subtracts it. Each chain draws its next spin with its own key.
    Here “one load” means one indexed lookup of the packed spins.
    """

    def run(
        self,
        key: Key[Array, ""],
        program: BlockSamplingProgram | IsingSamplingProgram,
        schedule: SamplingSchedule,
        init_state_free: list[_State] | None,
        state_clamp: list[_State],
        observation_carry_init: ObserveCarry,
        f_observe: AbstractObserver,
    ) -> tuple[ObserveCarry, PyTree]:
        if not isinstance(program, IsingSamplingProgram):
            raise TypeError(
                "PackedIsingBackend requires a logical IsingSamplingProgram."
            )
        if schedule.n_samples != 1:
            raise ValueError(
                "PackedIsingBackend supports a single record after warmup."
            )
        if init_state_free is None:
            raise ValueError("PackedIsingBackend requires explicit initial states.")

        spec = program.gibbs_spec
        if spec.clamped_blocks or spec.sampling_order != [[0], [1]]:
            raise ValueError(
                "PackedIsingBackend requires two sequential free blocks and no clamps."
            )

        left, right = spec.free_blocks
        if left.node_type != right.node_type or not issubclass(
            left.node_type, SpinNode
        ):
            raise TypeError("Both packed blocks must use the same SpinNode type.")

        _validate_sampling_state(program, init_state_free, state_clamp)
        compiled = self.compile(program)
        _, warmup_key = jax.random.split(key)
        sweep_keys = jax.random.split(warmup_key, schedule.n_warmup)
        states = _run_chain(sweep_keys, init_state_free, _neighbor_tables(compiled))
        carry, record = f_observe(
            compiled, states, state_clamp, observation_carry_init, jnp.array(0)
        )
        return carry, jax.tree.map(lambda x: x[None], record)
