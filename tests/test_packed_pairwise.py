import jax
import jax.numpy as jnp
import numpy as np
import pytest

from thrml import Block, PackedIsingBackend, SamplingSchedule, SpinNode, sample_states
from thrml.models import IsingEBM, IsingSamplingProgram


@pytest.fixture
def two_spins():
    left, right = SpinNode(), SpinNode()
    model = IsingEBM(
        [left, right],
        [(left, right)],
        jnp.array([0.4, 0.0]),
        jnp.array([-0.6]),
        jnp.array(1.0),
    )
    program = IsingSamplingProgram(model, [Block([left]), Block([right])], [])
    return program, [jnp.array([False]), jnp.array([False])], [Block([left, right])]


def test_two_spin_moments(two_spins):
    program, init, readout = two_spins

    def draw(key):
        return sample_states(
            key,
            program,
            SamplingSchedule(32, 1, 1),
            init,
            [],
            readout,
            backend=PackedIsingBackend(),
        )[0]

    keys = jax.random.split(
        jax.random.key(123), 4097
    )  # Includes a partially filled word.
    left, right = (
        2 * np.asarray(jax.jit(jax.vmap(draw))(keys)[:, 0], dtype=float) - 1
    ).T
    # P(s, t) ∝ exp(0.4*s - 0.6*s*t): s and s*t are independent.
    m, corr = np.tanh([0.4, -0.6])
    np.testing.assert_allclose(
        [left.mean(), right.mean(), (left * right).mean()],
        [m, m * corr, corr],
        atol=0.06,
    )


def test_packed_backend_rejects_multiple_records(two_spins):
    program, init, readout = two_spins
    with pytest.raises(ValueError, match="single record"):
        sample_states(
            jax.random.key(0),
            program,
            SamplingSchedule(2, 2, 1),
            init,
            [],
            readout,
            backend=PackedIsingBackend(),
        )
