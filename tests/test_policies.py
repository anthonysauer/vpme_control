"""The networks on their own, without the solver: zero start, symmetry, and which modes they act on."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import vpme

N = 64
X = 2 * jnp.pi * jnp.arange(N) / N
FIELD = jnp.sin(X) + 0.5 * jnp.cos(3 * X + 1.0) + 0.2 * jnp.sin(5 * X)
NETWORKS = (vpme.FourierNeuralOperator(width=4, layers=2, modes=6), vpme.FourierMLP(modes=6, hidden=(8, 8)))


def perturbed(weights):
    """Untrained weights give zero output (their last map is zero); shift them so that there is something to test."""
    shift = lambda w: w + 0.1 * jnp.cos(jnp.arange(w.size, dtype=float)).reshape(w.shape)
    return jax.tree_util.tree_map(shift, weights)


@pytest.mark.parametrize("network", NETWORKS)
def test_an_untrained_network_gives_zero_output(network):
    weights = network.init(jax.random.key(0))
    np.testing.assert_array_equal(network(weights, FIELD), 0)
    assert float(jnp.abs(network(perturbed(weights), FIELD)).max()) > 1e-3


def test_fourier_neural_operator_commutes_with_shifts():
    network = NETWORKS[0]
    weights = perturbed(network.init(jax.random.key(0)))
    np.testing.assert_allclose(network(weights, jnp.roll(FIELD, 5)), jnp.roll(network(weights, FIELD), 5), atol=1e-13)


def test_fourier_neural_operator_without_activation_is_one_gain_per_mode():
    network = vpme.FourierNeuralOperator(width=4, layers=2, modes=6, activation=lambda v: v)
    weights = perturbed(network.init(jax.random.key(0)))
    response = np.abs(np.fft.rfft(np.asarray(network(weights, jnp.cos(3 * X)))))
    assert response[3] > 1e-3 and np.delete(response, 3).max() < 1e-12 * response[3]
    grid_independent = network(weights, jnp.cos(3 * X[::2]))  # the same weights on a grid of half the size
    np.testing.assert_allclose(grid_independent, network(weights, jnp.cos(3 * X))[::2], atol=1e-13)


def test_fourier_mlp_output_is_limited_to_its_modes():
    network = NETWORKS[1]
    spectrum = np.abs(np.fft.rfft(np.asarray(network(perturbed(network.init(jax.random.key(0))), FIELD))))
    assert spectrum[1:7].max() > 1e-3 and spectrum[0] < 1e-12 and spectrum[7:].max() < 1e-12
