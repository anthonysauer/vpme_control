"""The objective J and its gradient, for one initial condition and for a batch."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import vpme


@pytest.fixture(scope="module")
def problem(spectral_solver):
    basis = vpme.FourierBasis((1,), spectral_solver.x, spectral_solver.params.length)
    objective = vpme.Objective(spectral_solver, lambda c: vpme.StaticField(basis.field(c)), control_weight=0.5)
    return objective, basis, jnp.array([[2e-4, -4e-4]])


@pytest.fixture(scope="module")
def batch(spectral_solver):
    """Three random initial conditions on modes 1 to 4."""
    keys = jax.random.split(jax.random.key(1), 3)
    amplitudes = jnp.array([1e-3, 1e-5, 1e-5, 1e-5])
    return jax.vmap(lambda key: spectral_solver.sample_initial_condition(key, amplitudes, scale_spread=3.0))(keys)


def test_cost_is_the_integral_reported_by_a_run(problem):
    """The optimizer and the evaluation use the same solver, so J is exactly the integral of the run's history."""
    objective, basis, coefficients = problem
    run = objective.run(coefficients)
    control_energy = 0.5 * float(jnp.sum(basis.field(coefficients) ** 2)) * objective.solver.params.dx
    expected = run.integrated_energy(t_max=8.0) + objective.control_weight * control_energy * 8.0
    assert float(objective.cost(coefficients, 8.0)) == pytest.approx(expected, rel=1e-13)
    assert objective.cost_of_run(run, 8.0) == pytest.approx(expected, rel=1e-13)
    assert float(objective.cost_and_grad(coefficients, 8.0)[0]) == pytest.approx(expected, rel=1e-13)


def test_gradient_matches_finite_differences(problem):
    objective, _, coefficients = problem
    _, gradient = objective.cost_and_grad(coefficients, 8.0)
    step = 1e-7
    for index in ((0, 0), (0, 1)):
        shift = jnp.zeros_like(coefficients).at[index].set(step)
        difference = (objective.cost(coefficients + shift, 8.0) - objective.cost(coefficients - shift, 8.0)) / (2 * step)
        assert float(gradient[index]) == pytest.approx(float(difference), rel=1e-5)


def test_evaluating_each_initial_condition_averages_to_the_batch_cost(spectral_solver, batch):
    """The reference numbers (`evaluate`, one run per sample) and the training loss (`cost` on a batch) agree."""
    objective = vpme.Objective(spectral_solver, vpme.ProportionalFeedback, control_weight=0.01, normalize=True)
    evaluation = objective.evaluate(0.5, batch, horizons=(4.0, 8.0))
    assert evaluation.cost.shape == (3, 2) and evaluation.eruption_time.shape == (3,)
    for column, horizon in enumerate((4.0, 8.0)):
        assert float(objective.cost(0.5, horizon, batch)) == pytest.approx(evaluation.cost[:, column].mean(), rel=1e-12)


def test_normalized_cost_is_relative_to_the_initial_energy(spectral_solver, problem, batch):
    objective, _, coefficients = problem
    normalized = vpme.Objective(spectral_solver, objective.control_from_params, objective.control_weight,
                                normalize=True)
    initial_energy = objective.run(coefficients, batch[0]).history["electric_energy"][0]
    assert float(normalized.cost(coefficients, 4.0, batch[0])) == pytest.approx(
        float(objective.cost(coefficients, 4.0, batch[0])) / initial_energy, rel=1e-12)


def test_gradient_through_a_network_matches_finite_differences(spectral_solver, batch):
    network = vpme.FourierNeuralOperator(width=4, layers=2, modes=6)
    objective = vpme.Objective(spectral_solver, lambda weights: vpme.NeuralFeedback(network, weights),
                               control_weight=0.01, normalize=True)
    wiggle = lambda w, phase: 0.3 * jnp.cos(phase + jnp.arange(w.size, dtype=float)).reshape(w.shape)
    weights = jax.tree_util.tree_map(lambda w: w + wiggle(w, 0.0), network.init(jax.random.key(0)))
    direction = jax.tree_util.tree_map(lambda w: wiggle(w, 1.0), weights)
    moved = lambda step: jax.tree_util.tree_map(lambda w, d: w + step * d, weights, direction)

    _, gradient = objective.cost_and_grad(weights, 4.0, batch)
    slope = sum(float(jnp.vdot(g, d)) for g, d in zip(jax.tree_util.tree_leaves(gradient),
                                                      jax.tree_util.tree_leaves(direction)))
    step = 1e-5
    difference = (objective.cost(moved(step), 4.0, batch) - objective.cost(moved(-step), 4.0, batch)) / (2 * step)
    assert slope == pytest.approx(float(difference), rel=1e-5)
