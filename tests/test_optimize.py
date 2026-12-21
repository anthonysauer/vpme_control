import jax.numpy as jnp
import numpy as np
import pytest

import vpme


@pytest.fixture(scope="module")
def problem(spectral_solver):
    basis = vpme.FourierBasis((1,), spectral_solver.x, spectral_solver.params.length)
    objective = vpme.Objective(spectral_solver, lambda c: vpme.StaticField(basis.field(c)), control_weight=0.5)
    return objective, basis, jnp.array([[2e-4, -4e-4]])


def test_horizons_are_rounded_up_to_whole_blocks(problem):
    objective = problem[0]  # dt = 0.04, 25 steps per block, t_end = 12
    assert objective.steps(4.0) == 100 and objective.steps(4.01) == 125 and objective.steps(99.0) == 300
    assert objective.horizon_after(4.2, margin=1.5) == pytest.approx(6.0)
    assert objective.horizon_after(float("nan")) == pytest.approx(12.0)


def test_cost_is_the_integral_reported_by_a_run(problem):
    """The optimizer and the evaluation use the same solver, so J is exactly the integral of the run's history."""
    objective, basis, coefficients = problem
    run = objective.run(coefficients)
    control_energy = 0.5 * float(jnp.sum(basis.field(coefficients) ** 2)) * objective.solver.params.dx
    expected = run.integrated_energy(t_max=8.0) + objective.control_weight * control_energy * 8.0
    assert float(objective.cost(coefficients, 8.0)) == pytest.approx(expected, rel=1e-13)
    assert float(objective.cost_and_grad(coefficients, 8.0)[0]) == pytest.approx(expected, rel=1e-13)


def test_gradient_matches_finite_differences(problem):
    objective, _, coefficients = problem
    _, gradient = objective.cost_and_grad(coefficients, 8.0)
    step = 1e-7
    for index in ((0, 0), (0, 1)):
        shift = jnp.zeros_like(coefficients).at[index].set(step)
        difference = (objective.cost(coefficients + shift, 8.0) - objective.cost(coefficients - shift, 8.0)) / (2 * step)
        assert float(gradient[index]) == pytest.approx(float(difference), rel=1e-5)


def test_scan_plane_locates_the_minimum_of_a_bowl():
    scan = vpme.scan_plane(lambda a, b: (a - 0.2) ** 2 + 2 * (b + 0.1) ** 2 + 3, center=(0.0, 0.0), half_width=0.4,
                           n_points=9)
    assert scan.cost.shape == (9, 9)
    assert scan.minimum == pytest.approx((0.2, -0.1, 3.0))


def test_adam_does_not_return_something_worse_than_its_start(problem):
    objective, _, coefficients = problem
    messages = []
    result = vpme.minimize_adam(objective, coefficients, horizon=8.0, learning_rate=2e-5, iterations=4,
                                max_horizon_updates=0, log=messages.append)
    assert result.cost <= float(objective.cost(coefficients, 8.0))
    assert result.horizon == pytest.approx(8.0) and len(result.trace) == 5 and messages
