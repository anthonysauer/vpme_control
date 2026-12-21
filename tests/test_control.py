from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

import vpme


def test_fourier_basis_round_trip(spectral_solver):
    s = spectral_solver
    basis = vpme.FourierBasis((1, 3, 4), s.x, s.params.length)
    coefficients = jnp.array([[1e-3, -2e-3], [0.0, 5e-4], [-7e-4, 1e-4]])
    np.testing.assert_allclose(basis.project(basis.field(coefficients)), coefficients, atol=1e-15)
    np.testing.assert_allclose(basis.field(coefficients),
                               1e-3 * jnp.cos(s.x) - 2e-3 * jnp.sin(s.x) + 5e-4 * jnp.sin(3 * s.x)
                               - 7e-4 * jnp.cos(4 * s.x) + 1e-4 * jnp.sin(4 * s.x), atol=1e-15)


def test_a_zero_static_field_changes_nothing(solver):
    free = solver.run()
    zero = solver.run(vpme.StaticField(jnp.zeros(solver.params.nx)))
    np.testing.assert_allclose(zero.history["electric_energy"], free.history["electric_energy"], rtol=1e-9)


def test_initial_linear_control_field_is_a_sine_on_the_seeded_mode(spectral_solver):
    """Linear theory: d rho = alpha cos(kx) has the field dE = alpha k sin(kx) / (1 + eps^2 k^2), here with the
    discrete symbols of the centred difference and Laplacian in place of k and k^2 (k = 1)."""
    s, p = spectral_solver, spectral_solver.params
    basis = vpme.FourierBasis((1, 2), s.x, p.length)
    coefficients = basis.project(-s.linearized_field(s.density(s.f0) - 1))
    derivative, laplacian = np.sin(p.dx) / p.dx, (2 - 2 * np.cos(p.dx)) / p.dx ** 2
    expected = -p.amplitude * derivative / (1 + p.eps ** 2 * laplacian)
    np.testing.assert_allclose(coefficients, [[0.0, expected], [0.0, 0.0]], atol=1e-12)


def test_linear_feedforward_suppresses_the_seeded_instability():
    """At eps = 1 only the seeded mode is unstable, so cancelling its field removes the growth."""
    solver = vpme.Solver(vpme.Params(eps=1.0, nx=32, nv=256))
    free = solver.run().history["electric_energy"][-1]
    controlled = solver.run(vpme.LinearFeedforward()).history["electric_energy"][-1]
    assert free > 1e-3 and controlled < 1e-6 * free


class DensityFeedback(NamedTuple):
    """A control written outside the package: from time `t_on`, oppose the linearized field of the observed density."""

    gain: float
    t_on: float = 0.0

    def initial_state(self, solver, f0):
        return None

    def field(self, solver, state, t, rho):
        return -self.gain * (t >= self.t_on) * solver.linearized_field(rho - 1), state


def test_a_custom_control_can_use_the_time_and_the_observed_density():
    solver = vpme.Solver(vpme.Params(eps=1.0, nx=32, nv=256))
    free = solver.run().history["electric_energy"]
    assert solver.run(DensityFeedback(gain=1.0)).history["electric_energy"][-1] < 1e-6 * free[-1]

    late = solver.run(DensityFeedback(gain=1.0, t_on=15.0)).history["electric_energy"]
    before = solver.run().t < 15.0
    np.testing.assert_allclose(late[before], free[before], rtol=1e-9)
    assert late[-1] < 1e-2 * free[-1]  # the growth stops; what has grown by t_on only phase-mixes away slowly


def test_a_custom_control_can_be_optimized(spectral_solver):
    objective = vpme.Objective(spectral_solver, lambda gain: DensityFeedback(gain))
    _, slope = objective.cost_and_grad(0.0, horizon=8.0)
    finite_difference = (objective.cost(1e-4, 8.0) - objective.cost(-1e-4, 8.0)) / 2e-4
    np.testing.assert_allclose(slope, finite_difference, rtol=1e-5)
