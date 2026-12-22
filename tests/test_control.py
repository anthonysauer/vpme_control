"""The controls: what each one applies, and that the solver hands a control the time and the field."""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

import vpme


def test_linear_feedforward_suppresses_the_seeded_instability():
    """At eps = 1 only the seeded mode is unstable, so cancelling its field removes the growth."""
    solver = vpme.Solver(vpme.Params(eps=1.0, nx=32, nv=256))
    free = solver.run().history["electric_energy"][-1]
    controlled = solver.run(vpme.LinearFeedforward()).history["electric_energy"][-1]
    assert free > 1e-3 and controlled < 1e-6 * free


class FieldFeedback(NamedTuple):
    """A control written outside the package: from time `t_on`, oppose the observed field."""

    gain: float
    t_on: float = 0.0

    def initial_state(self, solver, f0):
        return None

    def field(self, solver, state, t, E):
        return -self.gain * (t >= self.t_on) * E, state


def test_a_custom_control_can_use_the_time_and_the_observed_field():
    solver = vpme.Solver(vpme.Params(eps=1.0, nx=32, nv=256))
    free = solver.run().history["electric_energy"]
    assert solver.run(FieldFeedback(gain=1.0)).history["electric_energy"][-1] < 1e-6 * free[-1]

    late = solver.run(FieldFeedback(gain=1.0, t_on=15.0)).history["electric_energy"]
    before = solver.run().t < 15.0
    np.testing.assert_allclose(late[before], free[before], rtol=1e-9)
    assert late[-1] < 1e-2 * free[-1]  # the growth stops; what has grown by t_on only phase-mixes away slowly


def test_neural_feedback_has_zero_mean_and_scales_with_the_field(spectral_solver):
    s = spectral_solver
    network = vpme.FourierMLP(modes=6, hidden=(8,))
    weights = [w + 0.3 for w in network.init(jax.random.key(0))]  # the last map of an untrained network is zero
    control = vpme.NeuralFeedback(network, weights)
    E = 1e-3 * (jnp.sin(s.x) + 0.5 * jnp.cos(3 * s.x))
    H, _ = control.field(s, None, 0.0, E)
    assert float(jnp.abs(H).max()) > 1e-6 and abs(float(H.mean())) < 1e-18
    np.testing.assert_allclose(control.field(s, None, 0.0, 7 * E)[0], 7 * H, rtol=1e-12, atol=1e-18)
    np.testing.assert_array_equal(control.field(s, None, 0.0, 0 * E)[0], 0)
