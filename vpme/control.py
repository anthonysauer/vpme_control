"""External control fields H(t, x).

A control is any object with two methods,

    initial_state(solver, f0)          -> state carried from step to step (None if there is none)
    field(solver, state, t, E)         -> (H, new state)

`field` is called once per time step with the mid-step time t and the self-consistent field E(x) at that time (what
a sensor would observe), and returns the external field applied during the step.  It is traced by JAX, so it must
be written with jax.numpy.  Declaring a control as a NamedTuple makes its array fields differentiable inputs and
lets the compiled solver be reused when only their values change.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp


class NoControl(NamedTuple):
    def initial_state(self, solver, f0):
        return None

    def field(self, solver, state, t, E):
        return jnp.zeros(solver.params.nx), state


class StaticField(NamedTuple):
    """A time-independent field H(x)."""

    H: jax.Array

    def initial_state(self, solver, f0):
        return None

    def field(self, solver, state, t, E):
        return self.H, state


class LinearFeedforward(NamedTuple):
    """Open-loop cancellation of the linearized self-consistent field.

    If the total field vanished, the initial perturbation g = f0 - mu would stream freely, g(t, x, v) = g(0, x - v t, v),
    with density S(t, x).  Applying H = -dE[S], minus the linearized field of S, makes that free streaming the
    solution of the linearized equations.  The carried state is the freely streaming g, transported with the solver's
    own scheme.  The control is computed from the initial data alone: it does not react to the plasma."""

    def initial_state(self, solver, f0):
        return f0 - solver.equilibrium[None, :]

    def field(self, solver, streaming, t, E):
        half_step = solver.params.dt / 2
        streaming = solver.transport_x(streaming, half_step)  # now at mid-step
        H = -solver.linearized_field(solver.density(streaming))
        return H, solver.transport_x(streaming, half_step)


class ProportionalFeedback(NamedTuple):
    """H = -gain E: oppose the observed field.  The reference for learned feedback; gain 0 is no control."""

    gain: jax.Array | float

    def initial_state(self, solver, f0):
        return None

    def field(self, solver, state, t, E):
        return -self.gain * E, state


@dataclass(frozen=True)
class NeuralFeedback:
    """Feedback through a network N from policies.py:  H = |E| (N(E / |E|) - mean over x),  |E| the rms of E.

    The network always sees a field of unit size and H scales with E, as for a linear feedback.  Removing the mean
    matters because a uniform H only accelerates the plasma as a whole.  `network` is fixed; `weights` are the
    differentiable inputs."""

    network: Callable
    weights: Any

    def initial_state(self, solver, f0):
        return None

    def field(self, solver, state, t, E):
        size = jnp.sqrt(jnp.mean(E ** 2) + 1e-300)  # the offset keeps E = 0 from dividing by zero
        H = self.network(self.weights, E / size)
        return size * (H - H.mean()), state


jax.tree_util.register_dataclass(NeuralFeedback, data_fields=["weights"], meta_fields=["network"])


class FourierBasis:
    """Fields H(x) = sum_j a_j cos(k_j x) + b_j sin(k_j x) with k_j = 2 pi modes[j] / length.

    Coefficients are arrays of shape (len(modes), 2) holding the rows (a_j, b_j)."""

    def __init__(self, modes, x, length):
        self.modes = tuple(int(mode) for mode in modes)
        phase = 2 * jnp.pi / length * jnp.asarray(self.modes)[:, None] * x[None, :]
        self.cos, self.sin = jnp.cos(phase), jnp.sin(phase)

    def field(self, coefficients):
        return coefficients[:, 0] @ self.cos + coefficients[:, 1] @ self.sin

    def project(self, H):
        """Coefficients of the basis modes in a grid function H (the inverse of `field` on the grid)."""
        return 2 / H.shape[0] * jnp.stack([self.cos @ H, self.sin @ H], axis=1)
