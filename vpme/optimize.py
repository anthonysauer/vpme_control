"""Optimization of control parameters.

The objective is the time-integrated electric energy plus a penalty on the control effort,

    J(theta) = int_0^T [ 1/2 int E^2 dx + control_weight * 1/2 int H^2 dx ] dt,

for the control built from the parameters theta.

The horizon T decides what J measures.  Once the instability has erupted the energy sits on a plateau, so over a
long horizon J ~ plateau level * (T - eruption time), and it can be lowered by reducing the plateau (for instance by
scrambling the beams early) instead of delaying the eruption.  If T ends shortly after the eruption, J is dominated
by the rise itself and can only be lowered by delaying it.  `Objective.horizon_after` places T that way, and
`minimize_adam` keeps it there as the optimized control moves the eruption.
"""
from __future__ import annotations

import math
from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from .solver import DEFAULT_STEPS_PER_BLOCK, Run, Solver, trapezoid


class Evaluation(NamedTuple):
    """A control on a set of initial conditions (see `Objective.evaluate`)."""

    cost: np.ndarray  # cost[i, j]: J of initial condition i over horizon j
    eruption_time: np.ndarray  # one per initial condition; nan where the run does not erupt


class Objective:
    """J as a function of control parameters, for a fixed solver.

    control_from_params: maps the parameters (any pytree of arrays) to a control, using jax.numpy.
    normalize: divide J by the electric energy of the initial condition, so that perturbations of every size
    weigh equally.
    The initial condition is the solver's own unless `f0` is passed; a batch of them, of shape (batch, nx, nv),
    gives the mean of J over the batch.  Horizons are rounded up to whole blocks of `steps_per_block` steps (see
    `Solver.simulate`); each distinct horizon is compiled once.

    The control is built outside the compiled simulation, exactly as `run` builds it, so `cost(params, T)` equals
    `run(params).integrated_energy(T)` plus the control penalty to the last digit.  That matters once the eruption
    is set by modes growing from roundoff: there the last bit of the control field can change J by a factor of two.
    """

    def __init__(self, solver: Solver, control_from_params: Callable, control_weight: float = 0.0,
                 normalize: bool = False, steps_per_block: int = DEFAULT_STEPS_PER_BLOCK):
        if solver.params.n_steps % steps_per_block:
            raise ValueError("the run length must be a whole number of blocks")
        self.solver = solver
        self.control_from_params = control_from_params
        self.control_weight = control_weight
        self.normalize = normalize
        self.steps_per_block = steps_per_block
        self._cost = jax.jit(self._control_cost, static_argnames="n_steps")
        self._cost_and_grad = jax.jit(jax.value_and_grad(self._control_cost, allow_int=True),
                                      static_argnames="n_steps")

    def _control_cost(self, control, f0, n_steps):
        def cost(f0):
            _, history, _ = self.solver.simulate(control, f0, n_steps, self.steps_per_block)
            return self._history_cost(history, n_steps)

        return cost(f0) if f0.ndim == 2 else jax.vmap(cost)(f0).mean()

    def _history_cost(self, history, n_steps):
        """J over the first `n_steps` steps of a history (JAX or NumPy arrays)."""
        dt = self.solver.params.dt
        energy, effort = history["electric_energy"][: n_steps + 1], history["control_energy"][: n_steps + 1]
        J = trapezoid(energy, dt) + self.control_weight * dt * effort.sum()
        return J / energy[0] if self.normalize else J

    def _initial_condition(self, f0):
        return self.solver.f0 if f0 is None else jnp.asarray(f0)

    def steps(self, horizon: float) -> int:
        """Steps covering `horizon`: rounded up to whole blocks, at most the run length."""
        p = self.solver.params
        blocks = math.ceil(horizon / (self.steps_per_block * p.dt) - 1e-9)
        return min(p.n_steps, self.steps_per_block * blocks)

    def horizon_after(self, eruption_time: float, margin: float = 1.5) -> float:
        """The horizon ending `margin` after an eruption (the whole run if there was none)."""
        p = self.solver.params
        target = p.t_end if math.isnan(eruption_time) else eruption_time + margin
        return self.steps(target) * p.dt

    def cost(self, params, horizon: float, f0=None):
        return self._cost(self.control_from_params(params), self._initial_condition(f0), n_steps=self.steps(horizon))

    def cost_and_grad(self, params, horizon: float, f0=None):
        """J and its gradient: reverse-mode through the simulation, then through `control_from_params`."""
        control, pull_back = jax.vjp(self.control_from_params, params)
        cost, control_gradient = self._cost_and_grad(control, self._initial_condition(f0),
                                                     n_steps=self.steps(horizon))
        return cost, pull_back(control_gradient)[0]

    def run(self, params, f0=None) -> Run:
        """Full-length run under the control for `params`, from one initial condition."""
        return self.solver.run(self.control_from_params(params), f0)

    def cost_of_run(self, run: Run, horizon: float) -> float:
        """J over `horizon` read off a finished run: what `cost` returns for its control and initial condition."""
        return float(self._history_cost(run.history, self.steps(horizon)))

    def evaluate(self, params, initial_conditions, horizons, eruption_threshold: float = 1e-3) -> Evaluation:
        """One full-length run per initial condition: J over each horizon, and the eruption time."""
        runs = [self.run(params, f0) for f0 in initial_conditions]
        return Evaluation(cost=np.array([[self.cost_of_run(run, horizon) for horizon in horizons] for run in runs]),
                          eruption_time=np.array([run.eruption_time(eruption_threshold) for run in runs]))


class Landscape(NamedTuple):
    """A cost sampled on a grid of two parameters: cost[i, j] = J(a[i], b[j])."""

    a: np.ndarray
    b: np.ndarray
    cost: np.ndarray

    @property
    def minimum(self) -> tuple[float, float, float]:
        """(a, b, cost) at the grid point of lowest cost."""
        i, j = np.unravel_index(self.cost.argmin(), self.cost.shape)
        return float(self.a[i]), float(self.b[j]), float(self.cost[i, j])


def scan_plane(cost: Callable[[float, float], Any], center, half_width: float, n_points: int) -> Landscape:
    """Evaluate cost(a, b) on an n_points x n_points grid centred at `center`.  Forward solves only."""
    a = center[0] + np.linspace(-half_width, half_width, n_points)
    b = center[1] + np.linspace(-half_width, half_width, n_points)
    return Landscape(a, b, np.array([[float(cost(ai, bj)) for bj in b] for ai in a]))


class AdamResult(NamedTuple):
    params: Any  # best parameters of the last pass
    cost: float  # their cost over the final horizon
    horizon: float  # final horizon
    eruption_time: float  # of the run controlled by `params`
    trace: list[dict]  # one entry per cost evaluation: horizon, iteration, cost, grad_norm, params


def minimize_adam(objective: Objective, params, horizon: float, *, learning_rate: float, iterations: int,
                  eruption_threshold: float = 1e-3, margin: float = 1.5, window: tuple[float, float] = (0.5, 2.5),
                  max_horizon_updates: int = 3, log: Callable[[str], None] = print) -> AdamResult:
    """Adam descent on J with a self-consistent horizon.

    After each pass of `iterations` steps the optimized run's eruption time t* is measured.  If the horizon lies
    outside [t* + window[0], t* + window[1]] it is moved to t* + margin and the descent restarts from the current
    parameters, at most `max_horizon_updates` times.  Costs are comparable only within a pass.
    """
    optimizer = optax.adam(learning_rate)
    horizon = objective.steps(horizon) * objective.solver.params.dt
    trace = []
    for update in range(max_horizon_updates + 1):
        params, cost = _adam_pass(objective, optimizer, params, horizon, iterations, trace, log)
        eruption = objective.run(params).eruption_time(eruption_threshold)
        log(f"horizon {horizon:g}: best J = {cost:.4e}, optimized run erupts at t = {eruption:.2f}")
        if math.isnan(eruption) or eruption + window[0] <= horizon <= eruption + window[1]:
            break
        moved = objective.horizon_after(eruption, margin)
        if moved == horizon or update == max_horizon_updates:
            break
        log(f"  horizon is outside [t* + {window[0]:g}, t* + {window[1]:g}]: moving it to {moved:g}")
        horizon = moved
    return AdamResult(params, cost, horizon, eruption, trace)


def _adam_pass(objective, optimizer, params, horizon, iterations, trace, log):
    """`iterations` Adam steps at a fixed horizon; returns the best parameters visited and their cost."""
    state = optimizer.init(params)
    best_params, best_cost = params, math.inf
    for iteration in range(iterations + 1):
        cost, grad = objective.cost_and_grad(params, horizon)
        cost = float(cost)
        grad_norm = math.sqrt(sum(float(jnp.vdot(g, g)) for g in jax.tree_util.tree_leaves(grad)))
        trace.append(dict(horizon=horizon, iteration=iteration, cost=cost, grad_norm=grad_norm,
                          params=jax.tree_util.tree_map(np.asarray, params)))
        if cost < best_cost:
            best_params, best_cost = params, cost
        if iteration % 5 == 0 or iteration == iterations:
            log(f"  iteration {iteration:3d}  J = {cost:.4e}  |grad| = {grad_norm:.2e}")
        if iteration < iterations:
            updates, state = optimizer.update(grad, state, params)
            params = optax.apply_updates(params, updates)
    return best_params, best_cost
