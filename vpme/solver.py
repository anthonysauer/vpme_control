"""Solver for the 1D-1V Vlasov-Poisson system with massless (Boltzmann) electrons,

    f_t + v f_x + (E + H) f_v = 0,        E = -U_x,        eps^2 U_xx = exp(U) - int f dv,

on a periodic domain in x.  H(t, x) is an external control field (see control.py).

Time stepping is Strang splitting: half a step of transport in x, a field solve, a full step of transport in v,
half a step in x.  Transport is semi-Lagrangian, by exact Fourier shifts ("spectral") or by linear interpolation
("linear").  The potential solves the nonlinear Poisson equation by Newton iteration on the periodic
centred-difference grid (each iteration is a cyclic tridiagonal solve); there is no gauge freedom, because exp(U)
fixes the additive constant.

The solver is written in JAX, so the same code serves plain runs (`Solver.run`) and differentiable objectives
(`Solver.simulate`).  Arrays use the layout f[ix, iv].
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .control import NoControl

TRANSPORT_SCHEMES = ("spectral", "linear")
INITIAL_NEWTON_ITERATIONS = 30  # the first field solve starts from U = 0; later ones from the previous potential
DEFAULT_STEPS_PER_BLOCK = 25


@dataclass(frozen=True)
class Params:
    """Physical and numerical parameters of one run."""

    eps: float = 1.0  # Debye length in units of the domain scale
    nx: int = 256  # grid points in x
    nv: int = 512  # grid points in v
    length: float = 2 * math.pi  # period in x
    v_max: float = 3.0  # the velocity grid covers [-v_max, v_max]
    beam_velocity: float = 0.5  # the two beams are centred at +-beam_velocity
    beam_spread: float = 0.12  # standard deviation of each (Gaussian) beam
    amplitude: float = 1e-3  # relative density perturbation of the initial condition
    mode: int = 1  # Fourier mode number of that perturbation
    dt: float = 0.04  # time step; reduced slightly if t_end is not a whole number of steps
    t_end: float = 30.0
    transport: str = "spectral"  # "spectral": exact Fourier shifts; "linear": linear interpolation
    newton_iterations: int = 4  # per field solve

    def __post_init__(self):
        if min(self.eps, self.length, self.v_max, self.beam_spread, self.dt, self.t_end) <= 0:
            raise ValueError("eps, length, v_max, beam_spread, dt and t_end must be positive")
        if min(self.nx, self.nv) < 16 or not 0 < self.mode < self.nx // 2:
            raise ValueError("need nx, nv >= 16 and 0 < mode < nx // 2")
        if abs(self.amplitude) >= 1:
            raise ValueError("amplitude must be smaller than 1 in magnitude")
        if self.transport not in TRANSPORT_SCHEMES:
            raise ValueError(f"transport must be one of {TRANSPORT_SCHEMES}")
        n_steps = math.ceil(self.t_end / self.dt - 1e-9)
        object.__setattr__(self, "dt", self.t_end / n_steps)

    @property
    def n_steps(self) -> int:
        return round(self.t_end / self.dt)

    @property
    def dx(self) -> float:
        return self.length / self.nx

    @property
    def dv(self) -> float:
        return 2 * self.v_max / self.nv

    def wavenumber(self, mode: int) -> float:
        return 2 * math.pi * mode / self.length


class State(NamedTuple):
    f: jax.Array  # distribution function, shape (nx, nv)
    U: jax.Array  # potential consistent with f, shape (nx,)
    control: Any  # whatever the control carries from step to step
    t: jax.Array  # time


@dataclass
class Run:
    """Result of `Solver.run`, as NumPy arrays.  History entries are at t = 0, dt, ..., t_end."""

    params: Params
    x: np.ndarray
    v: np.ndarray
    t: np.ndarray
    history: dict[str, np.ndarray]
    final_field: np.ndarray  # E(x) at t_end
    frame_times: np.ndarray | None = None
    frames: np.ndarray | None = None  # f at frame_times (float32)

    def eruption_time(self, threshold: float = 1e-3) -> float:
        """First time at which the electric energy exceeds `threshold`; nan if it never does."""
        above = self.history["electric_energy"] > threshold
        return float(self.t[np.argmax(above)]) if above.any() else float("nan")

    def integrated_energy(self, t_max: float | None = None) -> float:
        """Time integral of the electric energy over [0, t_max] (default: the whole run)."""
        energy = self.history["electric_energy"]
        if t_max is not None:
            energy = energy[self.t <= t_max + 1e-9]
        return float(trapezoid(energy, self.params.dt))

    def summary(self) -> str:
        h = self.history
        return (f"mass drift={np.max(np.abs(h['mass'] / h['mass'][0] - 1)):.2e}, "
                f"energy drift={np.max(np.abs(h['total_energy'] / h['total_energy'][0] - 1)):.2%}, "
                f"min f={h['f_min'].min():.2e}, edge f={h['f_edge'].max():.2e}, "
                f"Poisson residual={h['poisson_residual'].max():.2e}")


def trapezoid(values, spacing):
    """Trapezoidal rule on a uniform grid (works on NumPy and JAX arrays)."""
    return spacing * (values.sum() - 0.5 * (values[0] + values[-1]))


def solve_cyclic_tridiagonal(diagonal, off_diagonal, rhs):
    """Solve A x = rhs for the periodic tridiagonal matrix with the given diagonal (a vector) and the constant
    `off_diagonal` on both neighbours, including the corners A[0, -1] and A[-1, 0].

    The corners are removed by a rank-one update (Sherman-Morrison), leaving two ordinary tridiagonal solves."""
    gamma = -diagonal[0]
    corner = off_diagonal / gamma
    reduced = diagonal.at[0].add(-gamma).at[-1].add(-off_diagonal * corner)
    update = jnp.zeros_like(rhs).at[0].set(gamma).at[-1].set(off_diagonal)
    lower = jnp.full_like(rhs, off_diagonal).at[0].set(0.0)
    upper = jnp.full_like(rhs, off_diagonal).at[-1].set(0.0)
    y, z = jax.lax.linalg.tridiagonal_solve(lower, reduced, upper, jnp.stack([rhs, update], axis=1)).T
    return y - z * (y[0] + corner * y[-1]) / (1 + z[0] + corner * z[-1])


class Solver:
    """Grids, operators and time stepping for one set of parameters."""

    def __init__(self, params: Params):
        p = self.params = params
        self.x = jnp.arange(p.nx) * p.dx
        self.v = -p.v_max + (jnp.arange(p.nv) + 0.5) * p.dv
        self.kx = 2 * jnp.pi * jnp.fft.fftfreq(p.nx, d=p.dx)  # Fourier variable conjugate to x
        self.kv = 2 * jnp.pi * jnp.fft.fftfreq(p.nv, d=p.dv)  # ... and to v
        self._x_phases: dict[float, np.ndarray] = {}

        beams = (jnp.exp(-0.5 * ((self.v - p.beam_velocity) / p.beam_spread) ** 2)
                 + jnp.exp(-0.5 * ((self.v + p.beam_velocity) / p.beam_spread) ** 2))
        self.equilibrium = beams / (beams.sum() * p.dv)  # mu(v), unit density on the grid
        self.f0 = self.initial_condition(p.amplitude * jnp.cos(p.wavenumber(p.mode) * self.x))

        edge = max(float(self.equilibrium[0]), float(self.equilibrium[-1]))
        if p.transport == "spectral" and edge > 1e-12 * float(self.equilibrium.max()):
            raise ValueError("spectral transport treats v as periodic: the equilibrium must vanish at +-v_max")
        self._simulate = jax.jit(self.simulate, static_argnames=("n_steps", "steps_per_block", "keep_frames"))

    # ---- initial conditions --------------------------------------------------------------------------------

    def initial_condition(self, density_perturbation):
        """f0(x, v) = (1 + density_perturbation(x)) mu(v)."""
        return (1 + density_perturbation)[:, None] * self.equilibrium[None, :]

    def sample_initial_condition(self, key, amplitudes, scale_spread: float = 1.0):
        """Random initial condition whose density perturbation is  s sum_k amplitudes[k - 1] cos(k-th mode + phase_k).

        The phases are independent and uniform.  The common factor s is log-uniform on
        [1 / scale_spread, scale_spread].  Pure JAX: `jax.vmap` over keys gives a batch of initial conditions."""
        phase_key, scale_key = jax.random.split(key)
        amplitudes = jnp.asarray(amplitudes)
        modes = jnp.arange(1, amplitudes.shape[0] + 1)
        phases = jax.random.uniform(phase_key, amplitudes.shape, maxval=2 * jnp.pi)
        waves = jnp.cos(self.params.wavenumber(1) * modes[:, None] * self.x[None, :] + phases[:, None])
        scale = scale_spread ** jax.random.uniform(scale_key, minval=-1.0, maxval=1.0)
        return self.initial_condition(scale * amplitudes @ waves)

    # ---- transport -----------------------------------------------------------------------------------------

    def transport_x(self, f, h):
        """Solve f_t + v f_x = 0 over a time h:  f(x, v) <- f(x - v h, v)."""
        p = self.params
        if p.transport == "spectral":
            return jnp.fft.ifft(jnp.fft.fft(f, axis=0) * self._x_phase(h), axis=0).real
        foot = (jnp.arange(p.nx)[:, None] - self.v[None, :] * h / p.dx) % p.nx
        left = jnp.floor(foot).astype(int)
        weight = foot - left
        columns = jnp.arange(p.nv)[None, :]
        return (1 - weight) * f[left % p.nx, columns] + weight * f[(left + 1) % p.nx, columns]

    def _x_phase(self, h: float) -> np.ndarray:
        """exp(-i kx v h), computed once per h.  NumPy on purpose: a cached JAX value would leak out of a trace."""
        if h not in self._x_phases:
            self._x_phases[h] = np.exp(-1j * np.asarray(self.kx)[:, None] * np.asarray(self.v)[None, :] * h)
        return self._x_phases[h]

    def transport_v(self, f, acceleration, h):
        """Solve f_t + a(x) f_v = 0 over a time h:  f(x, v) <- f(x, v - a(x) h).

        The spectral scheme treats the velocity grid as periodic, which is exact while f vanishes near +-v_max;
        the linear scheme takes f = 0 outside the grid."""
        p = self.params
        if p.transport == "spectral":
            phase = jnp.exp(-1j * self.kv[None, :] * acceleration[:, None] * h)
            return jnp.fft.ifft(jnp.fft.fft(f, axis=1) * phase, axis=1).real
        foot = jnp.arange(p.nv)[None, :] - acceleration[:, None] * h / p.dv
        left = jnp.floor(foot).astype(int)
        weight = foot - left

        def value(index):
            inside = (index >= 0) & (index < p.nv)
            return jnp.where(inside, jnp.take_along_axis(f, jnp.clip(index, 0, p.nv - 1), axis=1), 0.0)

        return (1 - weight) * value(left) + weight * value(left + 1)

    # ---- field ---------------------------------------------------------------------------------------------

    def density(self, f):
        return f.sum(axis=1) * self.params.dv

    def poisson_residual(self, U, rho):
        """exp(U) - eps^2 L U - rho, with L the periodic centred Laplacian."""
        laplacian = (jnp.roll(U, 1) + jnp.roll(U, -1) - 2 * U) / self.params.dx ** 2
        return jnp.exp(U) - self.params.eps ** 2 * laplacian - rho

    def solve_potential(self, rho, U_guess, iterations=None):
        """Newton iteration for the nonlinear Poisson equation, starting from U_guess."""
        coupling = (self.params.eps / self.params.dx) ** 2

        def newton_step(_, U):  # the Jacobian is diag(exp(U)) - eps^2 L
            return U - solve_cyclic_tridiagonal(jnp.exp(U) + 2 * coupling, -coupling, self.poisson_residual(U, rho))

        return jax.lax.fori_loop(0, iterations or self.params.newton_iterations, newton_step, U_guess)

    def electric_field(self, U):
        """E = -U_x by centred differences."""
        return -(jnp.roll(U, -1) - jnp.roll(U, 1)) / (2 * self.params.dx)

    def linearized_field(self, density_perturbation):
        """Field of a small density perturbation about the uniform state:  (1 - eps^2 L) dU = d rho,  dE = -dU_x."""
        coupling = (self.params.eps / self.params.dx) ** 2
        diagonal = jnp.full(self.params.nx, 1 + 2 * coupling)
        return self.electric_field(solve_cyclic_tridiagonal(diagonal, -coupling, density_perturbation))

    # ---- time stepping -------------------------------------------------------------------------------------

    def step(self, state: State, control) -> tuple[State, jax.Array]:
        """One Strang step.  Returns the new state and the external field that was applied."""
        dt = self.params.dt
        f = self.transport_x(state.f, dt / 2)
        U = self.solve_potential(self.density(f), state.U)
        E = self.electric_field(U)
        H, control_state = control.field(self, state.control, state.t + dt / 2, E)
        f = self.transport_v(f, E + H, dt)
        f = self.transport_x(f, dt / 2)
        U = self.solve_potential(self.density(f), U)  # potential of the new state: diagnostics and next guess
        return State(f, U, control_state, state.t + dt), H

    def diagnostics(self, f, U, H) -> dict[str, jax.Array]:
        """Scalar diagnostics of a state; H is the external field applied during the step that produced it."""
        p = self.params
        E = self.electric_field(U)
        kinetic = 0.5 * jnp.sum(f * self.v[None, :] ** 2) * p.dx * p.dv
        field = 0.5 * p.eps ** 2 * jnp.sum((jnp.roll(U, -1) - U) ** 2) / p.dx
        electrons = jnp.sum(jnp.exp(U) * (U - 1) + 1) * p.dx
        return dict(
            electric_energy=0.5 * jnp.sum(E ** 2) * p.dx,
            control_energy=0.5 * jnp.sum(H ** 2) * p.dx,
            mode_amplitude=2 * jnp.abs(jnp.fft.fft(E)[p.mode]) / p.nx,  # of the seeded Fourier mode of E
            mass=f.sum() * p.dx * p.dv,
            total_energy=kinetic + field + electrons,  # conserved without control
            poisson_residual=jnp.max(jnp.abs(self.poisson_residual(U, self.density(f)))),
            f_min=f.min(),
            f_edge=jnp.maximum(f[:, 0].max(), f[:, -1].max()),  # must stay negligible: the v grid is truncated
        )

    def simulate(self, control, f0, n_steps, steps_per_block=DEFAULT_STEPS_PER_BLOCK, keep_frames=False):
        """Advance f0 by n_steps under `control`.  Pure JAX: jit-able and reverse-differentiable.

        Steps are grouped into blocks of `steps_per_block`.  Each block is a `jax.checkpoint`, which bounds the
        memory of reverse-mode differentiation (only block-boundary states are stored; a block is recomputed
        when the backward pass reaches it).  With `keep_frames`, f is also recorded at the end of every block.

        Returns (final state, history, frames); history[name][n] is the diagnostic at t = n dt, n = 0..n_steps.
        """
        if n_steps % steps_per_block:
            raise ValueError(f"n_steps={n_steps} is not a multiple of steps_per_block={steps_per_block}")
        nx = self.params.nx
        U0 = self.solve_potential(self.density(f0), jnp.zeros(nx), INITIAL_NEWTON_ITERATIONS)
        state = State(f0, U0, control.initial_state(self, f0), jnp.zeros(()))

        def step(state, _):
            state, H = self.step(state, control)
            return state, self.diagnostics(state.f, state.U, H)

        @jax.checkpoint
        def block(state, _):
            state, diagnostics = jax.lax.scan(step, state, None, length=steps_per_block)
            return state, (diagnostics, state.f if keep_frames else None)

        state, (later, frames) = jax.lax.scan(block, state, None, length=n_steps // steps_per_block)
        initial = self.diagnostics(f0, U0, jnp.zeros(nx))
        history = {name: jnp.concatenate([initial[name][None], later[name].reshape(-1)]) for name in initial}
        return state, history, frames

    def run(self, control=NoControl(), f0=None, steps_per_frame: int | None = None) -> Run:
        """Simulate to t_end and return NumPy histories.  With `steps_per_frame`, also keep f every so many steps."""
        p = self.params
        f0 = self.f0 if f0 is None else jnp.asarray(f0)
        block = steps_per_frame or math.gcd(p.n_steps, DEFAULT_STEPS_PER_BLOCK)
        state, history, frames = self._simulate(control, f0, n_steps=p.n_steps, steps_per_block=block,
                                                keep_frames=steps_per_frame is not None)
        run = Run(params=p, x=np.asarray(self.x), v=np.asarray(self.v), t=p.dt * np.arange(p.n_steps + 1),
                  history={name: np.asarray(values) for name, values in history.items()},
                  final_field=np.asarray(self.electric_field(state.U)))
        if steps_per_frame is not None:
            run.frames = np.concatenate([np.asarray(f0)[None], np.asarray(frames)]).astype(np.float32)
            run.frame_times = p.dt * steps_per_frame * np.arange(len(run.frames))
        return run
