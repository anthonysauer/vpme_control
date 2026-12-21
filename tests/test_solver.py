"""Invariants of the building blocks: transport, field solve, time stepping."""
import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import vpme
from vpme.solver import solve_cyclic_tridiagonal


def test_params_are_validated():
    with pytest.raises(ValueError):
        vpme.Params(transport="cubic")
    with pytest.raises(ValueError):
        vpme.Params(amplitude=1.5)
    with pytest.raises(ValueError):
        vpme.Params(mode=200, nx=64)


def test_time_step_divides_the_run():
    params = vpme.Params(dt=0.07, t_end=1.0)
    assert params.n_steps == 15 and params.n_steps * params.dt == pytest.approx(1.0)
    assert dataclasses.replace(params, eps=0.5).n_steps == 15  # re-validation must not add a step


def test_transport_x_conserves_the_mass_of_each_velocity_slice(solver):
    moved = solver.transport_x(solver.f0, solver.params.dt / 2)
    np.testing.assert_allclose(moved.sum(axis=0), solver.f0.sum(axis=0), atol=1e-12)
    assert moved.min() >= -1e-12 * solver.f0.max()


def test_spectral_transport_x_is_an_exact_shift(spectral_solver):
    s, h = spectral_solver, 0.37
    wave = jnp.cos(s.params.wavenumber(3) * s.x)[:, None] * s.equilibrium[None, :]
    shifted = jnp.cos(s.params.wavenumber(3) * (s.x[:, None] - s.v[None, :] * h)) * s.equilibrium[None, :]
    np.testing.assert_allclose(s.transport_x(wave, h), shifted, atol=1e-13)


def test_transport_v_with_zero_field_is_the_identity(solver):
    unchanged = solver.transport_v(solver.f0, jnp.zeros(solver.params.nx), solver.params.dt)
    np.testing.assert_allclose(unchanged, solver.f0, atol=1e-12)


def test_transport_v_shifts_by_the_acceleration(solver):
    s, h = solver, 0.5
    acceleration = 0.2 * jnp.sin(s.x)
    moved = s.transport_v(jnp.ones(s.params.nx)[:, None] * s.equilibrium[None, :], acceleration, h)
    beams = sum(jnp.exp(-0.5 * ((s.v[None, :] - acceleration[:, None] * h - sign * s.params.beam_velocity)
                                / s.params.beam_spread) ** 2) for sign in (1, -1))
    exact = beams / (2 * jnp.sqrt(2 * jnp.pi) * s.params.beam_spread)
    tolerance = 1e-10 if s.params.transport == "spectral" else 5e-2  # linear interpolation is first order
    np.testing.assert_allclose(moved, exact, atol=tolerance * float(exact.max()))
    assert moved.min() >= -1e-12 * float(exact.max())


def test_cyclic_tridiagonal_solve_matches_a_dense_solve_and_is_differentiable():
    n, off = 24, -0.7
    x = jnp.linspace(0, 1, n)
    rhs = jnp.cos(5 * x) + 0.1

    def dense(u):
        cyclic = jnp.roll(jnp.eye(n), 1, axis=0) + jnp.roll(jnp.eye(n), -1, axis=0)
        return jnp.linalg.solve(jnp.diag(jnp.exp(u) + 2.0) + off * cyclic, rhs)

    def banded(u):
        return solve_cyclic_tridiagonal(jnp.exp(u) + 2.0, off, rhs)

    u = 0.3 * jnp.sin(7 * x)
    np.testing.assert_allclose(banded(u), dense(u), atol=1e-13)
    np.testing.assert_allclose(jax.jacrev(banded)(u), jax.jacrev(dense)(u), atol=1e-12)


def test_uniform_density_has_zero_potential(solver):
    U = solver.solve_potential(jnp.ones(solver.params.nx), 0.1 * jnp.cos(solver.x), 30)
    np.testing.assert_allclose(U, 0.0, atol=1e-13)


def test_potential_solves_the_poisson_equation_and_is_charge_neutral(solver):
    rho = 1 + 0.3 * jnp.cos(solver.x) + 0.1 * jnp.sin(3 * solver.x)
    U = solver.solve_potential(rho, jnp.zeros(solver.params.nx), 30)
    assert float(jnp.max(jnp.abs(solver.poisson_residual(U, rho)))) < 1e-13
    assert abs(float(jnp.sum(jnp.exp(U) - rho))) < 1e-11  # summing the discrete equation: electrons balance ions


def test_history_and_frames_layout(solver):
    p = solver.params
    run = solver.run(steps_per_frame=50)
    assert run.t.shape == (p.n_steps + 1,) and run.t[-1] == pytest.approx(p.t_end)
    assert all(values.shape == (p.n_steps + 1,) for values in run.history.values())
    assert run.frames.shape == (p.n_steps // 50 + 1, p.nx, p.nv)
    np.testing.assert_allclose(run.frame_times, np.arange(7) * 50 * p.dt)
    np.testing.assert_allclose(run.frames[0], solver.f0, rtol=1e-6, atol=1e-30)  # frames are single precision
    initial = solver.diagnostics(solver.f0, solver.solve_potential(solver.density(solver.f0), jnp.zeros(p.nx), 30),
                                 jnp.zeros(p.nx))
    assert run.history["electric_energy"][0] == pytest.approx(float(initial["electric_energy"]), rel=1e-12)


def test_uncontrolled_run_conserves_mass_and_energy(spectral_solver):
    history = spectral_solver.run().history
    assert np.max(np.abs(history["mass"] / history["mass"][0] - 1)) < 1e-12
    assert np.max(np.abs(history["total_energy"] / history["total_energy"][0] - 1)) < 1e-4
    assert history["poisson_residual"].max() < 1e-12


def test_simulate_needs_whole_blocks(spectral_solver):
    with pytest.raises(ValueError):
        spectral_solver.simulate(vpme.NoControl(), spectral_solver.f0, n_steps=30, steps_per_block=25)


def test_eruption_time_and_integrated_energy():
    params = vpme.Params(nx=16, nv=16, dt=0.5, t_end=2.0)
    energy = np.array([0.0, 1e-4, 2e-3, 5e-3, 1e-2])
    run = vpme.Run(params=params, x=None, v=None, t=0.5 * np.arange(5), history=dict(electric_energy=energy),
                   final_field=None)
    assert run.eruption_time(1e-3) == 1.0
    assert np.isnan(run.eruption_time(1.0))
    assert run.integrated_energy() == pytest.approx(0.5 * (0.5 * 0.0 + 1e-4 + 2e-3 + 5e-3 + 0.5 * 1e-2))
    assert run.integrated_energy(t_max=1.0) == pytest.approx(0.5 * (1e-4 + 0.5 * 2e-3))
