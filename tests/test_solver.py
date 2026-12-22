"""The two numbers reported for a run, and the random initial conditions.

Transport, the field solve and time stepping have no tests of their own: every run exercises them, and
test_dispersion.py checks the growth rate they produce against linear theory."""
import jax
import numpy as np
import pytest

import vpme


def test_eruption_time_and_integrated_energy():
    params = vpme.Params(nx=16, nv=16, dt=0.5, t_end=2.0)
    energy = np.array([0.0, 1e-4, 2e-3, 5e-3, 1e-2])
    run = vpme.Run(params=params, x=None, v=None, t=0.5 * np.arange(5), history=dict(electric_energy=energy),
                   final_field=None)
    assert run.eruption_time(1e-3) == 1.0
    assert np.isnan(run.eruption_time(1.0))
    assert run.integrated_energy() == pytest.approx(0.5 * (0.5 * 0.0 + 1e-4 + 2e-3 + 5e-3 + 0.5 * 1e-2))
    assert run.integrated_energy(t_max=1.0) == pytest.approx(0.5 * (1e-4 + 0.5 * 2e-3))


def test_sampled_initial_conditions_have_the_declared_amplitudes_and_random_phases(spectral_solver):
    s, amplitudes = spectral_solver, np.array([1e-3, 1e-6, 0.0, 2e-6])
    keys = jax.random.split(jax.random.key(0), 2)
    f0 = jax.vmap(lambda key: s.sample_initial_condition(key, amplitudes, scale_spread=3.0))(keys)
    coefficients = np.fft.rfft(np.asarray(f0.sum(axis=2) * s.params.dv), axis=1) / (s.params.nx / 2)
    scales = np.abs(coefficients[:, 1]) / amplitudes[0]
    assert np.all((scales > 1 / 3) & (scales < 3)) and scales[0] != scales[1]
    np.testing.assert_allclose(np.abs(coefficients[:, 1:5]), scales[:, None] * amplitudes, atol=1e-15)
    assert np.abs(coefficients[:, 5:]).max() < 1e-15 and np.allclose(coefficients[:, 0].real, 2)  # unit mean density
    assert abs(np.angle(coefficients[0, 1]) - np.angle(coefficients[1, 1])) > 1e-3

    unscaled = s.sample_initial_condition(keys[0], amplitudes)
    assert abs(np.fft.rfft(np.asarray(s.density(unscaled)))[1]) / (s.params.nx / 2) == pytest.approx(amplitudes[0])
