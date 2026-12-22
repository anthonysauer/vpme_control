"""The analytical growth rates, and that the simulated instability grows at the predicted rate."""
import dataclasses

import numpy as np
import pytest

import vpme

BASE = vpme.Params()


@pytest.mark.parametrize("eps, seeded, fastest_mode, fastest", [
    (1.0, 0.226313, 1, 0.226313), (0.5, 0.285789, 2, 0.452625),
    (0.25, 0.303363, 5, 0.943083), (0.125, 0.307995, 10, 1.886166)])
def test_growth_rates_of_the_default_equilibrium(eps, seeded, fastest_mode, fastest):
    spectrum = vpme.growth_spectrum(dataclasses.replace(BASE, eps=eps))
    assert spectrum.seeded_rate == pytest.approx(seeded, abs=1e-6)
    assert spectrum.fastest == (fastest_mode, pytest.approx(fastest, abs=1e-6))
    assert spectrum.fastest_resolved == spectrum.fastest
    assert np.all(spectrum.rates > 0)  # the scan stops at the last unstable mode


@pytest.mark.parametrize("transport, tolerance", [("spectral", 0.02), ("linear", 0.15)])  # linear is diffusive
def test_simulated_growth_matches_the_dispersion_relation(transport, tolerance):
    solver = vpme.Solver(vpme.Params(eps=1.0, nx=32, nv=256, transport=transport))
    run = solver.run()
    growing = run.t >= 15
    fitted = np.polyfit(run.t[growing], np.log(run.history["mode_amplitude"][growing]), 1)[0]
    assert fitted == pytest.approx(vpme.growth_spectrum(solver.params).seeded_rate, rel=tolerance)
