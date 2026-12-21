"""The solver must reproduce the original NumPy implementation it replaced.

Reference values were produced by that implementation (the notebook solver) with eps = 0.5 on a 32 x 256 grid.
In this setting every unstable mode is seeded deterministically, so the comparison is free of roundoff-seeded
growth and holds to high precision.  Values: electric energy and seeded-mode amplitude at steps 0, 100, 200, 300.
"""
import jax.numpy as jnp
import numpy as np
import pytest

import vpme

STEPS = [0, 100, 200, 300]
REFERENCE = {
    ("spectral", "none"): ([9.937318254443e-07, 1.825191369790e-07, 1.296223765772e-07, 8.721784807020e-06],
                           [0.000795379974, 0.000340873016, 0.000287087873, 0.002354163744]),
    ("spectral", "linear"): ([9.937318254443e-07, 1.366787192788e-07, 1.689349728866e-07, 1.154012468011e-07],
                             [0.000795379974, 0.000294978501, 0.000327938642, 0.000270798565]),
    ("spectral", "static"): ([9.937318254443e-07, 2.014976509865e-07, 1.335479198618e-06, 5.011082377430e-05],
                             [0.000795379974, 0.000358146826, 0.000921095504, 0.005626065815]),
    ("linear", "none"): ([9.937318254443e-07, 1.543117738300e-07, 4.130978672773e-07, 8.510125016691e-06],
                         [0.000795379974, 0.000310903563, 0.000467978966, 0.002113042771]),
    ("linear", "linear"): ([9.937318254443e-07, 8.217633266443e-08, 1.011668552010e-07, 3.262517475095e-08],
                           [0.000795379974, 0.000228724805, 0.000253779119, 0.000144053507]),
    ("linear", "static"): ([9.937318254443e-07, 1.686729291501e-07, 2.121871746656e-06, 4.365149927714e-05],
                           [0.000795379974, 0.000322855262, 0.001114999975, 0.004969363513]),
}


@pytest.mark.parametrize("control_name", ["none", "linear", "static"])
def test_matches_the_original_solver(solver, control_name):
    controls = {"none": vpme.NoControl(), "linear": vpme.LinearFeedforward(),
                "static": vpme.StaticField(3e-4 * jnp.sin(solver.x) - 1e-4 * jnp.cos(solver.x))}
    energy, amplitude = REFERENCE[solver.params.transport, control_name]
    history = solver.run(controls[control_name]).history
    np.testing.assert_allclose(history["electric_energy"][STEPS], energy, rtol=1e-6)
    np.testing.assert_allclose(history["mode_amplitude"][STEPS], amplitude, rtol=1e-6)
