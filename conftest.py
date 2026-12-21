"""Shared fixtures.  The grids are small so that the whole suite runs in about a minute on a CPU."""
import pytest

import vpme


@pytest.fixture(scope="session", params=vpme.solver.TRANSPORT_SCHEMES)
def solver(request):
    """A small solver for each transport scheme (eps = 0.5, 32 x 256 grid, t_end = 12)."""
    return vpme.Solver(vpme.Params(eps=0.5, nx=32, nv=256, t_end=12.0, transport=request.param))


@pytest.fixture(scope="session")
def spectral_solver():
    return vpme.Solver(vpme.Params(eps=0.5, nx=32, nv=256, t_end=12.0))
