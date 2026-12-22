"""Shared fixtures.  The grid is small so that the whole suite runs in well under a minute on a CPU."""
import pytest

import vpme


@pytest.fixture(scope="session")
def spectral_solver():
    """A small solver (eps = 0.5, 32 x 256 grid, t_end = 12), built once and shared by all tests."""
    return vpme.Solver(vpme.Params(eps=0.5, nx=32, nv=256, t_end=12.0))
