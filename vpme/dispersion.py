"""Linear growth rates of the two-beam equilibrium from the analytical dispersion relation.

For perturbations ~ exp(i k (x - c t)) the linearized system gives

    1 + eps^2 k^2 = int mu'(v) / (v - c) dv,        growth rate = k Im c.

For the symmetric two-beam equilibrium the unstable root is purely imaginary, c = i y with y > 0, and the equation
is real:  1 + eps^2 k^2 = chi(y),  chi(y) = 2 int_0^inf v mu'(v) / (v^2 + y^2) dv.  chi decreases from its value
at y = 0 (the Penrose value), so mode k is unstable exactly when 1 + eps^2 k^2 < chi(0).  The rates below are roots
of this continuous relation, not fits to a simulation.  An asymmetric equilibrium would need complex roots.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

from .solver import Params

MAX_MODES = 5000


def susceptibility(params: Params, y: float) -> float:
    """chi(y) = int mu'(v) / (v - i y) dv for the two-beam equilibrium (real for y >= 0)."""
    b, s = params.beam_velocity, params.beam_spread
    norm = 2 * math.sqrt(2 * math.pi) * s ** 3

    def slope(v):  # mu'(v)
        return -((v - b) * math.exp(-0.5 * ((v - b) / s) ** 2) + (v + b) * math.exp(-0.5 * ((v + b) / s) ** 2)) / norm

    def integrand(v):
        if y == 0 and abs(v) < 1e-10:  # limit of mu'(v) / v, i.e. mu''(0)
            return (b ** 2 / s ** 4 - 1 / s ** 2) * math.exp(-0.5 * (b / s) ** 2) / (math.sqrt(2 * math.pi) * s)
        return v * slope(v) / (v * v + y * y)

    upper = max(params.v_max, abs(b) + 12 * s)
    value, _ = quad(integrand, 0, upper, points=[abs(b)], epsabs=1e-10, epsrel=1e-10, limit=250)
    return 2 * value


@lru_cache(maxsize=None)
def penrose_value(params: Params) -> float:
    """chi(0): mode k is unstable exactly when 1 + eps^2 k^2 is below it."""
    return susceptibility(params, 0.0)


def growth_rate(params: Params, wavenumber: float) -> float:
    """Amplitude growth rate of the mode with the given wavenumber (0 if it is stable)."""
    target = 1 + (params.eps * wavenumber) ** 2
    if penrose_value(params) <= target + 1e-10:
        return 0.0
    upper = max(1.0, abs(params.beam_velocity), params.beam_spread)
    while susceptibility(params, upper) >= target:
        upper *= 2
    return wavenumber * brentq(lambda y: target - susceptibility(params, y), 0.0, upper, xtol=1e-12)


@dataclass(frozen=True)
class GrowthSpectrum:
    """Growth rates of the Fourier modes n = 1, 2, ... of the periodic domain, up to the last unstable one."""

    eps: float
    mode_numbers: np.ndarray
    rates: np.ndarray
    seeded_mode: int
    n_resolved: int  # modes 1 .. n_resolved are representable on the x grid

    @property
    def seeded_rate(self) -> float:
        index = self.seeded_mode - 1
        return float(self.rates[index]) if index < len(self.rates) else 0.0

    @property
    def fastest(self) -> tuple[int, float]:
        """(mode number, rate) of the fastest-growing mode."""
        return self._fastest(self.rates)

    @property
    def fastest_resolved(self) -> tuple[int, float]:
        """(mode number, rate) of the fastest-growing mode that the x grid can represent."""
        return self._fastest(self.rates[:self.n_resolved])

    def _fastest(self, rates):
        best = int(np.argmax(rates))
        return int(self.mode_numbers[best]), float(rates[best])

    def __str__(self):
        (fastest, rate), (resolved, _) = self.fastest, self.fastest_resolved
        text = (f"eps={self.eps:g}: seeded gamma={self.seeded_rate:.6f}; fastest n={fastest}, gamma={rate:.6f}; "
                f"fastest resolved n={resolved}")
        return text if fastest == resolved else text + "\n  WARNING: the grid cannot represent the fastest mode."


def growth_spectrum(params: Params) -> GrowthSpectrum:
    cutoff = math.sqrt(max(penrose_value(params) - 1, 0)) / params.eps  # modes above it are stable
    n_unstable = int(cutoff / params.wavenumber(1))
    if n_unstable > MAX_MODES:
        raise ValueError(f"{n_unstable} unstable modes; raise dispersion.MAX_MODES deliberately to scan them all")
    modes = np.arange(1, max(1, n_unstable) + 1)
    rates = np.array([growth_rate(params, params.wavenumber(n)) for n in modes])
    return GrowthSpectrum(eps=params.eps, mode_numbers=modes, rates=rates, seeded_mode=params.mode,
                          n_resolved=params.nx // 2 - 1)
