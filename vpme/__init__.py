"""VPME: Vlasov-Poisson with massless electrons; the two-stream instability and its control by an external field.

    solver      Params, Solver, Run: the JAX solver (one implementation for runs and for differentiation)
    control     NoControl, StaticField, LinearFeedforward, ProportionalFeedback, NeuralFeedback, FourierBasis
    policies    FourierNeuralOperator, FourierMLP: networks for NeuralFeedback
    dispersion  analytical growth rates of the two-beam equilibrium
    optimize    Objective, scan_plane, minimize_adam
    io          saving runs, tables and figures
    plotting    figures
"""
import jax

# Double precision is required: unstable modes that are not seeded explicitly grow from roundoff.
jax.config.update("jax_enable_x64", True)

from . import io, plotting  # noqa: E402
from .control import (FourierBasis, LinearFeedforward, NeuralFeedback, NoControl,  # noqa: E402
                      ProportionalFeedback, StaticField)
from .dispersion import GrowthSpectrum, growth_rate, growth_spectrum  # noqa: E402
from .optimize import AdamResult, Landscape, Objective, minimize_adam, scan_plane  # noqa: E402
from .policies import FourierMLP, FourierNeuralOperator  # noqa: E402
from .solver import Params, Run, Solver  # noqa: E402

__all__ = ["Params", "Solver", "Run", "NoControl", "StaticField", "LinearFeedforward", "ProportionalFeedback",
           "NeuralFeedback", "FourierBasis",
           "FourierNeuralOperator", "FourierMLP", "GrowthSpectrum", "growth_rate", "growth_spectrum", "Objective",
           "Landscape", "AdamResult", "scan_plane", "minimize_adam", "io", "plotting"]
