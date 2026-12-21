"""Figures.  Every function returns the Figure; save it with `io.save_figure`."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from .dispersion import GrowthSpectrum
from .optimize import Landscape
from .solver import Run

ENERGY_LABEL = r"$\frac{1}{2}\int E^2\,dx$"
TINY = 1e-300  # floor for logarithmic axes


def growth_reference(axis, t, values, rate, *, energy=False, anchor_time=8.0, efolds=6.0, **line_style):
    """Draw the slope exp(rate t) (exp(2 rate t) for an energy) as a guide through the curve at `anchor_time`.

    The anchor only sets the height and the segment spans `efolds` e-folds.  It is a slope guide, not a prediction
    of the amplitude: a mode that starts from nonlinear coupling or noise need not follow it early on."""
    exponent = (2 if energy else 1) * rate
    anchor = int(np.argmin(np.abs(t - anchor_time)))
    if rate <= 0 or values[anchor] <= 0:
        return
    segment = np.linspace(t[anchor], min(t[-1], t[anchor] + efolds / exponent), 100)
    style = dict(linestyle="--", color="black", linewidth=1.5) | line_style
    axis.semilogy(segment, values[anchor] * np.exp(exponent * (segment - t[anchor])), **style)


def growth_spectra(spectra: dict[float, GrowthSpectrum]):
    figure, axis = plt.subplots(figsize=(8, 4), constrained_layout=True)
    for eps, spectrum in spectra.items():
        axis.plot(spectrum.mode_numbers, spectrum.rates, label=f"epsilon={eps:g}")
    axis.set(xlabel="Spatial Fourier mode number n", ylabel="Amplitude growth rate gamma",
             title="Analytical dispersion relation: unstable branch")
    axis.grid(alpha=0.25)
    axis.legend()
    return figure


def _frame_indices(run: Run, count: int = 4):
    return np.linspace(0, len(run.frame_times) - 1, count, dtype=int)


def phase_space(run: Run):
    """f(x, v) at four evenly spaced frame times (the run must have been made with `steps_per_frame`)."""
    figure, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    for axis, index in zip(axes.flat, _frame_indices(run)):
        image = axis.pcolormesh(run.x, run.v, run.frames[index].T, shading="auto", cmap="magma", vmin=0,
                                vmax=run.frames.max(), rasterized=True)
        axis.set(xlabel="x", ylabel="v", title=f"t={run.frame_times[index]:.2f}")
        figure.colorbar(image, ax=axis, label="f")
    figure.suptitle(f"Phase space, epsilon={run.params.eps:g}")
    return figure


def field_and_density(run: Run, spectrum: GrowthSpectrum):
    """Density snapshots, electric energy and seeded-mode amplitude with growth-rate guides, and the final field."""
    p, history = run.params, run.history
    seeded_rate = spectrum.seeded_rate
    fastest_mode, fastest_rate = spectrum.fastest_resolved
    figure, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)

    for index in _frame_indices(run):
        axes[0, 0].plot(run.x, run.frames[index].sum(axis=1) * p.dv, label=f"t={run.frame_times[index]:.1f}")
    axes[0, 0].set(xlabel="x", ylabel="Ion density")

    axes[0, 1].semilogy(run.t, np.maximum(history["electric_energy"], TINY))
    growth_reference(axes[0, 1], run.t, history["electric_energy"], seeded_rate, energy=True,
                     label=f"seed: exp(2*{seeded_rate:.3f}*t)")
    if fastest_mode != p.mode:
        growth_reference(axes[0, 1], run.t, history["electric_energy"], fastest_rate, energy=True, color="tab:red",
                         linestyle=":", label=f"fastest: exp(2*{fastest_rate:.3f}*t)")
    axes[0, 1].set(xlabel="t", ylabel=f"Electric energy {ENERGY_LABEL}")

    axes[1, 0].semilogy(run.t, np.maximum(history["mode_amplitude"], TINY))
    growth_reference(axes[1, 0], run.t, history["mode_amplitude"], seeded_rate, label=f"exp({seeded_rate:.3f}*t)")
    axes[1, 0].set(xlabel="t", ylabel=f"|E Fourier mode {p.mode}|")

    axes[1, 1].plot(run.x, run.final_field)
    axes[1, 1].set(xlabel="x", ylabel="Final electric field")
    for axis in axes.flat[:3]:
        axis.legend(fontsize=8)
    figure.suptitle(f"Density and field diagnostics, epsilon={p.eps:g}")
    return figure


def conservation(run: Run):
    figure, axes = plt.subplots(1, 2, figsize=(10, 3), constrained_layout=True)
    for axis, name, label in zip(axes, ("mass", "total_energy"), ("mass", "total energy")):
        axis.plot(run.t, run.history[name] / run.history[name][0] - 1)
        axis.set(xlabel="t", ylabel=f"Relative {label} change")
    figure.suptitle(f"Conservation checks, epsilon={run.params.eps:g}")
    return figure


def energy_comparison(runs: dict[float, Run], spectra: dict[float, GrowthSpectrum], scale_by_eps: bool = False):
    """Electric-energy histories of all epsilons (times eps^2 with `scale_by_eps`), with growth-rate guides for the
    seeded mode (left) and for the fastest mode resolved by the grid (right)."""
    figure, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    panels = (("Seeded-mode reference slopes", lambda spectrum: spectrum.seeded_rate),
              ("Fastest-resolved-mode reference slopes", lambda spectrum: spectrum.fastest_resolved[1]))
    for axis, (title, reference_rate) in zip(axes, panels):
        for eps, run in runs.items():
            energy = run.history["electric_energy"] * (eps ** 2 if scale_by_eps else 1)
            rate = reference_rate(spectra[eps])
            line, = axis.semilogy(run.t, np.maximum(energy, TINY), label=fr"$\varepsilon={eps:g}$")
            growth_reference(axis, run.t, energy, rate, energy=True, color=line.get_color(),
                             label=f"ref: 2 gamma={2 * rate:.3f}")
        axis.set(xlabel="t", title=title,
                 ylabel=r"$\frac{\varepsilon^2}{2}\int E^2\,dx$" if scale_by_eps else ENERGY_LABEL)
        axis.grid(True, which="both", alpha=0.25)
        axis.legend(fontsize=8, ncol=2)
    return figure


def phase_space_gif(run: Run, path, fps: int = 15) -> None:
    """Animate the stored frames of f(x, v) into a GIF."""
    p = run.params
    figure, axis = plt.subplots(figsize=(7, 4))
    image = axis.imshow(run.frames[0].T, origin="lower", extent=[0, p.length, -p.v_max, p.v_max], aspect="auto",
                        vmin=0, vmax=run.frames.max(), cmap="magma")
    axis.set(xlabel="x", ylabel="v")
    figure.colorbar(image, ax=axis, label="f")

    def draw(index):
        image.set_data(run.frames[index].T)
        axis.set_title(f"epsilon={p.eps:g}, t={run.frame_times[index]:.2f}")

    FuncAnimation(figure, draw, frames=len(run.frames), interval=80).save(path, writer=PillowWriter(fps=fps))
    plt.close(figure)


def landscape(scan: Landscape, mode: int, marks: dict[str, tuple[float, float]] | None = None, title: str = ""):
    """log10 of the cost over the coefficients (a, b) of one Fourier mode; `marks` maps labels to (a, b) points."""
    figure, axis = plt.subplots(figsize=(6, 4.8), constrained_layout=True)
    image = axis.pcolormesh(scan.b * 1e3, scan.a * 1e3, np.log10(scan.cost), shading="auto")
    figure.colorbar(image, ax=axis, label=r"$\log_{10} J$")
    for (label, (a, b)), marker in zip((marks or {}).items(), ("w*", "r.", "c^", "ms")):
        axis.plot(b * 1e3, a * 1e3, marker, ms=10, label=label)
    axis.set(xlabel=fr"$b_{mode}\times10^3$", ylabel=fr"$a_{mode}\times10^3$", title=title)
    if marks:
        axis.legend(fontsize=8)
    return figure


def control_comparison(runs: dict[str, Run], fields: dict[str, np.ndarray], horizon: float | None = None,
                       title: str = ""):
    """Electric-energy histories of several controlled runs (left) and the static fields applied (right)."""
    figure, axes = plt.subplots(1, 2, figsize=(13, 4.5), constrained_layout=True)
    for label, run in runs.items():
        axes[0].semilogy(run.t, np.maximum(run.history["electric_energy"], TINY), label=label)
    if horizon is not None:
        axes[0].axvline(horizon, color="gray", ls=":", lw=1, label="optimization horizon")
    axes[0].set(xlabel="t", ylabel=ENERGY_LABEL, title=title)
    x = next(iter(runs.values())).x
    for label, field in fields.items():
        axes[1].plot(x, field, label=label)
    axes[1].set(xlabel="x", ylabel="H(x)", title="time-independent external field")
    for axis in axes:
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8)
    return figure
