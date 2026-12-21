"""Saving runs, tables and figures."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .dispersion import GrowthSpectrum
from .solver import Run


def run_folder(root: Path, eps: float) -> Path:
    """Folder of the run with the given epsilon, e.g. root/eps_0p125 (created if missing)."""
    folder = Path(root) / f"eps_{eps:g}".replace(".", "p")
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def save_run(run: Run, folder: Path, frames: bool = False) -> None:
    """Write the histories as diagnostics.npz and diagnostics.csv; with `frames`, also phase_space.npz (large)."""
    folder = Path(folder)
    names = list(run.history)
    np.savez_compressed(folder / "diagnostics.npz", t=run.t, eps=run.params.eps, **run.history)
    np.savetxt(folder / "diagnostics.csv", np.column_stack([run.t] + [run.history[name] for name in names]),
               delimiter=",", header=",".join(["t"] + names), comments="")
    if frames and run.frames is not None:
        np.savez_compressed(folder / "phase_space.npz", x=run.x, v=run.v, t=run.frame_times, f=run.frames,
                            eps=run.params.eps)


def save_growth_rates(spectra: dict[float, GrowthSpectrum], path: Path) -> None:
    """One row per (eps, mode): eps, mode number, growth rate, whether the x grid resolves the mode."""
    rows = [(eps, mode, rate, mode <= spectrum.n_resolved)
            for eps, spectrum in spectra.items() for mode, rate in zip(spectrum.mode_numbers, spectrum.rates)]
    np.savetxt(path, np.array(rows, dtype=float), delimiter=",", comments="",
               header="eps,mode_number,amplitude_growth_rate,resolved_on_grid", fmt=["%g", "%d", "%.12e", "%d"])


def save_json(data: dict, path: Path) -> None:
    Path(path).write_text(json.dumps(data, indent=2))


def save_figure(figure, path: Path) -> None:
    figure.savefig(path, dpi=160, bbox_inches="tight")
