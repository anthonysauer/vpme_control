# vpme: two-stream instability with massless electrons, and its control

Solver, linear theory and control optimization for

    f_t + v f_x + (E + H) f_v = 0,      E = -U_x,      eps^2 U_xx = exp(U) - int f dv

on a periodic domain in x, where `H(t, x)` is an external control field.

## Layout

    vpme/
        solver.py        Params, Solver, Run: the JAX solver (one implementation for runs and for gradients)
        control.py       NoControl, StaticField, LinearFeedforward, FourierBasis
        dispersion.py    analytical growth rates of the two-beam equilibrium
        optimize.py      Objective, scan_plane, minimize_adam
        io.py            saving runs, tables and figures
        plotting.py      figures
    tests/               checks of every building block (pytest, under a minute)
    two_stream.ipynb     driver notebook: epsilon sweep, growth rates, figures, static-field optimization

## Setup

    pip install -r requirements.txt
    pytest                      # from this folder

Open `two_stream.ipynb` from this folder so that `import vpme` resolves. In PyCharm, keep `vpme/` next to the
notebook (or mark this folder as a sources root).

## Using the package

```python
import vpme

solver = vpme.Solver(vpme.Params(eps=0.125))           # every other parameter has a default, see vpme.Params
free = solver.run()                                    # a Run: NumPy histories at t = 0, dt, ..., t_end
controlled = solver.run(vpme.LinearFeedforward())
print(free.summary())
print(free.eruption_time(), controlled.eruption_time(), controlled.integrated_energy(t_max=19))
```

`run.history` holds `electric_energy`, `control_energy`, `mode_amplitude`, `mass`, `total_energy`,
`poisson_residual`, `f_min` and `f_edge`. `solver.run(..., steps_per_frame=5)` also keeps `f(x, v)` every 5 steps in
`run.frames`.

## Extending it

**A new control** is a class with two methods; nothing in the solver changes. `field` receives the mid-step time
and the ion density at that time and returns the field for the step, plus whatever state it wants to carry.

```python
from typing import NamedTuple

class DensityFeedback(NamedTuple):
    """From time t_on, oppose the linearized field of the observed density."""
    gain: float
    t_on: float = 0.0

    def initial_state(self, solver, f0):
        return None

    def field(self, solver, state, t, rho):
        return -self.gain * (t >= self.t_on) * solver.linearized_field(rho - 1), state

solver.run(DensityFeedback(gain=1.0))
```

The fields of a `NamedTuple` control are inputs of the compiled solver: changing their values does not recompile,
and gradients flow to them. `LinearFeedforward` shows a control that carries state between steps.

**A new parameterization to optimize** is a function from parameters (any arrays, or a tuple/dict of arrays) to a
control:

```python
objective = vpme.Objective(solver, lambda gain: DensityFeedback(gain), control_weight=0.0)
cost, gradient = objective.cost_and_grad(0.5, horizon=19.0)
```

`objective.cost` is exactly `run.integrated_energy(horizon)` of the corresponding run (plus the control penalty), so
what is optimized is what the evaluation table reports.

**A new diagnostic** is one more entry in `Solver.diagnostics`; it then appears in `run.history` and in the saved
`diagnostics.npz` / `diagnostics.csv`.

**Another initial condition**: `solver.run(control, f0=...)`.

## Conventions

- Arrays are `f[ix, iv]`; `x = i dx`, `v` at cell centres of `[-v_max, v_max]`.
- One step is: half a step in x, field solve, full step in v with `E + H`, half a step in x. Histories are recorded
  at the end of each step.
- `transport="spectral"` (default) shifts by exact Fourier phases; `"linear"` uses linear interpolation. Use the
  spectral scheme for optimization: with linear interpolation the objective has a kink where the net field
  vanishes, and the interpolation error seeds the fast modes.
- Reverse-mode differentiation stores the state only every `steps_per_block` (25) steps, so optimization horizons
  are rounded up to whole blocks (multiples of 1.0 in time for `dt = 0.04`).
- Double precision is switched on when `vpme` is imported.

## Reproducibility

Unstable modes that the initial condition does not seed grow from roundoff (spectral transport) or from
interpolation error (linear transport). Whenever such a mode sets the eruption, eruption times and integrals across
the eruption differ between machines and library versions, by a few tenths of a time unit and tens of percent.
Every control that cancels the seeded mode well is in this regime at `eps = 0.125`: a change in the last bit of `H`
can change `J` by a factor of two, so differences of that size between such controls are not significant.

Within one process the code is deterministic: `objective.cost`, the values Adam reports and
`run.integrated_energy` agree to the last digit for the same control. The regression tests compare with the
original NumPy solver on a small grid, in the regime where the result does not depend on roundoff.
