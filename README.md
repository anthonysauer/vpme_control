# vpme: two-stream instability with massless electrons, and its control

Solver, linear theory and control optimization for

    f_t + v f_x + (E + H) f_v = 0,      E = -U_x,      eps^2 U_xx = exp(U) - int f dv

on a periodic domain in x, where `H(t, x)` is an external control field.

## Layout

    vpme/
        solver.py        Params, Solver, Run: the JAX solver (one implementation for runs and for gradients)
        control.py       NoControl, StaticField, LinearFeedforward, ProportionalFeedback, NeuralFeedback,
                         FourierBasis
        policies.py      FourierNeuralOperator, FourierMLP: networks for NeuralFeedback
        dispersion.py    analytical growth rates of the two-beam equilibrium
        optimize.py      Objective, scan_plane, minimize_adam
        io.py            saving runs, tables and figures
        plotting.py      figures
    tests/               checks of the parts where an error would be silent (pytest, under a minute)
    two_stream.ipynb     driver notebook: epsilon sweep, growth rates, figures, static-field optimization
    train_feedback.ipynb driver notebook: random initial conditions and reference runs for feedback control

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
and the self-consistent field E(x) at that time, and returns the external field for the step, plus whatever state
it wants to carry.

```python
from typing import NamedTuple

class FieldFeedback(NamedTuple):
    """From time t_on, oppose the observed field."""
    gain: float
    t_on: float = 0.0

    def initial_state(self, solver, f0):
        return None

    def field(self, solver, state, t, E):
        return -self.gain * (t >= self.t_on) * E, state

solver.run(FieldFeedback(gain=0.9))
```

The fields of a `NamedTuple` control are inputs of the compiled solver: changing their values does not recompile,
and gradients flow to them. `LinearFeedforward` shows a control that carries state between steps.

**A new parameterization to optimize** is a function from parameters (any arrays, or a tuple/dict of arrays) to a
control:

```python
objective = vpme.Objective(solver, lambda gain: FieldFeedback(gain), control_weight=0.0)
cost, gradient = objective.cost_and_grad(0.5, horizon=19.0)
```

`objective.cost` is exactly `run.integrated_energy(horizon)` of the corresponding run (plus the control penalty), so
what is optimized is what the evaluation table reports.

**A network as the control, on random initial conditions.** A network has `init(key)` and
`__call__(weights, E)`; `NeuralFeedback` rescales its input to unit size, rescales the output back and removes its
mean. `sample_initial_condition` draws random phases on modes 1, 2, ... with the given amplitudes.

```python
import jax, numpy as np

amplitudes = np.full(16, 1e-6); amplitudes[0] = 1e-3          # modes 1..16
keys = jax.random.split(jax.random.key(0), 8)
batch = jax.vmap(lambda key: solver.sample_initial_condition(key, amplitudes, scale_spread=3.0))(keys)

network = vpme.FourierNeuralOperator(width=16, layers=3, modes=24)
weights = network.init(jax.random.key(1))                     # untrained: applies no control
objective = vpme.Objective(solver, lambda w: vpme.NeuralFeedback(network, w), control_weight=0.01, normalize=True)
cost, gradient = objective.cost_and_grad(weights, horizon=3.0, f0=batch)   # mean over the batch
```

`objective.evaluate(params, initial_conditions, horizons)` runs every initial condition to the end and returns
the cost over each horizon and the eruption time, one row per initial condition. The reference to compare a
network with is the constant-gain feedback `vpme.ProportionalFeedback(gain)`, H = -gain E.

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
`run.integrated_energy` agree to the last digit for the same control.
