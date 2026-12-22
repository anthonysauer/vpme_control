"""Feedback policies: networks that map the measured field E(x) to an external field H(x).

A network is an object with two methods,

    init(key)               -> weights (a tree of real arrays)
    __call__(weights, E)    -> H, both real arrays on the x grid

It has no bias terms, so a vanishing field gives a vanishing output, and its last linear map starts at zero, so an
untrained network applies no control.  `control.NeuralFeedback` turns a network and its weights into a control.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class FourierNeuralOperator:
    """`layers` Fourier layers acting on `width` channels (functions on the grid),

        v  <-  activation(W v + F^-1[R_k F[v]_k]),

    with a real matrix W applied at every grid point and a complex matrix R_k for each mode k = 0..modes; higher
    modes pass through W alone.  E is lifted to the channels and the channels are projected to H by pointwise
    linear maps.  Every operation commutes with shifts of the grid, and the weights do not depend on the grid size.
    With the identity as activation the network is linear: one gain per mode."""

    width: int = 16
    layers: int = 3
    modes: int = 24
    activation: Callable = jax.nn.gelu

    def init(self, key):
        keys = jax.random.split(key, 2 * self.layers + 1)
        scale = (2 * self.width) ** -0.5
        return dict(
            lift=jax.random.normal(keys[0], (self.width,)),
            layers=[dict(pointwise=scale * jax.random.normal(k1, (self.width, self.width)),
                         spectral=scale * jax.random.normal(k2, (2, self.modes + 1, self.width, self.width)))
                    for k1, k2 in zip(keys[1::2], keys[2::2])],  # spectral holds the real and imaginary parts of R
            project=jnp.zeros(self.width),
        )

    def __call__(self, weights, field):
        n = field.shape[0]
        if self.modes >= n // 2:
            raise ValueError(f"a grid of {n} points cannot represent {self.modes} modes")
        v = field[:, None] * weights["lift"]  # shape (n, width)
        for layer in weights["layers"]:
            real, imaginary = layer["spectral"]
            spectrum = jnp.fft.rfft(v, axis=0)[: self.modes + 1]
            convolved = jnp.fft.irfft(jnp.einsum("kij,kj->ki", real + 1j * imaginary, spectrum), n=n, axis=0)
            v = self.activation(v @ layer["pointwise"].T + convolved)
        return v @ weights["project"]


@dataclass(frozen=True)
class FourierMLP:
    """A fully connected network on the Fourier coefficients of modes 1..modes: their real and imaginary parts in,
    those of H out.  Unlike the Fourier neural operator it mixes the modes freely, so it does not commute with
    shifts of the grid; it has to learn that from data."""

    modes: int = 24
    hidden: tuple[int, ...] = (128, 128, 128)
    activation: Callable = jax.nn.gelu

    def init(self, key):
        sizes = (2 * self.modes, *self.hidden)
        keys = jax.random.split(key, len(self.hidden))
        hidden = [jax.random.normal(k, (rows, columns)) * columns ** -0.5
                  for k, columns, rows in zip(keys, sizes, sizes[1:])]
        return hidden + [jnp.zeros((2 * self.modes, sizes[-1]))]

    def __call__(self, weights, field):
        n = field.shape[0]
        if self.modes >= n // 2:
            raise ValueError(f"a grid of {n} points cannot represent {self.modes} modes")
        coefficients = jnp.fft.rfft(field, norm="forward")[1: self.modes + 1]
        h = jnp.concatenate([coefficients.real, coefficients.imag])
        for matrix in weights[:-1]:
            h = self.activation(matrix @ h)
        real, imaginary = jnp.split(weights[-1] @ h, 2)
        spectrum = jnp.zeros(n // 2 + 1, dtype=complex).at[1: self.modes + 1].set(real + 1j * imaginary)
        return jnp.fft.irfft(spectrum, n=n, norm="forward")
