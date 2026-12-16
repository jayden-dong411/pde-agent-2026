"""Synthetic assimilation exams: a hidden high-fidelity truth, an honest LF model, sensors at a layout.

A heat case on [0, 1]: the truth is the exact series
``u = g0 + (g1 - g0) x + sum_k a_k exp(-alpha k^2 pi^2 t) sin(k pi x)``,
so no solver of the agent's makes it. The assimilator gets the equation with the true alpha, the boundary
values, and a background guess of the initial data (the amplitudes a_k with errors); the LF model runs that
guess on a coarse grid with a biased diffusivity ``alpha_LF = alpha (1 + bias)``. Sensors read the truth at
``times`` with Gaussian noise. The truth stays in ``HeatCase.truth`` and is only used to score.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .observation import LAYOUTS, ObservationSet, layout, relative_l2, sample
from .problem import PDEProblem


@dataclass
class HeatCase:
    name: str
    problem: PDEProblem  # what the assimilator sees: no exact solution, a background initial guess
    obs: ObservationSet
    lf_coefficients: dict
    amplitudes: np.ndarray = field(repr=False)  # hidden: the truth's a_k
    alpha: float = 0.05
    ends: tuple[float, float] = (0.0, 0.0)
    layout: str = "uniform"

    def truth(self, x, t) -> np.ndarray:
        """The hidden reference field at points (x, t) (scoring only)."""
        x, t = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(t, dtype=float))
        g0, g1 = self.ends
        out = g0 + (g1 - g0) * x
        for k, a in enumerate(self.amplitudes, start=1):
            out = out + a * np.exp(-self.alpha * (k * math.pi) ** 2 * t) * np.sin(k * math.pi * x)
        return out

    def truth_on(self, x: np.ndarray, times: np.ndarray) -> np.ndarray:
        tt, xx = np.meshgrid(times, x, indexing="ij")
        return self.truth(xx, tt)

    def score(self, result) -> dict:
        """Relative L2 errors of a reconstruction over the whole space-time grid and at the final time."""
        truth = self.truth_on(result.x, result.times)
        return {"space_time": relative_l2(result.u, truth), "final": relative_l2(result.u[-1], truth[-1])}


def heat_case(seed: int = 0, sensors: int = 6, kind: str = "uniform", alpha: float = 0.05, bias: float = 0.5,
              t_final: float = 0.5, modes: int = 6, background_error: float = 0.3, noise: float = 0.01,
              readings: int = 20, ends: tuple[float, float] = (0.2, -0.1), noise_seed: int | None = None,
              read_from: float = 0.0, alpha_guess: float | None = None) -> HeatCase:
    """One exam. ``noise`` is the reading std relative to max|truth|; ``readings`` per sensor, equally spaced in
    (read_from, T]. ``noise_seed`` (default: ``seed``) draws the noise alone, so the same truth can be read again
    with fresh noise. ``alpha_guess`` replaces the alpha the assimilator is told (for the inversion exams)."""
    if kind not in LAYOUTS:
        raise ValueError(f"layout must be one of {LAYOUTS}")
    rng = np.random.default_rng(seed)
    k = np.arange(1, modes + 1)
    amps = rng.normal(0.0, 1.0 / k)
    guess = amps + rng.normal(0.0, background_error / k)
    g0, g1 = ends
    terms = " + ".join(f"({float(c)!r})*sin({kk}*pi*x)" for kk, c in zip(k, guess))
    told = alpha if alpha_guess is None else float(alpha_guess)
    problem = PDEProblem(kind="heat", domain=[(0.0, 1.0)], t_final=t_final, coefficients={"alpha": told},
                         boundary_value=f"{g0!r} + ({g1 - g0!r})*x", initial=f"{g0!r} + ({g1 - g0!r})*x + {terms}",
                         name=f"heat-da-{kind}-{sensors}-{seed}")
    case = HeatCase(problem.name, problem, None, {"alpha": alpha * (1 + bias)}, amps, alpha, (g0, g1), kind)
    times = read_from + (t_final - read_from) * (np.arange(readings) + 1) / readings
    grid = np.linspace(0.0, 1.0, 257)
    top = float(np.max(np.abs(case.truth_on(grid, np.array([0.0, t_final])))))
    case.obs = sample(case.truth, layout(kind, sensors, seed=seed), times, noise * top,
                      seed=seed if noise_seed is None else noise_seed)
    return case


# --- viscous Burgers: an exact truth by the Cole-Hopf transform -------------------------------------------


@dataclass
class BurgersCase:
    """``u_t + u u_x = nu u_xx`` on [0, 1], u = 0 at both ends. The truth is exact (Cole-Hopf), not a solver's."""

    name: str
    problem: PDEProblem  # what the assimilator sees: no exact solution, a background initial guess
    obs: ObservationSet
    lf_coefficients: dict
    amplitudes: np.ndarray = field(repr=False)  # hidden: the truth's initial sine amplitudes
    nu: float = 0.03
    layout: str = "uniform"
    cosine: np.ndarray = field(default=None, repr=False)  # cosine coefficients of phi(x, 0)

    def __post_init__(self):
        if self.cosine is None:
            self.cosine = cole_hopf_coefficients(self.amplitudes, self.nu)

    def truth(self, x, t) -> np.ndarray:
        """u = -2 nu phi_x / phi, phi the heat solution from phi0 = exp(-int_0^x u0 / (2 nu)) (scoring only)."""
        x, t = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(t, dtype=float))
        shape = x.shape
        x, t = x.reshape(-1), t.reshape(-1)
        j = np.arange(self.cosine.size)
        out = np.empty(x.size)
        for start in range(0, x.size, 2048):  # chunks keep the (points x modes) matrices small
            xs, ts = x[start:start + 2048, None], t[start:start + 2048, None]
            decay = self.cosine * np.exp(-self.nu * (j * math.pi) ** 2 * ts)
            phi = np.sum(decay * np.cos(j * math.pi * xs), axis=1)
            phi_x = -np.sum(decay * (j * math.pi) * np.sin(j * math.pi * xs), axis=1)
            out[start:start + 2048] = -2.0 * self.nu * phi_x / phi
        return out.reshape(shape)

    def truth_on(self, x: np.ndarray, times: np.ndarray) -> np.ndarray:
        tt, xx = np.meshgrid(times, x, indexing="ij")
        return self.truth(xx, tt)

    def score(self, result) -> dict:
        truth = self.truth_on(result.x, result.times)
        return {"space_time": relative_l2(result.u, truth), "final": relative_l2(result.u[-1], truth[-1])}


def cole_hopf_coefficients(amplitudes: np.ndarray, nu: float, nodes: int = 4096) -> np.ndarray:
    """Cosine coefficients b_j of phi0(x) = exp(-int_0^x u0 / (2 nu)) on [0, 1] (DCT-I on ``nodes`` intervals),
    for u0 = sum a_k sin(k pi x). The series is cut where the coefficients fall below 1e-16 of the largest."""
    from scipy.fft import dct

    x = np.linspace(0.0, 1.0, nodes + 1)
    k = np.arange(1, len(amplitudes) + 1)
    integral = np.sum(np.asarray(amplitudes)[:, None] * (1 - np.cos(np.outer(k, math.pi * x))) / (k[:, None] * math.pi),
                      axis=0)
    exponent = -integral / (2 * nu)
    if exponent.max() - exponent.min() > 32:  # phi would span more than e^32: the series loses digits
        raise ValueError("initial data too large for this viscosity: the Cole-Hopf truth would lose precision")
    phi0 = np.exp(exponent - exponent.max())  # scaled: u does not depend on phi's size
    y = dct(phi0, type=1)
    b = y / nodes
    b[0] /= 2
    b[-1] /= 2
    keep = np.nonzero(np.abs(b) > 1e-16 * np.abs(b).max())[0]
    return b[: keep.max() + 1]


def burgers_case(seed: int = 0, sensors: int = 6, kind: str = "uniform", nu: float = 0.04, bias: float = 0.5,
                 t_final: float = 1.0, modes: int = 4, size: float = 1.5, background_error: float = 0.3,
                 noise: float = 0.01, readings: int = 40, noise_seed: int | None = None,
                 model_error: float = 0.0) -> BurgersCase:
    """One Burgers exam: initial data ``sum a_k sin(k pi x)`` with a_k ~ N(0, size / k); the assimilator is told
    the zero boundary data, a background guess (a_k with errors N(0, background_error x size / k)) and a
    viscosity ``nu (1 + model_error)`` (``model_error`` != 0: the assimilator's model is not the truth's); the LF
    model runs the guess with ``nu_LF = told nu x (1 + bias)`` on a coarse grid."""
    if kind not in LAYOUTS:
        raise ValueError(f"layout must be one of {LAYOUTS}")
    rng = np.random.default_rng(seed)
    k = np.arange(1, modes + 1)
    amps = rng.normal(0.0, size / k)
    guess = amps + rng.normal(0.0, background_error * size / k)
    terms = " + ".join(f"({float(c)!r})*sin({kk}*pi*x)" for kk, c in zip(k, guess))
    told = nu * (1 + model_error)
    problem = PDEProblem(kind="burgers", domain=[(0.0, 1.0)], t_final=t_final, coefficients={"nu": told},
                         boundary_value="0", initial=terms, equation="u_t + u*u_x = nu*u_xx + f",
                         name=f"burgers-da-{kind}-{sensors}-{seed}")
    case = BurgersCase(problem.name, problem, None, {"nu": told * (1 + bias)}, amps, nu, kind)
    times = t_final * (np.arange(readings) + 1) / readings
    grid = np.linspace(0.0, 1.0, 257)
    top = float(np.max(np.abs(case.truth_on(grid, np.array([0.0, t_final])))))
    case.obs = sample(case.truth, layout(kind, sensors, seed=seed), times, noise * top,
                      seed=seed if noise_seed is None else noise_seed)
    return case
