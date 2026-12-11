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
              readings: int = 20, ends: tuple[float, float] = (0.2, -0.1)) -> HeatCase:
    """One exam. ``noise`` is the reading std relative to max|truth|; ``readings`` per sensor, equally spaced in (0, T]."""
    if kind not in LAYOUTS:
        raise ValueError(f"layout must be one of {LAYOUTS}")
    rng = np.random.default_rng(seed)
    k = np.arange(1, modes + 1)
    amps = rng.normal(0.0, 1.0 / k)
    guess = amps + rng.normal(0.0, background_error / k)
    g0, g1 = ends
    terms = " + ".join(f"({float(c)!r})*sin({kk}*pi*x)" for kk, c in zip(k, guess))
    problem = PDEProblem(kind="heat", domain=[(0.0, 1.0)], t_final=t_final, coefficients={"alpha": alpha},
                         boundary_value=f"{g0!r} + ({g1 - g0!r})*x", initial=f"{g0!r} + ({g1 - g0!r})*x + {terms}",
                         name=f"heat-da-{kind}-{sensors}-{seed}")
    case = HeatCase(problem.name, problem, None, {"alpha": alpha * (1 + bias)}, amps, alpha, (g0, g1), kind)
    times = t_final * (np.arange(readings) + 1) / readings
    grid = np.linspace(0.0, 1.0, 257)
    top = float(np.max(np.abs(case.truth_on(grid, np.array([0.0, t_final])))))
    case.obs = sample(case.truth, layout(kind, sensors, seed=seed), times, noise * top, seed=seed)
    return case
