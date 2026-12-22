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
    # the LF model is biased from what the assimilator is told, not from the hidden truth (the same when no
    # ``alpha_guess`` is given; v3.1.1)
    case = HeatCase(problem.name, problem, None, {"alpha": told * (1 + bias)}, amps, alpha, (g0, g1), kind)
    times = read_from + (t_final - read_from) * (np.arange(readings) + 1) / readings
    grid = np.linspace(0.0, 1.0, 257)
    top = float(np.max(np.abs(case.truth_on(grid, np.array([0.0, t_final])))))
    case.obs = sample(case.truth, layout(kind, sensors, seed=seed), times, noise * top,
                      seed=seed if noise_seed is None else noise_seed)
    return case


# --- advection: an exact truth for an equation without an assimilation method of its own -------------------


@dataclass
class AdvectionCase:
    """``u_t + c u_x = 0``, periodic on [0, 1] (v3.10.0). The truth is the initial Fourier series carried along."""

    name: str
    problem: PDEProblem  # what the assimilator sees: no exact solution, a background initial guess
    obs: ObservationSet
    lf_coefficients: dict
    sines: np.ndarray = field(repr=False)  # hidden: the truth's initial amplitudes
    cosines: np.ndarray = field(repr=False)
    c: float = 1.0
    layout: str = "uniform"

    def truth(self, x, t) -> np.ndarray:
        """The hidden reference field at points (x, t) (scoring only)."""
        x, t = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(t, dtype=float))
        out = np.zeros(x.shape)
        for k, (a, b) in enumerate(zip(self.sines, self.cosines), start=1):
            angle = 2 * math.pi * k * (x - self.c * t)
            out = out + a * np.sin(angle) + b * np.cos(angle)
        return out

    def truth_on(self, x: np.ndarray, times: np.ndarray) -> np.ndarray:
        tt, xx = np.meshgrid(times, x, indexing="ij")
        return self.truth(xx, tt)

    def score(self, result) -> dict:
        truth = self.truth_on(result.x, result.times)
        return {"space_time": relative_l2(result.u, truth), "final": relative_l2(result.u[-1], truth[-1])}


def advection_case(seed: int = 0, sensors: int = 3, kind: str = "uniform", c: float = 1.0, bias: float = 0.05,
                   t_final: float = 1.0, modes: int = 4, background_error: float = 0.3, noise: float = 0.01,
                   readings: int = 20) -> AdvectionCase:
    """One advection exam: amplitudes N(0, 1 / k), a background with errors N(0, background_error / k), the true
    speed, and an LF model that carries the background at ``c (1 + bias)``."""
    if kind not in LAYOUTS:
        raise ValueError(f"layout must be one of {LAYOUTS}")
    rng = np.random.default_rng(seed)
    k = np.arange(1, modes + 1)
    sines, cosines = rng.normal(0.0, 1.0 / k), rng.normal(0.0, 1.0 / k)
    told_s = sines + rng.normal(0.0, background_error / k)
    told_c = cosines + rng.normal(0.0, background_error / k)
    terms = " + ".join(f"({float(a)!r})*sin({2 * kk}*pi*x) + ({float(b)!r})*cos({2 * kk}*pi*x)"
                       for kk, a, b in zip(k, told_s, told_c))
    problem = PDEProblem(kind="advection", domain=[(0.0, 1.0)], t_final=t_final, coefficients={"c": c},
                         boundary="periodic", initial=terms, name=f"advection-da-{kind}-{sensors}-{seed}")
    case = AdvectionCase(problem.name, problem, None, {"c": c * (1 + bias)}, sines, cosines, c, kind)
    times = t_final * (np.arange(readings) + 1) / readings
    top = float(np.max(np.abs(case.truth(np.linspace(0.0, 1.0, 257), 0.0))))
    case.obs = sample(case.truth, layout(kind, sensors, seed=seed), times, noise * top, seed=seed)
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


# --- 2-D Kolmogorov flow: the truth is a fine pseudo-spectral run the assimilator never gets ------------------


@dataclass
class KolmogorovCase:
    """Vorticity of 2-D Kolmogorov flow on [0, 2 pi]^2. The truth is a 128 x 128 run from a spun-up state; the
    assimilator works on its own 64 x 64 model and gets only the background (large scales, with errors)."""

    name: str
    problem: PDEProblem
    obs: ObservationSet
    lf_coefficients: dict
    times: np.ndarray = field(repr=False)  # hidden: the truth's frames
    frames: np.ndarray = field(repr=False)  # hidden: (frames, 128, 128)
    Re: float = 1000.0
    layout: str = "uniform"

    def truth_at(self, times: np.ndarray) -> np.ndarray:
        """The hidden truth at the given times: a kept frame, or a short fine run on from the frame before."""
        from .kolmogorov import Grid

        out = []
        for t in np.asarray(times, dtype=float):
            i = int(np.argmin(np.abs(self.times - t)))
            if abs(self.times[i] - t) <= 1e-9:
                out.append(self.frames[i])
                continue
            i = int(np.searchsorted(self.times, t) - 1)
            if i < 0 or t > self.times[-1] + 1e-9:
                raise ValueError(f"no truth at t = {t}")
            out.append(Grid.for_problem(self.frames.shape[-1], self.problem).run(self.frames[i], [self.times[i], t])[-1])
        return np.stack(out)

    def score(self, result) -> dict:
        """Relative L2 errors on the resolved band of ``result``'s grid: over all frames, over the last window's
        frames (without its start: what the verdict speaks about), and of the velocity over all frames."""
        from . import kolmogorov_da as kd

        truth = self.truth_at(result.times)
        out = {"space_time": kd.score(truth, result.w, result.n), "velocity": kd.velocity_score(truth, result.w, result.n)}
        last = result.info.get("last_window")
        if last is not None:
            keep = result.times > last["t0"] + 1e-9
            out["last_window"] = kd.score(truth[keep], result.w[keep], result.n)
        return out


_SPUN_UP: dict = {}


def kolmogorov_state(seed: int = 0, Re: float = 1000.0, drag: float = 0.1, kf: int = 4) -> np.ndarray:
    """A statistically steady 128 x 128 vorticity field: 40 time units at 64 x 64 from a random field, then 5 at
    128 x 128 (about 10 s; kept per process)."""
    from .kolmogorov import Grid, random_field, resample

    key = (int(seed), float(Re), float(drag), int(kf))
    if key not in _SPUN_UP:
        coarse, fine = Grid(64, 1.0 / Re, drag, kf), Grid(128, 1.0 / Re, drag, kf)
        w = coarse.run(random_field(64, seed, size=3.0), [0.0, 40.0])[-1]
        _SPUN_UP[key] = fine.run(resample(w, 128), [0.0, 5.0])[-1]
    return _SPUN_UP[key].copy()


def layout_2d(kind: str, m: int, seed: int = 0) -> np.ndarray:
    """Sensor positions in [0, 2 pi)^2. ``uniform``: a jittered grid (round(sqrt m)^2 sensors); ``random``;
    ``eccentric``: a jittered grid squeezed into one quarter; ``occluded``: the jittered grid without the band
    0.35 < x / 2 pi < 0.75."""
    from .kolmogorov import L

    if kind not in LAYOUTS:
        raise ValueError(f"layout must be one of {LAYOUTS}")
    rng = np.random.default_rng(seed + 31)
    s = max(1, int(round(math.sqrt(m))))
    nodes = (np.arange(s) + 0.5) / s
    xx, yy = np.meshgrid(nodes, nodes)
    grid = np.c_[xx.ravel(), yy.ravel()] + rng.uniform(-0.3, 0.3, (s * s, 2)) / s
    if kind == "random":
        unit = rng.uniform(0.0, 1.0, (m, 2))
    elif kind == "eccentric":
        unit = 0.5 * grid
    elif kind == "occluded":
        kept = grid[(grid[:, 0] < 0.35) | (grid[:, 0] > 0.75)]
        unit = kept if kept.size else grid[:max(1, min(m, grid.shape[0]))]
    else:
        unit = grid
    return np.mod(unit, 1.0) * L


def kolmogorov_case(seed: int = 0, sensors: int = 144, kind: str = "uniform", Re: float = 1000.0,
                    t_final: float = 2.0, every: float = 0.1, noise: float = 0.01, background_error: float = 0.3,
                    known_k: int = 4, bias: float = 0.5, drag: float = 0.1, kf: int = 4,
                    noise_seed: int | None = None) -> KolmogorovCase:
    """One 2-D exam. Readings every ``every`` time units at every sensor (noise std ``noise`` x max|truth|); the
    background is the truth's initial field cut to |k| <= ``known_k`` with complex errors of ``background_error``
    of each coefficient, given as a formula; the LF model runs with Re_LF = Re / (1 + bias) on its own grid."""
    from scipy import fft as sfft

    from .kolmogorov import L, Grid

    w0 = kolmogorov_state(seed, Re, drag, kf)
    g = Grid(128, 1.0 / Re, drag, kf)
    # reading times every ``every`` up to t_final, and t_final itself: never past it (v3.1.1: t_final = 0.55
    # with every = 0.2 put a reading at 0.6, outside the problem)
    count = int(math.floor(t_final / every + 1e-9))
    times = np.round(every * np.arange(count + 1), 12)
    times = times[times <= t_final * (1 + 1e-12)]
    if t_final - times[-1] > 1e-9 * max(1.0, t_final):
        times = np.append(times, t_final)
    frames = g.run(w0, times)
    rng = np.random.default_rng(seed + 1000)
    coef = sfft.rfft2(w0) / 128**2
    k = np.sqrt(g.k2)
    low = (k > 0) & (k <= known_k + 0.5)
    err = (rng.normal(size=coef.shape) + 1j * rng.normal(size=coef.shape)) / math.sqrt(2)
    guess = np.where(low, coef + background_error * np.abs(coef) * err, 0.0)
    terms = []
    ky_of = np.rint(np.fft.fftfreq(128, 1.0 / 128)).astype(int)
    for j, i in zip(*np.nonzero(guess)):
        kx, ky = int(i), int(ky_of[j])
        if kx == 0 and ky < 0:
            continue  # the mirror of a kept term
        c = 2.0 * guess[j, i]
        terms.append(f"({float(c.real)!r})*cos({kx}*x + {ky}*y) + ({float(-c.imag)!r})*sin({kx}*x + {ky}*y)")
    problem = PDEProblem(kind="kolmogorov", domain=[(0.0, L), (0.0, L)], boundary="periodic", t_final=t_final,
                         coefficients={"Re": Re, "drag": drag, "kf": kf}, initial=" + ".join(terms),
                         equation="w_t + u*w_x + v*w_y = (w_xx + w_yy)/Re - drag*w - kf*cos(kf*y)",
                         name=f"kolmogorov-da-{kind}-{sensors}-{seed}")
    positions = layout_2d(kind, sensors, seed)
    from .kolmogorov_da import operator

    H = operator(128, positions)
    read = times[1:]
    clean = np.concatenate([H @ frames[f].ravel() for f in range(1, times.size)])
    sigma = noise * float(np.max(np.abs(frames)))
    noise_rng = np.random.default_rng((seed if noise_seed is None else noise_seed) + 7919)
    obs = ObservationSet(np.tile(positions, (read.size, 1)), clean + noise_rng.normal(0.0, sigma, clean.size),
                         np.repeat(read, positions.shape[0]), sigma)
    return KolmogorovCase(problem.name, problem, obs, {"Re": Re / (1 + bias)}, times, frames, Re, kind)


# --- Rayleigh-Benard convection: The Well's DNS (or a small file of the same layout) as the hidden truth ------


@dataclass
class ConvectionCase:
    """Buoyancy readings from a Rayleigh-Benard trajectory; velocity and pressure stay hidden."""

    name: str
    problem: PDEProblem
    obs: ObservationSet
    source: str
    times: np.ndarray = field(repr=False)  # hidden: the frames' times
    frames: dict = field(repr=False)  # hidden: b, u, v (frames, nx, ny) on the data grid
    y: np.ndarray = field(repr=False)  # the data's y nodes
    Ra: float = 1e6
    layout: str = "uniform"
    lf_coefficients: dict = field(default_factory=dict)  # the LF model is told the problem's own Ra, Pr

    def truth_on(self, result) -> dict:
        """The hidden truth at ``result.times`` on the result's (LF) grid."""
        from .boussinesq import Channel
        from .convection_da import to_grid

        index = [int(np.argmin(np.abs(self.times - t))) for t in result.times]
        if any(abs(self.times[i] - t) > 1e-9 for i, t in zip(index, result.times)):
            raise ValueError("the truth is kept at the reading times only")
        ch = Channel.for_problem(result.x.size, result.y.size, self.problem)
        nx = self.frames["b"].shape[1]
        bottom, top = ch.bottom, ch.top
        return {"b": to_grid(self.frames["b"][index], nx, self.y, ch, (bottom, top)),
                "u": to_grid(self.frames["u"][index], nx, self.y, ch, (0.0, 0.0)),
                "v": to_grid(self.frames["v"][index], nx, self.y, ch, (0.0, 0.0))}

    def score(self, result) -> dict:
        from .convection_da import score

        return score(result, self.truth_on(result))

    def with_sensor(self, obs: ObservationSet, point, seed: int = 0) -> ObservationSet:
        """``obs`` plus one more buoyancy sensor at ``point`` = (x, y), read from the hidden truth at every reading
        time with the same noise as the others (v3.5.0: the exam's "install it and measure again")."""
        from . import the_well
        from .convection_da import operator

        x0, y0 = float(point[0]), float(point[1])
        nx = self.frames["b"].shape[1]
        x = np.arange(nx) * the_well.LX / nx
        pad_plates = self.y[0] > 1e-12 and self.y[-1] < the_well.LY - 1e-12
        ys = np.r_[0.0, self.y, the_well.LY] if pad_plates else np.asarray(self.y)
        H = operator(x, ys, the_well.LX, np.array([[x0, y0]]))
        c = self.problem.coefficients
        times = np.unique(np.round(obs.times, 12))
        index = [int(np.argmin(np.abs(self.times - t))) for t in times]
        clean = []
        for k in index:
            f = self.frames["b"][k]
            field = np.concatenate([np.full((nx, 1), c["bottom"]), f, np.full((nx, 1), c["top"])], axis=1) if pad_plates else f
            clean.append(float((H @ field.ravel())[0]))
        sigma = float(np.median(obs.sigma()))
        rng = np.random.default_rng(seed + 104729 + int(1000 * x0) * 7 + int(1000 * y0))
        values = np.asarray(clean) + rng.normal(0.0, sigma, len(clean))
        coords = np.vstack([obs.coords, np.tile([x0, y0], (len(times), 1))])
        noise = obs.noise_std if np.ndim(obs.noise_std) == 0 else np.r_[obs.sigma(), np.full(len(times), sigma)]
        return ObservationSet(coords, np.r_[obs.values, values], np.r_[obs.times, times], noise, obs.variables,
                              dict(obs.meta))


def layout_box(kind: str, m: int, seed: int = 0, Lx: float = 4.0, Ly: float = 1.0, margin: float = 0.04) -> np.ndarray:
    """Sensor positions in [0, Lx) x [margin, Ly - margin]. ``uniform``: a jittered grid about Lx/Ly times wider
    than tall; ``random``; ``eccentric``: the grid squeezed into the left quarter; ``occluded``: the grid without
    the band 0.35 Lx < x < 0.75 Lx."""
    if kind not in LAYOUTS:
        raise ValueError(f"layout must be one of {LAYOUTS}")
    if m < 1:
        raise ValueError("need at least one sensor")
    rng = np.random.default_rng(seed + 61)
    rows = max(1, int(round(math.sqrt(m * Ly / Lx))))
    cols = max(1, int(round(m / rows)))
    gx, gy = np.meshgrid((np.arange(cols) + 0.5) / cols, (np.arange(rows) + 0.5) / rows, indexing="ij")
    grid = np.c_[gx.ravel(), gy.ravel()]
    grid = grid + rng.uniform(-0.3, 0.3, grid.shape) / np.array([cols, rows])
    if kind == "random":
        grid = rng.uniform(0.0, 1.0, (m, 2))
    elif kind == "eccentric":
        grid = np.c_[0.25 * grid[:, 0], grid[:, 1]]
    elif kind == "occluded":
        kept = grid[(grid[:, 0] < 0.35) | (grid[:, 0] > 0.75)]
        grid = kept if kept.size else grid[:max(1, min(m, grid.shape[0]))]
    grid[:, 1] = np.clip(grid[:, 1], 0.0, 1.0)
    return np.c_[np.mod(grid[:, 0], 1.0) * Lx, margin + grid[:, 1] * (Ly - 2 * margin)]


def synthetic_convection_file(Ra: float = 1e6, folder: str | None = None, fine: bool | None = None) -> str:
    """A cached file in The Well's layout from the own solver: 128 x 65 up to Ra 1e7 (about half a minute the
    first time), 256 x 129 above (128 x 65 blows up at Ra 1e8; about three minutes). 40 time units. Stands in
    for The Well where its files cannot be downloaded (the cloud CI). ``fine=True`` forces 256 x 129: the truth
    for a 128 x 65 LF must be finer than the LF itself (v3.3.0)."""
    import os
    from pathlib import Path
    from uuid import uuid4

    from .the_well import write_synthetic

    base = Path(folder or os.environ.get("PDE_AGENT_CACHE") or Path.home() / ".pde_agent" / "cache")
    fine = Ra > 1.01e7 if fine is None else bool(fine)
    nx, ny = (256, 129) if fine else (128, 65)
    tag = "fine_" if fine else ""
    path = base / f"rayleigh_benard_synthetic_{tag}Rayleigh_{Ra:g}_Prandtl_1.hdf5"
    if not path.exists():
        tmp = path.with_suffix(f".part.{os.getpid()}.{uuid4().hex[:8]}")
        write_synthetic(tmp, Ra=Ra, frames=161, nx=nx, ny=ny)
        tmp.replace(path)
    return str(path)


def convection_case(path: str | None = None, trajectory: int = 0, start: float = 20.0, end: float = 30.0,
                    sensors: int = 64, kind: str = "uniform", noise: float = 0.01, seed: int = 0,
                    y_kind: str | None = None, Ra: float = 1e6) -> ConvectionCase:
    """One exam: buoyancy readings at every frame in (start, end] (The Well: every 0.25), noise std ``noise`` x
    the plate difference. ``path`` is a Well file; without it, a synthetic file from the own solver (``Ra``)."""
    from . import the_well
    from .convection_da import operator

    path = path or synthetic_convection_file(Ra, fine=True)  # finer than any LF the agent may refine to (v3.3.0)
    info = the_well.open_file(path)
    if not 0 <= trajectory < info.trajectories:
        raise ValueError(f"the file has trajectories 0..{info.trajectories - 1}")
    sel = np.nonzero((info.times > start + 1e-9) & (info.times <= end + 1e-9))[0]
    if sel.size == 0:
        raise ValueError(f"no frames in ({start}, {end}]; the file covers {info.times[0]}..{info.times[-1]}")
    y, _, _ = the_well.y_nodes(path, trajectory, int(sel[-1]), y_kind)
    first = the_well.read(path, trajectory, [0], velocity=False)["b"][0]
    bottom, top = the_well.plates(first, y)
    data = the_well.read(path, trajectory, sel)
    x = np.arange(info.nx) * the_well.LX / info.nx
    positions = layout_box(kind, sensors, seed)
    pad_plates = y[0] > 1e-12 and y[-1] < the_well.LY - 1e-12
    ys = np.r_[0.0, y, the_well.LY] if pad_plates else np.asarray(y)
    H = operator(x, ys, the_well.LX, positions)
    readings = []
    for f in data["b"]:
        field = np.concatenate([np.full((info.nx, 1), bottom), f, np.full((info.nx, 1), top)], axis=1) if pad_plates else f
        readings.append(H @ field.ravel())
    clean = np.concatenate(readings)
    sigma = noise * abs(bottom - top)
    rng = np.random.default_rng(seed + 7919)
    times = info.times[sel]
    obs = ObservationSet(np.tile(positions, (times.size, 1)), clean + rng.normal(0.0, sigma, clean.size),
                         np.repeat(times, positions.shape[0]), sigma, ("b",))
    problem = PDEProblem(kind="rayleigh_benard", domain=[(0.0, the_well.LX), (0.0, the_well.LY)], boundary="channel",
                         t_final=float(times[-1]), components=("b", "u", "v", "p"),
                         coefficients={"Ra": info.Ra, "Pr": info.Pr, "bottom": bottom, "top": top},
                         equation="b_t + u.grad b = lap(b)/sqrt(Ra Pr); u_t + u.grad u + grad p = lap(u)/sqrt(Ra/Pr) + b e_y",
                         name=f"rb-Ra{info.Ra:g}-{kind}-{len(positions)}-traj{trajectory}")
    return ConvectionCase(problem.name, problem, obs, str(path), times, {k: data[k] for k in ("b", "u", "v")}, y,
                          info.Ra, kind)
