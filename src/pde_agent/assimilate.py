"""Multi-fidelity sparse data assimilation without a high-fidelity full field (1-D heat equation so far).

What an assimilator gets: the problem as a solver sees it (the equation, its coefficients, boundary data,
a background guess of the initial data; never ``exact``), a low-fidelity (LF) prior, and sparse noisy
sensor readings (``observation.ObservationSet``). What it returns: the field on a finer space-time grid.

The LF prior is an independent cheap solve (``low_fidelity``): a coarse grid, and the coefficients of the
LF model, which may differ from the true ones (a biased diffusivity). It is never made by blurring or
sub-sampling a reference field.

Methods (``ASSIMILATORS``):

- ``lf``: the LF prior, interpolated to the grid (what one has without sensors);
- ``interp``: the sensors alone, interpolated in x (with the boundary data) and in t;
- ``gappy_pod``: Gappy POD in the LF subspace: the basis comes from an ensemble of LF runs from perturbed
  initial data, fitted to the readings with column normalisation and a ridge; it cannot leave the LF
  model's dynamics, so a biased LF model leaves a bias (the baseline that shows it);
- ``mfvar``: multi-fidelity variational assimilation: on the fine grid, the least-squares fit of
  ``|H u - y|^2 / sigma_y^2 + |W (u0 - I(u_LF)0)|^2 / sigma_b^2 + |N(u)|^2 / sigma_pde^2 + |B(u) - g|^2 / sigma_bc^2``
  with ``N`` the Crank-Nicolson residual of the heat equation and ``W`` an H1 weight on the initial
  correction (rough corrections are what going back in time cannot tell apart), plus a faint pull to the
  LF field everywhere that only keeps the system regular. The equation is linear, so this is one sparse
  linear least-squares solve. The initial data are not imposed: the sensors and the prior decide them.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import scipy.sparse as sparse
from scipy.interpolate import PchipInterpolator
from scipy.sparse.linalg import spsolve

from .observation import ObservationSet, check_inside, operator, split_loso
from .problem import PDEProblem, _names
from .solvers import builtin_registry

LF_METHOD = "heat.bdf2"  # L-stable: rough background data do not ring on the coarse grid
DEFAULTS = {
    "n": 64,  # fine-grid intervals in x
    "nt": 64,  # fine-grid time steps over [0, t_final]
    "lf_n": 16,  # LF grid intervals
    "sigma_b": 0.5,  # prior std of the correction to the LF initial data, relative to the field's scale
    "faint": 1e-3,  # weight of the pull to the LF field at later times (keeps the system regular)
    "sigma_pde": 1e-4,  # std of the equation's residual per step (in u), relative to the scale
    "sigma_bc": 1e-6,  # std of the boundary misfit, relative to the scale
    "sigma_floor": 1e-3,  # smallest reading std used, relative to the scale (exact readings are still fitted softly)
    "ensemble": 40,  # LF runs for the Gappy POD basis
    "modes": 8,  # sine modes perturbed in the ensemble's initial data
    "energy": 0.9999,  # POD energy kept
    "ridge": 1e-8,  # smallest Gappy POD ridge tried (relative to the largest squared singular value); GCV picks it
}


@dataclass
class LowFidelity:
    """An LF run: ``u[n, i]`` at ``times[n]`` on the coarse nodes ``x``."""

    x: np.ndarray
    times: np.ndarray
    u: np.ndarray
    n: int
    coefficients: dict
    method: str = LF_METHOD
    work: float = 0.0

    def on(self, x: np.ndarray) -> np.ndarray:
        """Linear interpolation to the nodes ``x`` at every time level."""
        return np.stack([np.interp(x, self.x, row) for row in self.u])


@dataclass
class AssimilationResult:
    method: str
    x: np.ndarray
    times: np.ndarray
    u: np.ndarray  # u[n, i] at times[n], x[i]
    lf: np.ndarray | None = None
    runtime: float = 0.0
    obs_misfit: float | None = None  # rms of (H u - y) / sigma over the readings
    pde_residual: float | None = None  # rms Crank-Nicolson residual per step, relative to the field's scale
    info: dict = field(default_factory=dict)
    std: np.ndarray | None = None  # the ensemble's spread at every point, for methods that carry one (v3.10.0)

    @property
    def final(self) -> np.ndarray:
        return self.u[-1]

    def at(self, x: np.ndarray, t: np.ndarray) -> np.ndarray:
        """The field at points (x, t), interpolated (bilinear) from the grid."""
        x, t = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(t, dtype=float))
        obs = ObservationSet(x.reshape(-1, 1), np.zeros(x.size), t.reshape(-1))
        return (operator(self.x, obs, self.times) @ self.u.reshape(-1)).reshape(x.shape)


# --- set-up --------------------------------------------------------------------------------------------


def _check(problem: PDEProblem, obs: ObservationSet) -> PDEProblem:
    view = problem.for_solver()  # an assimilator never sees the exact solution
    if view.kind != "heat" or view.dim != 1 or view.boundary != "dirichlet" or not view.time_dependent:
        raise ValueError("assimilation so far takes 1-D heat problems with Dirichlet boundaries")
    if not view.coefficients.get("alpha", 1.0) > 0:  # v3.1.1: checked here too, not only by the solver's own route
        raise ValueError("the diffusivity alpha must be positive")
    if obs.dim != 1 or obs.times is None:
        raise ValueError("readings need x and t")
    check_inside(obs, view.domain, view.t_final)
    if not view.has_field("initial"):
        raise ValueError("the LF model needs a background guess of the initial data (problem.initial)")
    return view


def grid(problem: PDEProblem, n: int, nt: int) -> tuple[np.ndarray, np.ndarray]:
    a, b = problem.domain[0]
    return np.linspace(a, b, int(n) + 1), np.linspace(0.0, problem.t_final, int(nt) + 1)


def lf_problem(problem: PDEProblem, coefficients: dict | None = None, initial=None) -> PDEProblem:
    """The problem the LF model solves: its own ``coefficients`` over the problem's, and other initial data
    (values on equally spaced nodes) if ``initial`` is given."""
    view = problem.for_solver()
    data = view.to_dict()
    data["exact"] = None
    changed = {k for k, v in (coefficients or {}).items() if view.coefficients.get(k) != float(v)}
    if changed:
        # only the equation's coefficients change: data that name a coefficient (a manufactured source such as
        # alpha*pi**2*sin(pi*x), a boundary value) keep the problem's values (v3.1.1: they took the LF ones)
        for name in ("source", "boundary_value", "initial", "initial_velocity"):
            text = data.get(name)
            if isinstance(text, str) and _names(text) & changed:
                data[name] = str(view.expr(name))
    data["coefficients"] = {**data["coefficients"], **(coefficients or {})}
    if initial is not None:
        data["initial"], data["initial_x"] = list(np.asarray(initial, dtype=float)), None
    return PDEProblem.from_dict(data)


def low_fidelity(problem: PDEProblem, times: np.ndarray, n: int = DEFAULTS["lf_n"],
                 coefficients: dict | None = None, initial=None, method: str = LF_METHOD) -> LowFidelity:
    """A cheap independent solve: the LF model (``coefficients`` over the problem's) on an n-interval grid.

    ``initial`` replaces the background initial data (an array on the coarse grid, for ensembles).
    The snapshots land on ``times`` (``save_times``), so the LF field needs no interpolation in time.
    """
    lf_view = lf_problem(problem, coefficients, initial)
    spec = builtin_registry().get(method)
    times = np.asarray(times, dtype=float)
    result = spec.run(lf_view, int(n), {"save_times": list(times)})
    by_time = dict(zip(result.snapshot_times, result.snapshots))
    rows = [by_time[t] if t in by_time else _nearest(by_time, t) for t in times]
    return LowFidelity(result.grid[0], times, np.stack(rows), int(n), dict(lf_view.coefficients), method,
                       float(result.work))


def _nearest(by_time: dict, t: float) -> np.ndarray:
    key = min(by_time, key=lambda s: abs(s - t))
    return by_time[key]


def _scale(*arrays: np.ndarray) -> float:
    top = max((float(np.max(np.abs(a))) for a in arrays if a is not None and np.size(a)), default=0.0)
    return top if top > 1e-12 else 1.0


# --- the methods ---------------------------------------------------------------------------------------


def _lf(ctx) -> np.ndarray:
    return ctx.lf_grid


def _interp(ctx) -> np.ndarray:
    """Sensors alone: PCHIP in x through the readings and the boundary values at each reading time, then linear in t."""
    view, obs, x, times = ctx.problem, ctx.obs, ctx.x, ctx.times
    g = view.fn("boundary_value")
    a, b = view.domain[0]
    levels = np.unique(np.round(obs.times, 12))
    frames = []
    for t in levels:
        pick = np.abs(obs.times - t) <= 1e-12 * max(1.0, abs(t))
        xs, ys = obs.coords[pick, 0], obs.values[pick]
        order = np.argsort(xs)
        xs, ys = xs[order], ys[order]
        ends = np.asarray(g(np.array([a, b]), 0.0, t), dtype=float) * np.ones(2)
        keep = (xs > a) & (xs < b)
        nodes = np.concatenate([[a], xs[keep], [b]])
        vals = np.concatenate([[ends[0]], ys[keep], [ends[1]]])
        nodes, idx = np.unique(nodes, return_index=True)
        frames.append(PchipInterpolator(nodes, vals[idx])(x))
    frames = np.array(frames)
    if levels.size == 1:
        return np.repeat(frames, times.size, axis=0)
    out = np.empty((times.size, x.size))
    for i in range(x.size):
        out[:, i] = np.interp(times, levels, frames[:, i])
    return out


def _gappy_pod(ctx) -> np.ndarray:
    """Gappy POD with a basis from an ensemble of LF runs (perturbed initial data, the LF model's coefficients)."""
    opts, view = ctx.options, ctx.problem
    rng = np.random.default_rng(int(opts.get("seed", 0)))
    lf = ctx.lf
    a, b = view.domain[0]
    xc = lf.x
    base = lf.u[0]
    amplitude = opts["sigma_b"] * ctx.scale
    members = [ctx.lf_grid.reshape(-1)]
    for _ in range(int(opts["ensemble"])):
        k = np.arange(1, int(opts["modes"]) + 1)
        c = rng.normal(0.0, amplitude / k)
        bump = (c[:, None] * np.sin(np.outer(k, np.pi * (xc - a) / (b - a)))).sum(axis=0)
        run = low_fidelity(view, ctx.times, lf.n, lf.coefficients, initial=base + bump)
        members.append(run.on(ctx.x).reshape(-1))
    snaps = np.array(members)
    mean = snaps.mean(axis=0)
    _, s, vt = np.linalg.svd(snaps - mean, full_matrices=False)
    energy = np.cumsum(s**2) / max(float(np.sum(s**2)), 1e-300)
    r = int(np.searchsorted(energy, opts["energy"]) + 1)
    r = max(1, min(r, len(ctx.obs) - 1, vt.shape[0]))
    phi = vt[:r].T
    A = ctx.H @ phi
    norms = np.linalg.norm(A, axis=0)
    norms[norms < 1e-300] = 1.0
    At = A / norms
    d = ctx.obs.values - ctx.H @ mean
    U, sv, Vt = np.linalg.svd(At, full_matrices=False)
    proj = U.T @ d
    rest = max(float(d @ d - proj @ proj), 0.0)  # the part of the readings no mode can reach (>= 0 up to rounding)
    m = len(ctx.obs)
    best = None
    top = float(sv[0]) ** 2 if sv.size and sv[0] > 0 else 1.0  # readings no mode reaches: any ridge (v3.1.1)
    for lam in opts["ridge"] * top * np.logspace(0, 8, 33):  # generalised cross-validation picks the ridge
        f = sv**2 / (sv**2 + lam)
        res = rest + float(np.sum(((1 - f) * proj) ** 2))
        gcv = m * res / max(m - float(np.sum(f)), 1e-12) ** 2
        if best is None or gcv < best[0]:
            best = (gcv, lam, f)
    _, lam, f = best
    # sv / (sv^2 + lam), not f / sv: the same where sv > 0, and 0 (not 0/0) for a direction no reading sees
    coef = (Vt.T @ (sv / (sv**2 + lam) * proj)) / norms
    ctx.info.update({"modes": r, "ensemble": len(members), "ridge": float(lam / top)})
    return (mean + phi @ coef).reshape(ctx.times.size, ctx.x.size)


def _cn_residual_matrix(view: PDEProblem, x: np.ndarray, times: np.ndarray):
    """``R u - r``: the Crank-Nicolson residual of u_t = alpha u_xx + f at the interior nodes of every step (in u)."""
    alpha = view.coefficients.get("alpha", 1.0)
    nx, nt = x.size, times.size - 1
    h, dt = x[1] - x[0], times[1] - times[0]
    m = nx - 2
    c = alpha * dt / (2 * h * h)
    # one step: (I - c D2) u^n - (I + c D2) u^{n-1}, D2 acting on all nodes (boundary nodes included as unknowns)
    rows = np.arange(m)
    inner = rows + 1
    def block(sign):
        # coefficients on the full node vector: centre 1 + sign*2c, neighbours -sign*c
        data = np.concatenate([np.full(m, -sign * c), np.full(m, 1 + sign * 2 * c), np.full(m, -sign * c)])
        cols = np.concatenate([inner - 1, inner, inner + 1])
        return sparse.csr_matrix((data, (np.tile(rows, 3), cols)), shape=(m, nx))
    new, old = block(+1.0), -block(-1.0)
    R = sparse.kron(sparse.eye(nt, nt + 1, k=1), new) + sparse.kron(sparse.eye(nt, nt + 1, k=0), old)
    f = view.fn("source")
    mids = 0.5 * (times[:-1] + times[1:])
    rhs = np.concatenate([dt * 0.5 * (np.asarray(f(x[1:-1], 0.0, t0), dtype=float) * np.ones(m)
                                     + np.asarray(f(x[1:-1], 0.0, t1), dtype=float) * np.ones(m))
                          for t0, t1 in zip(times[:-1], times[1:])]) if mids.size else np.zeros(0)
    return R.tocsr(), rhs


def prior_weights(x: np.ndarray, levels: int, scale: float, opts: dict):
    """Weights of the MF-VarDA prior: ``w0`` (L2 on the initial correction), ``smooth`` (on its slope, with the
    first-difference matrix ``D1``) and ``faint`` (on every point of the field)."""
    nx = x.size
    h, length = x[1] - x[0], x[-1] - x[0]
    sb = opts["sigma_b"] * scale
    w0 = math.sqrt(h / length) / sb
    D1 = sparse.diags([-np.ones(nx - 1), np.ones(nx - 1)], [0, 1], shape=(nx - 1, nx)) / h
    smooth = math.sqrt(2.0) * length / math.pi * w0
    faint = opts["faint"] * math.sqrt(1.0 / (nx * levels)) / sb
    return w0, smooth, faint, D1


def sigma_readings(obs: ObservationSet, scale: float, opts: dict) -> np.ndarray:
    """The reading std used in the fit: the stated noise, never below ``sigma_floor`` x scale."""
    return np.maximum(obs.sigma(), opts["sigma_floor"] * scale)


def _mfvar(ctx) -> np.ndarray:
    opts, view, x, times = ctx.options, ctx.problem, ctx.x, ctx.times
    nx, nl = x.size, times.size
    N = nx * nl
    scale = ctx.scale
    sigma_y = sigma_readings(ctx.obs, scale, opts)
    R, r = _cn_residual_matrix(view, x, times)
    # boundary rows
    g = view.fn("boundary_value")
    a, b = view.domain[0]
    ends = np.array([[float(v) for v in np.asarray(g(np.array([a, b]), 0.0, t), dtype=float) * np.ones(2)]
                     for t in times])
    bc_cols = np.concatenate([np.arange(nl) * nx, np.arange(nl) * nx + nx - 1])
    B = sparse.csr_matrix((np.ones(2 * nl), (np.arange(2 * nl), bc_cols)), shape=(2 * nl, N))
    bc = np.concatenate([ends[:, 0], ends[:, 1]])
    # the prior: the initial correction is smooth (an H1 penalty, ~ k^2 per sine mode, the ill-posed part of going
    # back in time) and of size sigma_b; later levels follow from the equation, with a faint pull to the LF field
    # that only keeps the system regular (the LF model's bias must not hold the answer back)
    w0, smooth, faint, D1 = prior_weights(x, nl, scale, opts)
    first = sparse.eye(nl, 1, format="csr").T  # picks time level 0
    lf0 = ctx.lf_grid[0]
    blocks = [
        (sparse.diags(1.0 / sigma_y) @ ctx.H, ctx.obs.values / sigma_y),
        (R / (opts["sigma_pde"] * scale), r / (opts["sigma_pde"] * scale)),
        (B / (opts["sigma_bc"] * scale), bc / (opts["sigma_bc"] * scale)),
        (sparse.kron(first, sparse.identity(nx)) * w0, lf0 * w0),
        (sparse.kron(first, D1) * smooth, (D1 @ lf0) * smooth),
        (sparse.identity(N, format="csr") * faint, ctx.lf_grid.reshape(-1) * faint),
    ]
    A = sparse.vstack([blk for blk, _ in blocks]).tocsc()
    rhs = np.concatenate([v for _, v in blocks])
    u = spsolve((A.T @ A).tocsc(), A.T @ rhs)
    ctx.info.update({"unknowns": N, "rows": A.shape[0]})
    return np.asarray(u).reshape(nl, nx)


ASSIMILATORS: dict[str, Callable] = {"lf": _lf, "interp": _interp, "gappy_pod": _gappy_pod, "mfvar": _mfvar}
METHOD_NAMES = {"lf": "纯低保真", "interp": "传感器插值", "gappy_pod": "LF 子空间 Gappy POD", "mfvar": "多保真变分同化"}


@dataclass
class _Context:
    problem: PDEProblem
    obs: ObservationSet
    x: np.ndarray
    times: np.ndarray
    lf: LowFidelity
    lf_grid: np.ndarray
    H: sparse.csr_matrix
    scale: float
    options: dict
    info: dict


def assimilate(problem: PDEProblem, obs: ObservationSet, method: str = "mfvar", lf: LowFidelity | None = None,
               lf_coefficients: dict | None = None, options: dict | None = None) -> AssimilationResult:
    """Reconstruct the field from the LF model, the readings and the equation.

    ``lf_coefficients`` are the LF model's coefficients (default: the problem's); ``lf`` a ready LF run on
    the fine grid's time levels. ``options`` override ``DEFAULTS`` (grid sizes, the weights).
    """
    if method not in ASSIMILATORS:
        raise ValueError(f"method must be one of {', '.join(ASSIMILATORS)}")
    start = time.perf_counter()
    view = _check(problem, obs)
    opts = {**DEFAULTS, **(options or {})}
    x, times = grid(view, opts["n"], opts["nt"])
    if lf is None:
        lf = low_fidelity(view, times, opts["lf_n"], lf_coefficients)
    elif lf.u.shape[0] != times.size or not np.allclose(lf.times, times):
        raise ValueError("the LF run must have a snapshot at every time level of the fine grid")
    lf_grid = lf.on(x)
    H = operator(x, obs, times)
    scale = _scale(lf_grid, obs.values)
    ctx = _Context(view, obs, x, times, lf, lf_grid, H, scale, opts,
                   {"lf_n": lf.n, "lf_coefficients": dict(lf.coefficients), "n": int(opts["n"]), "nt": int(opts["nt"]),
                    "scale": scale})
    u = ASSIMILATORS[method](ctx)
    result = AssimilationResult(method, x, times, u, lf_grid, info=ctx.info)
    sigma = sigma_readings(obs, ctx.scale, opts)
    result.obs_misfit = float(np.sqrt(np.mean(((H @ u.reshape(-1)) - obs.values) ** 2 / sigma**2)))
    R, r = _cn_residual_matrix(view, x, times)
    result.pde_residual = float(np.sqrt(np.mean((R @ u.reshape(-1) - r) ** 2))) / ctx.scale
    result.runtime = time.perf_counter() - start
    return result


def leave_one_out(problem: PDEProblem, obs: ObservationSet, method: str = "mfvar", lf: LowFidelity | None = None,
                  lf_coefficients: dict | None = None, options: dict | None = None) -> dict:
    """Leave each sensor out in turn and predict its readings: rms error, relative to the readings' rms.

    The evidence that needs no hidden truth (v2.8.0 builds the verdict on it). The LF run is shared.
    """
    view = _check(problem, obs)
    opts = {**DEFAULTS, **(options or {})}
    x, times = grid(view, opts["n"], opts["nt"])
    if lf is None:
        lf = low_fidelity(view, times, opts["lf_n"], lf_coefficients)
    errors, sizes, per_sensor = [], [], []
    for train, held in split_loso(obs):
        if len(train) == 0:
            continue
        fit = assimilate(view, train, method, lf=lf, options=opts)
        pred = fit.at(held.coords[:, 0], held.times)
        errors.append(pred - held.values)
        sizes.append(held.values)
        per_sensor.append({"x": float(held.coords[0, 0]),
                           "rmse": float(np.sqrt(np.mean((pred - held.values) ** 2)))})
    err = np.concatenate(errors) if errors else np.zeros(0)
    ref = np.concatenate(sizes) if sizes else np.zeros(0)
    rms = float(np.sqrt(np.mean(err**2))) if err.size else math.nan
    ref_rms = float(np.sqrt(np.mean(ref**2))) if ref.size else math.nan
    return {"rmse": rms, "relative": rms / ref_rms if ref_rms > 1e-300 else rms, "sensors": per_sensor}
