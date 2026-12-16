"""Multi-fidelity variational assimilation for the viscous Burgers equation, and rolling short windows.

``u_t + u u_x = nu u_xx + f`` on an interval, Dirichlet data. The assimilator gets the equation with nu, the
boundary data, a background guess of the initial data and sparse readings; never the exact solution.

MF-VarDA is the same fit as for the heat equation (``assimilate``), with the equation's residual now
nonlinear: on the fine space-time grid, minimise

    |H u - y|^2 / sigma_y^2 + |N(u)|^2 / sigma_pde^2 + |B u - g|^2 / sigma_bc^2
      + prior on the initial correction (L2 + H1, as for heat) + a faint pull to the LF field

with ``N`` the Crank-Nicolson residual of Burgers (central flux ``(u^2)_x / 2``, central diffusion). It is a
nonlinear least-squares problem; Gauss-Newton with the sparse Jacobian solves it, each step one sparse
linear solve, with a backtracking line search. The start is the LF field.

The LF model is an independent cheap solve: a coarse grid, Rusanov flux, explicit steps, and the LF model's
viscosity (which may be biased). It never comes from a reference field.

Rolling windows (``rolling``): cut [0, T] into short windows; in each, restart the LF solver from the previous
window's analysis (array initial data) and assimilate that window's readings only. On a nonlinear problem a
long window starts Gauss-Newton from an LF field that has drifted far from the truth, and the whole period
rides on the initial data; short windows keep the start close and the problem nearly linear.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from .assimilate import (
    AssimilationResult,
    LowFidelity,
    _scale,
    prior_weights,
    sigma_readings,
)
from .observation import ObservationSet, check_inside, operator
from .problem import PDEProblem

DEFAULTS = {
    "n": 64,  # fine-grid intervals in x
    "nt": 64,  # fine-grid time steps per window
    "lf_n": 16,  # LF grid intervals
    "sigma_b": 0.5,  # prior std of the initial correction, relative to the scale
    "faint": 1e-3,  # pull to the LF field everywhere
    "sigma_pde": 1e-4,  # std of the equation's residual per step, relative to the scale
    "sigma_bc": 1e-6,
    "sigma_floor": 1e-3,
    "iterations": 40,  # Gauss-Newton steps at most
    "gn_tol": 1e-9,  # stop when the objective falls by less than this fraction
}
LF_CFL = 0.4


def _check(problem: PDEProblem, obs: ObservationSet) -> PDEProblem:
    view = problem.for_solver()  # an assimilator never sees the exact solution
    if view.kind != "burgers" or view.dim != 1 or view.boundary != "dirichlet" or not view.time_dependent:
        raise ValueError("Burgers assimilation takes 1-D viscous Burgers problems with Dirichlet boundaries")
    if "nu" not in view.coefficients:
        raise ValueError("the viscosity nu must be given (coefficients['nu'])")
    if not view.coefficients["nu"] >= 0:  # v3.1.1
        raise ValueError("the viscosity nu must not be negative")
    if obs.dim != 1 or obs.times is None:
        raise ValueError("readings need x and t")
    check_inside(obs, view.domain, view.t_final)
    if not view.has_field("initial"):
        raise ValueError("the LF model needs a background guess of the initial data (problem.initial)")
    return view


def _ends(view: PDEProblem, t: float) -> np.ndarray:
    a, b = view.domain[0]
    return np.asarray(view.fn("boundary_value")(np.array([a, b]), 0.0, t), dtype=float) * np.ones(2)


def low_fidelity(view: PDEProblem, times: np.ndarray, n: int, nu: float, u0: np.ndarray) -> LowFidelity:
    """The LF run: ``n`` intervals, Rusanov flux, central diffusion, explicit Euler steps that land on ``times``.

    ``u0`` are the initial values on the coarse nodes. Steps obey ``LF_CFL`` for both the flux and diffusion."""
    a, b = view.domain[0]
    x = np.linspace(a, b, int(n) + 1)
    h = x[1] - x[0]
    f = view.fn("source")
    u = np.array(u0, dtype=float)
    u[[0, -1]] = _ends(view, times[0])
    out = [u.copy()]
    t = float(times[0])
    work = 0.0
    for target in times[1:]:
        while t < target - 1e-14:
            speed = max(float(np.max(np.abs(u))), 1e-12)
            dt = min(LF_CFL * h / speed, LF_CFL * h * h / max(nu, 1e-12) / 2.0, target - t)
            flux = 0.5 * u * u
            ul, ur = u[:-1], u[1:]
            lam = np.maximum(np.abs(ul), np.abs(ur))
            face = 0.5 * (flux[:-1] + flux[1:]) - 0.5 * lam * (ur - ul)
            new = u.copy()
            new[1:-1] = (u[1:-1] - dt / h * (face[1:] - face[:-1])
                         + nu * dt / (h * h) * (u[2:] - 2 * u[1:-1] + u[:-2])
                         + dt * np.asarray(f(x[1:-1], 0.0, t), dtype=float))
            t += dt
            new[[0, -1]] = _ends(view, t)
            u = new
            work += x.size
        out.append(u.copy())
    return LowFidelity(x, np.asarray(times, dtype=float), np.stack(out), int(n), {"nu": float(nu)},
                       "burgers.lf_rusanov", work)


# --- the fit -------------------------------------------------------------------------------------------


class _Fit:
    """The objective's pieces on one window: the linear rows (readings, boundary, prior, faint pull) and the
    nonlinear Crank-Nicolson residual with its sparse Jacobian."""

    def __init__(self, view, obs, x, times, background0, lf_grid, scale, opts):
        self.view, self.x, self.times, self.opts = view, x, times, opts
        nx, nl = x.size, times.size
        self.nx, self.nl, self.m = nx, nl, nx - 2
        self.h, self.dt = x[1] - x[0], times[1] - times[0]
        self.nu = float(view.coefficients["nu"])
        self.scale = scale
        f = view.fn("source")
        src = np.stack([np.asarray(f(x[1:-1], 0.0, t), dtype=float) * np.ones(nx - 2) for t in times])
        self.src = 0.5 * self.dt * (src[1:] + src[:-1])  # trapezoid source per step
        N = nx * nl
        has = obs is not None
        sigma_y = sigma_readings(obs, scale, opts) if has else np.zeros(0)
        H = operator(x, obs, times) if has else sparse.csr_matrix((0, N))
        values = obs.values if has else np.zeros(0)
        ends = np.array([_ends(view, t) for t in times])
        bc_cols = np.concatenate([np.arange(nl) * nx, np.arange(nl) * nx + nx - 1])
        B = sparse.csr_matrix((np.ones(2 * nl), (np.arange(2 * nl), bc_cols)), shape=(2 * nl, N))
        w0, smooth, faint, D1 = prior_weights(x, nl, scale, opts)
        first = sparse.eye(nl, 1, format="csr").T
        sbc = opts["sigma_bc"] * scale
        blocks = [
            (sparse.diags(1.0 / sigma_y) @ H if has else H, values / sigma_y if has else values),
            (B / sbc, np.concatenate([ends[:, 0], ends[:, 1]]) / sbc),
            (sparse.kron(first, sparse.identity(nx)) * w0, background0 * w0),
            (sparse.kron(first, D1) * smooth, (D1 @ background0) * smooth),
            (sparse.identity(N, format="csr") * faint, lf_grid.reshape(-1) * faint),
        ]
        self.L = sparse.vstack([blk for blk, _ in blocks]).tocsr()
        self.l = np.concatenate([v for _, v in blocks])
        self.H, self.sigma_y, self.obs = H, sigma_y, obs
        self.w_pde = 1.0 / (opts["sigma_pde"] * scale)
        # the fixed parts of the residual Jacobian
        m = self.m
        E = sparse.csr_matrix((np.ones(m), (np.arange(m), np.arange(1, nx - 1))), shape=(m, nx))
        nt = nl - 1
        self.P1 = sparse.kron(sparse.eye(nt, nl, k=1), sparse.identity(m)).tocsr()
        self.P0 = sparse.kron(sparse.eye(nt, nl, k=0), sparse.identity(m)).tocsr()
        self.Dt = (sparse.kron(sparse.eye(nt, nl, k=1), E) - sparse.kron(sparse.eye(nt, nl, k=0), E)).tocsr()

    def _spatial(self, u: np.ndarray):
        """N(u) = (u^2)_x / 2 - nu u_xx at the interior nodes of every level, and its Jacobian (block diagonal)."""
        h, nu, m, nx, nl = self.h, self.nu, self.m, self.nx, self.nl
        um, uc, up = u[:, :-2], u[:, 1:-1], u[:, 2:]
        val = (up * up - um * um) / (4 * h) - nu * (up - 2 * uc + um) / (h * h)
        rows = np.tile(np.arange(m), 3)[None, :] + (np.arange(nl) * m)[:, None]
        cols = np.concatenate([np.arange(m), np.arange(1, m + 1), np.arange(2, m + 2)])[None, :] + \
            (np.arange(nl) * nx)[:, None]
        data = np.concatenate([-um / (2 * h) - nu / (h * h), np.full_like(uc, 2 * nu / (h * h)),
                               up / (2 * h) - nu / (h * h)], axis=1)
        J = sparse.csr_matrix((data.reshape(-1), (rows.reshape(-1), cols.reshape(-1))), shape=(nl * m, nl * nx))
        return val, J

    def residual(self, u: np.ndarray, jacobian: bool = True):
        """The Crank-Nicolson residual per step (in u) and, if asked, its Jacobian."""
        val, J = self._spatial(u)
        r = (u[1:, 1:-1] - u[:-1, 1:-1]) + 0.5 * self.dt * (val[1:] + val[:-1]) - self.src
        if not jacobian:
            return r.reshape(-1), None
        Jr = self.Dt + 0.5 * self.dt * ((self.P1 + self.P0) @ J)
        return r.reshape(-1), Jr.tocsr()

    def objective(self, u: np.ndarray) -> float:
        r, _ = self.residual(u, jacobian=False)
        lin = self.L @ u.reshape(-1) - self.l
        return float(lin @ lin) + float((self.w_pde * r) @ (self.w_pde * r))

    def solve(self, start: np.ndarray) -> tuple[np.ndarray, dict]:
        u = np.array(start, dtype=float)
        value = self.objective(u)
        LtL, Ltl = (self.L.T @ self.L).tocsc(), self.L.T @ self.l
        steps, converged = 0, False
        for steps in range(1, int(self.opts["iterations"]) + 1):
            r, Jr = self.residual(u)
            Jw = Jr * self.w_pde
            A = (LtL + Jw.T @ Jw).tocsc()
            g = (LtL @ u.reshape(-1) - Ltl) + Jw.T @ (self.w_pde * r)
            delta = -spsolve(A, g).reshape(u.shape)
            step = 1.0
            while step > 1e-4:
                trial = u + step * delta
                new = self.objective(trial)
                if new <= value:
                    break
                step *= 0.5
            else:
                break
            drop = (value - new) / max(value, 1e-300)
            u, value = trial, new
            if drop < self.opts["gn_tol"]:
                converged = True
                break
        return u, {"gauss_newton_steps": steps, "converged": converged, "objective": value}


@dataclass
class _Window:
    u: np.ndarray
    lf: np.ndarray
    info: dict


def _assimilate_window(view, obs, x, times, background0, lf_nu, opts) -> _Window:
    lf = low_fidelity(view, times, opts["lf_n"], lf_nu, np.interp(np.linspace(x[0], x[-1], int(opts["lf_n"]) + 1),
                                                                    x, background0))
    lf_grid = lf.on(x)
    scale = _scale(lf_grid, obs.values if obs is not None else None)
    fit = _Fit(view, obs, x, times, background0, lf_grid, scale, opts)
    start = lf_grid.copy()
    start[0] = background0
    u, info = fit.solve(start)
    info["scale"] = scale
    return _Window(u, lf_grid, info)


def _window_obs(obs: ObservationSet, t0: float, t1: float, first: bool) -> ObservationSet | None:
    """The readings in (t0, t1] ([t0, t1] for the first window); None when there are none."""
    eps = 1e-12 * max(1.0, abs(t1))
    keep = (obs.times <= t1 + eps) & ((obs.times > t0 + eps) | first & (obs.times >= t0 - eps))
    return obs.subset(keep) if np.any(keep) else None


def _finish(view, obs, method, x, times, u, lf, info, start, opts) -> AssimilationResult:
    result = AssimilationResult(method, x, times, u, lf, info=info)
    scale = info.get("scale") or _scale(u)
    sigma = sigma_readings(obs, scale, opts)
    H = operator(x, obs, times)
    result.obs_misfit = float(np.sqrt(np.mean(((H @ u.reshape(-1)) - obs.values) ** 2 / sigma**2)))
    fit = _Fit(view, None, x, times, u[0], u, scale, opts)
    r, _ = fit.residual(u, jacobian=False)
    result.pde_residual = float(np.sqrt(np.mean(r**2))) / scale
    result.runtime = time.perf_counter() - start
    return result


def assimilate_burgers(problem: PDEProblem, obs: ObservationSet, lf_coefficients: dict | None = None,
                       options: dict | None = None) -> AssimilationResult:
    """One window over [0, T]: MF-VarDA by Gauss-Newton (``nt`` fine steps over the whole period)."""
    start = time.perf_counter()
    view = _check(problem, obs)
    opts = {**DEFAULTS, **(options or {})}
    a, b = view.domain[0]
    x = np.linspace(a, b, int(opts["n"]) + 1)
    times = np.linspace(0.0, view.t_final, int(opts["nt"]) + 1)
    background0 = np.asarray(view.fn("initial")(x, 0.0, 0.0), dtype=float) * np.ones_like(x)
    lf_nu = float((lf_coefficients or {}).get("nu", view.coefficients["nu"]))
    w = _assimilate_window(view, obs, x, times, background0, lf_nu, opts)
    info = {**w.info, "windows": 1, "lf_n": int(opts["lf_n"]), "lf_coefficients": {"nu": lf_nu},
            "n": int(opts["n"]), "nt": int(opts["nt"])}
    return _finish(view, obs, "burgers_mfvar", x, times, w.u, w.lf, info, start, opts)


def rolling(problem: PDEProblem, obs: ObservationSet, windows: int = 4, lf_coefficients: dict | None = None,
            options: dict | None = None) -> AssimilationResult:
    """Rolling short windows: ``windows`` equal windows of ``nt`` fine steps each; each restarts the LF solver
    from the previous window's analysis at its end (array initial data) and assimilates its own readings."""
    start = time.perf_counter()
    view = _check(problem, obs)
    opts = {**DEFAULTS, **(options or {})}
    windows = max(1, int(windows))
    a, b = view.domain[0]
    x = np.linspace(a, b, int(opts["n"]) + 1)
    edges = np.linspace(0.0, view.t_final, windows + 1)
    lf_nu = float((lf_coefficients or {}).get("nu", view.coefficients["nu"]))
    background0 = np.asarray(view.fn("initial")(x, 0.0, 0.0), dtype=float) * np.ones_like(x)
    rows, lf_rows, all_times, per_window = [], [], [], []
    pieces = []
    for w in range(windows):
        t0, t1 = edges[w], edges[w + 1]
        times = np.linspace(t0, t1, int(opts["nt"]) + 1)
        part = _window_obs(obs, t0, t1, first=(w == 0))
        # the window's problem: the same equation; its initial data are the previous analysis (an array)
        data = view.to_dict()
        data["exact"] = None
        data["initial"], data["initial_x"] = list(background0), list(x)
        win_view = PDEProblem.from_dict(data)
        win = _assimilate_window(win_view, part, x, times, background0, lf_nu, opts)
        # the window's own fit, judged on its own trajectory (v3.1.1): its start is an analysis that may jump
        # from the previous window's end, so the joined field below carries one jump per window boundary, which
        # is no residual of the equation and no misfit of the readings
        pieces.append((part, times, win.u))
        keep = slice(0 if w == 0 else 1, None)
        rows.append(win.u[keep])
        lf_rows.append(win.lf[keep])
        all_times.append(times[keep])
        per_window.append({"t": [float(t0), float(t1)], "readings": len(part) if part is not None else 0, **win.info})
        background0 = win.u[-1].copy()
    u, lf, times = np.vstack(rows), np.vstack(lf_rows), np.concatenate(all_times)
    scale = max(float(w.get("scale", 1.0)) for w in per_window)
    info = {"windows": windows, "per_window": per_window, "scale": scale, "lf_n": int(opts["lf_n"]),
            "lf_coefficients": {"nu": lf_nu}, "n": int(opts["n"]), "nt": int(opts["nt"]) * windows,
            "gauss_newton_steps": sum(w["gauss_newton_steps"] for w in per_window)}
    result = _finish(view, obs, "burgers_rolling", x, times, u, lf, info, start, opts)
    sq_res = sq_fit = 0.0
    n_res = n_fit = 0
    for part, wtimes, wu in pieces:
        r, _ = _Fit(view, None, x, wtimes, wu[0], wu, scale, opts).residual(wu, jacobian=False)
        sq_res, n_res = sq_res + float(np.sum(r**2)), n_res + r.size
        if part is not None:
            sigma = sigma_readings(part, scale, opts)
            sq_fit += float(np.sum(((operator(x, part, wtimes) @ wu.reshape(-1)) - part.values) ** 2 / sigma**2))
            n_fit += len(part)
    if n_fit:
        result.obs_misfit = math.sqrt(sq_fit / n_fit)
    if n_res:
        result.pde_residual = math.sqrt(sq_res / n_res) / scale
    return result
