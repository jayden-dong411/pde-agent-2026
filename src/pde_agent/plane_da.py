"""Assimilation for any smooth 2-D time-dependent equation or small system on a box, periodic or with walls (v3.13.0; walls: v4.0.0).

The 1-D route (``ensemble_da``) moves 60 members by their own statistics. In 2-D the unknown initial field has a few
hundred modes, and 60 members see false correlations between far-away places that have to be cut off by hand
(localization). Here the equation runs in batches for next to nothing (``planes``), so there is a run for *every* mode:
the derivative of the readings by the modes is known, nothing is sampled, and nothing needs localizing.

1. the unknown is a correction to the background's initial data, in all Fourier modes up to wavenumber ``modes``, for
   every component. The prior std of wavenumber k falls like ``k^-decay``; its size and the decay are chosen by the
   readings (marginal likelihood);
2. Gauss-Newton: run the background plus correction and one bump per mode, solve the linear Bayes problem, repeat until
   it settles. A nonlinear equation is first asked to fit loosely, then to the noise;
3. the posterior covariance gives the std of the whole field. Every decay the readings cannot rule out gets a say: the
   spread is the largest of them, the distance to its own answer included.

The verdict is that of ``generic_verdict``, with the same evidence: sensors left out, the spread, the solver's own error,
and the check of the equation (``question``). Components that are never read are inferred through the equation, and
their error counts.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
import sympy as sp
from scipy.stats import chi2

from .equation_check import ALARM, BLIND, CLOSE, NAMED, OK, SURPRISE, UNCHECKED, WRONG, EquationCheck, Suspect
from .observation import ObservationSet, check_inside, relative_l2
from .planes import DERIVATIVES, SIZES, PlaneModel, PlaneReading, axis_points, converged_plane, read_plane, sides, symbol
from .problem import PDEProblem

DEFAULTS = {
    "modes": 8,  # largest wavenumber of the initial correction
    "nt": 32,  # time levels of the answer at least
    "grid": 32,  # points a side the uncertainty is worked out on
    "out": 64,  # points a side of the answer
    "newton": 12,
    "solver_tol": 1e-3,  # relative change of the background run that counts as converged
    "sigma_floor": 1e-3,
    "folds": 3,
    "lf_n": 12,  # points a side of the low-fidelity baseline
    "question": True,
}
DECAYS = (1.0, 1.5, 2.0, 2.5, 3.0, 4.0)
PLAUSIBLE = 6.0  # decays whose -2 log L is within this of the best one have a say in the spread
SCALES = np.geomspace(1e-3, 30.0, 41)
METHODS = ("ensemble", "interp", "lf")
STRIDE = 1.0
LOST, LOST_WORK = 4.0, 8  # an rms misfit beyond this is no fit; the grid may still grow this much for it, not more
SCAN = (0.25, 0.4, 0.5, 0.6, 0.7, 0.85, 1.0, 1.2, 1.5, 1.8, 2.2, 3.0)  # times the stated value of a coefficient
SCAN_WAVES = 5  # with the wavenumbers up to this
REFITS = 9
SECONDS = 40.0  # no new refit is started after this: the finding stands, only its explanation is less complete
CANDIDATES = 12  # positions a side tried for the next sensor


@dataclass
class PlaneResult:
    """``u[level, component, y, x]`` at ``times`` on the points ``x``, ``y`` (the far ends of a periodic
    direction, equal to the near ones, are not repeated; between walls the points are the middles of cells)."""

    method: str
    x: np.ndarray
    y: np.ndarray
    times: np.ndarray
    u: np.ndarray
    components: tuple[str, ...]
    std: np.ndarray | None = None
    lf: np.ndarray | None = None
    obs_misfit: float | None = None
    runtime: float = 0.0
    info: dict = field(default_factory=dict)


def equation_of(problem: PDEProblem) -> PlaneReading:
    if not problem.equation.strip():
        raise ValueError(f"不知道 {problem.kind} 是什么方程：请在题目里写出 equation")
    return read_plane(problem.equation, tuple(problem.for_solver().coefficients), problem.components)


def check(problem: PDEProblem, obs: ObservationSet) -> PDEProblem:
    view = problem.for_solver()
    if view.dim != 2 or not view.time_dependent or view.boundary not in ("periodic", "box"):
        raise ValueError("通用二维同化只支持二维时变方程，边界是周期的，或者每条边是固定值 / 给定热流（box）")
    if obs.dim != 2 or obs.times is None:
        raise ValueError("readings need x, y and t")
    check_inside(obs, view.domain, view.t_final)
    if not view.has_field("initial"):
        raise ValueError("the model needs a background guess of the initial data (problem.initial)")
    observed(view, obs)
    return view


def observed(view: PDEProblem, obs: ObservationSet) -> int:
    """The number of the component the readings are of; the first one unless ``obs.variables`` names another."""
    components = view.components or ("u",)
    name = obs.variables[0] if obs.variables else components[0]
    if name not in components:
        if len(components) > 1 and name != "u":
            raise ValueError(f"读数是 {name}，方程里只有 {'、'.join(components)}")
        return 0
    return components.index(name)


def wavevectors(modes: int) -> np.ndarray:
    """One of each pair +-k of the integer wavevectors with 0 < |k| <= modes."""
    r = np.arange(-modes, modes + 1)
    kx, ky = (v.ravel() for v in np.meshgrid(r, r))
    keep = (kx**2 + ky**2 <= modes**2 + 1e-9) & ((ky > 0) | ((ky == 0) & (kx > 0)))
    k = np.stack([kx[keep], ky[keep]], axis=1)
    return k[np.argsort(np.sum(k**2, axis=1), kind="stable")]


class Basis:
    """The shapes of the initial correction, for every component: products of a wave in each direction. Periodic: a constant and
    a sine and cosine for every wavevector. A direction with walls has the half (or quarter) waves its conditions allow, up to
    the same wavelength."""

    def __init__(self, view: PDEProblem, modes: int, scales: np.ndarray):
        self.view, self.scales = view, scales
        self.sides = sides(view, 2 * modes + 1)
        self.unit = 2 if self.sides else 1  # wavenumber of one whole wave
        if not self.sides:
            self.k = wavevectors(modes)
            length = np.sqrt(np.sum(self.k**2, axis=1))
            one = np.concatenate([[1.0], length, length])
        else:
            axes = []
            for name in "xy":  # (wavenumber in periods of the box, sort)
                side = self.sides.get(name)
                if side is None:
                    axes.append([(k, "cos") for k in range(modes + 1)] + [(k, "sin") for k in range(1, modes + 1)])
                else:
                    axes.append([(k / 2, "sin" if side.family[0] == "s" else "cos") for k in side.waves(side.family)])
            self.k = [(p, q) for p in axes[0] for q in axes[1] if p[0] ** 2 + q[0] ** 2 <= modes**2 + 1e-9]
            one = np.array([max(1.0, self.unit * math.hypot(p[0], q[0])) for p, q in self.k])  # in half waves, as in 1-D
        self.wavenumber = np.tile(one, len(scales))
        self.amplitude = np.repeat(scales, one.size)
        self.count = self.wavenumber.size

    def on(self, model: PlaneModel) -> np.ndarray:
        """``[node, mode]``, every shape of size ``scales`` (no decay yet)."""
        (a, b), (c, d) = self.view.domain
        px, py = ((model.X - a) / (b - a)).ravel(), ((model.Y - c) / (d - c)).ravel()
        if self.sides:
            waves = {(axis, w): getattr(np, w[1])(2 * math.pi * w[0] * at)
                     for axis, at in ((0, px), (1, py)) for w in {pair[axis] for pair in self.k}}
            shapes = np.stack([waves[0, p] * waves[1, q] for p, q in self.k], axis=1)
        else:
            angle = 2 * math.pi * (np.outer(px, self.k[:, 0]) + np.outer(py, self.k[:, 1]))
            shapes = np.concatenate([np.ones((px.size, 1)), np.sin(angle), np.cos(angle)], axis=1)
        out = np.zeros((model.x.size, self.count))
        n, m = shapes.shape
        for i, scale in enumerate(self.scales):
            out[i * n:(i + 1) * n, i * m:(i + 1) * m] = scale * shapes
        return out


# --- the fit -------------------------------------------------------------------------------------------


@dataclass
class Posterior:
    """A linear Bayes problem solved: ``w`` in units of the undecayed shapes, ``root root^T`` its covariance."""

    w: np.ndarray
    root: np.ndarray
    score: float  # -2 log L
    decay: float
    s: float
    logdet: float = 0.0  # the part of the score that does not depend on the fit


def solve(J: np.ndarray, d: np.ndarray, wavenumber: np.ndarray, decays=DECAYS) -> list[Posterior]:
    """Posteriors of ``d = J w + e`` (e of unit std, w ~ N(0, s^2 k^-2 decay)), one per decay with its best s."""
    out = []
    for decay in decays:
        size = wavenumber**-decay
        A = J * size
        left, sv, right = np.linalg.svd(A, full_matrices=False)
        proj = left.T @ d
        rest = max(float(d @ d - proj @ proj), 0.0)

        def curve(log_s):
            grow = np.exp(2 * log_s)[:, None] * sv**2
            return np.sum(proj**2 / (1 + grow) + np.log1p(grow), axis=1) + rest

        logs = np.log(SCALES)
        for _ in range(3):
            values = curve(logs)
            j = int(np.clip(np.argmin(values), 1, logs.size - 2))
            log_s, best = logs[np.argmin(values)], float(values.min())
            logs = np.linspace(logs[j - 1], logs[j + 1], 11)
        s2 = math.exp(2 * log_s)
        shrink = s2 / (1 + s2 * sv**2)
        w = size * (right.T @ (shrink * sv * proj))
        # the covariance: along the rows of ``right`` s^2 / (1 + s^2 sv^2), s^2 in everything the readings do not see
        full = math.sqrt(s2) * (np.eye(size.size) - right.T @ ((1 - np.sqrt(shrink / s2))[:, None] * right))
        out.append(Posterior(w, size[:, None] * full, best, decay, math.sqrt(s2), float(np.sum(np.log1p(s2 * sv**2)))))
    return out


class Fit:
    """The model, the readings, and the best initial correction."""

    def __init__(self, view: PDEProblem, obs: ObservationSet, reading: PlaneReading, opts: dict):
        self.view, self.obs, self.reading, self.opts = view, obs, reading, opts
        self.field = observed(view, obs)
        at = np.unique(obs.times)
        self.levels = _levels(at, view.t_final, int(opts["nt"]))
        if view.boundary == "box":  # next to a wall the error falls like a power of n, not exponentially: leave less of it
            self.opts = opts = {**opts, "solver_tol": float(opts["solver_tol"]) / 4}
        self.sizes = tuple(s for s in SIZES if s > 2 * int(opts["modes"]))  # the finest mode has to fit on the grid
        self.model, self.substeps, self.change = converged_plane(view, reading, self.levels, float(opts["solver_tol"]),
                                                                 sizes=self.sizes)
        background = self.model.unknowns(self.model.initial())
        spread = background.std(axis=1)
        seen = float(np.std(obs.values))
        whole = max(float(np.sqrt(np.mean(background**2))), 1e-12)
        scales = np.maximum(spread, 0.05 * np.abs(background).max(axis=1))
        scales[self.field] = max(scales[self.field], seen)
        self.scales = np.where(scales > 0, scales, whole)
        self.basis = Basis(view, int(opts["modes"]), self.scales)
        self.runs = 0
        self._prepare()
        self.w = np.zeros(self.basis.count)
        self.posteriors: list[Posterior] = []

    def _prepare(self) -> None:
        obs = self.obs
        self.background, self.shapes = self.model.initial(), self.basis.on(self.model)
        self.places, where = np.unique(np.round(obs.coords, 12), axis=0, return_inverse=True)
        self.place = where.reshape(-1)
        self.watch = self.model.values(self.places, self.field)
        size = max(float(np.sqrt(np.mean(obs.values**2))), float(self.scales[self.field]))
        self.sigma = np.hypot(np.maximum(obs.sigma(), self.opts["sigma_floor"] * size), self.change * size)
        self.level = np.clip(np.floor(obs.times / self.view.t_final * (self.levels.size - 1) + 1e-9).astype(int),
                             0, self.levels.size - 2)
        self.weight = np.clip(obs.times / self.view.t_final * (self.levels.size - 1) - self.level, 0.0, 1.0)

    def at_readings(self, out: np.ndarray) -> np.ndarray:
        """``out[level, place, member]`` -> ``[reading, member]``."""
        w = self.weight[:, None]
        return (1 - w) * out[self.level, self.place] + w * out[self.level + 1, self.place]

    def bumps(self, w: np.ndarray, watch: np.ndarray, levels: np.ndarray | None = None, substeps: int | None = None):
        """``(field[level, point], derivative[level, point, mode])`` at the points ``watch`` reads."""
        eps = 1.0 if self.model.is_linear else 1e-3
        start = self.background + self.shapes @ w
        starts = np.concatenate([start[:, None], start[:, None] + eps * self.shapes], axis=1)
        out = self.model.run(starts[None], self.model.theta()[None], self.levels if levels is None else levels, None,
                             substeps or self.substeps, watch=watch)[:, 0]
        self.runs += starts.shape[1]
        return out[:, :, 0], (out[:, :, 1:] - out[:, :, :1]) / eps

    def linearise(self, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        out, slope = self.bumps(w, self.watch)
        h, J = self.at_readings(out[:, :, None])[:, 0], self.at_readings(slope)
        return h, J

    def _steps(self, w: np.ndarray, loose: float, most: int) -> tuple:
        """Damped Gauss-Newton from ``w``: ``(objective, w, h, J, posteriors)`` of the best point seen. The objective is
        -2 log of the marginal likelihood by Laplace at the point itself: the linearised one is no judge of a point far out,
        where a runaway solution can look like a perfect fit."""
        y, sigma, best, trial, shrink = self.obs.values, loose * self.sigma, None, w, 1.0
        k = self.basis.wavenumber
        for _ in range(most):
            h, J = self.linearise(trial)
            value, posts = math.inf, []
            if np.all(np.isfinite(h)) and np.all(np.isfinite(J)):
                A = J / sigma[:, None]
                posts = solve(A, (y - h) / sigma + A @ trial, k)
                value = float(np.sum(((y - h) / sigma) ** 2)) + min(
                    float(np.sum((trial * k**p.decay / p.s) ** 2)) + p.logdet for p in posts)
            if math.isfinite(value) and (best is None or value < best[0] + 1e-6):
                best = (value, trial, h, J, posts)
                if self.model.is_linear:
                    break
                top = min(posts, key=lambda p: p.score)
                move = top.w - trial
                if float(np.sum((A @ move) ** 2)) < 0.01:
                    break
                # no step moves the initial data by more than their own size: beyond that the linear model is fiction
                shrink = min(1.0, STRIDE / math.sqrt(float(move @ move) / 2 + 1e-300))
                trial = trial + shrink * move
                continue
            if best is None:
                trial = 0.5 * trial
                continue
            shrink *= 0.4
            if shrink < 1e-3:
                break
            trial = best[1] + shrink * move
        if best is None:
            raise ValueError("从背景初值附近出发的解都算不完：检查方程、系数和初值")
        return best

    def run(self) -> None:
        most = int(self.opts["newton"])
        for attempt in range(3):
            if self.model.is_linear:
                best = self._steps(self.w, 1.0, 1)
            else:
                w = self.w
                if attempt == 0:
                    off = float(np.sqrt(np.mean(((self.obs.values - self.linearise(w)[0]) / self.sigma) ** 2)))
                    for loose in [v for v in (100.0, 30.0, 10.0, 3.0) if v < max(off, 4.0)]:
                        w = self._steps(w, loose, 4)[1]
                best = self._steps(w, 1.0, most)
            self.score, at, self.h, self.J, self.posteriors = best
            self.top = min(self.posteriors, key=lambda p: p.score)
            self.w = self.top.w if self.model.is_linear else at
            if attempt == 2 or not self._refine():
                break
        # at the solution: residual and derivative in units of the noise
        self.A = self.J / self.sigma[:, None]
        self.d = (self.obs.values - self.h) / self.sigma + self.A @ at
        self.fitted = self.h + self.J @ (self.w - at)

    def _refine(self) -> bool:
        """The grid was chosen on the background: is it fine enough for the answer?"""
        def start(model):
            return model.initial() + self.basis.on(model) @ self.w

        try:
            model, substeps, change = converged_plane(self.view, self.reading, self.levels, 3 * float(self.opts["solver_tol"]),
                                                      start, self.sizes)
        except ValueError:  # an answer no grid resolves, as a wrong equation can ask for: ``_numerics`` says so
            return False
        if model.size <= self.model.size and substeps <= self.substeps:
            self.change = max(self.change, change)
            return False
        # an answer far from the readings is refused on any grid; next to a blow-up it would ask for hundreds of times the work
        off = float(np.sqrt(np.mean(((self.obs.values - self.h) / self.sigma) ** 2)))
        if off > LOST and model.size**2 * substeps > LOST_WORK * self.model.size**2 * self.substeps:
            self.change = max(self.change, change)
            return False
        self.model = model if model.size > self.model.size else self.model
        self.substeps, self.change = max(substeps, self.substeps), change
        self._prepare()
        return True


def _levels(readings: np.ndarray, t_final: float, nt: int) -> np.ndarray:
    from .ensemble_da import answer_levels

    levels = answer_levels(readings, t_final, nt)
    on = readings / t_final * (levels.size - 1)
    return levels if np.all(np.abs(on - np.round(on)) < 1e-6) else np.linspace(0.0, t_final, 4 * nt + 1)


# --- the evidence --------------------------------------------------------------------------------------


def _norm(values: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Rms over time (trapezoid) and points per component of ``values[level, component, point]``."""
    return np.sqrt(np.einsum("l,lcp->c", weight, values**2) / values.shape[2])


def _uncertainty(fit: Fit, levels: np.ndarray) -> dict:
    """The std of the field on a coarser grid, and the relative spread, over every plausible decay."""
    n, q = int(fit.opts["grid"]), fit.model.fields
    points = _points(fit.view, n)
    watch = np.concatenate([fit.model.values(points, i) for i in range(q)])
    u, G = fit.bumps(fit.w, watch)
    shape = (fit.levels.size, q, n * n)
    weight = np.ones(fit.levels.size)
    weight[[0, -1]] = 0.5
    weight /= weight.sum()
    size = np.maximum(_norm(u.reshape(shape), weight), 1e-300)
    low = min(p.score for p in fit.posteriors)
    var, spreads = None, []
    flat = G.reshape(-1, G.shape[2])
    for post in fit.posteriors:
        if post.score - low > PLAUSIBLE:
            continue
        own = np.sum((flat @ post.root) ** 2, axis=1) + (flat @ (post.w - fit.top.w)) ** 2
        own = own.reshape(shape)
        spreads.append((math.sqrt(float(np.mean(_norm(np.sqrt(own), weight) ** 2 / size**2))), post.decay))
        var = own if var is None else np.maximum(var, own)
    spread, decay = max(spreads)
    return {"std": np.sqrt(var).reshape(fit.levels.size, q, n, n), "spread": spread, "G": G, "size": size, "weight": weight,
            "decays": [x for _, x in spreads], "widest": decay, "points": points}


def _held_out(fit: Fit, folds: int) -> dict | None:
    """The evidence of sensors left out in turn (see ``ensemble_da._held_out``), refitted on the linearised model."""
    if len(fit.obs.sensors()) < 2 or folds < 2:
        return None
    index, count = fit.obs.sensor_index(), 0
    miss = noise = spread = expected = size = 0.0
    worst, order = [], np.random.default_rng(0).permutation(index.max() + 1)
    for part in np.array_split(order, min(folds, order.size)):
        out = np.isin(index, part)
        posts = solve(fit.A[~out], fit.d[~out], fit.basis.wavenumber)
        low = min(p.score for p in posts)
        top = min(posts, key=lambda p: p.score)
        B, sigma = fit.J[out], fit.sigma[out]
        guess = B @ top.w
        var = np.max([np.sum((B @ p.root) ** 2, axis=1) + (B @ (p.w - top.w)) ** 2 for p in posts
                      if p.score - low <= PLAUSIBLE], axis=0)
        r2 = ((fit.d[out] * sigma) - guess) ** 2
        miss, noise, spread = miss + float(r2.sum()), noise + float(np.sum(sigma**2)), spread + float(var.sum())
        expected += float(np.sum(r2 / (var + sigma**2)))
        size += float(np.sum(fit.obs.values[out] ** 2))
        count += int(out.sum())
        worst += [math.sqrt(float(np.mean((r2 / (var + sigma**2))[index[out] == s]))) for s in part]
    size = max(size, 1e-300)
    return {"folds": min(folds, order.size), "ratio": math.sqrt(expected / count), "worst": max(worst),
            "error": math.sqrt(max(0.0, miss - noise) / size), "spread": math.sqrt(spread / size)}


def _numerics(fit: Fit, n_out: int) -> dict:
    """The answer's initial data run again on a doubled grid, with the step halved, and both."""
    points = _points(fit.view, 24)
    q = fit.model.fields

    def run(size, substeps):
        model = PlaneModel(fit.view, fit.reading, size)
        start = model.initial() + fit.basis.on(model) @ fit.w
        watch = np.concatenate([model.values(points, i) for i in range(q)])
        out = model.run(start[None, :, None], model.theta()[None], fit.levels, None, substeps, watch=watch)[:, 0, :, 0]
        return out[int(model.lifted):]  # see ``converged_plane``

    n, k = fit.model.size, fit.substeps
    used, short, both = run(n, k), run(n, 2 * k), run(2 * n, 2 * k)
    parts = [slice(i * len(points), (i + 1) * len(points)) for i in range(q)]

    def gap(a, b):
        return math.sqrt(float(np.mean([relative_l2(a[:, p], b[:, p]) ** 2 for p in parts])))

    return {"time": gap(used, short), "space": gap(short, both), "total": gap(used, both), "dt": None}


def _points(view: PDEProblem, n: int) -> np.ndarray:
    return np.stack([g.ravel() for g in np.meshgrid(axis_points(view, 0, n), axis_points(view, 1, n))], axis=1)


def _advice(fit: Fit, known: dict) -> dict | None:
    """Where one more sensor, read at the same times, would cut the spread the most (no reading is made up)."""
    view = fit.view
    (a, b), (c, d) = view.domain
    s = (np.arange(CANDIDATES) + 0.5) / CANDIDATES
    spots = np.stack([g.ravel() for g in np.meshgrid(a + (b - a) * s, c + (d - c) * s)], axis=1)
    _, slope = fit.bumps(fit.w, fit.model.values(spots, fit.field))
    rows = np.unique(np.round(fit.obs.times / view.t_final * (fit.levels.size - 1)).astype(int))
    post = next(p for p in fit.posteriors if p.decay == known["widest"])
    G = known["G"].reshape(known["weight"].size, fit.model.fields, -1, fit.basis.count)
    scaled = G * np.sqrt(known["weight"])[:, None, None, None] / known["size"][None, :, None, None]
    flat = scaled.reshape(-1, fit.basis.count) @ post.root / math.sqrt(G.shape[2] * G.shape[1])
    gram, sigma = flat.T @ flat, float(np.median(fit.sigma))
    taken, best = fit.obs.sensors(), None
    for i, spot in enumerate(spots):
        away = np.abs(taken - spot) / np.array([b - a, d - c])
        for axis in (0, 1):
            if "xy"[axis] not in fit.model.sides:
                away[:, axis] = np.minimum(away[:, axis], 1 - away[:, axis])
        if np.min(np.hypot(*away.T)) < 0.02:
            continue
        B = slope[rows, i] @ post.root / sigma
        inner = np.linalg.solve(np.eye(len(rows)) + B @ B.T, B @ gram @ B.T)
        left = float(np.trace(gram) - np.trace(inner))
        if best is None or left < best[0]:
            best = (left, spot)
    if best is None:
        return None
    return {"x": float(best[1][0]), "y": float(best[1][1]), "spread_after": math.sqrt(max(best[0], 0.0))}


# --- is it the right equation? ---------------------------------------------------------------------------


def suspects_for(reading: PlaneReading, view: PDEProblem) -> list[tuple[Suspect, int | None]]:
    """Every coefficient, and for every component the usual terms no coefficient already covers, with its number."""
    out: list[tuple[Suspect, int | None]] = []
    shapes = {n: [sp.expand(sp.diff(r, sp.Symbol(n))) for r in reading.rhs] for n in reading.names}
    for n in reading.names:
        out.append((Suspect(n, f"系数 {n} 不准", "coefficient", None, float(view.coefficients.get(n, 0.0))), None))
    several = len(reading.components) > 1
    for i, c in enumerate(reading.components):
        u, ux, uy = symbol(c), symbol(c, "x"), symbol(c, "y")
        lap = symbol(c, "xx") + symbol(c, "yy")
        terms = [(ux, f"{c}_x"), (uy, f"{c}_y"), (lap, f"{c}_xx + {c}_yy"), (u, c), (u**2, f"{c}^2"), (u**3, f"{c}^3"),
                 (sp.Integer(1), "1")]
        if not several:
            terms.append((u * (ux + uy), f"{c}*({c}_x + {c}_y)"))
        for j, (term, text) in enumerate(terms):
            if any(all((s == 0) == (k != i) for k, s in enumerate(shape)) and sp.simplify(shape[i] / term).is_number
                   for shape in shapes.values()):
                continue
            where = f"{c} 的方程里" if several else ""
            what = f"{where}少了一个常数源项" if term == 1 else f"{where}少了 {text} 项"
            out.append((Suspect(f"extra{i}x{j}", what, "term", term, shown=text), i))
    return out


def question(fit: Fit, known: dict, tol: float) -> EquationCheck:
    """Score test of every suspect at the answer; the likeliest are refitted together with the initial data."""
    started = time.perf_counter()
    pairs = suspects_for(fit.reading, fit.view)
    suspects = [s for s, _ in pairs]
    out = EquationCheck(OK, fit.view.equation, suspects, limit=tol / 2)
    more = fit.reading.plus({s.name: (i, s.expr) for s, i in pairs if s.kind == "term"})
    model = PlaneModel(fit.view, more, fit.model.size)
    base, start = model.theta(), (fit.background + fit.shapes @ fit.w)[None, :, None]
    watch = np.concatenate([fit.watch, *(fit.model.values(known["points"], i) for i in range(fit.model.fields))])
    size_u = float(np.sqrt(np.mean(fit.model.unknowns(fit.background) ** 2))) + 1e-12
    steps = np.array([1e-3 * max(abs(s.stated), 1e-3) if s.kind == "coefficient" else _small(s.expr, size_u, fit.view.t_final) for s in suspects])
    theta = np.repeat(base[None], 2 * len(suspects), axis=0)
    for k, (s, h) in enumerate(zip(suspects, steps)):
        theta[2 * k, model.names.index(s.name)] += h
        theta[2 * k + 1, model.names.index(s.name)] -= h
    run = model.run(start, theta, fit.levels, None, fit.substeps, watch=watch)[:, :, :, 0]
    slope = (run[:, 0::2] - run[:, 1::2]) / (2 * steps[None, :, None])  # [level, suspect, point]
    n = fit.watch.shape[0]
    at = fit.at_readings(np.moveaxis(slope[:, :, :n], 1, 2)) / fit.sigma[:, None]  # [reading, suspect]
    A, d, q = fit.A, fit.d, fit.model.fields
    low = min(p.score for p in fit.posteriors)
    weight, G = known["weight"], known["G"]
    for post in fit.posteriors:  # the least alarming and the blindest of the plausible priors decide
        if post.score - low > PLAUSIBLE:
            continue
        B = A @ post.root
        rest = d - A @ post.w  # S^-1 d for S = I + B B^T is the residual at the posterior mean
        for k, s in enumerate(suspects):
            g = at[:, k]
            pull = B.T @ g
            info = float(g @ g - pull @ pull)
            if not math.isfinite(info) or info <= 1e-12:
                s.gain, s.effect, s.sd = 0.0, math.inf, math.inf
                continue
            amplitude, sd = float(g @ rest) / info, 1 / math.sqrt(info)
            gain = amplitude**2 * info
            moved = (slope[:, k, n:] - G @ (post.root @ pull)).reshape(weight.size, q, -1)
            effect = sd * math.sqrt(float(np.mean(_norm(moved, weight) ** 2 / known["size"] ** 2)))
            if not math.isfinite(s.amplitude) or gain < s.gain:
                s.amplitude, s.sd, s.gain = amplitude, sd, gain
            s.effect = effect if not math.isfinite(s.effect) else max(s.effect, effect)
    top = fit.top
    total = float(d @ (d - A @ top.w))
    out.surprise = float(chi2.sf(total, max(1, d.size - 2)))
    for k, s in enumerate(suspects):
        if s.gain > ALARM:
            _unbias(fit, model, s, float(steps[k]), at[:, k])
    best = max(s.gain for s in suspects)
    if best > ALARM or out.surprise < SURPRISE:
        out.state = WRONG
        # the coefficients first: a wrong speed can be far off, where the slope at the stated value says little
        follow = sorted(range(len(suspects)), key=lambda k: (suspects[k].kind != "coefficient", -suspects[k].gain))[:REFITS]
        for k in follow:
            if time.perf_counter() - started > SECONDS:
                break
            _refit(fit, model, suspects[k])
        out.suspects = sorted(suspects, key=lambda s: (not s.refitted, -s.gain))
        # a refit that gains with next to no change only found better initial data: that names no cause
        named = [s for s in out.suspects if s.refitted and s.gain > ALARM and abs(s.amplitude) > 3 * s.sd]
        named = [s for s in named if s.gain > named[0].gain - CLOSE]
        if named:
            out.reasons.append("读数和题目的方程对不上。更符合读数的改法：" + "；".join(_describe(s) for s in named[:NAMED]))
        else:
            out.reasons.append(f"读数和题目的方程对不上（只靠噪声出现这种偏差的概率约 {out.surprise:.1g}），"
                               "常见的缺项里也没有哪一项能解释")
    else:
        out.suspects = sorted(suspects, key=lambda s: -s.gain)
        out.allowed = max(s.effect if math.isfinite(s.effect) else math.inf for s in suspects)
        if not out.allowed <= out.limit:
            out.state = BLIND
            worst = max(suspects, key=lambda s: s.effect if math.isfinite(s.effect) else math.inf)
            out.reasons.append(f"读数没有和方程矛盾，但也分辨不了：{worst.what}的话，场可以差到 {out.allowed:.2g} 而读数看不出来"
                               f"（要 ≤ {out.limit:.2g}）")
        else:
            out.reasons.append(f"方程检查：{len(suspects)} 种可能的写错都没有发现，"
                               f"读数看不出来的改动最多让场变 {out.allowed:.2g}")
    out.runtime = time.perf_counter() - started
    return out


def _unbias(fit: Fit, model: PlaneModel, s: Suspect, step: float, g: np.ndarray) -> None:
    """The gain of an alarming suspect with the uncertainty of the initial data taken into account (v4.0.0).

    The slope of the likelihood at the best initial data is not the slope of the marginal likelihood: with few sensors many
    waves are uncertain, and each of them pulls the amplitude its way (a diffusion that damps them looked too strong in 7 of
    40 cases with the right equation). What is missing is ``trace(dA C A^T)``, C the posterior covariance; ``dA``, how the
    derivative of the readings by every mode changes with the amplitude, costs one more run per mode."""
    theta = model.theta()[None].copy()
    theta[0, model.names.index(s.name)] += step
    eps, start = 1.0 if model.is_linear else 1e-3, fit.background + fit.shapes @ fit.w
    out = model.run(np.concatenate([start[:, None], start[:, None] + eps * fit.shapes], axis=1)[None], theta, fit.levels, None,
                    fit.substeps, watch=fit.watch)[:, 0]
    dA = (fit.at_readings((out[:, :, 1:] - out[:, :, :1]) / eps) - fit.J) / step / fit.sigma[:, None]
    if not np.all(np.isfinite(dA)):
        return
    low, found = min(p.score for p in fit.posteriors), None
    for post in fit.posteriors:
        if post.score - low > PLAUSIBLE:
            continue
        B = fit.A @ post.root
        pull = B.T @ g
        info = float(g @ g - pull @ pull)
        if not math.isfinite(info) or info <= 1e-12:
            continue
        amplitude = (float(g @ (fit.d - fit.A @ post.w)) - float(np.sum((dA @ post.root) * B))) / info
        if found is None or amplitude**2 * info < found[0]:
            found = amplitude**2 * info, amplitude, 1 / math.sqrt(info)
    if found is not None and found[0] < s.gain:
        s.gain, s.amplitude, s.sd = found


def _small(term: sp.Expr, size: float, span: float) -> float:
    """An amplitude at which a term the equation lacks changes next to nothing, also where ``u**3`` is a million (v4.0.0: a
    temperature of 100 made the runs of the check blow up)."""
    state = sorted(term.free_symbols, key=str)
    degree = sp.Poly(term, *state).total_degree() if state else 0
    return 1e-4 * min(1.0, size, size / (span * size**degree))


def _describe(s: Suspect) -> str:
    if s.kind == "coefficient":
        return f"{s.what}：题目给 {s.stated:.4g}，读数更支持 {s.stated + s.amplitude:.4g} ± {s.sd:.2g}"
    return f"{s.what}，系数约 {s.amplitude:.3g} ± {s.sd:.2g}"


def _refit(fit: Fit, model: PlaneModel, s: Suspect, rounds: int = 16, refresh: int = 3) -> None:
    """Gauss-Newton for the suspect's amplitude together with the initial data, with the prior of the answer.

    The derivative by the initial data costs a run per mode, so it is kept from step to step and worked out again (at most
    ``refresh`` times) only when a step made with the old one fails or the fit has settled. A wrong speed can be a whole
    wavelength off, so a coefficient first tries the values of ``SCAN``, with the long waves only."""
    j, size = model.names.index(s.name), fit.basis.wavenumber**-fit.top.decay * fit.top.s
    y, sigma, eps = fit.obs.values, fit.sigma, 1e-3
    step = 1e-3 * max(abs(s.stated), 1e-2)
    theta = model.theta()[None].copy()
    stated, reach = theta[0, j], abs(s.stated) * 0.95 if s.kind == "coefficient" and s.stated else math.inf

    def readings(w, a, modes=None, bump=False):
        start = fit.background + fit.shapes @ w
        starts = start[:, None] if modes is None else np.concatenate([start[:, None], start[:, None] + eps * modes], axis=1)
        here = theta.copy()
        here[0, j] = stated + a
        both = np.repeat(here, 2, axis=0) if bump else here
        if bump:
            both[1, j] += step
        return fit.at_readings(np.concatenate(list(np.moveaxis(
            model.run(starts[None], both, fit.levels, None, fit.substeps, watch=fit.watch), 1, 0)), axis=2))

    def slopes(w, a):
        out = readings(w, a, fit.shapes)
        return (out[:, 1:] - out[:, :1]) / eps * size / sigma[:, None]

    trial, J = (fit.w.copy(), 0.0), fit.J * size / sigma[:, None]
    if s.kind == "coefficient" and s.stated:
        long = fit.basis.wavenumber <= SCAN_WAVES * fit.basis.unit
        tried, base = [], np.where(long, fit.w, 0.0)  # the short ones only patched up the misfit of the stated value
        for factor in SCAN:
            out = readings(base, (factor - 1) * s.stated, fit.shapes[:, long])
            if not np.all(np.isfinite(out)):
                continue
            A = (out[:, 1:] - out[:, :1]) / eps * size[long] / sigma[:, None]
            z0 = (base / size)[long]
            r = (y - out[:, 0]) / sigma + A @ z0
            z = np.linalg.solve(A.T @ A + np.eye(z0.size), A.T @ r)
            w = base.copy()
            w[long] = size[long] * z
            tried.append((float(np.sum((r - A @ z) ** 2) + z @ z), factor, w))
        if tried:
            _, factor, w = min(tried, key=lambda t: t[0])
            if factor != 1.0:
                trial, J = (w, (factor - 1) * s.stated), None
    if J is None:
        J, refresh = slopes(*trial), refresh - 1
    best, fresh, shrink, move = None, False, 1.0, None
    for _ in range(rounds):
        w, a = trial
        out = readings(w, a, bump=True)
        r = (y - out[:, 0]) / sigma
        cost = float(r @ r + np.sum((w / size) ** 2)) if np.all(np.isfinite(out)) and np.all(np.isfinite(J)) else math.inf
        if best is None and not math.isfinite(cost):
            return
        if best is None or cost < best[0] - 1e-3:
            fresh, shrink = best is None and w is not fit.w and s.kind == "coefficient", 1.0
            best = (cost, w, a, r, (out[:, 1] - out[:, 0]) / step / sigma)
        elif fresh or refresh <= 0:  # the direction is as good as it gets: a shorter step
            shrink *= 0.5
            if shrink < 0.1:
                break
            trial = (best[1] + shrink * move[0], best[2] + shrink * move[1])
            continue
        else:
            J, fresh, refresh, shrink = slopes(best[1], best[2]), True, refresh - 1, 1.0
        while True:
            _, w, a, r, by_a = best
            A = np.concatenate([J, by_a[:, None]], axis=1)
            H = A.T @ A
            H[:-1, :-1] += np.eye(w.size)
            H += 1e-12 * np.trace(H) / len(H) * np.eye(len(H))
            inverse = np.linalg.inv(H)
            full = inverse @ (A.T @ r - np.append(w / size, 0.0))
            sd = math.sqrt(max(inverse[-1, -1], 0.0))
            small = float(full @ (H @ full)) < 0.01
            if not small or fresh or refresh <= 0:
                break
            J, fresh, refresh = slopes(w, a), True, refresh - 1
        if small:
            break
        move = (size * full[:-1], float(np.clip(full[-1], -reach - a, math.inf)))
        trial = (w + move[0], a + move[1])
    here = float(np.sum(((y - fit.fitted) / sigma) ** 2) + np.sum((fit.w / size) ** 2))
    s.gain, s.amplitude, s.sd, s.refitted = max(here - best[0], 0.0), best[2], sd, True


# --- the front door ------------------------------------------------------------------------------------


def interpolate(view: PDEProblem, obs: ObservationSet, x: np.ndarray, y: np.ndarray, times: np.ndarray) -> np.ndarray:
    """The readings alone: thin-plate splines (around a periodic box) at every reading time, linear in between."""
    from scipy.interpolate import RBFInterpolator

    (a, b), (c, d) = view.domain
    grid = np.stack([g.ravel() for g in np.meshgrid(x, y)], axis=1)
    at = np.unique(np.round(obs.times, 12))
    turns = [(0,) if view.boundary == "box" and axis in view.walls else (-1, 0, 1) for axis in "xy"]
    frames = []
    for t in at:
        now = np.abs(obs.times - t) <= 1e-9 * max(1.0, abs(t))
        spots, first = np.unique(np.round(obs.coords[now], 12), axis=0, return_index=True)
        values = obs.values[now][first]
        around = np.concatenate([spots + [i * (b - a), j * (d - c)] for i in turns[0] for j in turns[1]])
        near = np.all((around > [a - 0.5 * (b - a), c - 0.5 * (d - c)]) & (around < [b + 0.5 * (b - a), d + 0.5 * (d - c)]), axis=1)
        around, tiled = around[near], np.tile(values, len(turns[0]) * len(turns[1]))[near]
        if len(np.unique(around[:, 0])) < 2 or len(np.unique(around[:, 1])) < 2:
            frames.append(np.full(len(grid), values.mean()))
            continue
        frames.append(RBFInterpolator(around, tiled, neighbors=min(50, len(around)))(grid))
    frames = np.array(frames)
    level = np.clip(np.searchsorted(at, times, side="right") - 1, 0, max(at.size - 2, 0))
    if at.size == 1:
        return np.repeat(frames, times.size, axis=0).reshape(times.size, y.size, x.size)
    w = np.clip((times - at[level]) / (at[level + 1] - at[level]), 0.0, 1.0)[:, None]
    return ((1 - w) * frames[level] + w * frames[level + 1]).reshape(times.size, y.size, x.size)


def low_fidelity(view: PDEProblem, reading: PlaneReading, x, y, times, coefficients: dict | None, n: int) -> np.ndarray | None:
    """The background run with its own coefficients on a coarse grid; None if it blows up."""
    lf = PDEProblem.from_dict({**view.to_dict(), "coefficients": {**view.coefficients, **(coefficients or {})}})
    model = PlaneModel(lf, reading, n)
    points = np.stack([g.ravel() for g in np.meshgrid(x, y)], axis=1)
    watch = np.concatenate([model.values(points, i) for i in range(model.fields)])
    out = model.run(model.initial()[None, :, None], model.theta()[None], times, None, 4, watch=watch)[:, 0, :, 0]
    return out.reshape(times.size, model.fields, y.size, x.size) if np.all(np.isfinite(out)) else None


def assimilate_plane(problem: PDEProblem, obs: ObservationSet, tol: float = 0.1, method: str = "ensemble",
                     lf_coefficients: dict | None = None, options: dict | None = None) -> PlaneResult:
    """The whole field in space and time from sparse readings, with the evidence for a verdict in ``info``."""
    started = time.perf_counter()
    view = check(problem, obs)
    opts = {**DEFAULTS, **(options or {})}
    say = opts.pop("_progress", None) or (lambda stage, text: None)
    reading = equation_of(problem)
    n = int(opts["out"])
    x, y = axis_points(view, 0, n), axis_points(view, 1, n)
    components = reading.components
    levels = _levels(np.unique(obs.times), view.t_final, int(opts["nt"]))
    lf = low_fidelity(view, reading, x, y, levels, lf_coefficients, int(opts["lf_n"]))
    if method == "lf":
        if lf is None:
            raise ValueError("低保真模型算不完")
        return PlaneResult("lf", x, y, levels, lf, components, lf=lf, runtime=time.perf_counter() - started)
    if method == "interp":
        only = interpolate(view, obs, x, y, levels)
        u = np.full((levels.size, len(components), n, n), np.nan)
        u[:, observed(view, obs)] = only
        return PlaneResult("interp", x, y, levels, u, components, lf=lf, runtime=time.perf_counter() - started)
    if method != "ensemble":
        raise ValueError(f"method must be one of {', '.join(METHODS)}")
    say("assimilate", "通用二维同化：给初值的每个模态跑一次方程，再用读数一起定出来")
    fit = Fit(view, obs, reading, opts)
    fit.run()
    fine = PlaneModel(view, reading, max(fit.model.size, 32))
    points = np.stack([g.ravel() for g in np.meshgrid(x, y)], axis=1)
    watch = np.concatenate([fine.values(points, i) for i in range(fine.fields)])
    u = fine.run((fine.initial() + fit.basis.on(fine) @ fit.w)[None, :, None], fine.theta()[None], levels, None,
                 fit.substeps, watch=watch)[:, 0, :, 0].reshape(levels.size, fine.fields, n, n)
    known = _uncertainty(fit, levels)
    result = PlaneResult("ensemble", x, y, levels, u, components, lf=lf)
    from scipy.ndimage import zoom

    factor = n / known["std"].shape[-1]
    std = known["std"]
    for axis, name in ((3, "x"), (2, "y")):
        std = zoom(std, [factor if i == axis else 1 for i in range(4)], order=1, grid_mode=True,
                   mode="nearest" if name in fit.model.sides else "grid-wrap")
    result.std = np.maximum(std, 0.0)
    result.obs_misfit = float(np.sqrt(np.mean(((fit.fitted - obs.values) / fit.sigma) ** 2)))
    say("verify", "留出传感器、加密网格和时间步、检查方程")
    result.info = {"method": "gauss_newton", "n": fit.model.size, "substeps": fit.substeps, "modes": fit.basis.count,
                   "runs": fit.runs, "spread": known["spread"], "decays": known["decays"], "decay": fit.top.decay,
                   "held_out": _held_out(fit, int(opts["folds"])), "numerics": _numerics(fit, n),
                   "advice": _advice(fit, known), "observed": components[fit.field], "solver": "general.fourier2d",
                   "equation": question(fit, known, tol) if opts["question"] else None}
    result.runtime = time.perf_counter() - started
    return result


__all__ = ["assimilate_plane", "PlaneResult", "interpolate", "low_fidelity", "check", "UNCHECKED", "DERIVATIVES"]
