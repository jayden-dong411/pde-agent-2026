"""Find unknown coefficients of any smooth 1-D equation together with its initial data, with a 95% interval (v3.12.0).

``inversion`` does this for the heat equation's alpha with the equation built in. Here the equation is text and runs in
``lines``; any of its coefficients may be unknown, up to ``MAX_UNKNOWN`` at once.

The unknowns are the coefficients theta and the correction w to the background's initial data (``modes`` smooth shapes
with prior N(0, s^2 size_k^2)). For given theta the readings are, linearised at the best w,

    y ~ N(h(theta, w0) - J w0,  S),    S = s^2 J J' + R        (J: the readings' change per unit of each mode)

so w integrates out in closed form and theta has the marginal likelihood

    -2 log L(theta) = min_s [ d' S^-1 d + log det S ]          (d = y - h(theta, w0) + J w0)

with the prior size s profiled. For an equation linear in u this is exact; otherwise w0 is found by Gauss-Newton steps.
Every curve below is this one function, evaluated for many theta in one batch:

- the estimate is the minimiser (a grid over the searched range, then Newton steps);
- the 95% interval of a coefficient is ``{-2 log L_profile - min <= 3.84}``, the other unknowns profiled out;
- a coefficient whose interval runs into the end of the searched range is not identifiable from these readings, and
  so is a pair the readings cannot tell apart (correlation above ``TWINS``, both intervals open or wide).

- readings on a few sensors can fit several separate values (a wave that went round once more looks the same): every
  local minimum of the first look is followed, and if another one lies within the 95% level the answer says so.

A coefficient keeps the sign of its guess and is searched in the logarithm over guess / RANGE .. guess x RANGE; one
guessed 0 is searched on a plain scale over -SPAN .. SPAN. ``search`` overrides either.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import minimum_filter
from scipy.stats import chi2

from .assimilate import _scale, sigma_readings
from .ensemble_da import answer_levels, correction_basis
from .equations import EquationBook
from .inversion import CHI2_95, IDENTIFIED, STATE_NAMES, UNIDENTIFIABLE, WEAK, WIDE
from .lines import U, UX, UXX, LineModel, Reading, converged, equation_text, read_equation
from .observation import ObservationSet, check_inside
from .problem import PDEProblem

MAX_UNKNOWN = 3
END_NAMES = ("g_left", "g_right")  # unknowns that are offsets of the boundary data, not coefficients
RANGE = 5.0
SPAN = 5.0
GRID = {1: 201, 2: 35, 3: 11}  # points per unknown of the first look, for an equation linear in u
GRID_NONLINEAR = {1: 41, 2: 15, 3: 7}  # every point costs a Gauss-Newton fit
LOOK_STEPS = 4  # Gauss-Newton steps per point of the first look
BASINS = 6  # local minima of the first look followed to the bottom
TWINS = 0.95
SCALES = np.exp(np.linspace(math.log(0.02), math.log(20.0), 41))  # prior size of the correction, relative to sigma_b
DEFAULTS = {
    "modes": 24,  # shapes of the initial correction: finer than any structure the readings are likely to show
    "nt": 32,  # time levels at least; the solver takes as many steps between them as it needs
    "sigma_b": 0.5,
    "sigma_floor": 1e-3,
    "solver_tol": 1e-4,  # relative change of the background run that counts as converged
    "newton": 12,  # Gauss-Newton steps at most for the initial data of a nonlinear equation
}
BATCH = 1200  # runs per batch (memory)


# --- readings of many runs -----------------------------------------------------------------------------


class Readout:
    """The equation run in batches and read at the sensors: ``h(theta, w)`` and its derivatives."""

    def __init__(self, problem: PDEProblem, obs: ObservationSet, reading: Reading, options: dict | None = None):
        self.view = view = problem.for_solver()
        self.obs, self.reading = obs, reading
        self.opts = opts = {**DEFAULTS, **(options or {})}
        if obs.dim != 1 or obs.times is None:
            raise ValueError("readings need x and t")
        check_inside(obs, view.domain, view.t_final)
        if not view.has_field("initial"):
            raise ValueError("needs a background guess of the initial data (problem.initial)")
        read_at = np.unique(obs.times)
        self.levels = answer_levels(read_at, view.t_final, max(int(opts["nt"]), min(read_at.size, 256)))
        on = read_at / view.t_final * (self.levels.size - 1)
        if np.any(np.abs(on - np.round(on)) > 1e-6):  # times on no even grid are read between levels: keep those close
            self.levels = np.linspace(0.0, view.t_final, 257)
        self.scale = _scale(np.asarray(view.fn("initial")(np.linspace(*view.domain[0], 129), 0.0, 0.0), dtype=float), obs.values)
        self.places, self.place = np.unique(obs.coords[:, 0], return_inverse=True)
        self._use(*converged(view, reading, self.levels, opts["solver_tol"]))
        at = obs.times / view.t_final * (self.levels.size - 1)
        self.before = np.clip(np.floor(at + 1e-9).astype(int), 0, self.levels.size - 2)
        self.weight = np.clip(at - self.before, 0.0, 1.0)
        self.linear = self.model.is_linear
        self.runs = 0

    def _use(self, model: LineModel, substeps: int, change: float) -> None:
        self.model, self.substeps, self.change = model, substeps, change
        self.background = model.initial()
        self.sigma = np.hypot(sigma_readings(self.obs, self.scale, self.opts), change * self.scale)
        self.basis, size = basis(model.x, self.view, int(self.opts["modes"]))
        self.size = size * self.opts["sigma_b"] * self.scale
        self.watch = model.values(self.places)

    def refine(self, theta: np.ndarray, w: np.ndarray) -> bool:
        """Is the grid fine enough at these coefficients and this correction too? If not, take a finer one: True."""
        def start(model):
            shapes, _ = basis(model.x, self.view, int(self.opts["modes"]))
            return model.initial() + (w * self.size) @ shapes

        model, substeps, change = converged(self.view, self.reading, self.levels, 3 * self.opts["solver_tol"], start,
                                            theta)
        if model.x.size <= self.model.x.size and substeps <= self.substeps:
            return False
        if model.x.size < self.model.x.size:
            model = self.model
        self._use(model, max(substeps, self.substeps), change)
        return True

    def at_sensors(self, out: np.ndarray) -> np.ndarray:
        """``out[level, group, place, member]`` -> ``[group, reading, member]`` (linear between levels)."""
        lo, hi = out[self.before, :, self.place], out[self.before + 1, :, self.place]
        w = self.weight[:, None, None]
        return np.moveaxis((1 - w) * lo + w * hi, 0, 1)

    def read(self, starts: np.ndarray, theta: np.ndarray, ends: np.ndarray | None = None) -> np.ndarray:
        """``[group, reading, member]`` for ``starts[group or 1, node, member]``; NaN where a run blew up."""
        theta = np.atleast_2d(theta)
        per = max(1, BATCH // starts.shape[2])
        parts = []
        for k in range(0, theta.shape[0], per):
            some = starts if starts.shape[0] == 1 else starts[k:k + per]
            parts.append(self.at_sensors(self.model.run(some, theta[k:k + per], self.levels,
                                                        None if ends is None else ends[k:k + per],
                                                        self.substeps, watch=self.watch)))
        self.runs += theta.shape[0] * starts.shape[2]
        return np.concatenate(parts)

    def starts(self, w: np.ndarray) -> np.ndarray:
        """``[group, node, 1 + modes]``: the start of ``w[group, mode]`` and one bump along every mode."""
        eps = 1.0 if self.linear else 1e-3
        centre = self.background + (w * self.size) @ self.basis
        bumps = eps * self.size[:, None] * self.basis
        return np.concatenate([centre[:, :, None], centre[:, :, None] + bumps.T[None]], axis=2)

    def linearise(self, theta: np.ndarray, w: np.ndarray, ends=None) -> tuple[np.ndarray, np.ndarray]:
        """``(h[group, reading], J[group, reading, mode])`` at ``(theta, w)``."""
        Y = self.read(self.starts(w), theta, ends)
        return Y[:, :, 0], (Y[:, :, 1:] - Y[:, :, :1]) / (1.0 if self.linear else 1e-3)


def basis(x: np.ndarray, view: PDEProblem, modes: int) -> tuple[np.ndarray, np.ndarray]:
    """The smoother's shapes of the initial correction on this model's points."""
    ends = np.concatenate([x, view.domain[0][1:]]) if view.boundary == "periodic" else x
    shapes, size = correction_basis(ends, view.boundary, modes)
    return (shapes[:, :-1] if view.boundary == "periodic" else shapes), size


# --- the likelihood ------------------------------------------------------------------------------------


@dataclass
class Fits:
    """The marginal likelihood at every theta of a batch, and what it was made of."""

    value: np.ndarray  # -2 log L, profiled over s; inf where the runs blew up
    s: np.ndarray
    w: np.ndarray  # [group, mode] posterior mean of the correction
    h: np.ndarray  # [group, reading] at the linearisation point
    J: np.ndarray
    at: np.ndarray  # [group, mode] linearisation point

    def best(self, linear: bool) -> np.ndarray:
        """The correction the runs were seen to be fine at. For a nonlinear equation that is where it was linearised:
        the posterior mean is only a proposal for the next step, and may be a wild one if the steps ran out."""
        return np.nan_to_num(self.w if linear else self.at)


def fit(readout: Readout, theta: np.ndarray, w: np.ndarray | None = None, ends: np.ndarray | None = None) -> Fits:
    """The marginal likelihood at every row of ``theta``. A nonlinear equation is linearised at the best w, found by
    Gauss-Newton steps from ``w``; a step that makes the fit worse is halved, a group that has settled is left alone."""
    theta = np.atleast_2d(np.asarray(theta, dtype=float))
    groups, modes = theta.shape[0], readout.size.size
    at = np.zeros((groups, modes)) if w is None else np.broadcast_to(w, (groups, modes)).copy()
    if readout.linear:
        h, J = readout.linearise(theta, at, ends)
        return Fits(*marginal(readout, h, J, at), h, J, at)
    y, sigma, n = readout.obs.values, readout.sigma, readout.obs.values.size
    out = Fits(np.full(groups, np.inf), np.full(groups, np.nan), np.full((groups, modes), np.nan),
               np.full((groups, n), np.nan), np.full((groups, n, modes), np.nan), at.copy())
    cost, live = np.full(groups, np.inf), np.arange(groups)
    trial = at.copy()
    for _ in range(int(readout.opts["newton"])):
        h, J = readout.linearise(theta[live], trial[live], None if ends is None else ends[live])
        value, s, mean = marginal(readout, h, J, trial[live])
        s_ref = np.where(np.isfinite(out.s[live]), out.s[live], s)
        now = np.sum(((y - h) / sigma) ** 2, axis=1) + np.sum(trial[live] ** 2, axis=1) / s_ref**2
        better = np.isfinite(now) & (now <= cost[live] + 1e-6)
        kept = live[better]
        for name, new in (("value", value), ("s", s), ("w", mean), ("h", h), ("J", J), ("at", trial[live])):
            getattr(out, name)[kept] = new[better]
        # what the linear model still expects to gain: small once the point it was taken at is the best one
        change = np.einsum("grm,gm->gr", J, mean - trial[live]) / sigma
        done = better & (np.sum(change**2, axis=1) < 0.01)
        cost[kept] = now[better]
        trial[kept] = mean[better]
        worse = live[~better]
        trial[worse] = np.where(np.isfinite(cost[worse])[:, None], 0.5 * (trial[worse] + out.at[worse]), 0.5 * trial[worse])
        live = live[~done]
        if live.size == 0:
            break
    return out


def best_fit(readout: Readout, theta: np.ndarray, starts=()) -> Fits:
    """``fit`` of one theta from several starts, the best one: the background, a path that first asks for a loose match
    of the readings and then tightens it, and every correction in ``starts``. Gauss-Newton steps on a nonlinear equation
    can end in a hollow of their own, and a bad fit of the right equation looks exactly like a wrong equation."""
    theta = np.atleast_2d(theta)[:1]
    if readout.linear:
        return fit(readout, theta)
    sigma, steps = readout.sigma, readout.opts["newton"]
    readout.opts["newton"] = 2 * steps
    try:
        found = [fit(readout, theta)]
        w = None
        for loose in (10.0, 3.0):
            readout.sigma = loose * sigma
            w = fit(readout, theta, w).best(False)[:1]
        readout.sigma = sigma
        found += [fit(readout, theta, start) for start in (w, *starts)]
    finally:
        readout.sigma, readout.opts["newton"] = sigma, steps
    return min(found, key=lambda f: float(f.value[0]))


def marginal(readout: Readout, h: np.ndarray, J: np.ndarray, at: np.ndarray):
    """``(value, s, posterior mean of w)`` of the linearised model, s profiled over ``SCALES`` and refined."""
    sigma = readout.sigma
    good = np.isfinite(h).all(axis=1) & np.isfinite(J).all(axis=(1, 2))
    value, s = np.full(h.shape[0], np.inf), np.full(h.shape[0], np.nan)
    mean = np.full(at.shape, np.nan)
    if not good.any():
        return value, s, mean
    A = J[good] / sigma[:, None]
    d = (readout.obs.values - h[good] + np.einsum("grm,gm->gr", J[good], at[good])) / sigma
    left, sv, right = np.linalg.svd(A, full_matrices=False)
    proj = np.einsum("grk,gr->gk", left, d)
    rest = np.maximum(np.sum(d * d, axis=1) - np.sum(proj**2, axis=1), 0.0) + 2 * float(np.sum(np.log(sigma)))

    def curve(log_s):  # [group, point]
        grow = np.exp(2 * log_s)[:, :, None] * sv[:, None, :] ** 2
        return np.sum(proj[:, None, :] ** 2 / (1 + grow) + np.log1p(grow), axis=2) + rest[:, None]

    logs = np.broadcast_to(np.log(SCALES), (len(d), SCALES.size))
    for _ in range(3):  # zoom in around the best point
        values = curve(logs)
        k = np.clip(np.argmin(values, axis=1), 1, logs.shape[1] - 2)
        rows = np.arange(len(d))
        lo, hi = logs[rows, k - 1], logs[rows, k + 1]
        best_log, best = logs[rows, np.argmin(values, axis=1)], values.min(axis=1)
        logs = lo[:, None] + (hi - lo)[:, None] * np.linspace(0, 1, 11)
    value[good], s[good] = best, np.exp(best_log)
    s2 = s[good, None] ** 2
    mean[good] = np.einsum("gkm,gk->gm", right, s2 * sv / (1 + s2 * sv**2) * proj)
    return value, s, mean


# --- the search ----------------------------------------------------------------------------------------


@dataclass
class Axis:
    """How one coefficient is searched: ``value = forward(z)`` for z in [low, high]; ``sign`` 0: a plain scale."""

    name: str
    guess: float
    sign: int
    low: float
    high: float

    def forward(self, z):
        return self.sign * np.exp(z) if self.sign else np.asarray(z, dtype=float)

    def back(self, value: float) -> float:
        return math.log(abs(value)) if self.sign else float(value)


def axes_for(reading: Reading, unknown: dict[str, float], search: dict | None = None) -> list[Axis]:
    """``search``: name -> (low, high), overriding the default range around the guess."""
    out = []
    for name, guess in unknown.items():
        if _diffusive(reading, name) and not guess > 0:
            raise ValueError(f"{name} 乘在 u_xx 前面，猜测值必须是正数")
        given = (search or {}).get(name)
        low, high = (float(given[0]), float(given[1])) if given is not None else (
            sorted((guess / RANGE, guess * RANGE)) if guess else (-SPAN, SPAN))
        if not (math.isfinite(low) and math.isfinite(high) and low < high):
            raise ValueError(f"{name} 的搜索范围不对：({low}, {high})")
        sign = 1 if low > 0 else -1 if high < 0 else 0
        if _diffusive(reading, name) and sign != 1:
            raise ValueError(f"{name} 乘在 u_xx 前面，搜索范围必须是正数")
        ends = sorted((math.log(abs(low)), math.log(abs(high)))) if sign else (low, high)
        out.append(Axis(name, guess, sign, *ends))
    return out


def _diffusive(reading: Reading, name: str) -> bool:
    import sympy as sp

    return sp.Symbol(name) in sp.diff(reading.rhs, UXX).free_symbols


class Likelihood:
    """-2 log L as a function of the unknowns' search coordinates z, with the other coefficients as given."""

    def __init__(self, readout: Readout, axes: list[Axis]):
        self.readout, self.axes = readout, axes
        self.fixed = readout.model.theta()
        names = readout.model.names
        self.where = [names.index(a.name) if a.name in names else None for a in axes]
        self.at_end = [None if a.name in names else END_NAMES.index(a.name) for a in axes]
        self.w: np.ndarray | None = None  # where the nonlinear fits start
        self.last: Fits | None = None

    def theta(self, z: np.ndarray) -> np.ndarray:
        z = np.atleast_2d(z)
        theta = np.repeat(self.fixed[None], z.shape[0], axis=0)
        for k, (axis, at) in enumerate(zip(self.axes, self.where)):
            if at is not None:
                theta[:, at] = axis.forward(z[:, k])
        return theta

    def ends(self, z: np.ndarray) -> np.ndarray | None:
        """What the unknowns named ``END_NAMES`` add to the boundary data; None without such an unknown."""
        if all(at is None for at in self.at_end):
            return None
        z = np.atleast_2d(z)
        out = np.zeros((z.shape[0], 2))
        for k, (axis, at) in enumerate(zip(self.axes, self.at_end)):
            if at is not None:
                out[:, at] = axis.forward(z[:, k])
        return out

    def __call__(self, z: np.ndarray) -> np.ndarray:
        self.last = fit(self.readout, self.theta(z), self.w, self.ends(z))
        return self.last.value

    def settle(self, k: int = 0) -> None:
        """Start the next fits from the initial data found at row k of the last call (nonlinear equations only)."""
        if not self.readout.linear and math.isfinite(self.last.value[k]):
            self.w = self.last.at[k].copy()

    def inside(self, z: np.ndarray) -> np.ndarray:
        return np.clip(z, [a.low for a in self.axes], [a.high for a in self.axes])


def minimise(f: Likelihood, start: np.ndarray, free: list[int], width: np.ndarray, rounds: int = 12) -> tuple[np.ndarray, float]:
    """Damped Newton steps on the coordinates ``free`` from ``start``, all differences of a step in one batch."""
    z, h = np.array(start, dtype=float), width.copy()
    p = len(free)
    best = float(f(z[None])[0])
    f.settle()
    for _ in range(rounds):
        points = [z]
        pairs = [(i, j) for i in range(p) for j in range(i + 1, p)]
        for i in range(p):
            for sign in (1, -1):
                q = z.copy()
                q[free[i]] += sign * h[free[i]]
                points.append(q)
        for i, j in pairs:
            q = z.copy()
            q[free[i]] += h[free[i]]
            q[free[j]] += h[free[j]]
            points.append(q)
        v = f(np.array(points))
        if not np.all(np.isfinite(v)):
            h *= 0.3
            if np.all(h[free] < 1e-9 * (1 + np.abs(z[free]))):
                break
            continue
        up, down = v[1:2 * p + 1:2], v[2:2 * p + 2:2]
        H = np.diag(up - 2 * v[0] + down)
        for (i, j), both in zip(pairs, v[2 * p + 1:]):
            H[i, j] = H[j, i] = both - up[i] - up[j] + v[0]
        g = 0.5 * (up - down)
        eig, vec = np.linalg.eigh(H)
        step = -vec @ ((vec.T @ g) / np.maximum(np.abs(eig), 1e-6 * max(1.0, float(np.max(np.abs(eig))))))
        step = np.clip(step, -8.0, 8.0) * h[free]
        tries = np.repeat(z[None], 5, axis=0)
        tries[:, free] += np.outer([1.0, 0.5, 0.25, 0.1, 0.0], step)
        tries = f.inside(tries)
        got = f(tries)
        k = int(np.nanargmin(np.where(np.isfinite(got), got, np.inf)))
        f.settle(k)
        gain, moved = best - float(got[k]), np.abs(tries[k] - z)[free]
        z, best = tries[k], min(best, float(got[k]))
        # the difference step follows the curve: about one unit of -2 log L
        curvature = np.maximum(np.diag(H), 1e-12) / h[free] ** 2
        h[free] = np.clip(np.sqrt(1.0 / curvature), 1e-6 * (1 + np.abs(z[free])), width[free])
        if gain < 1e-4 and np.all(moved < 0.02 * h[free]):
            break
    return z, best


@dataclass
class Coefficient:
    name: str
    value: float
    interval: tuple[float, float]
    closed: tuple[bool, bool]
    guess: float
    state: str
    rivals: list[float] = field(default_factory=list)  # separate values that fit about as well

    def covers(self, value: float) -> bool:
        return self.interval[0] <= value <= self.interval[1]

    def text(self) -> str:
        lo, hi = self.interval
        ends = ("" if self.closed[0] else "≤") + f"{lo:.4g}", ("" if self.closed[1] else "≥") + f"{hi:.4g}"
        return f"{self.name} ≈ {self.value:.4g}，95% 区间 [{ends[0]}, {ends[1]}]（猜测值 {self.guess:.4g}）：{STATE_NAMES[self.state]}"


@dataclass
class ParameterFit:
    """Unknown coefficients found together with the initial data."""

    equation: str
    coefficients: list[Coefficient]
    state: str  # the weakest of the coefficients' states
    reasons: list[str]
    misfit: float  # rms residual of the readings / their std, at the estimate
    surprise: float  # p-value of the readings under the fitted model (chi-square of d' S^-1 d)
    score: float  # -2 log L at the estimate: smaller fits better
    readings: int
    correlation: np.ndarray | None = field(default=None, repr=False)
    x: np.ndarray | None = field(default=None, repr=False)
    times: np.ndarray | None = field(default=None, repr=False)
    u: np.ndarray | None = field(default=None, repr=False)
    std: np.ndarray | None = field(default=None, repr=False)  # of u, the coefficients' uncertainty included
    field_error: float = 0.0  # the part of it that comes from the coefficients, rms relative to u
    runtime: float = 0.0
    runs: int = 0

    @property
    def values(self) -> dict[str, float]:
        return {c.name: c.value for c in self.coefficients}

    @property
    def bic(self) -> float:
        """-2 log L with a charge for every fitted coefficient, to compare equations on the same readings."""
        return self.score + len(self.coefficients) * math.log(self.readings)

    def text(self) -> str:
        lines = [f"方程 {self.equation}", *("  " + c.text() for c in self.coefficients),
                 f"  读数拟合 {self.misfit:.3g}σ"]
        return "\n".join(lines + [f"  · {r}" for r in self.reasons])

    def to_dict(self) -> dict:
        return {"equation": self.equation, "state": self.state, "reasons": self.reasons, "misfit": self.misfit,
                "surprise": self.surprise, "score": self.score, "bic": self.bic, "readings": self.readings,
                "runtime": self.runtime, "runs": self.runs,
                "coefficients": [{"name": c.name, "value": c.value, "interval": list(c.interval),
                                  "closed": list(c.closed), "guess": c.guess, "state": c.state}
                                 for c in self.coefficients]}


def find_coefficients(problem: PDEProblem, obs: ObservationSet, unknown, equations: EquationBook | None = None,
                      options: dict | None = None, search: dict | None = None, reading: Reading | None = None,
                      field_wanted: bool = True) -> ParameterFit:
    """Estimate the coefficients named in ``unknown`` (their values in the problem are the guesses)."""
    started = time.perf_counter()
    view = problem.for_solver()
    names = [unknown] if isinstance(unknown, str) else list(unknown)
    text = equation_text(problem, equations)
    reading = reading or read_equation(text, tuple(view.coefficients))
    missing = [n for n in names if n not in reading.names]
    if missing:
        raise ValueError(f"方程 {text} 里没有系数 {'、'.join(missing)}（有：{'、'.join(reading.names) or '无'}）")
    if not names or len(set(names)) != len(names) or len(names) > MAX_UNKNOWN:
        raise ValueError(f"未知系数要 1 到 {MAX_UNKNOWN} 个，不能重复")
    readout = Readout(problem, obs, reading, options)
    axes = axes_for(reading, {n: view.coefficients.get(n, 0.0) for n in names}, search)
    f = Likelihood(readout, axes)
    p = len(axes)
    points, grid = _look(f)
    width = np.array([(a.high - a.low) / (grid - 1) for a in axes])
    unresolved = None
    for attempt in range(3):
        bottoms: list[tuple[np.ndarray, float, np.ndarray | None]] = []
        for start, w in points:
            f.w = w
            z, best = minimise(f, start, list(range(p)), 0.25 * width)
            if not any(np.all(np.abs(z - other) < 0.05 * width) for other, *_ in bottoms):
                bottoms.append((z, best, f.w))
        bottoms.sort(key=lambda b: b[1])
        z, best, home = bottoms[0]
        f.w = home
        here = fit(readout, f.theta(z), f.w)
        # the grid was chosen at the guess; the estimate may need a finer one
        try:
            finer = attempt < 2 and readout.refine(f.theta(z)[0], here.best(readout.linear)[0])
        except ValueError as exc:  # no grid resolves the answer: say so instead of refusing one
            unresolved, finer = str(exc), False
        if not finer:
            break
        points = [(q, w) for q, _, w in bottoms]
    rivals = [(q, w) for q, v, w in bottoms[1:] if v - best <= CHI2_95]
    bends = []
    for q, w in rivals:
        f.w = w
        bends.append(_hessian(f, q, 0.25 * width)[0])
    f.w = home
    found = fit(readout, f.theta(z), f.w)
    H, h = _hessian(f, z, 0.25 * width)
    sd = _spread(H)
    results = []
    for j, axis in enumerate(axes):
        (lo, lo_closed), (hi, hi_closed) = (_edge(f, z, best, j, side, sd[j], H) for side in (-1, 1))
        value = float(axis.forward(z[j]))
        low, high = sorted((float(axis.forward(lo)), float(axis.forward(hi))))
        if axis.sign < 0:
            lo_closed, hi_closed = hi_closed, lo_closed
        apart = []
        for (q, w), curved in zip(rivals, bends):  # the honest interval holds every value the readings cannot rule out
            if not low <= float(axis.forward(q[j])) <= high:
                apart.append(float(axis.forward(q[j])))
                f.w = w
                edges = [float(axis.forward(_edge(f, q, best, j, side, _spread(curved)[j], curved)[0]))
                         for side in (-1, 1)]
                low, high = min(low, *edges), max(high, *edges)
                f.w = home
        if not (lo_closed and hi_closed):
            state = UNIDENTIFIABLE
        elif apart or ((high / low if axis.sign > 0 else low / high) > WIDE if axis.sign else high - low > abs(value)):
            state = UNIDENTIFIABLE if apart else WEAK
        else:
            state = IDENTIFIED
        results.append(Coefficient(axis.name, value, (low, high), (lo_closed, hi_closed), axis.guess, state, apart))
    order = [IDENTIFIED, WEAK, UNIDENTIFIABLE]
    worst = max((c.state for c in results), key=order.index)
    correlation = _correlation(H)
    reasons = []
    for c in results:
        if c.rivals:
            values = "、".join(f"{v:.4g}" for v in (c.value, *c.rivals))
            reasons.append(f"{c.name} 有几个分开的值都说得通（{values}）：这些读数分不清是哪一个，不可辨识")
        elif c.state == UNIDENTIFIABLE:
            reasons.append(f"{c.name} 的区间一直开到搜索范围的边界：这些读数界定不了它，不可辨识")
        elif c.state == WEAK:
            reasons.append(f"{c.name} 的区间偏宽")
    if correlation is not None:
        for i in range(p):
            for j in range(i + 1, p):
                if abs(correlation[i, j]) > TWINS:
                    reasons.append(f"{axes[i].name} 和 {axes[j].name} 几乎分不开（相关系数 {correlation[i, j]:.2f}）："
                                   "两个一起变时读数差不多")
    if unresolved:
        reasons.append(f"这组系数下的解算不准，估计值和区间只供参考：{unresolved}")
        worst = UNIDENTIFIABLE
    misfit, surprise = goodness(readout, found)
    result = ParameterFit(text, results, worst, reasons, misfit, surprise, best, len(obs), correlation,
                          runs=readout.runs)
    if field_wanted:
        _field(readout, f, z, H, found, result)
    result.runtime = time.perf_counter() - started
    return result


def _look(f: Likelihood) -> tuple[list[tuple[np.ndarray, np.ndarray | None]], int]:
    """The lowest local minima on a grid over the searched box, best first, and the grid's points per unknown."""
    p = len(f.axes)
    per = (GRID if f.readout.linear else GRID_NONLINEAR)[p]
    grids = [np.linspace(a.low, a.high, per) for a in f.axes]
    points = np.stack([g.ravel() for g in np.meshgrid(*grids, indexing="ij")], axis=1)
    steps, f.readout.opts["newton"] = f.readout.opts["newton"], LOOK_STEPS
    seen = np.concatenate([[[a.back(a.guess) for a in f.axes]], points])
    values = f(seen)[1:]
    f.readout.opts["newton"] = steps
    if not np.isfinite(values).any():
        raise ValueError("搜索范围内的系数都算不出结果：检查方程、猜测值和初值")
    table = np.where(np.isfinite(values), values, np.inf).reshape((per,) * p)
    lowest = table <= minimum_filter(table, size=3, mode="nearest")
    found = np.nonzero(lowest.ravel() & np.isfinite(table.ravel()))[0]
    found = found[np.argsort(table.ravel()[found])]
    chosen = [0, *(found[:BASINS] + 1)]  # row 0 is the guess itself
    return [(f.inside(seen[k]), None if f.readout.linear else f.last.best(False)[k]) for k in chosen], per


def _hessian(f: Likelihood, z: np.ndarray, width: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Second derivatives of -2 log L at z in the search coordinates, by differences of about one unit in size."""
    p, h = z.size, width.copy()
    centre = float(f(z[None])[0])
    for _ in range(8):  # steps along which the curve rises by 0.3 to 3
        eye = np.diag(h)
        rise = 0.5 * (f(z + eye) + f(z - eye)) - centre
        rise = np.where(np.isfinite(rise), rise, 1e9)
        if np.all((rise > 0.3) & (rise < 3.0)):
            break
        h = np.clip(h * np.sqrt(1.0 / np.clip(rise, 1e-2, 1e4)), 1e-9 * (1 + np.abs(z)), width * 4)
    H = np.diag(2 * rise / h**2)
    pairs = [(i, j) for i in range(p) for j in range(i + 1, p)]
    if pairs:
        points = []
        for i, j in pairs:
            for si, sj in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                q = z.copy()
                q[i] += si * h[i]
                q[j] += sj * h[j]
                points.append(q)
        v = f(np.array(points)).reshape(-1, 4)
        for (i, j), (pp, pm, mp, mm) in zip(pairs, v):
            cross = (pp - pm - mp + mm) / (4 * h[i] * h[j])
            H[i, j] = H[j, i] = cross if math.isfinite(cross) else 0.0
    return H, h


def _spread(H: np.ndarray) -> np.ndarray:
    """Posterior std in the search coordinates; inf where the curve is flat."""
    try:
        cov = np.linalg.inv(H / 2)
    except np.linalg.LinAlgError:
        return np.full(len(H), np.inf)
    d = np.diag(cov)
    return np.where(d > 0, np.sqrt(np.abs(d)), np.inf)


def _correlation(H: np.ndarray) -> np.ndarray | None:
    if len(H) < 2:
        return None
    try:
        cov = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return None
    d = np.diag(cov)
    return cov / np.sqrt(np.outer(d, d)) if np.all(d > 0) else None


def _edge(f: Likelihood, z: np.ndarray, best: float, j: int, side: int, sd: float, H: np.ndarray) -> tuple[float, bool]:
    """Where the profile of coordinate j crosses the 95% level on one side: ``(z_j, found inside the range)``."""
    axis = f.axes[j]
    limit = axis.high if side > 0 else axis.low
    others = [i for i in range(z.size) if i != j]
    reach = abs(limit - z[j])
    if reach < 1e-12:
        return limit, False
    slope = -np.linalg.lstsq(H[np.ix_(others, others)], H[others, j], rcond=None)[0] if others else np.zeros(0)
    width = np.array([(a.high - a.low) / 40 for a in f.axes])
    home = f.w

    def rise(distance: float) -> float:
        """The profile this far from the estimate, above its minimum."""
        q = z.copy()
        q[j] += side * distance
        if others:
            q[others] += side * distance * slope
            f.w = home
            value = minimise(f, f.inside(q), others, np.minimum(width, 0.5 * sd) if math.isfinite(sd) else width,
                             rounds=3)[1]
            f.w = home
        else:
            value = float(f(q[None])[0])
        return max(value - best, 0.0) if math.isfinite(value) else math.inf

    step = min(1.96 * sd, reach) if math.isfinite(sd) and sd > 0 else reach / 8
    inner, low = 0.0, 0.0  # known to lie below the level, and the curve there
    for _ in range(12):
        outer = min(step, reach)
        high = rise(outer)
        if high > CHI2_95:
            break
        inner, low = outer, high
        if outer >= reach:
            return limit, False
        step *= 1.4
    else:
        return limit, False
    for k in range(12):  # the root of a parabola's square root is a straight line away
        if outer - inner < 1e-3 * outer:
            break
        if math.isfinite(high) and k % 4 != 3:
            share = (math.sqrt(CHI2_95) - math.sqrt(low)) / (math.sqrt(high) - math.sqrt(low))
        else:
            share = 0.5
        at = inner + min(max(share, 0.02), 0.98) * (outer - inner)
        value = rise(at)
        if abs(value - CHI2_95) < 0.03:
            return float(z[j] + side * at), True
        if value > CHI2_95:
            outer, high = at, value
        else:
            inner, low = at, value
    return float(z[j] + side * 0.5 * (inner + outer)), True


def goodness(readout: Readout, found: Fits, k: int = 0) -> tuple[float, float]:
    """``(rms residual / std, p-value)`` of group k: whether the readings look like draws from the fitted model."""
    J, at, s = found.J[k], found.at[k], found.s[k]
    sigma = readout.sigma
    fitted = found.h[k] + J @ (found.w[k] - at)
    misfit = float(np.sqrt(np.mean(((readout.obs.values - fitted) / sigma) ** 2)))
    d = (readout.obs.values - found.h[k] + J @ at) / sigma
    A = J / sigma[:, None] * s
    left, sv, _ = np.linalg.svd(A, full_matrices=False)
    proj = left.T @ d
    total = float(d @ d - proj @ proj + np.sum(proj**2 / (1 + sv**2)))
    return misfit, float(chi2.sf(total, max(1, d.size - 1)))


def _field(readout: Readout, f: Likelihood, z: np.ndarray, H: np.ndarray, found: Fits, result: ParameterFit) -> None:
    """The reconstruction at the estimate on an even grid, and its std from the joint posterior of w and theta."""
    model, n = readout.model, 128
    a, b = readout.view.domain[0]
    per = max(1, round(128 / (readout.levels.size - 1)))
    levels = np.linspace(0.0, readout.view.t_final, per * (readout.levels.size - 1) + 1)
    result.x, result.times = np.linspace(a, b, n + 1), levels
    watch = model.values(result.x)
    theta, w = f.theta(z), found.best(readout.linear)[:1]

    def run(starts, th):
        return model.run(starts, th, levels, None, max(1, math.ceil(readout.substeps / per)), watch=watch)

    out = run(readout.starts(w), theta)[:, 0]  # [level, point, 1 + modes]
    result.u = out[:, :, 0]
    G = (out[:, :, 1:] - out[:, :, :1]) / (1.0 if readout.linear else 1e-3)
    s = float(found.s[0])
    J = found.J[0] / readout.sigma[:, None]
    root = np.linalg.cholesky(np.linalg.inv(np.eye(J.shape[1]) / s**2 + J.T @ J))
    var = np.sum((G @ root) ** 2, axis=2)
    sd, own = _spread(H), np.zeros_like(var)
    if np.all(np.isfinite(sd)):  # the fields of the refitted starts along the coefficients' principal directions
        cov = np.linalg.inv(H / 2)
        eig, vec = np.linalg.eigh(cov)
        moves = [np.sqrt(max(e, 0.0)) * vec[:, i] for i, e in enumerate(eig)]
        for move in moves:
            near = f.inside(z + move)
            other = fit(readout, f.theta(near), None if readout.linear else found.at[0])
            if math.isfinite(other.value[0]):
                moved = run(readout.starts(other.best(readout.linear)[:1])[:, :, :1], f.theta(near))[:, 0, :, 0]
                own += np.where(np.isfinite(moved), moved - result.u, 0.0) ** 2
    else:
        own[:] = np.inf
    result.std = np.sqrt(var + own)
    result.field_error = float(np.sqrt(np.mean(own))) / max(float(np.sqrt(np.mean(result.u**2))), 1e-300)


__all__ = ["Coefficient", "ParameterFit", "find_coefficients", "fit", "Readout", "Likelihood", "goodness", "U", "UX",
           "LineModel"]
