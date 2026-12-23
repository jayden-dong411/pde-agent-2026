"""Assimilation for any 1-D time-dependent equation the agent has a solver for (v3.10.0).

The dedicated methods (heat in ``assimilate``, Burgers in ``burgers_da``) build the equation into a least-squares
system. This one only *calls* a solver: no adjoint, no Jacobian, nothing per equation, so it works with every
solver in the registry, those a language model wrote included.

What it gets is what every assimilator gets: the equation, its coefficients, the boundary data, a background guess
of the initial data, and sparse noisy readings; never ``exact``. The unknown is the correction to the background's
initial data, written in a few sine modes (sine and cosine modes and a constant on a periodic interval), with the
prior std of mode k ``sigma_b x scale / k``. Then an ensemble smoother with multiple data assimilation (ES-MDA,
Emerick and Reynolds 2013):

1. draw ``members`` corrections from the prior;
2. run the solver from each and read every run at the sensors;
3. move the corrections by the ensemble's own regression of correction on reading, with the noise variance inflated
   by ``iterations``; repeat 2-3 ``iterations`` times (on a linear equation that is one exact Bayesian update);
4. run the final ensemble: its mean is the answer, its spread the ``std``.

The solver is picked by measuring (``choose_solver``): every candidate runs the background on n and 2n intervals; of
those that move by less than ``numerical_tol`` the one with the least work is used, and while none does the grid is
doubled. What the chosen one still moves by is added to the reading noise.

Limits, on purpose stated here: the spread says nothing about a wrong equation, wrong coefficients or structure finer
than the modes, and it came out up to about twice too small in the trial runs behind the roadmap. So there is no
trust verdict yet (v3.11.0): the agent never calls these answers VERIFIED. At a shock the mean of the members smears
the front. An equation of second order in time takes its initial velocity as given; only u(x, 0) is corrected.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Callable

import numpy as np
import scipy.sparse as sparse
from scipy.interpolate import CubicSpline

from .assimilate import AssimilationResult, _interp, _scale, lf_problem, sigma_readings
from .observation import ObservationSet, check_inside, k_fold_sensors, operator, relative_l2
from .problem import PDEProblem
from .sandbox import SkillRunError
from .solvers import builtin_registry
from .solvers.base import SolverRegistry, SolverSpec
from .trajectories import run_trajectories
from .verify import SHOCK_KINDS

DEFAULTS = {
    "n": 64,  # solver grid intervals to start from (doubled up to max_n while the solver has not converged)
    "max_n": 256,
    "nt": 128,  # time levels of the answer, equally spaced over [0, t_final]
    "lf_n": 16,  # LF baseline's grid intervals
    "members": 60,
    "iterations": 4,
    "modes": 12,  # modes of the initial correction (v3.11.0: 8 left the finer ones out, unseen by the spread)
    "sigma_b": 0.5,  # prior std of the correction's first mode, relative to the field's scale
    "sigma_floor": 1e-3,  # smallest reading std used, relative to the scale
    "numerical_tol": 0.01,  # relative change of the background run on a doubled grid that counts as converged
    "time_budget": 600.0,  # seconds; a run predicted to take longer stops after its first pass
    "seed": 0,
    # evidence for the verdict (``generic_verdict``), off unless asked for: it costs about ``folds`` more ensembles
    "folds": 0,  # groups of sensors left out in turn
    "numerics": False,  # measure the solver's space and time error on the answer
}
METHODS = ("ensemble", "interp", "lf")
METHOD_NAMES = {"ensemble": "集合平滑（通用）", "interp": "传感器插值", "lf": "纯低保真"}
RETRIES = 4  # a member that blows up is pulled halfway to the others and run again, this often at most; then it
# becomes a copy of one that ran
CANDIDATES = 39  # positions tried for the next sensor
RUNAWAY = 100.0  # a member beyond this many times the field's scale counts as blown up: one such run (Fisher-KPP from
# slightly negative data heads for minus infinity) wrecks the regression of all the others


# --- set-up --------------------------------------------------------------------------------------------


def check(problem: PDEProblem, obs: ObservationSet) -> PDEProblem:
    view = problem.for_solver()  # an assimilator never sees the exact solution
    if view.dim != 1 or not view.time_dependent or view.boundary not in ("dirichlet", "periodic", "neumann", "robin"):
        raise ValueError("通用同化只支持一维时变方程，边界是 dirichlet、periodic、neumann 或 robin")
    if view.components is not None:
        raise ValueError("通用同化只支持单个未知量的方程")
    if obs.dim != 1 or obs.times is None:
        raise ValueError("readings need x and t")
    check_inside(obs, view.domain, view.t_final)
    if not view.has_field("initial"):
        raise ValueError("the model needs a background guess of the initial data (problem.initial)")
    return view


def _options(options: dict | None) -> dict:
    opts = {**DEFAULTS, **(options or {})}
    opts["numerics"] = bool(opts["numerics"])
    for name in DEFAULTS:
        if name != "numerics" and (isinstance(opts[name], bool) or not isinstance(opts[name], (int, float))):
            raise ValueError(f"{name} must be a number, got {opts[name]!r}")
    for name, low in (("n", 4), ("max_n", 4), ("nt", 2), ("lf_n", 4), ("members", 10), ("iterations", 1),
                      ("modes", 1), ("seed", 0), ("folds", 0)):
        opts[name] = int(opts[name])
        if opts[name] < low:
            raise ValueError(f"{name} must be at least {low}")
    for name in ("sigma_b", "sigma_floor", "numerical_tol", "time_budget"):
        opts[name] = float(opts[name])
        if not (math.isfinite(opts[name]) and opts[name] > 0):
            raise ValueError(f"{name} must be positive")
    opts["max_n"] = max(opts["n"], opts["max_n"])
    return opts


def time_levels(values, t_final: float) -> np.ndarray:
    """0 and the given times, sorted, those within rounding of each other or of the ends merged."""
    eps = 1e-9 * t_final
    out = [0.0]
    for t in sorted(float(v) for v in np.ravel(values)):
        t = t_final if abs(t - t_final) <= eps else t
        if t - out[-1] > eps:
            out.append(t)
    return np.array(out if len(out) > 1 else [0.0, float(t_final)])


def answer_levels(readings: np.ndarray, t_final: float, nt: int) -> np.ndarray:
    """The answer's time levels: at least ``nt`` equal steps over [0, t_final], and up to twice as many if that puts
    every reading time on a level (so the last run needs no extra stops); ``nt`` steps if nothing does."""
    for count in range(nt, 2 * nt + 1):
        at = readings / t_final * count
        if np.all(np.abs(at - np.round(at)) <= 1e-9 * count):
            return np.linspace(0.0, t_final, count + 1)
    return np.linspace(0.0, t_final, nt + 1)


def correction_basis(x: np.ndarray, boundary: str, modes: int) -> tuple[np.ndarray, np.ndarray]:
    """``(basis[mode, node], size[mode])``: the shapes the initial correction is made of and their relative prior std.

    Sines that vanish at the ends for Dirichlet data; a constant, sines and cosines up to the same wavenumber on a
    periodic interval; a constant and cosines where the boundary data leave u free (v3.12.0)."""
    s = (x - x[0]) / (x[-1] - x[0])
    if boundary == "periodic":
        k = np.arange(1, max(1, modes // 2) + 1)
        angle = 2 * math.pi * np.outer(k, s)
        return np.vstack([np.ones_like(s), np.sin(angle), np.cos(angle)]), np.concatenate([[1.0], 1.0 / k, 1.0 / k])
    if boundary in ("neumann", "robin"):
        k = np.arange(1, max(2, modes))
        return np.vstack([np.ones_like(s), np.cos(math.pi * np.outer(k, s))]), np.concatenate([[1.0], 1.0 / k])
    k = np.arange(1, modes + 1)
    return np.sin(math.pi * np.outer(k, s)), 1.0 / k


# --- the solver ----------------------------------------------------------------------------------------


@dataclass
class Choice:
    spec: SolverSpec
    n: int
    change: float  # relative L2 change of the background run when the grid is doubled
    background: np.ndarray  # the background run at the readings' times on the n-interval grid
    tried: list[dict] = field(default_factory=list)


def candidates(problem: PDEProblem, registry: SolverRegistry) -> list[SolverSpec]:
    """The grid solvers for this problem; at shocks only those that do not ring."""
    specs = [s for s in registry.for_problem(problem) if not {"neural", "adaptive"} & set(s.traits)]
    if problem.kind in SHOCK_KINDS:
        specs = [s for s in specs if "nonoscillatory" in s.traits] or specs
    return specs


def choose_solver(view: PDEProblem, registry: SolverRegistry, levels: np.ndarray, opts: dict,
                  time_order: int = 1) -> Choice:
    """Measure the candidates on the background run and pick one, with the grid it needs (see the module notes)."""
    specs = candidates(view, registry)
    if opts.get("solver"):
        specs = [s for s in specs if s.name == opts["solver"]]
        if not specs:
            raise ValueError(f"没有叫 {opts['solver']} 的方法能解这道题")
    if not specs:
        raise ValueError(f"还没有能解 {view.signature()} 的求解器：先让 agent 学会这个方程（--learn），再同化")
    a, b = view.domain[0]
    tried: list[dict] = []
    runs: dict[tuple[str, int], tuple[np.ndarray | None, float]] = {}

    def run(spec: SolverSpec, n: int):
        if (spec.name, n) not in runs:
            start = np.asarray(view.fn("initial")(np.linspace(a, b, n + 1), 0.0, 0.0), dtype=float)
            try:
                (u,), work, _ = run_trajectories(spec, view, [start], n, levels, None, time_order)
            except SkillRunError as exc:
                u, work = exc, 0.0
            if isinstance(u, Exception):
                tried.append({"method": spec.name, "n": n, "error": str(u)[:200]})
                u = None
            runs[spec.name, n] = (u, work)
        return runs[spec.name, n]

    n, best = opts["n"], None
    while True:
        found = []
        for spec in specs:
            coarse, work = run(spec, n)
            fine, _ = run(spec, 2 * n)
            if coarse is None or fine is None:
                continue
            change = relative_l2(coarse, fine[:, ::2])
            tried.append({"method": spec.name, "n": n, "change": change, "work": work})
            found.append((change, work, spec, coarse))
        good = [f for f in found if f[0] <= opts["numerical_tol"]]
        if good:
            best = (n, min(good, key=lambda f: f[1]))
            break
        if found:
            pick = min(found, key=lambda f: f[0])
            if best is None or pick[0] < best[1][0]:
                best = (n, pick)
        if 2 * n > opts["max_n"]:
            break
        n *= 2
    if best is None:
        why = "；".join(f"{t['method']}（n = {t['n']}）：{t['error']}" for t in tried if "error" in t)
        raise ValueError(f"现有的求解器都跑不完背景初值：{why[:600]}")
    n, (change, _, spec, coarse) = best
    return Choice(spec, n, float(change), coarse, tried)


# --- the smoother --------------------------------------------------------------------------------------


def smoother_step(Z: np.ndarray, Y: np.ndarray, y: np.ndarray, sigma: np.ndarray, inflation: float,
                  rng: np.random.Generator) -> np.ndarray:
    """One ES-MDA update of the parameters ``Z[member, parameter]`` from their predicted readings ``Y[member, k]``."""
    members = Z.shape[0]
    r = sigma * math.sqrt(inflation)
    A = (Z - Z.mean(axis=0)) / math.sqrt(members - 1)
    B = (Y - Y.mean(axis=0)) / r / math.sqrt(members - 1)
    D = (y - Y) / r + rng.normal(size=Y.shape)  # every member fits its own perturbed copy of the readings
    # Z + D B^T (I + B B^T)^-1 A: the Kalman gain written in the members' space, small however many readings
    return Z + (D @ B.T) @ np.linalg.solve(np.eye(members) + B @ B.T, A)


def readings_operator(x: np.ndarray, obs: ObservationSet, times: np.ndarray, periodic: bool) -> sparse.csr_matrix:
    """The readings as linear combinations of a space-time field (levels, nodes): cubic in x, linear in t.

    v3.11.0: linear interpolation in x (``observation.operator``) misreads the smoother's finest modes by a few
    percent on 64 intervals, more than the noise of a good sensor."""
    n, m = x.size - 1, len(obs)
    if n < 3:
        return operator(x, obs, times)
    at = np.clip((obs.coords[:, 0] - x[0]) / (x[-1] - x[0]) * n, 0.0, n)
    left = np.minimum(np.floor(at).astype(int), n - 1) - 1
    if not periodic:
        left = np.clip(left, 0, n - 3)
    s = at - left  # position in the 4-node stencil 0, 1, 2, 3
    wx = np.stack([-(s - 1) * (s - 2) * (s - 3) / 6, s * (s - 2) * (s - 3) / 2,
                   -s * (s - 1) * (s - 3) / 2, s * (s - 1) * (s - 2) / 6])
    nodes = left + np.arange(4)[:, None]
    if periodic:
        nodes = nodes % n
    level = np.clip(np.searchsorted(times, obs.times, side="right") - 1, 0, times.size - 2)
    w = np.clip((obs.times - times[level]) / (times[level + 1] - times[level]), 0.0, 1.0)
    rows = np.tile(np.arange(m), 8)
    cols = np.concatenate([((level + dn) * x.size + nodes).ravel() for dn in (0, 1)])
    vals = np.concatenate([(wx * wt).ravel() for wt in (1 - w, w)])
    return sparse.csr_matrix((vals, (rows, cols)), shape=(m, times.size * x.size))


class _Smoother:
    """Several ensembles that start from the same prior draws and see different readings, run side by side.

    The first one sees all readings and gives the answer; the others each leave out a group of sensors and are the
    held-out evidence of the verdict (``generic_verdict``). They share the first iteration's runs, and every later
    iteration is one batch of all of them, so a learned skill starts one process per iteration, not one per ensemble."""

    def __init__(self, ctx):
        self.ctx, view, opts = ctx, ctx.view, ctx.opts
        self.x = np.linspace(*view.domain[0], ctx.choice.n + 1)
        self.background = np.asarray(view.fn("initial")(self.x, 0.0, 0.0), dtype=float)
        self.basis, size = correction_basis(self.x, view.boundary, opts["modes"])
        self.size = size * opts["sigma_b"] * ctx.scale
        # a solver that still moves on a finer grid cannot be fitted closer than that
        self.numerical = ctx.choice.change * float(np.sqrt(np.mean(ctx.choice.background**2)))
        self.retried = 0
        self.floor = None  # members whose initial data went below zero run away: hold them at zero (see ``forward``)
        self.positive = bool(np.min(self.background) >= 0 and np.all(ctx.obs.values > -5 * np.maximum(ctx.obs.sigma(), 1e-300)))
        self.say = opts.get("_progress") or (lambda stage, text: None)

    def initial(self, Z: np.ndarray) -> np.ndarray:
        start = self.background + (Z * self.size) @ self.basis
        return start if self.floor is None else np.maximum(start, self.floor)

    def sigma(self, obs: ObservationSet) -> np.ndarray:
        return np.hypot(sigma_readings(obs, self.ctx.scale, self.ctx.opts), self.numerical)

    def forward(self, Z: np.ndarray, levels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The runs of ``Z[ensemble, member, parameter]`` at ``levels``; a member that blew up is pulled toward its
        ensemble's others and run again."""
        ctx, shape, members = self.ctx, Z.shape, Z.shape[1]
        Z = Z.reshape(-1, shape[-1]).copy()
        fields, todo = [None] * len(Z), list(range(len(Z)))
        for attempt in range(RETRIES + 1):
            answers, _, _ = run_trajectories(ctx.choice.spec, ctx.view, list(self.initial(Z[todo])), ctx.choice.n,
                                             levels, None, ctx.time_order)
            failed, why = [], ""
            for i, answer in zip(todo, answers):
                if not isinstance(answer, Exception) and np.max(np.abs(answer)) > RUNAWAY * ctx.scale:
                    answer = ValueError(f"解长到了场的量级的 {RUNAWAY:g} 倍以上")
                if isinstance(answer, Exception):
                    failed.append(i)
                    why = str(answer)
                else:
                    fields[i] = answer
            if failed and self.positive and self.floor is None:
                # a density is never negative, and a front runs away from the least negative value (v4.0.0): all of them again
                self.floor, fields, todo = 0.0, [None] * len(Z), list(range(len(Z)))
                continue
            if not failed:
                return Z.reshape(shape), np.stack(fields).reshape(shape[:2] + fields[0].shape)
            if attempt == RETRIES:
                raise ValueError(f"{len(failed)} 个集合成员用 {ctx.choice.spec.name} 一直算不完：{why[:200]}")
            for e in {i // members for i in failed}:
                mine = range(e * members, (e + 1) * members)
                good = [i for i in mine if fields[i] is not None]
                centre = Z[good].mean(axis=0) if good else np.zeros(shape[-1])  # 0: the background, which did run
                bad = [i for i in failed if i // members == e]
                if attempt == RETRIES - 1 and good:  # the mean of runs that work need not work itself: copy one that did
                    Z[bad] = Z[[good[j % len(good)] for j in range(len(bad))]]
                else:
                    Z[bad] = centre + 0.5 * (Z[bad] - centre)
            self.retried += len(failed)
            todo = failed
        raise AssertionError("unreachable")

    def readings(self, fields: np.ndarray, levels: np.ndarray, obs: ObservationSet) -> np.ndarray:
        """``fields[member, level, node]`` at the readings of ``obs``."""
        H = readings_operator(self.x, obs, levels, self.ctx.view.boundary == "periodic")
        return np.asarray(H @ fields.reshape(len(fields), -1).T).T

    def run(self, sets: list[ObservationSet], last_levels: np.ndarray) -> np.ndarray:
        """The final parameters ``Z[ensemble, member, parameter]``, one ensemble per set of readings."""
        ctx, opts = self.ctx, self.ctx.opts
        rngs = [np.random.default_rng(opts["seed"] if e == 0 else [opts["seed"], e]) for e in range(len(sets))]
        first = rngs[0].normal(size=(opts["members"], self.basis.shape[0]))
        Z = np.repeat(first[None], len(sets), axis=0)
        sigmas = [self.sigma(obs) for obs in sets]
        for k in range(opts["iterations"]):
            extra = f"（另有 {len(sets) - 1} 组留出传感器的集合）" if len(sets) > 1 else ""
            self.say("assimilate", f"集合平滑第 {k + 1}/{opts['iterations']} 次更新：{opts['members']} 个成员{extra}，"
                                   f"{ctx.choice.spec.name}，n = {ctx.choice.n}")
            started = time.perf_counter()
            Z_now, fields = self.forward(Z[:1] if k == 0 else Z, ctx.levels)
            one = time.perf_counter() - started
            # the runs still to come, the last one with more time levels
            left = one * ((opts["iterations"] - k) * len(sets) - 1 + max(1.0, last_levels.size / ctx.levels.size))
            if k == 0 and one + left > opts["time_budget"]:
                raise ValueError(f"估计要 {one + left:.0f} 秒，超过时间预算 {opts['time_budget']:.0f} 秒："
                                 f"减少 members（现在 {opts['members']}）或 nt，或者调大 time_budget")
            out = []
            for e, (obs, sigma, rng) in enumerate(zip(sets, sigmas, rngs)):
                now = 0 if k == 0 else e  # the first runs are the same for every ensemble
                Y = self.readings(fields[now], ctx.levels, obs)
                out.append(smoother_step(Z_now[now], Y, obs.values, sigma, opts["iterations"], rng))
            Z = np.stack(out)
        return Z


def _ensemble(ctx) -> AssimilationResult:
    view, obs, opts, choice = ctx.view, ctx.obs, ctx.opts, ctx.choice
    began = time.perf_counter()
    smoother = _Smoother(ctx)
    splits = list(k_fold_sensors(obs, opts["folds"])) if opts["folds"] >= 2 else []
    out_levels = answer_levels(ctx.levels, view.t_final, opts["nt"])
    last_levels = time_levels(np.concatenate([out_levels, ctx.levels]), view.t_final)
    Z = smoother.run([obs] + [train for train, _ in splits], last_levels)
    smoother.say("assimilate", "用更新后的集合跑全部时间层")
    Z0, fields = smoother.forward(Z[:1], last_levels)
    mean, spread = fields[0].mean(axis=0), fields[0].std(axis=0, ddof=1)
    fit = smoother.readings(mean[None], last_levels, obs)[0]
    pick = np.array([int(np.argmin(np.abs(last_levels - t))) for t in out_levels])
    result = AssimilationResult("ensemble", smoother.x, out_levels, mean[pick], std=spread[pick])
    sigma = smoother.sigma(obs)
    result.obs_misfit = float(np.sqrt(np.mean(((fit - obs.values) / sigma) ** 2)))
    size_of_answer = float(np.linalg.norm(result.u))
    result.info.update({
        "members": opts["members"], "iterations": opts["iterations"], "parameters": int(smoother.basis.shape[0]),
        "numerical_change": choice.change, "tried": choice.tried,
        # the ensemble's own error estimate: rms std / rms field. Not a verdict (see ``generic_verdict``)
        "spread": float(np.linalg.norm(result.std)) / size_of_answer if size_of_answer > 1e-300 else math.inf,
    })
    if opts["folds"] >= 2:
        result.info["advice"] = _next_sensor(smoother, fields[0], last_levels, obs, size_of_answer, pick)
    if splits:
        smoother.say("verify", f"用 {len(splits)} 组留出的传感器检查答案")
        _, held_fields = smoother.forward(Z[1:], ctx.levels)
        result.info["held_out"] = _held_out(smoother, splits, held_fields, mean, last_levels)
    if opts["numerics"]:
        smoother.say("verify", "空间和时间各加密一次，量求解器的误差")
        result.info["numerics"] = numerical_errors(view, choice.spec, smoother.initial(Z0[0].mean(axis=0)), choice.n,
                                                   last_levels, ctx.time_order)
    result.info.update({"retried": smoother.retried, "smoother_seconds": time.perf_counter() - began})
    return result


def _next_sensor(smoother: _Smoother, fields: np.ndarray, levels: np.ndarray, obs: ObservationSet, size: float,
                 pick: np.ndarray) -> dict | None:
    """Where one more sensor, read at the same times with the same noise, would cut the ensemble's spread the most,
    and the spread expected then (a virtual Kalman update in the members' space; no reading is made up)."""
    members = len(fields)
    x, taken = smoother.x, obs.sensors()[:, 0]
    A = (fields - fields.mean(axis=0))[:, pick].reshape(members, -1) / math.sqrt(members - 1)
    gram = A @ A.T
    a, b = x[0], x[-1]
    times, sigma = np.unique(np.round(obs.times, 12)), float(np.median(smoother.sigma(obs)))
    best = None
    for at in a + (b - a) * np.arange(1, CANDIDATES + 1) / (CANDIDATES + 1):
        if np.min(np.abs(taken - at)) <= 0.5 * (x[1] - x[0]):
            continue
        new = ObservationSet(np.full(times.size, at), np.zeros(times.size), times, sigma)
        Y = smoother.readings(fields, levels, new)
        B = (Y - Y.mean(axis=0)) / sigma / math.sqrt(members - 1)
        left = float(np.trace(np.linalg.solve(np.eye(members) + B @ B.T, gram)))
        if best is None or left < best[0]:
            best = (left, float(at))
    if best is None or not size > 0:
        return None
    return {"x": best[1], "spread_after": math.sqrt(max(best[0], 0.0)) / size}


def _held_out(smoother: _Smoother, splits, fields: np.ndarray, answer: np.ndarray, levels: np.ndarray) -> dict:
    """What the ensembles that did not get some sensors say there, and how far their fields are from the answer.

    ``ratio``: rms of the misses in units of what the ensemble expected (its spread and the noise): 1 when the spread
    is honest. ``error``: the misses beyond the noise, relative to the readings. ``spread``: the ensembles' rms
    spread at those points, relative to the readings. ``change``: relative L2 distance of each ensemble's mean from
    the answer over the readings' time levels, their rms."""
    ctx = smoother.ctx
    at = np.array([int(np.argmin(np.abs(levels - t))) for t in ctx.levels])
    reference = answer[at]
    miss, expected, noise, spread, size, change, worst = 0.0, 0.0, 0.0, 0.0, 0.0, [], []
    for (_, held), members in zip(splits, fields):
        Y = smoother.readings(members, ctx.levels, held)
        sigma, var = smoother.sigma(held), Y.var(axis=0, ddof=1)
        r2 = (Y.mean(axis=0) - held.values) ** 2
        miss += float(r2.sum())
        noise += float(np.sum(sigma**2))
        spread += float(var.sum())
        expected += float(np.sum(r2 / (var + sigma**2)))
        size += float(np.sum(held.values**2))
        change.append(relative_l2(members.mean(axis=0), reference))
        index = held.sensor_index()
        worst += [math.sqrt(float(np.mean((r2 / (var + sigma**2))[index == i]))) for i in range(index.max() + 1)]
    count = len(ctx.obs)
    size = max(size, 1e-300)
    return {"folds": len(splits), "ratio": math.sqrt(expected / count), "worst": max(worst),
            "error": math.sqrt(max(0.0, miss - noise) / size), "spread": math.sqrt(spread / size),
            "change": math.sqrt(float(np.mean(np.square(change))))}


def numerical_errors(view: PDEProblem, spec: SolverSpec, u0: np.ndarray, n: int, levels: np.ndarray,
                     time_order: int = 1) -> dict:
    """How far the solver's own error moves the answer, in space and in time (v3.11.0): relative L2 changes.

    Three runs from the answer's initial data: as used (step dt), the same grid with the step a doubled grid would
    take (at most dt / 2), and the doubled grid with that same step. The first two differ by the time error only
    (``time``), the last two by the space error only (``space``); ``total`` compares the first and the last. A solver
    that ignores ``dt_max`` cannot be split: ``time`` and ``space`` are None and ``total`` is a plain grid doubling."""
    a, b = view.domain[0]
    x, fine = np.linspace(a, b, n + 1), np.linspace(a, b, 2 * n + 1)
    u0_fine = refine_initial(x, u0, fine, view.boundary == "periodic")

    def run(start, grid_n, dt_max=None):
        options = {} if dt_max is None else {"dt_max": dt_max}
        (u,), _, dt = run_trajectories(spec, view, [start], grid_n, levels, options, time_order)
        if isinstance(u, Exception):
            raise u
        return u, dt

    out = {"space": None, "time": None, "total": math.inf, "dt": None}
    try:
        used, dt = run(u0, n)
        doubled, dt_fine = run(u0_fine, 2 * n)
        out["total"], out["dt"] = relative_l2(used, doubled[:, ::2]), dt
        if dt is None or dt_fine is None:
            return out
        step = min(dt / 2, dt_fine)
        short, dt_short = run(u0, n, step)
        if dt_short is None or dt_short > step * (1 + 1e-6):
            return out  # the solver took its own step all the same
        if dt_fine > step * (1 + 1e-6):
            doubled, _ = run(u0_fine, 2 * n, step)
        out.update(time=relative_l2(used, short), space=relative_l2(short, doubled[:, ::2]),
                   total=relative_l2(used, doubled[:, ::2]))
    except (RuntimeError, ArithmeticError, ValueError) as exc:  # SolverDiverged and SkillRunError included
        out["error"] = str(exc)[:200]
    return out


def refine_initial(x: np.ndarray, u: np.ndarray, fine: np.ndarray, periodic: bool) -> np.ndarray:
    """``u`` on a finer grid by a cubic spline (exact enough not to show up as solver error)."""
    if periodic:
        u = np.append(u[:-1], u[0])  # the two ends are the same point
    return CubicSpline(x, u, bc_type="periodic" if periodic else "not-a-knot")(fine)


# --- the baselines -------------------------------------------------------------------------------------


def interpolate(view: PDEProblem, obs: ObservationSet, x: np.ndarray, times: np.ndarray) -> np.ndarray:
    """The readings alone, interpolated in x (with the boundary data, or around the period) and then in t."""
    if view.boundary == "dirichlet":
        return _interp(SimpleNamespace(problem=view, obs=obs, x=x, times=times))
    levels = np.unique(np.round(obs.times, 12))
    length = x[-1] - x[0]
    frames = []
    for t in levels:
        now = np.abs(obs.times - t) <= 1e-12 * max(1.0, abs(t))
        xs, first = np.unique(obs.coords[now, 0], return_index=True)
        ys = obs.values[now][first]
        if view.boundary == "periodic":
            xs, ys = np.concatenate([xs - length, xs, xs + length]), np.tile(ys, 3)
        frames.append(np.interp(x, xs, ys))  # beyond the outer sensors of a free end: constant
    frames = np.array(frames)
    return np.stack([np.interp(times, levels, frames[:, i]) for i in range(x.size)], axis=1)


def _low_fidelity(ctx, x: np.ndarray, times: np.ndarray, coefficients: dict | None) -> np.ndarray | None:
    """The background run of the LF model (its own coefficients, a coarse grid) on the answer's grid; None if it
    blows up there. It is only a baseline here: the smoother does not use it."""
    n = min(ctx.opts["lf_n"], ctx.choice.n)
    lf = lf_problem(ctx.view, coefficients)
    coarse = np.linspace(x[0], x[-1], n + 1)
    try:
        (u,), _, _ = run_trajectories(ctx.choice.spec, lf, [lf.fn("initial")(coarse, 0.0, 0.0)], n, times, None,
                                   ctx.time_order)
    except SkillRunError:
        return None
    return None if isinstance(u, Exception) else np.stack([np.interp(x, coarse, row) for row in u])


# --- the entry -----------------------------------------------------------------------------------------


def assimilate_ensemble(problem: PDEProblem, obs: ObservationSet, registry: SolverRegistry | None = None,
                        method: str = "ensemble", lf_coefficients: dict | None = None, options: dict | None = None,
                        time_order: int = 1, choice: Choice | None = None) -> AssimilationResult:
    """Reconstruct the field of any 1-D time-dependent equation with a solver in ``registry`` (default: built in).

    ``method``: ``ensemble``, or a baseline (``lf``, ``interp``). ``time_order``: the equation's order in time
    (``Equation.time_order``). ``choice``: a solver already picked for this problem (held-out refits share it)."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {', '.join(METHODS)}")
    start = time.perf_counter()
    view, opts = check(problem, obs), _options(options)
    # the smoother runs to the readings' own times, unless there are more of them than the answer has levels
    levels = time_levels(obs.times, view.t_final)
    if levels.size > opts["nt"] + 1:
        levels = np.linspace(0.0, view.t_final, opts["nt"] + 1)
    registry = registry if registry is not None else builtin_registry()
    if choice is None:
        choice = choose_solver(view, registry, levels, opts, time_order)
    ctx = SimpleNamespace(view=view, obs=obs, opts=opts, levels=levels, choice=choice, time_order=time_order,
                          scale=_scale(choice.background, obs.values))
    if method == "ensemble":
        try:
            result = _ensemble(ctx)
        except SkillRunError as exc:
            raise ValueError(f"技能 {choice.spec.name} 批量求解失败：{exc}") from exc
        result.lf = _low_fidelity(ctx, result.x, result.times, lf_coefficients)
    else:
        x = np.linspace(*view.domain[0], choice.n + 1)
        times = answer_levels(levels, view.t_final, opts["nt"])
        lf = _low_fidelity(ctx, x, times, lf_coefficients)
        if method == "lf" and lf is None:
            raise ValueError(f"低保真模型在 {opts['lf_n']} 个区间的网格上发散了")
        result = AssimilationResult(method, x, times, lf if method == "lf" else interpolate(view, obs, x, times), lf)
        fit = result.at(obs.coords[:, 0], obs.times)
        result.obs_misfit = float(np.sqrt(np.mean(((fit - obs.values) / sigma_readings(obs, ctx.scale, opts)) ** 2)))
    result.info.update({"solver": choice.spec.name, "origin": choice.spec.origin, "n": choice.n, "nt": result.times.size - 1,
                        "lf_n": opts["lf_n"], "scale": ctx.scale})
    result.runtime = time.perf_counter() - start
    return result


def held_out_errors(obs: ObservationSet, runs: dict[str, Callable[[ObservationSet], AssimilationResult]],
                    folds: int = 3) -> dict[str, float]:
    """Each method's error at sensors it did not get: rms over ``folds`` groups of sensors, relative to the readings.

    How the agent picks between a dedicated method and the smoother without any truth. A method that fails on a fold
    counts as infinitely wrong; with fewer than two sensors there is nothing to hold out and the dict is empty."""
    wrong = {name: 0.0 for name in runs}
    size, splits = 0.0, list(k_fold_sensors(obs, folds))
    for train, held in splits:
        size += float(np.sum(held.values**2))
        for name, run in runs.items():
            try:
                miss = run(train).at(held.coords[:, 0], held.times) - held.values
                wrong[name] += float(np.sum(miss**2))
            except (ValueError, FloatingPointError):
                wrong[name] = math.inf
    if not splits:
        return {}
    return {name: math.sqrt(w / size if size > 0 else w) for name, w in wrong.items()}
