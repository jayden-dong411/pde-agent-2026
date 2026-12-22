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
    "modes": 8,  # modes of the initial correction
    "sigma_b": 0.5,  # prior std of the correction's first mode, relative to the field's scale
    "sigma_floor": 1e-3,  # smallest reading std used, relative to the scale
    "numerical_tol": 0.01,  # relative change of the background run on a doubled grid that counts as converged
    "time_budget": 600.0,  # seconds; a run predicted to take longer stops after its first pass
    "seed": 0,
}
METHODS = ("ensemble", "interp", "lf")
METHOD_NAMES = {"ensemble": "集合平滑（通用）", "interp": "传感器插值", "lf": "纯低保真"}
RETRIES = 4  # a member that blows up is pulled halfway to the others and run again, this often at most


# --- set-up --------------------------------------------------------------------------------------------


def check(problem: PDEProblem, obs: ObservationSet) -> PDEProblem:
    view = problem.for_solver()  # an assimilator never sees the exact solution
    if view.dim != 1 or not view.time_dependent or view.boundary not in ("dirichlet", "periodic"):
        raise ValueError("通用同化只支持一维时变方程，边界是 dirichlet 或 periodic")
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
    for name in DEFAULTS:
        if isinstance(opts[name], bool) or not isinstance(opts[name], (int, float)):
            raise ValueError(f"{name} must be a number, got {opts[name]!r}")
    for name, low in (("n", 4), ("max_n", 4), ("nt", 2), ("lf_n", 4), ("members", 10), ("iterations", 1),
                      ("modes", 1), ("seed", 0)):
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


def correction_basis(x: np.ndarray, boundary: str, modes: int) -> tuple[np.ndarray, np.ndarray]:
    """``(basis[mode, node], size[mode])``: the shapes the initial correction is made of and their relative prior std.

    Sines that vanish at the ends for Dirichlet data; a constant, sines and cosines up to the same wavenumber on a
    periodic interval."""
    s = (x - x[0]) / (x[-1] - x[0])
    if boundary == "periodic":
        k = np.arange(1, max(1, modes // 2) + 1)
        angle = 2 * math.pi * np.outer(k, s)
        return np.vstack([np.ones_like(s), np.sin(angle), np.cos(angle)]), np.concatenate([[1.0], 1.0 / k, 1.0 / k])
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
                (u,), work = run_trajectories(spec, view, [start], n, levels, None, time_order)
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


def _ensemble(ctx) -> AssimilationResult:
    view, obs, opts, choice = ctx.view, ctx.obs, ctx.opts, ctx.choice
    say = opts.get("_progress") or (lambda stage, text: None)
    began = time.perf_counter()
    rng = np.random.default_rng(opts["seed"])
    x = np.linspace(*view.domain[0], choice.n + 1)
    background = np.asarray(view.fn("initial")(x, 0.0, 0.0), dtype=float)
    basis, size = correction_basis(x, view.boundary, opts["modes"])
    size = size * opts["sigma_b"] * ctx.scale
    # a solver that still moves on a finer grid cannot be fitted closer than that
    numerical = choice.change * float(np.sqrt(np.mean(choice.background**2)))
    sigma = np.hypot(sigma_readings(obs, ctx.scale, opts), numerical)
    retried = [0]

    def forward(Z: np.ndarray, levels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The runs of all members at ``levels``; a member that blew up is pulled toward the others and run again."""
        Z, fields, todo = Z.copy(), [None] * len(Z), list(range(len(Z)))
        for attempt in range(RETRIES + 1):
            answers, _ = run_trajectories(choice.spec, view, list(background + (Z[todo] * size) @ basis), choice.n,
                                          levels, None, ctx.time_order)
            failed, why = [], ""
            for i, answer in zip(todo, answers):
                if isinstance(answer, Exception):
                    failed.append(i)
                    why = str(answer)
                else:
                    fields[i] = answer
            if not failed:
                return Z, np.stack(fields)
            if attempt == RETRIES:
                raise ValueError(f"{len(failed)} 个集合成员用 {choice.spec.name} 一直算不完：{why[:200]}")
            good = [i for i, u in enumerate(fields) if u is not None]
            centre = Z[good].mean(axis=0) if good else np.zeros(Z.shape[1])  # 0: the background, which did run
            Z[failed] = centre + 0.5 * (Z[failed] - centre)
            retried[0] += len(failed)
            todo = failed
        raise AssertionError("unreachable")

    def readings(fields: np.ndarray, levels: np.ndarray) -> np.ndarray:
        H = operator(x, obs, levels)
        return np.asarray(H @ fields.reshape(len(fields), -1).T).T

    Z = rng.normal(size=(opts["members"], basis.shape[0]))
    out_levels = np.linspace(0.0, view.t_final, opts["nt"] + 1)
    last_levels = time_levels(np.concatenate([out_levels, ctx.levels]), view.t_final)
    for k in range(opts["iterations"]):
        say("assimilate", f"集合平滑第 {k + 1}/{opts['iterations']} 次更新：{opts['members']} 个成员，"
                          f"{choice.spec.name}，n = {choice.n}")
        started = time.perf_counter()
        Z, fields = forward(Z, ctx.levels)
        one = time.perf_counter() - started
        # the runs still to come, the last one with more time levels
        left = one * (opts["iterations"] - k - 1 + max(1.0, last_levels.size / ctx.levels.size))
        if k == 0 and one + left > opts["time_budget"]:
            raise ValueError(f"估计要 {one + left:.0f} 秒，超过时间预算 {opts['time_budget']:.0f} 秒："
                             f"减少 members（现在 {opts['members']}）或 nt，或者调大 time_budget")
        Z = smoother_step(Z, readings(fields, ctx.levels), obs.values, sigma, opts["iterations"], rng)
    say("assimilate", "用更新后的集合跑全部时间层")
    Z, fields = forward(Z, last_levels)
    mean, spread = fields.mean(axis=0), fields.std(axis=0, ddof=1)
    fit = readings(mean[None], last_levels)[0]
    pick = np.array([int(np.argmin(np.abs(last_levels - t))) for t in out_levels])
    result = AssimilationResult("ensemble", x, out_levels, mean[pick], std=spread[pick])
    result.obs_misfit = float(np.sqrt(np.mean(((fit - obs.values) / sigma) ** 2)))
    size_of_answer = float(np.linalg.norm(result.u))
    result.info.update({
        "members": opts["members"], "iterations": opts["iterations"], "parameters": int(basis.shape[0]),
        "retried": retried[0], "numerical_change": choice.change, "tried": choice.tried,
        # the ensemble's own error estimate: rms std / rms field. Not a verdict (see the module notes)
        "spread": float(np.linalg.norm(result.std)) / size_of_answer if size_of_answer > 1e-300 else math.inf,
        "smoother_seconds": time.perf_counter() - began,
    })
    return result


# --- the baselines -------------------------------------------------------------------------------------


def interpolate(view: PDEProblem, obs: ObservationSet, x: np.ndarray, times: np.ndarray) -> np.ndarray:
    """The readings alone, interpolated in x (with the boundary data, or around the period) and then in t."""
    if view.boundary != "periodic":
        return _interp(SimpleNamespace(problem=view, obs=obs, x=x, times=times))
    levels = np.unique(np.round(obs.times, 12))
    length = x[-1] - x[0]
    frames = []
    for t in levels:
        now = np.abs(obs.times - t) <= 1e-12 * max(1.0, abs(t))
        xs, first = np.unique(obs.coords[now, 0], return_index=True)
        ys = obs.values[now][first]
        frames.append(np.interp(x, np.concatenate([xs - length, xs, xs + length]), np.tile(ys, 3)))
    frames = np.array(frames)
    return np.stack([np.interp(times, levels, frames[:, i]) for i in range(x.size)], axis=1)


def _low_fidelity(ctx, x: np.ndarray, times: np.ndarray, coefficients: dict | None) -> np.ndarray | None:
    """The background run of the LF model (its own coefficients, a coarse grid) on the answer's grid; None if it
    blows up there. It is only a baseline here: the smoother does not use it."""
    n = min(ctx.opts["lf_n"], ctx.choice.n)
    lf = lf_problem(ctx.view, coefficients)
    coarse = np.linspace(x[0], x[-1], n + 1)
    try:
        (u,), _ = run_trajectories(ctx.choice.spec, lf, [lf.fn("initial")(coarse, 0.0, 0.0)], n, times, None,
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
        times = np.linspace(0.0, view.t_final, opts["nt"] + 1)
        lf = _low_fidelity(ctx, x, times, lf_coefficients)
        if method == "lf" and lf is None:
            raise ValueError(f"低保真模型在 {opts['lf_n']} 个区间的网格上发散了")
        result = AssimilationResult(method, x, times, lf if method == "lf" else interpolate(view, obs, x, times), lf)
        fit = result.at(obs.coords[:, 0], obs.times)
        result.obs_misfit = float(np.sqrt(np.mean(((fit - obs.values) / sigma_readings(obs, ctx.scale, opts)) ** 2)))
    result.info.update({"solver": choice.spec.name, "origin": choice.spec.origin, "n": choice.n, "nt": opts["nt"],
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
