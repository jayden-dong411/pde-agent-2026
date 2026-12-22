"""1-D advection ``u_t + c * u_x = f`` on a periodic interval."""

from __future__ import annotations

import numpy as np

from ..problem import PDEProblem
from .base import Snapshots, SolveResult, SolverSpec, check_growth, grid, growth_limit, step_work, time_segments


def _setup(problem: PDEProblem, n: int, cfl: float, options: dict):
    c = problem.coefficients.get("c", 1.0)
    (x,) = grid(problem, n)
    h = float(x[1] - x[0])
    xp = x[:-1]  # the last node repeats the first one
    speed = abs(c) if abs(c) > 1e-12 else 1.0
    segments = time_segments(problem.t_final, cfl * h / speed, options)
    u0 = problem.fn("initial")(xp)
    return c, x, xp, h, segments, u0


def _march(problem: PDEProblem, options: dict, segments, u: np.ndarray, step, name: str, limit: float):
    """Run ``step(u, t, dt) -> u`` over the stretches; returns (u, total steps, largest dt, snapshots)."""
    snaps = Snapshots(options, problem.t_final)
    snaps.take(0.0, lambda: np.append(u, u[0]))
    total, largest = 0, 0.0
    for t0, t1, steps, dt in segments:
        for k in range(steps):
            u = step(u, t0, k, dt)
            if k % 64 == 0:
                check_growth(u, limit, name, total + k)
        total, largest = total + steps, max(largest, dt)
        snaps.take(t1, lambda: np.append(u, u[0]))
    check_growth(u, limit, name, total)
    return u, total, largest, snaps


def _result(x, u, steps, dt, problem, info, snaps: Snapshots) -> SolveResult:
    return snaps.attach(SolveResult(
        u=np.append(u, u[0]), grid=(x,), n=x.size - 1, t=problem.t_final,
        steps=steps, dt=dt, work=float(u.size * steps), info=info,
    ))


def solve_upwind(problem: PDEProblem, n: int, options: dict) -> SolveResult:
    """First-order upwind differences; stable for |c| dt / h <= 1."""
    c, x, xp, h, segments, u = _setup(problem, n, options.get("cfl", 0.8), options)
    f = problem.fn("source")
    limit = growth_limit(u, f(xp, 0.0, 0.0))

    def step(u, t0, k, dt):
        nu = c * dt / h
        if c >= 0:
            du = u - np.roll(u, 1)
        else:
            du = np.roll(u, -1) - u
        return u - nu * du + dt * f(xp, 0.0, t0 + k * dt)

    u, steps, dt, snaps = _march(problem, options, segments, u, step, "advection.upwind", limit)
    return _result(x, u, steps, dt, problem, {"cfl": abs(c * dt / h)}, snaps)


def solve_lax_wendroff(problem: PDEProblem, n: int, options: dict) -> SolveResult:
    """Second-order Lax-Wendroff with a second-order source treatment."""
    c, x, xp, h, segments, u = _setup(problem, n, options.get("cfl", 0.8), options)
    f = problem.fn("source")
    limit = growth_limit(u, f(xp, 0.0, 0.0))

    def step(u, t0, k, dt):
        nu = c * dt / h
        t_half = t0 + (k + 0.5) * dt
        up, um = np.roll(u, -1), np.roll(u, 1)
        fh = f(xp, 0.0, t_half)
        fx = (np.roll(fh, -1) - np.roll(fh, 1)) / (2.0 * h)
        return u - 0.5 * nu * (up - um) + 0.5 * nu**2 * (up - 2.0 * u + um) + dt * fh - 0.5 * dt**2 * c * fx

    u, steps, dt, snaps = _march(problem, options, segments, u, step, "advection.lax_wendroff", limit)
    return _result(x, u, steps, dt, problem, {"cfl": abs(c * dt / h)}, snaps)


def solve_rk4_central4(problem: PDEProblem, n: int, options: dict) -> SolveResult:
    """Method of lines: fourth-order central differences in x, classical RK4 in time (low dissipation and dispersion)."""
    c, x, xp, h, segments, u = _setup(problem, n, options.get("cfl", RK4_CFL), options)
    f = problem.fn("source")
    limit = growth_limit(u, f(xp, 0.0, 0.0))

    def rhs(v: np.ndarray, t: float) -> np.ndarray:
        dx = (8.0 * (np.roll(v, -1) - np.roll(v, 1)) - (np.roll(v, -2) - np.roll(v, 2))) / (12.0 * h)
        return -c * dx + f(xp, 0.0, t)

    def step(u, t0, k, dt):
        t = t0 + k * dt
        k1 = rhs(u, t)
        k2 = rhs(u + 0.5 * dt * k1, t + 0.5 * dt)
        k3 = rhs(u + 0.5 * dt * k2, t + 0.5 * dt)
        k4 = rhs(u + dt * k3, t + dt)
        return u + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    u, steps, dt, snaps = _march(problem, options, segments, u, step, "advection.rk4_central4", limit)
    result = _result(x, u, steps, dt, problem, {"cfl": abs(c) * dt / h}, snaps)
    result.work *= RK4_WEIGHT
    return result


RK4_CFL = 1.0  # RK4 is stable on the imaginary axis up to 2.83; the 4th-order stencil's largest eigenvalue is 1.37 c/h
RK4_WEIGHT = 8.0  # four stages of a five-point stencil, against one three-point update for upwind or Lax-Wendroff


def cost_rk4(problem: PDEProblem, n: int) -> float:
    h = (problem.domain[0][1] - problem.domain[0][0]) / n
    speed = abs(problem.coefficients.get("c", 1.0))
    return RK4_WEIGHT * step_work(problem, n, RK4_CFL * h / (speed if speed > 1e-12 else 1.0))


def cost(problem: PDEProblem, n: int) -> float:
    h = (problem.domain[0][1] - problem.domain[0][0]) / n
    speed = abs(problem.coefficients.get("c", 1.0))
    return step_work(problem, n, 0.8 * h / (speed if speed > 1e-12 else 1.0))


SOLVERS = (
    SolverSpec(
        name="advection.upwind",
        kind="advection",
        dims=(1,),
        boundaries=("periodic",),
        order=1.0,
        solve=solve_upwind,
        cost=cost,
        traits=("dissipative", "nonoscillatory"),
        description="First-order upwind, monotone and robust",
    ),
    SolverSpec(
        name="advection.lax_wendroff",
        kind="advection",
        dims=(1,),
        boundaries=("periodic",),
        order=2.0,
        solve=solve_lax_wendroff,
        cost=cost,
        dispersion=(1 - 0.8**2) / 6,  # modified wavenumber at cfl 0.8
        description="Second-order Lax-Wendroff",
    ),
    SolverSpec(
        name="advection.rk4_central4",
        kind="advection",
        dims=(1,),
        boundaries=("periodic",),
        order=4.0,
        solve=solve_rk4_central4,
        cost=cost_rk4,
        dispersion=1 / 30 + RK4_CFL**4 / 120,  # the stencil's lag plus RK4's
        description="Method of lines: fourth-order central differences + RK4; pays off for tight tolerances and long times",
    ),
)
