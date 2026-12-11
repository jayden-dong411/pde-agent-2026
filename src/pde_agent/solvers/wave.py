"""1-D wave equation ``u_tt = c^2 * u_xx + f`` with Dirichlet boundaries."""

from __future__ import annotations

import numpy as np

from ..problem import PDEProblem
from .base import Snapshots, SolveResult, SolverSpec, check_growth, grid, growth_limit, step_work, time_segments


def solve_leapfrog(problem: PDEProblem, n: int, options: dict) -> SolveResult:
    """Central differences in space and time; stable for |c| dt / h <= 1.

    Where a save time changes the step (from dt1 to dt2) the first step of the new stretch is the
    variable-step form ``u+ = u + (dt2/dt1)(u - u-) + dt2 (dt1 + dt2)/2 * u_tt``.
    """
    c = problem.coefficients.get("c", 1.0)
    (x,) = grid(problem, n)
    h = float(x[1] - x[0])
    speed = abs(c) if abs(c) > 1e-12 else 1.0
    segments = time_segments(problem.t_final, options.get("cfl", 0.8) * h / speed, options)
    snaps = Snapshots(options, problem.t_final)
    g, f = problem.fn("boundary_value"), problem.fn("source")
    inner, ends = x[1:-1], x[[0, -1]]

    def lap(u):
        return u[:-2] - 2.0 * u[1:-1] + u[2:]

    u_prev = problem.fn("initial")(x)
    v0 = problem.fn("initial_velocity")(x)
    limit = growth_limit(u_prev, v0, f(x, 0.0, 0.0))
    snaps.take(0.0, lambda: u_prev)
    u = u_prev
    total, largest, dt_old = 0, 0.0, None
    for t0, t1, steps, dt in segments:
        s2 = (c * dt / h) ** 2
        first = np.empty_like(u)
        if dt_old is None:  # Taylor start: u(dt) = u0 + dt*v0 + dt^2/2 * u_tt(0)
            first[1:-1] = u_prev[1:-1] + dt * v0[1:-1] + 0.5 * (s2 * lap(u_prev) + dt**2 * f(inner, 0.0, 0.0))
        else:
            accel = (c / h) ** 2 * lap(u) + f(inner, 0.0, t0)
            first[1:-1] = u[1:-1] + (dt / dt_old) * (u[1:-1] - u_prev[1:-1]) + 0.5 * dt * (dt_old + dt) * accel
        first[[0, -1]] = g(ends, 0.0, t0 + dt)
        if dt_old is None:
            u = first
        else:
            u_prev, u = u, first
        for k in range(1, steps):
            u_next = np.empty_like(u)
            u_next[1:-1] = 2.0 * u[1:-1] - u_prev[1:-1] + s2 * lap(u) + dt**2 * f(inner, 0.0, t0 + k * dt)
            u_next[[0, -1]] = g(ends, 0.0, t0 + (k + 1) * dt)
            u_prev, u = u, u_next
            if k % 64 == 0:
                check_growth(u, limit, "wave.leapfrog", total + k)
        total, largest, dt_old = total + steps, max(largest, dt), dt
        snaps.take(t1, lambda: u)
    check_growth(u, limit, "wave.leapfrog", total)
    return snaps.attach(SolveResult(
        u=u, grid=(x,), n=n, t=problem.t_final, steps=total, dt=largest,
        work=float(x.size * total), info={"cfl": abs(c) * largest / h},
    ))


def cost(problem: PDEProblem, n: int) -> float:
    h = (problem.domain[0][1] - problem.domain[0][0]) / n
    speed = abs(problem.coefficients.get("c", 1.0))
    return step_work(problem, n, 0.8 * h / (speed if speed > 1e-12 else 1.0))


SOLVERS = (
    SolverSpec(
        name="wave.leapfrog",
        kind="wave",
        dims=(1,),
        boundaries=("dirichlet",),
        order=2.0,
        solve=solve_leapfrog,
        cost=cost,
        description="Second-order leapfrog (central differences in space and time)",
    ),
)
