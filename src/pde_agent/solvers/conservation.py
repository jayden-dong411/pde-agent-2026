"""Shock-capturing finite volumes for 1-D conservation laws ``u_t + F(u)_x = f``.

Two fluxes: linear advection ``F = c u`` and inviscid Burgers ``F = u^2 / 2``.
The grid nodes serve as cell centres, so results sit on the common node grid.
Periodic problems drop the repeated last node; Dirichlet problems hold the
boundary values in ghost cells (inflow or outflow, as the characteristics decide).

Methods: Rusanov (local Lax-Friedrichs, first order, monotone), MUSCL with a
minmod limiter and SSP-RK2 (second order away from extrema, no new extrema),
WENO5 with Lax-Friedrichs flux splitting and SSP-RK3 (fifth order on smooth
data, essentially non-oscillatory at jumps). ``work`` counts node updates times
flux evaluations per step: 1 for Rusanov, 4 for MUSCL, 12 for WENO5.

Linear advection steps with one fixed step. A nonlinear flux sets its step
anew every step from the current solution (largest |F'(u)| over the cells and
the boundary values at that time), so a solution that grows (a source, an
inflow) stays within the CFL limit and one that decays after a shock takes
longer steps; the last step lands on ``t_final``. A step is at most twice the
one before it (the first one is set by the data's speeds at both ends of the
run), so data that start at rest under a source do not leap to ``t_final`` in
one step; ``dt_max`` caps every step and save times are landed on exactly.
"""

from __future__ import annotations

import numpy as np

from ..problem import PDEProblem
from .base import (MAX_STEPS, Snapshots, SolveResult, SolverSpec, check_growth, dt_cap, grid, growth_limit, save_times,
                   step_work, time_segments)

STEP_GROWTH = 2.0  # a nonlinear run's step may at most double from one step to the next
GHOSTS = 3  # WENO5 reads three cells to each side
WEIGHT = {"rusanov": 1.0, "muscl": 4.0, "weno5": 12.0}
CFL = {"rusanov": 0.8, "muscl": 0.45, "weno5": 0.45}


def _flux(kind: str, coefficients: dict):
    if kind == "advection":
        c = coefficients.get("c", 1.0)
        return (lambda u: c * u), (lambda u: np.full_like(u, abs(c)))
    return (lambda u: 0.5 * u * u), np.abs


def conservation_form(problem: PDEProblem):
    """``(F, q)``: the flux of ``u_t + F(u)_x = f`` and the entropy flux ``q`` that goes with the entropy
    ``u^2/2`` (``q' = u F'``), for the kinds these solvers know; ``None`` for others."""
    if problem.kind == "advection":
        c = problem.coefficients.get("c", 1.0)
        return (lambda u: c * u), (lambda u: 0.5 * c * u * u)
    if problem.kind == "burgers_inviscid":
        return (lambda u: 0.5 * u * u), (lambda u: u ** 3 / 3.0)
    return None


def _speed(problem: PDEProblem, xs: np.ndarray) -> float:
    if problem.kind == "advection":
        return abs(problem.coefficients.get("c", 1.0))
    values = [np.abs(np.asarray(problem.fn("initial")(xs, 0.0, 0.0), dtype=float) * np.ones_like(xs))]
    if problem.boundary == "dirichlet" and problem.expr("boundary_value") is not None:
        ends = xs[[0, -1]]
        values += [np.abs(np.asarray(problem.fn("boundary_value")(ends, 0.0, t), dtype=float) * np.ones(2))
                   for t in (0.0, problem.t_final)]
    top = float(max(np.max(v) for v in values))
    return top if np.isfinite(top) and top > 1e-12 else 1.0


def _minmod(a, b):
    return np.where(a * b > 0, np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0)


def _weno_left(v0, v1, v2, v3, v4):
    """Fifth-order WENO value at the right face of the cell v2, from cells v0..v4 (left-biased)."""
    eps = 1e-6
    b0 = 13 / 12 * (v0 - 2 * v1 + v2) ** 2 + 0.25 * (v0 - 4 * v1 + 3 * v2) ** 2
    b1 = 13 / 12 * (v1 - 2 * v2 + v3) ** 2 + 0.25 * (v1 - v3) ** 2
    b2 = 13 / 12 * (v2 - 2 * v3 + v4) ** 2 + 0.25 * (3 * v2 - 4 * v3 + v4) ** 2
    a0, a1, a2 = 0.1 / (eps + b0) ** 2, 0.6 / (eps + b1) ** 2, 0.3 / (eps + b2) ** 2
    q0 = (2 * v0 - 7 * v1 + 11 * v2) / 6
    q1 = (-v1 + 5 * v2 + 2 * v3) / 6
    q2 = (2 * v2 + 5 * v3 - v4) / 6
    return (a0 * q0 + a1 * q1 + a2 * q2) / (a0 + a1 + a2)


def _face_fluxes(method: str, ue: np.ndarray, flux, speed) -> np.ndarray:
    """Numerical flux at the faces between the extended cells ``ue`` (m + 2 GHOSTS cells -> m + 1 faces)."""
    g = GHOSTS
    m = ue.size - 2 * g
    if method == "rusanov":
        left, right = ue[g - 1:g + m], ue[g:g + m + 1]
    elif method == "muscl":
        slope = _minmod(ue[1:-1] - ue[:-2], ue[2:] - ue[1:-1])  # for cells 1 .. size-2
        left = ue[g - 1:g + m] + 0.5 * slope[g - 2:g - 1 + m]
        right = ue[g:g + m + 1] - 0.5 * slope[g - 1:g + m]
    else:  # weno5 with global Lax-Friedrichs splitting
        alpha = float(np.max(speed(ue)))
        fp = 0.5 * (flux(ue) + alpha * ue)
        fm = 0.5 * (flux(ue) - alpha * ue)
        # face i+1/2 for i = g-1 .. g+m-1
        idx = np.arange(g - 1, g + m)
        plus = _weno_left(fp[idx - 2], fp[idx - 1], fp[idx], fp[idx + 1], fp[idx + 2])
        minus = _weno_left(fm[idx + 3], fm[idx + 2], fm[idx + 1], fm[idx], fm[idx - 1])
        return plus + minus
    a = np.maximum(speed(left), speed(right))
    return 0.5 * (flux(left) + flux(right)) - 0.5 * a * (right - left)


def _solve(problem: PDEProblem, n: int, options: dict, method: str) -> SolveResult:
    name = f"{problem.kind}.{method}"
    if n < GHOSTS + 1:  # a periodic grid wraps its ghost cells from GHOSTS cells of its own (v3.1.1)
        raise ValueError(f"{name} needs n >= {GHOSTS + 1}, got {n}")
    flux, speed = _flux(problem.kind, problem.coefficients)
    (x,) = grid(problem, n)
    h = float(x[1] - x[0])
    periodic = problem.boundary == "periodic"
    cells = x[:-1] if periodic else x
    cfl = options.get("cfl", CFL[method])
    first_step = cfl * h / _speed(problem, x)
    u = np.asarray(problem.fn("initial")(cells, 0.0, 0.0), dtype=float) * np.ones_like(cells)
    f = problem.fn("source")
    g_fn = None if periodic else problem.fn("boundary_value")
    limit = growth_limit(u, f(cells, 0.0, 0.0))
    g = GHOSTS
    snaps = Snapshots(options, problem.t_final)

    def rhs(v: np.ndarray, t: float) -> np.ndarray:
        if periodic:
            ue = np.concatenate([v[-g:], v, v[:g]])
        else:
            left, right = np.asarray(g_fn(x[[0, -1]], 0.0, t), dtype=float) * np.ones(2)
            ue = np.concatenate([np.full(g, left), v, np.full(g, right)])
        faces = _face_fluxes(method, ue, flux, speed)
        return -(faces[1:] - faces[:-1]) / h + f(cells, 0.0, t)

    def advance(u: np.ndarray, t: float, dt: float) -> np.ndarray:
        if method == "rusanov":
            return u + dt * rhs(u, t)
        if method == "muscl":  # SSP-RK2 (Heun)
            u1 = u + dt * rhs(u, t)
            return 0.5 * u + 0.5 * (u1 + dt * rhs(u1, t + dt))
        u1 = u + dt * rhs(u, t)  # SSP-RK3
        u2 = 0.75 * u + 0.25 * (u1 + dt * rhs(u1, t + dt))
        return u / 3 + 2 / 3 * (u2 + dt * rhs(u2, t + 0.5 * dt))

    def nodes(u: np.ndarray, t: float) -> np.ndarray:
        """The cell values as node values at time t (boundary nodes hold the data where the flow enters)."""
        if periodic:
            return np.append(u, u[0])
        out = u.copy()
        out[[0, -1]] = np.asarray(g_fn(x[[0, -1]], 0.0, t), dtype=float) * np.ones(2)
        if problem.kind == "burgers_inviscid":
            if u[0] < 0:
                out[0] = u[0]
            if u[-1] > 0:
                out[-1] = u[-1]
        elif problem.coefficients.get("c", 1.0) >= 0:
            out[-1] = u[-1]
        else:
            out[0] = u[0]
        return out

    snaps.take(0.0, lambda: nodes(u, 0.0))
    if problem.kind == "advection":
        steps, largest = 0, 0.0
        for t0, t1, count, dt in time_segments(problem.t_final, first_step, options):
            for k in range(count):
                u = advance(u, t0 + k * dt, dt)
                if k % 64 == 0:
                    check_growth(u, limit, name, steps + k)
            steps, largest = steps + count, max(largest, dt)
            snaps.take(t1, lambda: nodes(u, t1))
        dt = largest
    else:  # nonlinear: the step follows the current wave speeds
        cap = dt_cap(options)
        stops = [s for s in save_times(options, problem.t_final) if 0.0 < s < problem.t_final] + [problem.t_final]
        t, steps, largest, ceiling = 0.0, 0, 0.0, first_step
        for stop in stops:
            while t < stop * (1 - 1e-12):
                fastest = float(np.max(speed(u))) if u.size else 0.0
                if g_fn is not None:
                    fastest = max(fastest, float(np.max(np.abs(np.asarray(g_fn(x[[0, -1]], 0.0, t), dtype=float)))))
                step = min(cfl * h / max(fastest, 1e-12), ceiling)
                ceiling = STEP_GROWTH * step
                if cap is not None:
                    step = min(step, cap)
                step = min(step, stop - t)
                remaining = stop - t - step
                if 0 < remaining < 1e-9 * stop:
                    step += remaining  # do not leave a sliver for a last step
                u = advance(u, t, step)
                t, steps, largest = t + step, steps + 1, max(largest, step)
                if t >= stop * (1 - 1e-12):
                    t = stop  # land exactly, so the next stretch starts where a run that stops here ends
                if steps % 64 == 0:
                    check_growth(u, limit, name, steps)
                if steps > MAX_STEPS:
                    raise ValueError(f"needs more than {MAX_STEPS} time steps; this grid is too fine for the scheme")
            snaps.take(stop, lambda: nodes(u, stop))
        dt = problem.t_final / max(steps, 1)  # the mean step, for the checks that step around t_final
    check_growth(u, limit, name, steps)
    out = nodes(u, problem.t_final)
    return snaps.attach(SolveResult(u=out, grid=(x,), n=n, t=problem.t_final, steps=steps, dt=dt,
                                    work=float(cells.size * steps * WEIGHT[method]),
                                    info={"cfl": cfl if problem.kind != "advection" else dt * _speed(problem, x) / h,
                                          "largest_step": largest}))


def _cost(method: str):
    def cost(problem: PDEProblem, n: int) -> float:
        (x,) = grid(problem, n)
        h = float(x[1] - x[0])
        return WEIGHT[method] * step_work(problem, n, CFL[method] * h / _speed(problem, x))
    return cost


def _has_jumps(problem: PDEProblem) -> bool:
    from ..verify import error_norm

    return error_norm(problem) == "l1"


def _spec(kind: str, method: str, order: float, description: str, boundaries, traits=(), accepts=None) -> SolverSpec:
    return SolverSpec(
        name=f"{kind}.{method}", kind=kind, dims=(1,), boundaries=boundaries, order=order, accepts=accepts,
        solve=lambda p, n, o, m=method: _solve(p, n, o, m), cost=_cost(method), traits=("nonoscillatory",) + traits,
        description=description,
    )


SOLVERS = (
    _spec("burgers_inviscid", "rusanov", 1.0, "Rusanov (local Lax-Friedrichs) finite volume, first order, monotone",
          ("periodic", "dirichlet"), ("dissipative",)),
    _spec("burgers_inviscid", "muscl", 2.0, "MUSCL with minmod limiter and SSP-RK2, second order, no new extrema",
          ("periodic", "dirichlet")),
    _spec("burgers_inviscid", "weno5", 3.0, "WENO5 with Lax-Friedrichs splitting and SSP-RK3 (third order overall)",
          ("periodic", "dirichlet")),
    # for linear advection the limited schemes are only offered when the data jump: on smooth data the limiter
    # clips extrema and the linear schemes (Lax-Wendroff, RK4 + central differences) are cheaper for the same error
    _spec("advection", "muscl", 2.0, "MUSCL with minmod limiter and SSP-RK2; no oscillations at jumps",
          ("periodic",), accepts=_has_jumps),
    _spec("advection", "weno5", 3.0, "WENO5 with SSP-RK3 (fifth order in space, third in time); non-oscillatory at jumps",
          ("periodic",), accepts=_has_jumps),
)
