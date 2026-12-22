"""Fisher-KPP u_t = D*u_xx + r*u*(1 - u) + f with Dirichlet data: Crank-Nicolson diffusion, Heun reaction.

Written by a language model (Claude) from the task text, in the format the agent's own skills have, and admitted by
the same exam; ``generic_exam`` uses it as the "equation the agent just learned".
"""

import numpy as np
import scipy.sparse as sparse
from scipy.sparse.linalg import splu

from pde_agent.skill_api import Snapshots, SolveResult, check_growth, grid, growth_limit, laplacian_1d, time_segments

EQUATION = {
    "kind": "fisher_kpp",
    "form": "u_t = D*u_xx + r*u*(1 - u) + f",
    "time_order": 1,
    "defaults": {"D": 0.01, "r": 1.0},
    "description": "Fisher-KPP reaction-diffusion equation (nonlinear growth)",
}


def operator(u, x, y, t, c):
    """L(u) as a sympy expression, so that the PDE reads L(u) = f."""
    import sympy as sp

    return sp.diff(u, t) - c["D"] * sp.diff(u, x, 2) - c["r"] * u * (1 - u)


SOLVER = {
    "name": "fisher_kpp.imex_heun",
    "kind": "fisher_kpp",
    "dims": [1],
    "boundaries": ["dirichlet"],
    "order": 2,
    "description": "Crank-Nicolson for diffusion, Heun predictor-corrector for the reaction",
    "cost": {"steps": "h", "cfl": 0.5, "per_node": 4.0},
}


def solve(problem, n, options):
    D = problem.coefficients.get("D", 0.01)
    r = problem.coefficients.get("r", 1.0)
    (x,) = grid(problem, n)
    h = float(x[1] - x[0])
    inner, ends = x[1:-1], x[[0, -1]]
    g, f = problem.fn("boundary_value"), problem.fn("source")
    segments = time_segments(problem.t_final, min(options.get("cfl", 0.5) * h, 0.2 / max(abs(r), 1e-12)), options)
    snaps = Snapshots(options, problem.t_final)

    m = inner.size
    eye = sparse.identity(m, format="csc")
    a = D * laplacian_1d(m, h)

    def forcing(t):
        b = f(inner, 0.0, t) * np.ones(m)
        left, right = g(ends, 0.0, t)
        b[0] += D * left / h**2
        b[-1] += D * right / h**2
        return b

    def full(v, t):
        out = np.empty_like(x)
        out[1:-1] = v
        out[[0, -1]] = g(ends, 0.0, t)
        return out

    u0 = np.asarray(problem.fn("initial")(x), dtype=float)
    u = u0[1:-1].copy()
    limit = growth_limit(u0)
    snaps.take(0.0, lambda: u0)
    old = forcing(0.0)
    total, largest, factored = 0, 0.0, None
    for t0, t1, steps, dt in segments:
        if factored is None or abs(dt - factored) > 1e-12 * dt:
            factored = dt
            lhs = splu((eye - 0.5 * dt * a).tocsc())
            rhs_op = (eye + 0.5 * dt * a).tocsr()
        for k in range(steps):
            t = t0 + k * dt
            new = forcing(t + dt)
            base = rhs_op @ u + 0.5 * dt * (old + new)
            now = r * u * (1 - u)
            guess = lhs.solve(base + dt * now)
            u = lhs.solve(base + 0.5 * dt * (now + r * guess * (1 - guess)))
            old = new
            if k % 16 == 0:
                check_growth(u, limit, SOLVER["name"], total + k)
        total, largest = total + steps, max(largest, dt)
        snaps.take(t1, lambda: full(u, t1))
    return snaps.attach(SolveResult(u=full(u, problem.t_final), grid=(x,), n=n, t=problem.t_final, steps=total,
                                    dt=largest, work=float(2 * x.size * total)))
