"""Reaction-diffusion u_t = D*u_xx - r*u + f with Crank-Nicolson (example skill).

This file shows the format of a learned skill. It is given to the language
model as an example and is used by the tests.
"""

import numpy as np
import scipy.sparse as sparse
from scipy.sparse.linalg import splu

from pde_agent.skill_api import Snapshots, SolveResult, check_growth, grid, growth_limit, laplacian_1d, time_segments

# Only needed when the skill introduces a new equation kind.
EQUATION = {
    "kind": "reaction_diffusion",
    "form": "u_t = D * u_xx - r * u + f",
    "time_order": 1,
    "defaults": {"D": 1.0, "r": 1.0},
    "description": "Linear reaction-diffusion equation",
}


def operator(u, x, y, t, c):
    """L(u) as a sympy expression, so that the PDE reads L(u) = f."""
    import sympy as sp

    return sp.diff(u, t) - c["D"] * sp.diff(u, x, 2) + c["r"] * u


SOLVER = {
    "name": "reaction_diffusion.crank_nicolson",
    "kind": "reaction_diffusion",
    "dims": [1],
    "boundaries": ["dirichlet"],
    "order": 2,
    "description": "Crank-Nicolson in time, central differences in space",
    # optional, for the method selector: dt = cfl * h (see solve), one sparse solve per step
    "cost": {"steps": "h", "cfl": 1.0, "per_node": 2.0},
}


def solve(problem, n, options):
    D = problem.coefficients.get("D", 1.0)
    r = problem.coefficients.get("r", 1.0)
    (x,) = grid(problem, n)
    h = float(x[1] - x[0])
    inner, ends = x[1:-1], x[[0, -1]]
    g, f = problem.fn("boundary_value"), problem.fn("source")
    # one stretch of equal steps, or one per asked save time; ``dt_max`` caps the step
    segments = time_segments(problem.t_final, options.get("cfl", 1.0) * h, options)
    snaps = Snapshots(options, problem.t_final)

    m = inner.size
    eye = sparse.identity(m, format="csc")
    a = D * laplacian_1d(m, h) - r * eye

    def forcing(t):
        left, right = g(ends, 0.0, t)
        b = np.zeros(m)
        b[0], b[-1] = left, right
        return D * b / h**2 + f(inner, 0.0, t)

    def full(u, t):
        out = np.empty_like(x)
        out[1:-1] = u
        out[[0, -1]] = g(ends, 0.0, t)
        return out

    u0 = problem.fn("initial")(x)
    u = u0[1:-1].copy()
    snaps.take(0.0, lambda: u0)
    limit = growth_limit(u0)
    old = forcing(0.0)
    total, largest, factored = 0, 0.0, None
    for t0, t1, steps, dt in segments:
        if factored is None or abs(dt - factored) > 1e-12 * dt:  # factor again only when the step changes
            factored = dt
            lhs = splu((eye - 0.5 * dt * a).tocsc())
            rhs_op = (eye + 0.5 * dt * a).tocsr()
        for k in range(steps):
            new = forcing(t0 + (k + 1) * dt)
            u = lhs.solve(rhs_op @ u + 0.5 * dt * (old + new))
            old = new
            if k % 64 == 0:
                check_growth(u, limit, SOLVER["name"], total + k)
        total, largest = total + steps, max(largest, dt)
        snaps.take(t1, lambda: full(u, t1))

    return snaps.attach(SolveResult(u=full(u, problem.t_final), grid=(x,), n=n, t=problem.t_final, steps=total,
                                    dt=largest, work=float(x.size * total)))
