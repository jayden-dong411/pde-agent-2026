"""Convection-diffusion u_t + c*u_x = D*u_xx + f on a periodic interval, Crank-Nicolson.

Written by a language model (Claude) from the task text, in the format the agent's own skills have, and admitted by
the same exam; ``generic_exam`` uses it as the "equation the agent just learned".
"""

import numpy as np
import scipy.sparse as sparse
from scipy.sparse.linalg import splu

from pde_agent.skill_api import Snapshots, SolveResult, check_growth, grid, growth_limit, time_segments

EQUATION = {
    "kind": "convection_diffusion",
    "form": "u_t + c*u_x = D*u_xx + f",
    "time_order": 1,
    "defaults": {"c": 1.0, "D": 0.01},
    "description": "Linear convection-diffusion equation",
}


def operator(u, x, y, t, c):
    """L(u) as a sympy expression, so that the PDE reads L(u) = f."""
    import sympy as sp

    return sp.diff(u, t) + c["c"] * sp.diff(u, x) - c["D"] * sp.diff(u, x, 2)


SOLVER = {
    "name": "convection_diffusion.crank_nicolson",
    "kind": "convection_diffusion",
    "dims": [1],
    "boundaries": ["periodic"],
    "order": 2,
    "description": "Crank-Nicolson in time, central differences in space",
    "cost": {"steps": "h", "cfl": 0.5, "per_node": 2.0},
}


def solve(problem, n, options):
    c = problem.coefficients.get("c", 1.0)
    D = problem.coefficients.get("D", 0.01)
    (x,) = grid(problem, n)
    h = float(x[1] - x[0])
    segments = time_segments(problem.t_final, options.get("cfl", 0.5) * h / max(1.0, abs(c)), options)
    snaps = Snapshots(options, problem.t_final)

    nodes = x[:-1]  # the last node repeats the first
    m = nodes.size
    left = sparse.csc_matrix((np.ones(m), (np.arange(m), np.arange(m) - 1 + m * (np.arange(m) == 0))), shape=(m, m))
    right = left.T
    eye = sparse.identity(m, format="csc")
    a = D * (left - 2 * eye + right) / h**2 - c * (right - left) / (2 * h)
    f = problem.fn("source")

    u = np.asarray(problem.fn("initial")(x), dtype=float)[:-1].copy()
    limit = growth_limit(u)
    snaps.take(0.0, lambda: np.append(u, u[0]))
    old = f(nodes, 0.0, 0.0)
    total, largest, factored = 0, 0.0, None
    for t0, t1, steps, dt in segments:
        if factored is None or abs(dt - factored) > 1e-12 * dt:
            factored = dt
            lhs = splu((eye - 0.5 * dt * a).tocsc())
            rhs_op = (eye + 0.5 * dt * a).tocsr()
        for k in range(steps):
            new = f(nodes, 0.0, t0 + (k + 1) * dt)
            u = lhs.solve(rhs_op @ u + 0.5 * dt * (old + new))
            old = new
            if k % 64 == 0:
                check_growth(u, limit, SOLVER["name"], total + k)
        total, largest = total + steps, max(largest, dt)
        snaps.take(t1, lambda: np.append(u, u[0]))
    return snaps.attach(SolveResult(u=np.append(u, u[0]), grid=(x,), n=n, t=problem.t_final, steps=total, dt=largest,
                                    work=float(x.size * total)))
