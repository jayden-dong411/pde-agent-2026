"""Runs of any 1-D time-dependent solver from many initial states, with the field at every asked time.

The ensemble smoother (``ensemble_da.py``) needs the same thing from every solver, built in or learned: start from
an array, give the field at a list of times. Built-in solvers do that themselves (``save_times``). A learned skill
only has to return the final state, so for one that ignores ``save_times`` the run is cut at the asked times and
each piece restarts from the state the one before it returned (the source and the boundary data move along,
``PDEProblem.window``). An equation of second order in time cannot restart from u alone; there every asked time gets
a run of its own from t = 0, which is dear, and only happens for a second-order skill without ``save_times``.

``run_trajectories`` runs a whole batch. For a learned skill the batch goes to one limited process
(``SolverSpec.batch_runner``, ``sandbox.run_skill_batch``) instead of one process per solve.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np

from .problem import PDEProblem
from .solvers.base import SolverDiverged, SolverSpec

SNAPSHOTS, RESTART, RERUN = "snapshots", "restart", "rerun"


class TrajectoryRunner:
    """``runner(u0)`` -> ``u[level, node]`` at ``times`` (0 first, strictly increasing) on the n-interval grid.

    ``solve(problem, n, options)`` is one run of the solver. How it gives the times (``mode``) is found out on the
    first run and kept. ``work`` adds up what the solver reports.
    """

    def __init__(self, solve: Callable, problem: PDEProblem, n: int, times, options: dict | None = None,
                 time_order: int = 1):
        self.times = [float(t) for t in times]
        if len(self.times) < 2 or self.times[0] != 0.0 or any(b <= a for a, b in zip(self.times, self.times[1:])):
            raise ValueError("a trajectory needs at least two increasing times that start at 0")
        view = problem.for_solver()
        self.solve, self.n, self.options = solve, int(n), dict(options or {})
        self.time_order = int(time_order)
        self.whole = _warm(view.window(0.0, min(self.times[-1], view.t_final)))
        a, b = view.domain[0]
        self.x = np.linspace(a, b, self.n + 1)
        self.mode: str | None = None
        self.work = 0.0
        self.dt: float | None = None  # the largest time step the solver reported so far
        self._windows: list[PDEProblem] | None = None

    def __call__(self, u0=None) -> np.ndarray:
        if u0 is None:
            u0 = np.asarray(self.whole.fn("initial")(self.x, 0.0, 0.0), dtype=float)
        with np.errstate(all="ignore"):  # a member that blows up is reported as diverged, not as warnings
            u = self._run(np.asarray(u0, dtype=float))
        if not np.all(np.isfinite(u)):
            raise SolverDiverged("the run left finite values")
        return u

    def _step(self, problem: PDEProblem, u0: np.ndarray, options: dict):
        result = self.solve(problem.with_initial(u0), self.n, options)
        if np.shape(result.u) != (self.n + 1,):
            raise ValueError(f"the solver returned shape {np.shape(result.u)}, expected {(self.n + 1,)}")
        self.work += float(result.work)
        if result.dt is not None and math.isfinite(result.dt) and result.dt > 0:
            self.dt = max(self.dt or 0.0, float(result.dt))
        return result

    def _run(self, u0: np.ndarray) -> np.ndarray:
        if self.mode in (None, SNAPSHOTS):
            result = self._step(self.whole, u0, {**self.options, "save_times": list(self.times)})
            got = np.asarray(result.snapshot_times, dtype=float)
            if got.shape == (len(self.times),) and np.allclose(got, self.times, rtol=0, atol=1e-9 * self.times[-1]):
                self.mode = SNAPSHOTS
                return np.stack([np.asarray(row, dtype=float) for row in result.snapshots])
            if self.mode == SNAPSHOTS:
                raise ValueError("the solver returned the asked times on one run and not on another")
            self.mode = RESTART if self.time_order == 1 else RERUN
        rows = [u0]
        for k, window in enumerate(self._pieces()):
            start = rows[k] if self.mode == RESTART else u0
            rows.append(np.asarray(self._step(window, start, self.options).u, dtype=float))
            if not np.all(np.isfinite(rows[-1])):
                raise SolverDiverged(f"the run left finite values before t = {self.times[k + 1]:.3g}")
        return np.stack(rows)

    def _pieces(self) -> list[PDEProblem]:
        if self._windows is None:
            starts = self.times[:-1] if self.mode == RESTART else [0.0] * (len(self.times) - 1)
            self._windows = [_warm(self.whole.window(a, b)) for a, b in zip(starts, self.times[1:])]
        return self._windows


def _warm(problem: PDEProblem) -> PDEProblem:
    """Compile the problem's formulas once; the members made from it (``with_initial``) share them."""
    problem._fields = dict(problem._fields)
    for name in ("source", "boundary_value", "initial_velocity"):
        problem.fn(name)
    return problem


def run_all(runner: TrajectoryRunner, initials) -> list:
    """The trajectory of every initial state; a run that failed is its exception."""
    out: list = []
    for u0 in initials:
        try:
            out.append(runner(u0))
        except (RuntimeError, ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:  # SolverDiverged included
            out.append(exc)
    return out


def run_trajectories(spec: SolverSpec, problem: PDEProblem, initials, n: int, times, options: dict | None = None,
                     time_order: int = 1) -> tuple[list, float, float | None]:
    """``(fields, work, dt)``: per initial state ``u[level, node]`` at ``times``, or the exception that run ended with;
    the work of them all, and the largest time step the solver reported (None if it reports none).

    ``initials``: arrays on the solver's own nodes (n + 1 equally spaced)."""
    initials = [np.asarray(u0, dtype=float) for u0 in initials]
    if spec.batch_runner is not None:
        return spec.batch_runner(problem, initials, int(n), [float(t) for t in times], dict(options or {}), time_order)
    runner = TrajectoryRunner(spec.run, problem, n, times, options, time_order)
    return run_all(runner, initials), runner.work, runner.dt
