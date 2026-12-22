"""Solver interface, registry and shared numerical helpers.

Every solver, built in or learned, returns the solution at the final time on
the same tensor grid: ``n`` equal intervals per spatial dimension, so values
sit on ``linspace(a, b, n + 1)`` and ``u[i, j]`` is ``u(x_i, y_j)``. A common
grid lets the agent compare methods and estimate errors by refinement.

Two run options shape the time grid of the built-in time-stepping solvers
(heat, advection, wave, conservation laws). ``dt_max`` caps the step whatever
the scheme's own choice. ``save_times`` asks for snapshots: every save time
in (0, t_final) ends a stretch of equal steps, so the snapshot at a time
``s`` is the same run, to rounding, as one that stops at ``s`` with the
earlier save times (the first snapshot is the plain run to its time). The
snapshots come back in ``SolveResult.snapshot_times`` / ``snapshots``, arrays
on the result grid; without the option nothing changes and nothing is kept.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, Iterable

import numpy as np
import scipy.sparse as sparse

from ..problem import PDEProblem


class SolverDiverged(RuntimeError):
    """Raised when a scheme blows up (usually a stability limit was exceeded)."""


@dataclass
class SolveResult:
    u: np.ndarray
    grid: tuple[np.ndarray, ...]
    n: int
    method: str = ""
    t: float | None = None
    steps: int = 0
    dt: float | None = None
    work: float = 0.0
    runtime: float = 0.0
    info: dict = field(default_factory=dict)
    snapshot_times: list[float] = field(default_factory=list)
    snapshots: list[np.ndarray] = field(default_factory=list)


SolveFn = Callable[[PDEProblem, int, dict], SolveResult]
CostFn = Callable[[PDEProblem, int], float]
DampingFn = Callable[[PDEProblem, int, float], float]


@dataclass(frozen=True)
class SolverSpec:
    """A numerical method the agent can choose.

    ``order`` is the expected convergence rate in ``n`` (error ~ n^-order).
    ``origin`` is ``builtin`` or ``learned``. Optional hints for choosing a
    method from problem features (see ``features.py``): ``cost`` predicts the
    work of a run on an n-interval grid before running it; ``damping`` gives
    the fraction of a decaying mode with wavenumber k that a run on an
    n-interval grid leaves behind at the final time (schemes that are not
    L-stable, like Crank-Nicolson, leave fast modes ringing); ``traits`` name
    other weaknesses, so far ``dissipative`` (smears travelling waves), or
    properties, so far ``adaptive`` (``n`` sets a tolerance, not a grid).
    ``stability`` is the step limit of an explicit ODE method: |lambda| dt
    may not exceed it. ``accepts`` narrows which problems of its class the
    method can take (Verlet only takes separable systems). ``runner``, when
    set, does the run instead of ``solve``: a learned skill runs in its own
    limited process (``sandbox.run_skill``), which gets the whole problem and
    hands the skill ``for_solver()`` there. ``batch_runner`` runs many initial
    states of one problem in a single such process (``trajectories.py``).
    ``dispersion`` is the constant C of a transport scheme's phase error,
    ``C (k h)^order`` per radian a wave of wavenumber k travels: on long runs
    that error, not the local one, sets the grid (``features.predict``).
    """

    name: str
    kind: str
    dims: tuple[int, ...]
    boundaries: tuple[str, ...]
    order: float
    solve: SolveFn
    description: str = ""
    origin: str = "builtin"
    cost: CostFn | None = None
    damping: DampingFn | None = None
    traits: tuple[str, ...] = ()
    stability: float | None = None
    accepts: Callable[[PDEProblem], bool] | None = None
    runner: Callable[[PDEProblem, int, dict], SolveResult] | None = None
    batch_runner: Callable | None = None  # (problem, initials, n, times, options, time_order) -> (fields, work, dt)
    dispersion: float | None = None

    def supports(self, problem: PDEProblem) -> bool:
        return (
            problem.kind == self.kind
            and problem.dim in self.dims
            and problem.boundary in self.boundaries
            and (self.accepts is None or bool(self.accepts(problem)))
        )

    def run(self, problem: PDEProblem, n: int, options: dict | None = None) -> SolveResult:
        start = time.perf_counter()
        if self.runner is not None:  # in another process, which takes the same step there
            result = self.runner(problem, int(n), dict(options or {}))
        else:
            # the one place where solvers lose sight of the exact solution
            result = self.solve(problem.for_solver(), int(n), dict(options or {}))
        result.runtime = time.perf_counter() - start
        result.method = self.name
        # an ODE solver returns the state vector at the final time
        expected = (int(n) + 1,) * problem.dim if problem.dim else (problem.size,)
        if np.shape(result.u) != expected:
            raise ValueError(f"{self.name} returned shape {np.shape(result.u)}, expected {expected}")
        if not np.all(np.isfinite(result.u)):
            raise SolverDiverged(f"{self.name} produced non-finite values at n={n}")
        return result


class SolverRegistry:
    def __init__(self, specs: Iterable[SolverSpec] = ()):
        self._specs: dict[str, SolverSpec] = {}
        for spec in specs:
            self.register(spec)

    def register(self, spec: SolverSpec, replace: bool = False) -> None:
        if spec.name in self._specs and not replace:
            raise ValueError(f"solver {spec.name!r} already registered")
        self._specs[spec.name] = spec

    def get(self, name: str) -> SolverSpec | None:
        return self._specs.get(name)

    def __iter__(self):
        return iter(self._specs.values())

    def __len__(self) -> int:
        return len(self._specs)

    def for_problem(self, problem: PDEProblem) -> list[SolverSpec]:
        return [s for s in self._specs.values() if s.supports(problem)]


# --- helpers shared by built-in and learned solvers -------------------------


def grid(problem: PDEProblem, n: int) -> tuple[np.ndarray, ...]:
    """1-D node coordinates per dimension: ``n`` intervals, ``n + 1`` nodes."""
    if n < 2:
        raise ValueError("need at least 2 intervals")
    return tuple(np.linspace(a, b, n + 1) for a, b in problem.domain)


def mesh(axes: tuple[np.ndarray, ...]) -> tuple[np.ndarray, ...]:
    return tuple(np.meshgrid(*axes, indexing="ij"))


def evaluate(fn, points: tuple[np.ndarray, ...], t: float = 0.0) -> np.ndarray:
    """Evaluate a problem field ``fn(x, y, t)`` at 1-D or 2-D points."""
    if len(points) == 1:
        return fn(points[0], 0.0, t)
    return fn(points[0], points[1], t)


MAX_STEPS = 2_000_000
STEP_OVERHEAD = 64  # fixed cost of one time step (Python loop, boundary updates), in node updates


def step_work(problem: PDEProblem, n: int, dt: float) -> float:
    """Predicted work of a time-stepping run: steps x (nodes + per-step overhead)."""
    steps = max(1, math.ceil(problem.t_final / dt - 1e-9))
    return float(steps * ((n + 1) ** problem.dim + STEP_OVERHEAD))


def time_grid(t_final: float, dt_target: float, max_steps: int = MAX_STEPS) -> tuple[int, float]:
    """Number of steps and the step that lands exactly on ``t_final``."""
    if not dt_target > 0:
        raise ValueError("time step must be positive")
    steps = max(1, math.ceil(t_final / dt_target - 1e-9))
    if steps > max_steps:
        raise ValueError(f"needs {steps} time steps (limit {max_steps}); this grid is too fine for the scheme")
    return steps, t_final / steps


def dt_cap(options: dict | None) -> float | None:
    """The ``dt_max`` option, checked: a positive number or None."""
    value = (options or {}).get("dt_max")
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not (math.isfinite(value) and value > 0):
        raise ValueError(f"dt_max must be a positive number, got {value!r}")
    return float(value)


def save_times(options: dict | None, t_final: float) -> list[float]:
    """The ``save_times`` option, sorted, without repeats, within [0, t_final].

    Times past ``t_final`` are dropped (the checks run the same options to shorter times),
    times within rounding of ``t_final`` (or of each other) are merged.
    """
    raw = (options or {}).get("save_times")
    if raw is None:
        return []
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        raw = [raw]
    try:
        values = sorted(float(v) for v in raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"save_times must be a list of numbers: {exc}") from exc
    eps = 1e-12 * t_final
    out: list[float] = []
    for v in values:
        if not math.isfinite(v) or v < -eps:
            raise ValueError(f"save times must be finite and not negative, got {v!r}")
        if v > t_final + eps:
            continue
        v = min(max(v, 0.0), t_final)
        if t_final - v <= eps:
            v = t_final
        elif v <= eps:
            v = 0.0  # within rounding of the start, as of the end (v3.1.1: 1e-15 made a sliver of a first step)
        if out and v - out[-1] <= eps:
            continue
        out.append(v)
    return out


def time_segments(t_final: float, dt_target: float, options: dict | None = None,
                  max_steps: int = MAX_STEPS) -> list[tuple[float, float, int, float]]:
    """Stretches ``(t_start, t_end, steps, dt)`` of equal steps from 0 to ``t_final``.

    One stretch (``time_grid``) unless ``save_times`` ask for stops before ``t_final``;
    ``dt_max`` caps ``dt_target``.
    """
    cap = dt_cap(options)
    if cap is not None:
        dt_target = min(dt_target, cap)
    stops = [s for s in save_times(options, t_final) if 0.0 < s < t_final] + [t_final]
    out, start, total = [], 0.0, 0
    for stop in stops:
        steps, dt = time_grid(stop - start, dt_target, max_steps)
        total += steps
        if total > max_steps:
            raise ValueError(f"needs {total} time steps (limit {max_steps}); this grid is too fine for the scheme")
        out.append((start, stop, steps, dt))
        start = stop
    return out


class Snapshots:
    """Collects the solution at the save times while a solver steps (nothing when none were asked for)."""

    def __init__(self, options: dict | None, t_final: float):
        self.times = save_times(options, t_final)
        self.values: dict[float, np.ndarray] = {}

    def __bool__(self) -> bool:
        return bool(self.times)

    def take(self, t: float, full: Callable[[], np.ndarray]) -> None:
        """Keep ``full()`` (the whole node array) if ``t`` is a save time."""
        if self.times and t in self.times and t not in self.values:
            self.values[t] = np.array(full(), dtype=float, copy=True)

    def attach(self, result: SolveResult) -> SolveResult:
        if self.times:
            if self.times[-1] == result.t and result.t not in self.values:
                self.values[result.t] = np.array(result.u, dtype=float, copy=True)
            result.snapshot_times = [t for t in self.times if t in self.values]
            result.snapshots = [self.values[t] for t in result.snapshot_times]
        return result


def laplacian_1d(m: int, h: float) -> sparse.csc_matrix:
    """Second-difference matrix ``(u[i-1] - 2u[i] + u[i+1]) / h^2`` on m nodes."""
    main = np.full(m, -2.0)
    off = np.ones(m - 1)
    return sparse.diags([off, main, off], [-1, 0, 1], format="csc") / h**2


def check_growth(u: np.ndarray, limit: float, method: str, step: int) -> None:
    """Abort early when the solution has clearly blown up."""
    if not np.all(np.isfinite(u)) or np.max(np.abs(u)) > limit:
        raise SolverDiverged(f"{method} diverged at step {step}")


def growth_limit(*arrays: np.ndarray) -> float:
    scale = max((float(np.max(np.abs(a))) for a in arrays if np.size(a)), default=0.0)
    return 1e6 * (1.0 + scale)
