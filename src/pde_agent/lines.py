"""A solver for any smooth 1-D time-dependent equation written as text (v3.12.0).

The other solvers know one equation each. This one reads ``u_t = D*u_xx - c*u_x + r*u*(1 - u) + f`` (or ``u_tt = ...``)
and runs it, for many initial states and many values of the coefficients at once. That is what finding coefficients
(``parameters``) and questioning the equation itself (``equation_check``) need: hundreds of runs that differ in a
coefficient or in a term the user did not write.

- space: collocation, on Chebyshev points between two ends, on equal spacing around a period;
- time: the linear part with constant coefficients goes through its matrix exponential, the rest (nonlinear terms,
  source, boundary data) through the fourth-order exponential Runge-Kutta scheme of Cox and Matthews. A linear equation
  without source and with zero boundary data is stepped exactly;
- boundaries: ``dirichlet`` (u = g), ``neumann`` (u_n = g), ``robin`` (u_n + k u = g), ``periodic``. ``u_n`` is the
  derivative along the outward normal: -u_x at the left end, u_x at the right end.

Limits: derivatives up to u_xx; smooth solutions only, a shock makes it ring (``converged`` then says so); an equation of
first order in space needs a periodic interval, since between two ends it takes data at the inflow only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
import sympy as sp
from scipy.interpolate import CubicSpline
from scipy.linalg import expm

from .equations import EquationBook, _inner, operator_from_text, repeats, standing_part
from .problem import PDEProblem, T, X
from .solvers.base import Snapshots, SolverDiverged, SolveResult, SolverRegistry, SolverSpec, dt_cap

SIZES = (24, 32, 48, 64, 96, 128)  # collocation intervals tried by ``converged``
BLOW_UP = 1e8
ACCEPT = 2e-3  # relative change up to which ``converged`` still gives the finest model
U, UX, UXX, UT = sp.symbols("u_ ux_ uxx_ ut_", real=True)


# --- reading the equation ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Reading:
    """``u_t = rhs`` or ``u_tt = rhs`` with ``rhs`` in the symbols U, UX, UXX (UT), x, t and the coefficients' names; the
    source f is not in it."""

    rhs: sp.Expr
    order: int  # 1 or 2 in time
    names: tuple[str, ...]

    def plus(self, terms: dict[str, sp.Expr]) -> Reading:
        """With ``name * term`` added for every item; the names become coefficients."""
        extra = sum((sp.Symbol(name) * term for name, term in terms.items()), sp.Integer(0))
        return Reading(self.rhs + extra, self.order, self.names + tuple(terms))

    @property
    def space_order(self) -> int:
        free = self.rhs.free_symbols
        return 2 if UXX in free else 1 if UX in free else 0


def equation_text(problem: PDEProblem, equations: EquationBook | None = None) -> str:
    """The problem's own text, or the form its kind is known by."""
    if problem.equation.strip():
        return problem.equation
    known = equations.get(problem.kind) if equations is not None else None
    if known is None:
        from .equations import builtin_equations

        known = builtin_equations().get(problem.kind)
    if known is None:
        raise ValueError(f"不知道 {problem.kind} 是什么方程：请在题目里写出 equation")
    return known.form


def read_equation(text: str, names) -> Reading:
    """``text`` solved for its time derivative. ``ValueError`` when this solver cannot take it."""
    operator = operator_from_text(text, names)
    swap: dict[sp.Symbol, sp.Expr] = {_inner("u"): U}
    lead = None
    order = operator.time_order
    if order not in (1, 2):
        raise ValueError("只支持对时间一阶或二阶的方程")
    for name, axes in operator.derivatives.items():
        symbol = _inner(name)
        if "y" in axes:
            swap[symbol] = sp.Integer(0)  # one space dimension
        elif axes == "t" * order:
            lead = symbol
        elif axes in ("x", "xx", "t"):
            swap[symbol] = {"x": UX, "xx": UXX, "t": UT}[axes]
        else:
            raise ValueError(f"通用一维求解器不支持 u_{axes} 项")
    factor = sp.diff(operator.expr, lead) if lead is not None else sp.Integer(0)
    if factor == 0 or not factor.is_number:
        raise ValueError("时间导数项前面只能是常数")
    rest = sp.expand(operator.expr - operator.standing - factor * lead)  # standing: a term without u, such as a heat source
    if lead in rest.free_symbols:
        raise ValueError("时间导数必须是一次的")
    rhs = sp.expand((-rest / factor).xreplace(swap))
    used = {s.name for s in rhs.free_symbols}
    # the source of ``factor * u_t = ... + f`` is divided by the factor too
    if factor != 1:
        raise ValueError("请把方程写成 u_t = … 或 u_tt = … 的形式，时间导数前不带系数")
    return Reading(rhs, order, tuple(n for n in names if n in used))


# --- the grids -----------------------------------------------------------------------------------------


def chebyshev(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Points on [-1, 1] in increasing order and the differentiation matrix (Trefethen's ``cheb``)."""
    theta = math.pi * np.arange(n + 1) / n
    x = -np.cos(theta)
    c = np.ones(n + 1)
    c[[0, -1]] = 2.0
    c *= (-1.0) ** np.arange(n + 1)
    dx = x[:, None] - x[None, :]
    D = np.outer(c, 1.0 / c) / (dx + np.eye(n + 1))
    return x, D - np.diag(D.sum(axis=1))


def fourier(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """n (even) points on [0, 1) and the first and second differentiation matrices for period 1."""
    n += n % 2
    x = np.arange(n) / n
    k = 2 * math.pi * np.fft.fftfreq(n, 1.0 / n)
    odd = k.copy()
    odd[n // 2] = 0.0
    eye = np.fft.fft(np.eye(n), axis=0)
    D1 = np.real(np.fft.ifft(1j * odd[:, None] * eye, axis=0))
    D2 = np.real(np.fft.ifft(-(k**2)[:, None] * eye, axis=0))
    return x, D1, D2


def chebyshev_values(nodes: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Matrix of the polynomial interpolant through Chebyshev ``nodes``, evaluated ``at`` (barycentric)."""
    n = nodes.size - 1
    w = (-1.0) ** np.arange(n + 1)
    w[[0, -1]] *= 0.5
    d = at[:, None] - nodes[None, :]
    hit = np.abs(d) < 1e-14 * (nodes[-1] - nodes[0])
    d[hit] = 1.0
    m = w / d
    m /= m.sum(axis=1, keepdims=True)
    rows = hit.any(axis=1)
    m[rows] = hit[rows].astype(float)
    return m


def fourier_values(n: int, at: np.ndarray) -> np.ndarray:
    """Matrix of the trigonometric interpolant through n equal points on [0, 1), evaluated ``at``."""
    k = np.fft.fftfreq(n, 1.0 / n)
    phase = np.exp(2j * math.pi * np.outer(at, k))
    phase[:, n // 2] = np.cos(math.pi * n * at)  # the highest mode is a plain cosine
    return np.real(phase @ np.fft.fft(np.eye(n), axis=0)) / n


def boundary_factors(problem: PDEProblem) -> tuple[float, float]:
    """k of ``u_n + k u = g`` at the two ends."""
    return problem.robin if problem.boundary == "robin" else (0.0, 0.0)


# --- the model -----------------------------------------------------------------------------------------


class LineModel:
    """The equation on ``size`` collocation intervals.

    ``run(starts, theta, levels)``: ``starts[group, node, member]`` on ``self.x``; ``theta[group, coefficient]`` in the
    order of ``self.names``. Every group has its own coefficients, all its members share them. ``ends``, if given, is
    added to the boundary data: ``ends[group, 0 or 1]``."""

    def __init__(self, problem: PDEProblem, reading: Reading, size: int = 48):
        view = problem.for_solver()
        if view.dim != 1 or not view.time_dependent or view.components is not None:
            raise ValueError("通用一维求解器只解单个未知量的一维时变方程")
        self.periodic = view.boundary == "periodic"
        if view.boundary not in ("dirichlet", "periodic", "neumann", "robin"):
            raise ValueError(f"通用一维求解器不支持 {view.boundary} 边界")
        if not self.periodic and reading.space_order < 2:
            raise ValueError("对空间一阶的方程只在流入端有边界条件，通用一维求解器只支持它的周期边界")
        self.view, self.reading, self.names = view, reading, reading.names
        a, b = view.domain[0]
        length = b - a
        if self.periodic:
            s, D1, D2 = fourier(size)
            self.x, self.D1, self.D2 = a + length * s, D1 / length, D2 / length**2
            self.inside = np.arange(self.x.size)
        else:
            s, D = chebyshev(size)
            self.x = a + length * (s + 1) / 2
            self.x[[0, -1]] = a, b
            self.D1 = D * 2 / length
            self.D2 = self.D1 @ self.D1
            self.inside = np.arange(1, self.x.size - 1)
        self._steps: tuple = (None, None)  # the last run's step matrices
        self._last: np.ndarray | None = None  # and its final state
        self._closure()
        self._split()
        f = view.expr("source")
        alone = reading.rhs.xreplace({s: 0 for s in (U, UX, UXX, UT)})
        alone = alone.xreplace({sp.Symbol(n): sp.Float(view.coefficients.get(n, 0.0)) for n in reading.names})
        self.source = None if f is None or f == 0 or (alone != 0 and repeats(alone, view)) else view.fn("source")
        g = view.expr("boundary_value")
        self.data = None if self.periodic or g is None or g == 0 else view.fn("boundary_value")

    def _closure(self) -> None:
        """All node values from the inner ones and the boundary data: ``u = from_inside u_i + from_ends g``."""
        m, inside = self.x.size, self.inside
        if self.periodic:
            self.from_inside, self.from_ends = np.eye(m), np.zeros((m, 2))
            return
        rows = np.zeros((2, m))
        if self.view.boundary == "dirichlet":
            rows[0, 0] = rows[1, -1] = 1.0
        else:
            left, right = boundary_factors(self.view)
            rows[0], rows[1] = -self.D1[0], self.D1[-1]
            rows[0, 0] += left
            rows[1, -1] += right
        ends = np.linalg.inv(rows[:, [0, -1]])
        self.from_inside, self.from_ends = np.zeros((m, inside.size)), np.zeros((m, 2))
        self.from_inside[inside, np.arange(inside.size)] = 1.0
        self.from_inside[[0, -1]] = -ends @ rows[:, inside]
        self.from_ends[[0, -1]] = ends

    def _split(self) -> None:
        """The linear part with constant coefficients (functions of theta) and the rest."""
        rhs, linear = self.reading.rhs, {}
        names = [sp.Symbol(n) for n in self.names]
        state = {U, UX, UXX, UT}
        zero = {s: 0 for s in state}
        rest = rhs
        for symbol in (U, UX, UXX, UT):
            part = sp.diff(rhs, symbol)
            constant = part.xreplace(zero)
            if constant.free_symbols & {X, T}:
                constant = sp.Integer(0)  # varies in space or time: with the rest
            linear[symbol] = sp.lambdify(names, constant, "numpy")
            rest = rest - constant * symbol
        rest = sp.expand(rest)
        self.is_linear = not (rest.free_symbols & state) or all(
            not (sp.diff(rest, s).free_symbols & state) for s in state)
        self.linear = linear
        self.rest = None if rest == 0 else sp.lambdify([U, UX, UXX, UT, X, T, *names], rest, ["scipy", "numpy"])

    # -- one batch --

    def full(self, inner: np.ndarray, g: np.ndarray) -> np.ndarray:
        """Node values ``[group, node, member]`` from the inner ones and ``g[group, 2]``."""
        if self.periodic:
            return inner
        return self.from_inside @ inner + (self.from_ends @ g[:, :, None])

    def run(self, starts: np.ndarray, theta: np.ndarray, levels: np.ndarray, ends: np.ndarray | None = None,
            substeps: int = 1, watch: np.ndarray | None = None, resume: bool = False) -> np.ndarray:
        """``out[level, group, point, member]``: the field at ``levels`` (equally spaced from 0), at the nodes or, with
        ``watch`` (a matrix ``[point, node]``), at the points it reads. A run that blows up is NaN from there on. ``resume``
        continues the previous call from where it ended (``starts`` only gives the shape)."""
        theta = np.atleast_2d(np.asarray(theta, dtype=float))
        groups = theta.shape[0]
        starts = np.broadcast_to(starts, (groups,) + starts.shape[-2:])
        coef = {name: theta[:, k] for k, name in enumerate(self.names)}
        steps = (levels.size - 1) * substeps
        dt = (levels[-1] - levels[0]) / steps
        m = self.inside.size
        second = self.reading.order == 2

        def factor(symbol):
            return np.broadcast_to(np.asarray(self.linear[symbol](*coef.values()), dtype=float), (groups,))[:, None, None]

        whole = factor(U) * np.eye(self.x.size) + factor(UX) * self.D1 + factor(UXX) * self.D2
        if not self.periodic:
            A = (whole @ self.from_inside)[:, self.inside]
            from_g = (whole @ self.from_ends)[:, self.inside]
        else:
            A, from_g = whole, None
        if second:
            L = np.zeros((groups, 2 * m, 2 * m))
            L[:, :m, m:] = np.eye(m)
            L[:, m:, :m] = A
            L[:, m:, m:] = factor(UT) * np.eye(m)
        else:
            L = A + factor(UT)  # factor(UT) is 0 here
        shift = np.zeros((groups, 2)) if ends is None else np.asarray(ends, dtype=float)
        a, b = self.view.domain[0]

        def data(t):
            g = shift
            if self.data is not None:
                g = g + np.asarray(self.data(np.array([a, b]), 0.0, t), dtype=float)
            return g

        forced = self.rest is not None or self.source is not None or self.data is not None or bool(np.any(shift))
        args = [c[:, None, None] for c in coef.values()]
        at = self.x[:, None]

        def push(state, t):
            """Everything but L u: nonlinear terms, source, boundary data."""
            g = data(t)
            out = np.zeros((groups, m, state.shape[2]))
            if from_g is not None and (self.data is not None or np.any(shift)):
                out += from_g @ g[:, :, None]
            if self.source is not None:
                out += np.asarray(self.source(self.x[self.inside], 0.0, t), dtype=float)[:, None]
            if self.rest is not None:
                u = self.full(state[:, :m], g)
                v = self.full(state[:, m:], np.zeros((groups, 2))) if second else 0.0
                out += np.broadcast_to(self.rest(u, self.D1 @ u, self.D2 @ u, v, at, t, *args), u.shape)[:, self.inside]
            return np.concatenate([np.zeros_like(out), out], axis=1) if second else out

        state = np.array(starts[:, self.inside], dtype=float)
        if resume:
            state = self._last
        elif second:
            v0 = np.asarray(self.view.fn("initial_velocity")(self.x, 0.0, 0.0), dtype=float)[:, None]
            state = np.concatenate([state, np.broadcast_to(v0[self.inside], state.shape)], axis=1)

        def seen(state, t, first=False):
            u = starts if first else self.full(state[:, :m], data(t))
            return u if watch is None else watch @ u

        out = np.full((levels.size,) + seen(state, 0.0, True).shape, np.nan)
        out[0] = seen(state, levels[0], True)
        with np.errstate(all="ignore"):
            key = (theta.tobytes(), forced, float(f"{dt:.10e}"))
            if self._steps[0] != key:  # pieces of one run mostly share the step
                self._steps = key, _etd(L, dt) if forced else (expm(L * dt),)
            if forced:
                E, E2, Q, f1, f2, f3 = self._steps[1]
            else:
                E, = self._steps[1]
            for k in range(steps):
                t = levels[0] + k * dt
                if forced:
                    N0 = push(state, t)
                    half = E2 @ state
                    s1 = half + Q @ N0
                    N1 = push(s1, t + dt / 2)
                    s2 = half + Q @ N1
                    N2 = push(s2, t + dt / 2)
                    s3 = E2 @ s1 + Q @ (2 * N2 - N0)
                    N3 = push(s3, t + dt)
                    state = E @ state + f1 @ N0 + 2 * (f2 @ (N1 + N2)) + f3 @ N3
                else:
                    state = E @ state
                if (k + 1) % substeps == 0:
                    bad = ~(np.max(np.abs(state), axis=1, keepdims=True) < BLOW_UP)
                    if bad.any():
                        state = np.where(bad, np.nan, state)
                    out[(k + 1) // substeps] = seen(state, t + dt)
        self._last = state
        return out

    def initial(self) -> np.ndarray:
        if self.view.initial_is_array:
            return self.between_nodes(np.asarray(self.view.initial), self.view.initial_x)
        return np.asarray(self.view.fn("initial")(self.x, 0.0, 0.0), dtype=float) * np.ones_like(self.x)

    def between_nodes(self, values: np.ndarray, nodes=None) -> np.ndarray:
        """Smooth (cubic) values on this model's points from an array on ``nodes`` (default: equally spaced)."""
        a, b = self.view.domain[0]
        nodes = np.linspace(a, b, values.shape[0]) if nodes is None else np.asarray(nodes)
        if values.shape[0] < 4:
            return np.interp(self.x, nodes, values)
        if self.periodic:
            values = np.concatenate([values[:-1], values[:1]])  # both ends are the same point
        return CubicSpline(nodes, values, bc_type="periodic" if self.periodic else "not-a-knot")(self.x)

    def theta(self) -> np.ndarray:
        """The problem's own coefficients, 0 for names it does not have (added terms)."""
        return np.array([self.view.coefficients.get(name, 0.0) for name in self.names])

    def values(self, at: np.ndarray) -> np.ndarray:
        """Matrix that reads a node vector at the points ``at``."""
        a, b = self.view.domain[0]
        if self.periodic:
            return fourier_values(self.x.size, (np.asarray(at, dtype=float) - a) / (b - a))
        return chebyshev_values(self.x, np.asarray(at, dtype=float))


def _etd(L: np.ndarray, h: float):
    """The matrices of ETDRK4 for ``u' = L u + N``: exp and the phi functions of h L / 2 and h L, by Taylor series on a
    scaled matrix and doubling. No division by L, which may be singular (a pure transport or Neumann operator is)."""
    eye = np.eye(L.shape[-1])
    size = float(np.max(np.sum(np.abs(h / 2 * L), axis=-1)))
    halvings = max(0, math.ceil(math.log2(max(size, 1e-300) / 0.5)))
    z = h / 2 * L / 2.0**halvings
    p3 = np.zeros_like(z) + eye / math.factorial(3 + 12)
    for k in range(11, -1, -1):  # phi3 = sum z^k / (k + 3)!
        p3 = z @ p3 + eye / math.factorial(k + 3)
    p2 = z @ p3 + eye / 2
    p1 = z @ p2 + eye
    e = z @ p1 + eye

    def double(e, p1, p2, p3):
        return e @ e, (e @ p1 + p1) / 2, (p1 @ p1 + 2 * p2) / 4, (p1 @ p2 + p2 + 2 * p3) / 8

    for _ in range(halvings):
        e, p1, p2, p3 = double(e, p1, p2, p3)
    E2, Q = e, h / 2 * p1
    E, p1, p2, p3 = double(e, p1, p2, p3)
    return E, E2, Q, h * (p1 - 3 * p2 + 4 * p3), h * (p2 - 2 * p3), h * (4 * p3 - p2)


def converged(problem: PDEProblem, reading: Reading, levels: np.ndarray, tol: float, start=None, theta=None,
              sizes=SIZES, max_substeps: int = 16) -> tuple[LineModel, int, float]:
    """The smallest model whose background run no longer moves (relative L2 over space and time) by more than ``tol``
    when the points are increased or the step halved: ``(model, substeps, change)``. If none is, the finest one as long
    as it moves by less than ``ACCEPT`` (the caller counts the change as an error of the readings), else ``ValueError``.
    ``start(model)`` gives other initial data than the problem's, ``theta`` other coefficients."""
    a, b = problem.domain[0]
    probe = np.linspace(a, b, 101)

    def field(size, substeps):
        model = LineModel(problem, reading, size)
        u0 = model.initial() if start is None else start(model)
        return model, model.run(u0[None, :, None], (model.theta() if theta is None else theta)[None], levels, None, substeps,
                                watch=model.values(probe))[:, 0, :, 0]

    def moved(coarse, fine):
        size = float(np.linalg.norm(fine))
        gap = float(np.linalg.norm(coarse - fine))
        return gap / size if size > 1e-300 and math.isfinite(gap) else math.inf

    substeps, best, last = 1, math.inf, math.inf
    k = 0
    model, now = field(sizes[0], substeps)
    while True:
        _, short = field(sizes[k], 2 * substeps)
        in_time = moved(now, short)
        if in_time > tol / 2 and 2 * substeps <= max_substeps:
            substeps, now = 2 * substeps, short
            continue
        if k + 1 == len(sizes):
            break
        finer, next_ = field(sizes[k + 1], substeps)
        change = math.hypot(in_time, moved(now, next_))
        best = min(best, change)
        if change <= tol:
            return model, substeps, change
        k, model, now = k + 1, finer, next_
        last = change
    if last <= ACCEPT:
        return model, substeps, last
    raise ValueError(f"通用一维求解器在 {sizes[-1]} 个点上还没收敛（最小变化 {best:.2g}）：解里可能有激波或很薄的边界层")


# --- as a solver of the registry -----------------------------------------------------------------------


def with_general(problem: PDEProblem, registry: SolverRegistry, equations: EquationBook | None = None) -> SolverRegistry:
    """``registry``, plus this module's solver when nothing in it can take the problem and the equation's text can be
    read. A solver the agent has (built in or learned) goes first; ``registry`` itself is left alone."""
    alone = problem.dim == 1 and standing_part(problem) != 0  # the other solvers do not know of a term without u in the text
    if registry.for_problem(problem) and not alone:
        return registry
    try:
        spec = general_solver(problem, equations)
    except ValueError as exc:
        if alone:
            raise ValueError(f"方程里有不含 u 的项，而通用求解器读不了这个方程（{exc}）：请把那些项写进源项 source") from exc
        return registry
    if alone:
        return SolverRegistry([spec])
    return SolverRegistry([*registry, spec])


def general_solver(problem: PDEProblem, equations: EquationBook | None = None) -> SolverSpec:
    """A ``SolverSpec`` for this problem's equation, for the agent's own routes (solve and assimilation)."""
    text = equation_text(problem, equations)
    reading = read_equation(text, tuple(problem.for_solver().coefficients))
    LineModel(problem, reading, 8)  # raises here, not in the middle of a solve

    def runs(view: PDEProblem, starts: Callable, n: int, stops: list[float], options: dict):
        """``(rows[stop][node, member], steps, largest step, points)`` for the members ``starts(model)[node, member]``."""
        model = LineModel(view, reading, min(max(12, n), 160))
        read = model.values(np.linspace(*view.domain[0], n + 1))
        target = min(view.t_final / n, dt_cap(options) or math.inf)
        members, theta = starts(model)[None], model.theta()[None]
        rows, total, largest, begin = [], 0, 0.0, 0.0
        for stop in stops:
            steps = max(1, math.ceil((stop - begin) / target - 1e-9))
            last = model.run(members, theta, np.linspace(begin, stop, 2), None, steps, watch=read, resume=begin > 0)
            rows.append(last[-1, 0])
            total, largest, begin = total + steps, max(largest, (stop - begin) / steps), stop
        return rows, total, largest, model.x.size

    def solve(view: PDEProblem, n: int, options: dict) -> SolveResult:
        out_x = np.linspace(*view.domain[0], n + 1)
        shots = Snapshots(options, view.t_final)
        stops = [t for t in shots.times if 0.0 < t < view.t_final] + [view.t_final]
        rows, total, dt, points = runs(view, lambda model: model.initial()[:, None], n, stops, options)
        if not all(np.all(np.isfinite(row)) for row in rows):
            raise SolverDiverged(f"general.collocation diverged at n={n}")
        shots.take(0.0, lambda: np.asarray(view.fn("initial")(out_x, 0.0, 0.0), dtype=float) * np.ones_like(out_x))
        for stop, row in zip(stops, rows):
            shots.take(stop, lambda row=row: row[:, 0])
        return shots.attach(SolveResult(u=rows[-1][:, 0], grid=(out_x,), n=n, t=view.t_final, steps=total, dt=dt,
                                        work=float(total * (points**2 + 64))))

    def batch(view: PDEProblem, initials, n: int, times, options: dict, time_order: int = 1):
        rows, total, dt, points = runs(view.for_solver(), lambda model: model.between_nodes(np.stack(initials, axis=1)),
                                       n, list(times[1:]), options)
        fields = np.stack([np.stack(initials, axis=1), *rows])  # [level, node, member]
        out = []
        for i in range(fields.shape[2]):
            good = bool(np.all(np.isfinite(fields[:, :, i])))
            out.append(fields[:, :, i] if good else SolverDiverged("the run left finite values"))
        return out, float(total * (points**2 + 64)) * len(initials), dt

    return SolverSpec(name="general.collocation", kind=problem.kind, dims=(1,), boundaries=(problem.boundary,),
                      order=4.0, solve=solve, description="按方程文本求解的通用一维配点法（光滑解）",
                      batch_runner=batch, accepts=lambda p: p.time_dependent and p.components is None
                      and equation_text(p, equations) == text)
