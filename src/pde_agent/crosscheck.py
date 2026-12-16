"""Cross-checks for answers without an exact solution.

Grid refinement estimates the error of a solution from how it changes when the
grid is refined. That estimate cannot see a solution that converges, but to the
wrong answer (a solver with a wrong sign or coefficient, a boundary handled
wrongly) or one that is not yet in its asymptotic range. Two independent
checks look at the answer itself instead:

* **residual spot check**: put the numerical solution back into the equation.
  A smooth interpolant (quintic spline) through the grid values gives the
  spatial derivatives, two extra runs at ``T - d`` and ``T + d`` give the time
  derivatives, and ``L(u) - f`` is sampled at random points between the
  nodes. It is reported relative to the size of the largest term of the
  equation, so it says "the equation holds to x %".
* **conservation drift**: where the equation conserves something, the answer
  has to as well. The checks are found from the equation itself, by applying
  its operator to test functions, so learned equations get them too:

  - mass ``∫u``: periodic boundaries and a spatial part in divergence form
    (``∫ L(w) = 0`` for every periodic ``w``); the source and, for second
    order equations, the initial velocity are booked in,
  - energy ``½∫u²`` of a first order equation without source, on periodic or
    zero boundaries: conserved when ``∫ w L(w) = 0`` (transport), not allowed
    to grow when ``∫ w L(w) ≥ 0`` (diffusion, viscous Burgers),
  - energy ``½∫u_t² + ½∫u S(u)`` of a linear second order equation
    ``u_tt + S(u) = 0`` (waves) on periodic or zero boundaries.

* **weak form and entropy** (answers that may hold a shock or a jump, see
  ``verify.weak_solution``): there ``L(u) = f`` holds in integral form only,
  and a strong residual at a shock is O(1) however good the answer. For
  ``u_t + F(u)_x = f`` with a known flux the check is, for smooth test
  functions ``φ`` (periodic, or vanishing at the walls),
  ``d/dt ∫φu = ∫φ'F(u) + ∫φf``, relative to the size of its terms; and
  the entropy condition ``d/dt ∫ψη(u) ≤ ∫ψ'q(u) + ∫ψη'(u)f`` for
  ``ψ ≥ 0`` with ``η = u²/2`` picks the physical solution among the weak
  ones (an expansion shock satisfies the weak form but makes entropy).
  Energy of a nonlinear law is then only required not to grow.

* **independent integration** (ODEs): the final state is compared with a run
  of a different, tightly toleranced adaptive integrator (DOP853 for non-stiff
  problems, Radau or BDF for stiff ones). An ODE answer has no grid to
  interpolate, but a second opinion from another method family is cheap.

Every check ends in one of three states: pass, fail, or inconclusive (it
could not be done). The residual check (PDEs) and the reference run (ODEs)
are required: when one cannot be done the answer is a candidate, never
verified. ``cross_check`` runs them all; ``contract.py`` adds the checks of
the problem's own conditions (grid, time, boundary and initial data).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import sympy as sp
from scipy.integrate import simpson
from scipy.interpolate import RectBivariateSpline, make_interp_spline

from .problem import PDEProblem, T, X, Y
from .solvers.base import SolveResult, SolverSpec, evaluate, mesh
from .verify import SHOCK_KINDS, weak_solution

# how far the answer may be off, as a multiple of the tolerance (and never less than the floor)
RESIDUAL_FACTOR = 20.0
RESIDUAL_FLOOR = 0.01
DRIFT_FACTOR = 10.0
DRIFT_FLOOR = 1e-6
TIME_STEP = 0.02  # the extra runs sit at most T*TIME_STEP before and after T
STEPS_APART = 2  # ... and, for a time-stepping solver, this many of its own steps
PROBES = 400
MARGIN = 0.05  # probes keep this fraction of each side away from the boundary

ODE_FACTOR = 10.0  # the independent ODE run may differ by this multiple of tol (and never less than ODE_FLOOR)
ODE_FLOOR = 1e-8
ODE_STIFF = 50.0  # stiffness above which the reference run uses an implicit method

CHECK_NAMES = {"residual": "残差抽查", "weak": "积分形式残差", "entropy": "熵条件", "mass": "质量守恒",
               "energy": "能量守恒", "energy_decay": "能量不增",
               "reference": "独立积分对照", "grid": "网格坐标", "time": "返回时间", "boundary": "边界条件",
               "periodic": "周期条件", "initial": "初值", "initial_velocity": "初速度", "exact": "对比精确解"}


STATUS_TEXT = {"pass": "通过", "fail": "没通过", "inconclusive": "无法验证"}


@dataclass
class Check:
    """One piece of evidence about an answer.

    ``status`` is ``pass``, ``fail`` or ``inconclusive`` (the check could not
    be done: an exception, a reference run that did not finish, an operator
    sympy cannot handle). ``required`` checks have to pass for the answer to
    count as verified; an optional check that cannot run is only reported.
    """

    name: str  # residual | mass | energy | energy_decay | reference | grid | time | boundary | periodic | initial | initial_velocity
    value: float  # relative residual or relative drift (nan when inconclusive)
    limit: float
    passed: bool
    detail: str = ""
    required: bool = True
    status: str = ""

    def __post_init__(self) -> None:
        if not self.status:
            self.status = "pass" if self.passed else "fail"
        self.passed = self.status == "pass"

    @classmethod
    def inconclusive(cls, name: str, why: str, required: bool = True, limit: float = math.nan) -> Check:
        return cls(name, math.nan, limit, False, why, required=required, status="inconclusive")

    def describe(self) -> str:
        label = CHECK_NAMES.get(self.name, self.name)
        if self.status == "inconclusive":
            return f"{label} 无法验证（{self.detail}）"
        mark = STATUS_TEXT[self.status]
        return f"{label} {self.value:.1e}（上限 {self.limit:.0e}，{mark}）"

    def to_dict(self) -> dict:
        return {"name": self.name, "value": self.value, "limit": self.limit, "passed": self.passed,
                "status": self.status, "required": self.required, "detail": self.detail}


@dataclass
class CrossCheck:
    """All the evidence about one answer, and the verdict it adds up to.

    ``status``: ``fail`` when any check failed, ``inconclusive`` when a
    required check could not be done (or nothing could be checked at all),
    ``pass`` only when every required check passed. An empty list is never a
    pass: not being able to check is not the same as checking.
    """

    checks: list[Check] = field(default_factory=list)
    work: float = 0.0
    skipped: str = ""  # why nothing could be checked

    @property
    def status(self) -> str:
        if any(c.status == "fail" for c in self.checks):
            return "fail"
        if not any(c.required for c in self.checks):
            return "inconclusive"
        if any(c.required and c.status == "inconclusive" for c in self.checks):
            return "inconclusive"
        return "pass"

    @property
    def passed(self) -> bool:
        return self.status == "pass"

    def failed(self) -> list[Check]:
        return [c for c in self.checks if c.status == "fail"]

    def missing(self) -> list[Check]:
        """Required checks that could not be done."""
        return [c for c in self.checks if c.required and c.status == "inconclusive"]

    def merge(self, other: CrossCheck) -> CrossCheck:
        skipped = "；".join(s for s in (self.skipped, other.skipped) if s)
        return CrossCheck(self.checks + other.checks, self.work + other.work, skipped)

    def describe(self) -> str:
        if not self.checks:
            return f"验证：没有可做的检查（{self.skipped}），结果无法验证" if self.skipped else "验证：没有可做的检查，结果无法验证"
        return f"验证（{STATUS_TEXT[self.status]}）：" + "；".join(c.describe() for c in self.checks)

    def to_dict(self) -> dict:
        return {"passed": self.passed, "status": self.status, "checks": [c.to_dict() for c in self.checks],
                "skipped": self.skipped}


# --- the operator in terms of the unknown function ----------------------------------

def _unknown(dim: int):
    return sp.Function("U")(X, T) if dim == 1 else sp.Function("U")(X, Y, T)


@dataclass
class _Symbolic:
    """``L(U)`` for an unknown function ``U``, its terms and the derivatives they need."""

    expr: sp.Expr
    terms: list[sp.Expr]
    needs: dict[sp.Expr, tuple[int, int, int]]  # U or a derivative of U -> (order in x, y, t)
    linear: bool


def symbolic_operator(equation, coefficients: dict, dim: int) -> _Symbolic | None:
    """The operator applied to an unknown function, or None if sympy cannot do that for this operator."""
    U = _unknown(dim)
    try:
        expr = sp.expand(equation.apply(U, coefficients))
        doubled = sp.expand(equation.apply(2 * U, coefficients))
    except Exception:
        return None
    if not isinstance(expr, sp.Expr) or expr.free_symbols - {X, Y, T}:
        return None
    needs: dict[sp.Expr, tuple[int, int, int]] = {}
    for d in expr.atoms(sp.Derivative):
        if d.expr != U:
            return None
        counts = {X: 0, Y: 0, T: 0}
        for var, k in d.variable_count:
            counts[var] += int(k)
        needs[d] = (counts[X], counts[Y], counts[T])
    if expr.has(U):
        needs[U] = (0, 0, 0)
    if any(order[2] > 2 or order[0] + order[1] > 4 for order in needs.values()):
        return None
    linear = sp.simplify(doubled - 2 * expr) == 0
    return _Symbolic(expr, list(sp.Add.make_args(expr)), needs, linear)


# --- smooth interpolants of a grid solution ----------------------------------------

class _Interpolant:
    def __init__(self, result: SolveResult):
        axes = result.grid
        k = 5 if result.n >= 6 else 3
        if len(axes) == 1:
            self.spline = make_interp_spline(axes[0], result.u, k=k)
        else:
            self.spline = RectBivariateSpline(axes[0], axes[1], result.u, kx=k, ky=k, s=0)
        self.dim = len(axes)

    def __call__(self, points: tuple[np.ndarray, ...], dx: int = 0, dy: int = 0) -> np.ndarray:
        if self.dim == 1:
            return self.spline(points[0], nu=dx) if dy == 0 else np.zeros_like(points[0])
        return self.spline.ev(points[0], points[1], dx=dx, dy=dy)


def _probes(problem: PDEProblem, count: int = PROBES, seed: int = 0) -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(seed)
    out = []
    for a, b in problem.domain:
        pad = MARGIN * (b - a)
        out.append(rng.uniform(a + pad, b - pad, count))
    return tuple(out)


def _shifted(problem: PDEProblem, t_final: float) -> PDEProblem:
    data = problem.to_dict()
    data["t_final"] = t_final
    return PDEProblem.from_dict(data)


def _values(sym: _Symbolic, needs_values: dict, points, t: float, f: np.ndarray):
    """``L(u)`` term by term at the probes, from the numeric values of U and its derivatives."""
    symbols = {atom: sp.Symbol(f"q{i}") for i, atom in enumerate(sym.needs)}
    args = (X, Y, T, *symbols.values())
    x = points[0]
    y = points[1] if len(points) > 1 else np.zeros_like(x)
    tt = np.full_like(x, t)
    numeric = [needs_values[atom] for atom in symbols]
    terms = []
    for term in sym.terms:
        fn = sp.lambdify(args, term.xreplace(symbols), modules=["scipy", "numpy"])
        terms.append(np.broadcast_to(np.asarray(fn(x, y, tt, *numeric), dtype=float), x.shape))
    return terms


def time_offset(problem: PDEProblem, result: SolveResult) -> float:
    """How far before and after T the extra runs go.

    A few of the solver's own steps when it reports its step: the runs then
    take the same steps and continue the same discrete trajectory, so their
    difference is not drowned by the error of each run.
    """
    t_final = problem.t_final or 0.0
    delta = TIME_STEP * t_final
    if result.dt and result.dt > 0:
        delta = min(delta, STEPS_APART * result.dt)
    return delta


class Neighbours:
    """The answer at T - d and T + d on the same grid, run once when first needed."""

    def __init__(self, spec: SolverSpec, problem: PDEProblem, result: SolveResult, options: dict | None):
        self.spec, self.problem, self.result, self.options = spec, problem, result, options
        self.delta = time_offset(problem, result)
        self.work = 0.0
        self._runs: dict[int, SolveResult] = {}

    def __getitem__(self, sign: int) -> SolveResult:
        if sign not in self._runs:
            shifted = _shifted(self.problem, self.problem.t_final + sign * self.delta)
            self._runs[sign] = self.spec.run(shifted, self.result.n, self.options)
            self.work += self._runs[sign].work
        return self._runs[sign]


def residual_check(problem: PDEProblem, result: SolveResult, sym: _Symbolic, tol: float,
                   neighbours: Neighbours | None) -> Check | None:
    """Relative residual of the answer at random points between the nodes."""
    points = _probes(problem)
    t_final = problem.t_final or 0.0
    now = _Interpolant(result)
    others: dict[int, _Interpolant] = {}
    if any(order[2] for order in sym.needs.values()):
        if not problem.time_dependent or neighbours is None:
            return None
        others = {sign: _Interpolant(neighbours[sign]) for sign in (-1, 1)}
        delta = neighbours.delta
    values = {}
    for atom, (dx, dy, dt) in sym.needs.items():
        if dt == 0:
            values[atom] = now(points, dx, dy)
        elif dt == 1:
            values[atom] = (others[1](points, dx, dy) - others[-1](points, dx, dy)) / (2 * delta)
        else:
            values[atom] = (others[1](points, dx, dy) - 2 * now(points, dx, dy) + others[-1](points, dx, dy)) / delta**2
    with np.errstate(all="ignore"):
        f = evaluate(problem.fn("source"), points, t_final)
        terms = _values(sym, values, points, t_final, f)
    residual = sum(terms) - f
    # scale-free: ‖L(u) - f‖₂ over the largest of ‖each term of L(u)‖₂ and ‖f‖₂, so neither the units of u
    # nor a source that is large or tiny next to the rest moves the verdict
    scale = max(float(np.sqrt(np.mean(np.square(term)))) for term in [*terms, f])
    limit = _residual_limit(tol)
    if not np.all(np.isfinite(residual)) or not math.isfinite(scale):
        return Check("residual", math.inf, limit, False, "残差不是有限数")
    if scale < 1e-12:  # every term vanishes: the equation holds exactly
        return Check("residual", 0.0, limit, True, "方程各项都为 0")
    value = float(np.sqrt(np.mean(residual**2))) / scale
    return Check("residual", value, limit, value <= limit, f"{PROBES} 个网格点之间的随机点")


WEAK_MODES = 4  # test functions per family in the weak-form and entropy checks


def _weak_tests(problem: PDEProblem, x: np.ndarray, positive: bool) -> list[tuple[np.ndarray, np.ndarray]]:
    """Smooth test functions ``(φ, φ')`` on the grid: periodic, or vanishing at both walls; ``positive``: φ ≥ 0."""
    (a, b), periodic = problem.domain[0], problem.boundary == "periodic"
    length = b - a
    s = (x - a) / length
    out = []
    for k in range(1, WEAK_MODES + 1):
        if periodic:
            w = 2 * np.pi * k
            if positive:
                out.append((1.0 + 0.9 * np.cos(w * s + k), -0.9 * w / length * np.sin(w * s + k)))
            else:
                out.append((np.sin(w * s), w / length * np.cos(w * s)))
                out.append((np.cos(w * s), -w / length * np.sin(w * s)))
        else:
            w = np.pi * k
            if positive:  # sin^2(pi s) (1 + 0.8 sin(2 pi k s)) >= 0, zero at both walls
                base, dbase = np.sin(np.pi * s) ** 2, 2 * np.pi / length * np.sin(np.pi * s) * np.cos(np.pi * s)
                bump = 1.0 + 0.8 * np.sin(2 * w * s)
                out.append((base * bump, dbase * bump + base * 1.6 * w / length * np.cos(2 * w * s)))
            else:
                out.append((np.sin(w * s), w / length * np.cos(w * s)))
    if periodic and positive:
        out.append((np.ones_like(s), np.zeros_like(s)))  # the total entropy
    return out


def weak_checks(problem: PDEProblem, result: SolveResult, tol: float, neighbours: Neighbours) -> list[Check]:
    """Integral-form residual and entropy condition of ``u_t + F(u)_x = f`` (1-D, a flux these solvers know).

    Both use the answer at ``T`` and the runs at ``T ± d`` for the time derivative; integrals are trapezoid
    sums on the grid, which hold across a jump. Values are relative to the largest term of the balance.
    """
    from .solvers.conservation import conservation_form

    limit = _residual_limit(tol)
    form = conservation_form(problem)
    if form is None:
        return [Check.inconclusive("weak", "不知道这个方程的通量，没法做积分形式的检查", limit=limit)]
    flux, entropy_flux = form
    x = result.grid[0]
    t_final = problem.t_final
    u, later, earlier = (np.asarray(r, dtype=float) for r in (result.u, neighbours[1].u, neighbours[-1].u))
    with np.errstate(all="ignore"):
        f = np.asarray(evaluate(problem.fn("source"), (x,), t_final), dtype=float) * np.ones_like(x)

    def integral(values: np.ndarray) -> float:
        return float(np.trapezoid(values, x)) if hasattr(np, "trapezoid") else float(np.trapz(values, x))

    def balance(tests, density, fluxes, production):
        """(rate - transport - production, size of the largest term) for each test function."""
        for phi, dphi in tests:
            rate = (integral(phi * density(later)) - integral(phi * density(earlier))) / (2 * neighbours.delta)
            moved = integral(dphi * fluxes(u))
            made = integral(phi * production(u))
            size = max(abs(rate), integral(np.abs(dphi * fluxes(u))), integral(np.abs(phi * production(u))))
            yield rate - moved - made, size

    rows = list(balance(_weak_tests(problem, x, False), lambda v: v, flux, lambda v: f))
    scale = max(s for _, s in rows)
    checks = []
    if not all(math.isfinite(r) and math.isfinite(s) for r, s in rows):
        return [Check("weak", math.inf, limit, False, "积分不是有限数")]
    value = max(abs(r) for r, _ in rows) / scale if scale > 1e-14 else 0.0
    checks.append(Check("weak", value, limit, value <= limit,
                        f"d/dt∫φu = ∫φ'F(u) + ∫φf，{len(rows)} 个光滑测试函数（解可能有间断，逐点残差不适用）"))
    rows = list(balance(_weak_tests(problem, x, True), lambda v: 0.5 * v * v, entropy_flux, lambda v: v * f))
    scale = max(s for _, s in rows)
    made = max(r for r, _ in rows) / scale if scale > 1e-14 else 0.0
    value = max(made, 0.0)
    checks.append(Check("entropy", value, limit, value <= limit,
                        f"η = u²/2：d/dt∫ψη ≤ ∫ψ'q(u) + ∫ψuf（ψ ≥ 0），最大的熵产生相对值 {made:.1e}"))
    return checks


def _residual_limit(tol: float) -> float:
    return max(RESIDUAL_FACTOR * tol, RESIDUAL_FLOOR)


def _drift_limit(tol: float) -> float:
    return max(DRIFT_FACTOR * tol, DRIFT_FLOOR)


# --- what the equation conserves --------------------------------------------------

def _test_functions(problem: PDEProblem, periodic: bool, count: int = 4, seed: int = 1) -> list[sp.Expr]:
    """Smooth time-independent functions that are periodic on the domain, or vanish on its boundary."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(count):
        w = sp.Integer(1)
        for axis, (a, b) in zip((X, Y), problem.domain):
            s = (axis - a) / (b - a)
            k1, k2 = rng.integers(1, 4, size=2)
            c1, c2, phase = (float(v) for v in rng.uniform(0.3, 1.0, size=3))
            if periodic:
                part = c1 * sp.sin(2 * sp.pi * k1 * s + phase) + c2 * sp.cos(2 * sp.pi * k2 * s) + 0.5
            else:
                part = c1 * sp.sin(sp.pi * k1 * s) + c2 * sp.sin(sp.pi * (k2 + 3) * s)
            w = w * part
        out.append(w)
    return out


def _fine_points(problem: PDEProblem, m: int = 512):
    axes = tuple(np.linspace(a, b, m + 1) for a, b in problem.domain)
    return axes, mesh(axes)


def _integrate(values: np.ndarray, axes: tuple[np.ndarray, ...]) -> float:
    out = values
    for axis in reversed(axes):
        out = simpson(out, x=axis, axis=-1)
    return float(out)


def _field(expr: sp.Expr, points, t: float = 0.0) -> np.ndarray:
    fn = sp.lambdify((X, Y, T), expr, modules=["scipy", "numpy"])
    x = points[0]
    y = points[1] if len(points) > 1 else np.zeros_like(x)
    return np.broadcast_to(np.asarray(fn(x, y, np.full_like(x, t)), dtype=float), x.shape)


def _sign_on_tests(equation, problem: PDEProblem, periodic: bool, weight: bool) -> list[float] | None:
    """``∫ L(w)`` (or ``∫ w L(w)``) over test functions, relative to the size of the integrand."""
    axes, points = _fine_points(problem, 256)
    out = []
    try:
        for w in _test_functions(problem, periodic):
            lw = equation.apply(w, problem.coefficients)
            integrand = _field(w * lw if weight else lw, points)
            scale = _integrate(np.abs(integrand), axes)
            if not math.isfinite(scale):
                return None
            out.append(_integrate(integrand, axes) / scale if scale > 1e-14 else 0.0)
    except Exception:
        return None
    return out


def _zero(expr: sp.Expr | None) -> bool:
    return expr is not None and expr.is_zero is True


def conservation_laws(equation, problem: PDEProblem, sym: _Symbolic | None) -> list[str]:
    """Which of mass, energy and energy_decay the answer to this problem has to respect."""
    if equation is None or problem.dim not in (1, 2) or not problem.time_dependent:
        return []
    periodic = problem.boundary == "periodic"
    zero_wall = problem.boundary == "dirichlet" and _zero(problem.expr("boundary_value"))
    no_source = _zero(problem.expr("source"))
    laws = []
    if periodic and equation.time_order in (1, 2):
        mass = _sign_on_tests(equation, problem, True, weight=False)
        if mass is not None and all(abs(v) < 1e-8 for v in mass):
            laws.append("mass")
    if no_source and (periodic or zero_wall):
        signs = _sign_on_tests(equation, problem, periodic, weight=True)
        if signs is None:
            return laws
        if equation.time_order == 1:
            if all(abs(v) < 1e-8 for v in signs):
                # a smooth solution keeps its energy; past a shock a nonlinear law dissipates it (entropy).
                # First order in space with zero Dirichlet data: the data hold only at the inflow, energy leaves
                # through the outflow end, so it can only decay (v3.1.1). The tests vanish at both ends and cannot
                # see that. An operator sympy cannot read is treated the same way (the weaker law)
                shocked = problem.kind in SHOCK_KINDS and weak_solution(problem)
                outflow = zero_wall and (sym is None or _space_order(sym) <= 1)
                laws.append("energy_decay" if shocked or outflow else "energy")
            elif all(v > -1e-8 for v in signs):
                laws.append("energy_decay")
        elif equation.time_order == 2 and sym is not None and sym.linear and _plain_second_order(sym) \
                and all(v > -1e-8 for v in signs):
            laws.append("energy")
    return laws


def _space_order(sym: _Symbolic) -> int:
    """The highest order of the space derivatives in the operator."""
    return max((order[0] + order[1] for order in sym.needs.values()), default=0)


def _plain_second_order(sym: _Symbolic) -> bool:
    """``L(U) = U_tt + S(U)`` with S free of time derivatives."""
    tt = [atom for atom, order in sym.needs.items() if order == (0, 0, 2)]
    if len(tt) != 1 or any(order[2] == 1 or (order[2] == 2 and order != (0, 0, 2)) for order in sym.needs.values()):
        return False
    return sp.simplify(sp.diff(sym.expr, tt[0]) - 1) == 0


def _grid_integral(u: np.ndarray, result: SolveResult) -> float:
    return _integrate(u, result.grid)


def drift_checks(laws: list[str], equation, problem: PDEProblem, result: SolveResult,
                 sym: _Symbolic | None, tol: float, neighbours: Neighbours) -> list[Check]:
    """Compare what the answer holds at the final time with what the data put in."""
    checks: list[Check] = []
    if not laws:
        return checks
    t_final = problem.t_final
    axes, points = _fine_points(problem)
    volume = float(np.prod([b - a for a, b in problem.domain]))
    initial = problem.expr("initial")  # None for array data: then the wave energy below is skipped
    u0 = np.broadcast_to(evaluate(problem.fn("initial"), points, 0.0), points[0].shape)
    limit = _drift_limit(tol)

    if "mass" in laws:
        mass0 = _integrate(u0, axes)
        expected = mass0
        nodes, weights = np.polynomial.legendre.leggauss(24)
        s = 0.5 * t_final * (nodes + 1)
        w = 0.5 * t_final * weights
        forcing = np.array([_integrate(evaluate(problem.fn("source"), points, si), axes) for si in s])
        if equation.time_order == 1:
            expected += float(np.sum(w * forcing))
        else:
            v0 = _field(problem.expr("initial_velocity"), points)
            expected += t_final * _integrate(v0, axes) + float(np.sum(w * (t_final - s) * forcing))
        mass = _grid_integral(result.u, result)
        size = volume * max(float(np.max(np.abs(u0))), float(np.max(np.abs(result.u))), 1e-300)
        value = abs(mass - expected) / size
        checks.append(Check("mass", value, limit, value <= limit, f"∫u 末时刻 {mass:.6g}，应为 {expected:.6g}",
                            required=False))

    if "energy" in laws and equation.time_order == 1 or "energy_decay" in laws:
        e0 = 0.5 * _integrate(u0**2, axes)
        e1 = 0.5 * _grid_integral(result.u**2, result)
        if e0 > 1e-300:
            drift = (e1 - e0) / e0
            if "energy" in laws:
                value = abs(drift)
                checks.append(Check("energy", value, limit, value <= limit, f"½∫u² 从 {e0:.6g} 变成 {e1:.6g}",
                                    required=False))
            else:
                value = max(drift, 0.0)
                checks.append(Check("energy_decay", value, limit, value <= limit,
                                    f"½∫u² 从 {e0:.6g} 变成 {e1:.6g}（只许减少）", required=False))

    if "energy" in laws and equation.time_order == 2 and sym is not None and initial is not None:
        try:
            static = [atom for atom, order in sym.needs.items() if order != (0, 0, 2)]
            tt = next(atom for atom, order in sym.needs.items() if order == (0, 0, 2))
            spatial = _Symbolic(sym.expr.xreplace({tt: 0}), [], {a: sym.needs[a] for a in static}, True)
            spatial.terms = [spatial.expr]
            v0 = _field(problem.expr("initial_velocity"), points)
            s0 = _field(equation.apply(initial, problem.coefficients), points)
            e0 = 0.5 * _integrate(v0**2, axes) + 0.5 * _integrate(u0 * s0, axes)
            ut = (neighbours[1].u - neighbours[-1].u) / (2 * neighbours.delta)
            now = _Interpolant(result)
            gaxes = result.grid
            gpoints = mesh(gaxes)
            values = {atom: now(gpoints, dx, dy) for atom, (dx, dy, _) in spatial.needs.items()}
            s1 = _values(spatial, values, gpoints, t_final, np.zeros_like(result.u))[0]
            e1 = 0.5 * _integrate(ut**2, gaxes) + 0.5 * _integrate(result.u * s1, gaxes)
        except Exception:
            return checks
        if e0 > 1e-300:
            value = abs(e1 - e0) / e0
            checks.append(Check("energy", value, limit, value <= limit, f"能量从 {e0:.6g} 变成 {e1:.6g}",
                                required=False))
    return checks


def cross_check(equation, spec: SolverSpec, problem: PDEProblem, result: SolveResult, tol: float,
                options: dict | None = None) -> CrossCheck:
    """All checks that apply to this answer. Never raises.

    The residual spot check is required: when it cannot be done (3-D, an
    operator sympy cannot handle, an error while interpolating) it is recorded
    as inconclusive, so the answer can be a candidate but not verified. The
    conservation checks are optional evidence, but a failed one still fails.
    """
    out = CrossCheck()
    if problem.dim == 0:
        return ode_check(spec, problem, result, tol)
    limit = _residual_limit(tol)
    if problem.dim == 3:
        out.skipped = "三维问题"
        out.checks.append(Check.inconclusive("residual", "三维问题还不能做残差抽查", limit=limit))
        return out
    if equation is None:
        out.skipped = "不知道方程的算子"
        out.checks.append(Check.inconclusive("residual", "不知道方程的算子", limit=limit))
        return out
    sym = symbolic_operator(equation, problem.coefficients, problem.dim)
    neighbours = Neighbours(spec, problem, result, options) if problem.time_dependent else None
    if neighbours is not None and weak_solution(problem):
        try:
            out.checks += weak_checks(problem, result, tol, neighbours)
        except Exception as exc:
            out.checks.append(Check.inconclusive("weak", f"积分形式检查出错：{type(exc).__name__}", limit=limit))
    elif sym is None:
        out.checks.append(Check.inconclusive("residual", "算子太特殊，没法代回方程", limit=limit))
    else:
        try:
            check = residual_check(problem, result, sym, tol, neighbours)
            out.checks.append(check if check is not None else
                              Check.inconclusive("residual", "缺少时间导数需要的相邻时刻", limit=limit))
        except Exception as exc:
            out.checks.append(Check.inconclusive("residual", f"残差抽查出错：{type(exc).__name__}", limit=limit))
    try:
        out.checks += drift_checks(conservation_laws(equation, problem, sym), equation, problem, result, sym, tol,
                                   neighbours)
    except Exception as exc:
        out.checks.append(Check.inconclusive("mass", f"守恒检查出错：{type(exc).__name__}", required=False))
    out.work = neighbours.work if neighbours else 0.0
    if out.missing():
        out.skipped = "；".join(c.detail for c in out.missing())
    return out


def ode_check(spec: SolverSpec, problem, result: SolveResult, tol: float) -> CrossCheck:
    """Compare an ODE answer at ``t_final`` with an independent adaptive run of another method family."""
    from scipy.integrate import solve_ivp

    out = CrossCheck()
    try:
        stiff = problem.stiffness() > ODE_STIFF
    except Exception:
        stiff = False
    method = ("BDF" if spec.name == "ode.radau" else "Radau") if stiff else "DOP853"
    rtol = min(1e-6, max(1e-12, tol * 1e-3))
    scale = max(1.0, float(np.max(np.abs(problem.y0))))
    try:
        with np.errstate(all="ignore"):
            sol = solve_ivp(problem.f, (0.0, problem.t_final), problem.y0, method=method, rtol=rtol,
                            atol=rtol * scale * 1e-3, **({"jac": problem.jac} if stiff else {}))
    except Exception as exc:
        out.skipped = f"参考积分出错：{type(exc).__name__}"
        out.checks.append(Check.inconclusive("reference", out.skipped, limit=max(ODE_FACTOR * tol, ODE_FLOOR)))
        return out
    c = problem.costs
    out.work = float(sol.nfev * c["f"] + getattr(sol, "njev", 0) * c["jac"] + getattr(sol, "nlu", 0) * c["lu"])
    if not sol.success or not np.all(np.isfinite(sol.y[:, -1])):
        out.skipped = "参考积分没有算完"
        out.checks.append(Check.inconclusive("reference", out.skipped, limit=max(ODE_FACTOR * tol, ODE_FLOOR)))
        return out
    reference = sol.y[:, -1]
    size = float(np.max(np.abs(reference)))
    diff = float(np.max(np.abs(np.asarray(result.u) - reference)))
    value = diff / size if size > 1e-12 else diff
    limit = max(ODE_FACTOR * tol, ODE_FLOOR)
    out.checks.append(Check("reference", value, limit, bool(value <= limit), f"参考方法 {method}，rtol = {rtol:.0e}"))
    return out
