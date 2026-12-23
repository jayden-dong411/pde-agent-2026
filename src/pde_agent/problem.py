"""Problem specification: what the agent is asked to solve.

A problem is plain data (JSON-serialisable) so it can be stored in the
experience memory, produced by the language model, or written by hand.
Mathematical fields are expression strings in the variables ``x``, ``y``
and ``t`` such as ``"sin(pi*x)*exp(-t)"``. The initial data of a 1-D problem
may instead be an array of values on grid nodes (``initial_x``, by default
equally spaced over the domain); solvers see it through ``fn("initial")`` as
the piecewise-linear interpolant, which is exact at the data's own nodes, so a
run restarted from a snapshot on the same grid continues it exactly.
"""

from __future__ import annotations

import copy
import io
import math
import re
import tokenize
from dataclasses import dataclass, field, fields
from typing import Any, Callable

import numpy as np
import sympy as sp

X, Y, T = sp.symbols("x y t", real=True)

BOUNDARY_KINDS = ("dirichlet", "periodic", "channel",  # channel: periodic in x, walls in y (v3.2.0, "box")
                  "box",  # 2-D: conditions on the sides, see PDEProblem.walls (v4.0.0)
                  "neumann", "robin")  # 1-D only: u_n = g, u_n + k u = g with u_n along the outward normal (v3.12.0)

# sympify is an eval, so expressions are restricted to arithmetic on numbers
# and a whitelist of names: no quotes, underscores, attributes or builtins.
_SAFE_CHARS = re.compile(r"^[0-9A-Za-z\s.+\-*/^(),]*$")
_FUNCTIONS = {
    "sin", "cos", "tan", "cot", "sec", "csc", "asin", "acos", "atan", "atan2",
    "sinh", "cosh", "tanh", "asinh", "acosh", "atanh", "exp", "log", "sqrt",
    "Abs", "abs", "sign", "Min", "Max", "floor", "ceiling", "erf", "erfc", "Heaviside",
}
_CONSTANTS = {"x": X, "y": Y, "t": T, "pi": sp.pi, "E": sp.E, "e": sp.E}

_EXPR_FIELDS = ("source", "boundary_value", "initial", "initial_velocity", "exact")

Field = Callable[..., np.ndarray]


def _names(text: str) -> set[str]:
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(text).readline))
    except (tokenize.TokenError, SyntaxError) as exc:
        raise ValueError(f"cannot parse expression {text!r}: {exc}") from exc
    return {tok.string for tok in tokens if tok.type == tokenize.NAME}


def parse_expr(text: str, coefficients: dict[str, float] | None = None,
               variables: dict[str, sp.Symbol] | None = None) -> sp.Expr:
    """Parse an expression in x, y, t; coefficient names are substituted.

    ``variables`` adds more symbols by name (the unknowns ``y1, y2, ...`` of an ODE).
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"empty expression: {text!r}")
    # sympify drops newlines, which would glue checked names (l, e, n) into an unchecked one (len)
    text = " ".join(text.split())
    if not _SAFE_CHARS.match(text):
        raise ValueError(f"unsupported characters in expression: {text!r}")
    coefficients = coefficients or {}
    variables = variables or {}
    unknown = _names(text) - _FUNCTIONS - set(_CONSTANTS) - set(coefficients) - set(variables)
    if unknown:
        raise ValueError(f"unknown names in {text!r}: {', '.join(sorted(unknown))}")
    local: dict[str, Any] = dict(_CONSTANTS)
    for name, value in coefficients.items():
        local[name] = sp.Float(value)
    local.update(variables)
    try:
        expr = sp.sympify(text, locals=local, convert_xor=True)
    except (sp.SympifyError, SyntaxError, TypeError) as exc:
        raise ValueError(f"cannot parse expression {text!r}: {exc}") from exc
    if not isinstance(expr, sp.Expr):
        raise ValueError(f"not a scalar expression: {text!r}")
    unknown = expr.free_symbols - {X, Y, T} - set(variables.values())
    if unknown:
        names = ", ".join(sorted(str(s) for s in unknown))
        raise ValueError(f"unknown symbols in {text!r}: {names}")
    return expr


def lambdify_field(expr: sp.Expr) -> Field:
    """Turn an expression into ``f(x, y=0, t=0)`` that broadcasts like numpy."""
    raw = sp.lambdify((X, Y, T), expr, modules=["scipy", "numpy"])

    def evaluate(x, y=0.0, t=0.0):
        x, y, t = (np.asarray(v, dtype=float) for v in (x, y, t))
        shape = np.broadcast_shapes(x.shape, y.shape, t.shape)
        return np.broadcast_to(np.asarray(raw(x, y, t), dtype=float), shape).copy()

    return evaluate


def wall_condition(text: str, coefficients: dict[str, float] | None = None) -> tuple[str, float]:
    """A condition on a wall (v4.0.0): ``"1"`` or ``"value 1"`` holds the field at a value, ``"flux 0"`` holds its
    derivative along +y (0 = insulated)."""
    word, _, tail = str(text).strip().partition(" ")
    kind, body = (word, tail) if word in ("value", "flux") else ("value", str(text))
    expr = parse_expr(body, coefficients)
    value = None if expr.free_symbols else float(expr)
    if value is None or not math.isfinite(value):
        raise ValueError(f"a wall condition must be a constant: {text!r}")
    return kind, value


def _as_values(data: Any, what: str) -> tuple[float, ...]:
    try:
        values = np.asarray(data, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{what} must be numbers: {exc}") from exc
    if values.ndim != 1:
        raise ValueError(f"{what} must be a 1-D list of numbers (got shape {values.shape})")
    if values.size < 2:
        raise ValueError(f"{what} needs at least 2 values")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{what} must be finite")
    return tuple(float(v) for v in values)


def _nested(values: np.ndarray):
    return tuple(_nested(v) for v in values) if values.ndim else float(values)


def plane_field(gx: np.ndarray, gy: np.ndarray, values: np.ndarray) -> Field:
    """``f(x, y, t=0)``: the bicubic interpolant (linear below 4 points a side) through ``values[y, x]``."""
    from scipy.interpolate import RectBivariateSpline

    order = 3 if min(values.shape) >= 4 else 1
    spline = RectBivariateSpline(gy, gx, values, kx=order, ky=order)

    def evaluate(x, y=0.0, t=0.0):
        x, y, t = (np.asarray(v, dtype=float) for v in (x, y, t))
        shape = np.broadcast_shapes(x.shape, y.shape, t.shape)
        return spline.ev(np.broadcast_to(y, shape), np.broadcast_to(x, shape))

    return evaluate


def array_field(nodes: np.ndarray, values: np.ndarray) -> Field:
    """``f(x, y=0, t=0)``: the piecewise-linear interpolant through (nodes, values), constant in y and t."""
    nodes, values = np.asarray(nodes, dtype=float).copy(), np.asarray(values, dtype=float).copy()

    def evaluate(x, y=0.0, t=0.0):
        x, y, t = (np.asarray(v, dtype=float) for v in (x, y, t))
        shape = np.broadcast_shapes(x.shape, y.shape, t.shape)
        return np.broadcast_to(np.interp(x, nodes, values), shape).copy()

    return evaluate


def _boundary_interpolant(exact: sp.Expr, domain: list[tuple[float, float]]) -> sp.Expr:
    """Dirichlet data that match ``exact`` on the boundary and ignore its interior.

    Linear interpolation between the two end values in 1-D, a Coons patch over
    the four edges in 2-D. In 3-D ``exact`` itself is returned, and that leaks
    nothing: expressions cannot use ``z``, so ``exact`` is the same on every
    plane z = const and the faces z = c and z = d already hold all of it.
    """
    if len(domain) == 3:
        return exact
    a, b = domain[0]
    s = (X - a) / (b - a)
    if len(domain) == 1:
        return (1 - s) * exact.subs(X, a) + s * exact.subs(X, b)
    c, d = domain[1]
    r = (Y - c) / (d - c)

    def e(p, q):
        return exact.subs({X: p, Y: q})

    return ((1 - s) * e(a, Y) + s * e(b, Y) + (1 - r) * e(X, c) + r * e(X, d)
            - ((1 - s) * (1 - r) * e(a, c) + s * (1 - r) * e(b, c) + (1 - s) * r * e(a, d) + s * r * e(b, d)))


@dataclass
class PDEProblem:
    """A PDE problem ``L(u) = source`` on a box, optionally up to ``t_final``.

    ``kind`` names the equation (``poisson``, ``heat``, ``advection``,
    ``wave`` or a kind the agent learned later); ``equation`` is an optional
    human-readable form such as ``"u_t = D*u_xx - r*u + f"``. Missing initial
    or boundary data fall back to ``exact`` when it is given. Solvers get
    ``for_solver()``, a copy without ``exact`` whose fallbacks keep only
    boundary information.

    ``boundary_value`` is g(x, t): the value of u for ``dirichlet``, of the outward normal derivative u_n for
    ``neumann`` (-u_x at the left end, u_x at the right end), of u_n + k u for ``robin`` with ``robin = (k at the
    left end, k at the right end)``.

    ``box`` (2-D, v4.0.0): ``walls`` gives the conditions on the sides, ``{"x": (left, right), "y": (bottom, top)}``; a
    direction it does not name is periodic.

    ``channel`` (2-D): periodic in x, walls at the bottom and the top; ``walls`` gives every field's condition on them
    (``wall_condition``). A velocity ``u``, ``v`` does not slip.

    With several ``components`` in 2-D (v3.13.0) ``equation`` and ``initial`` hold one part per component, separated by
    semicolons.

    ``initial`` is a formula, or a list of numbers (2-D: ``[y][x]``, see ``_plane_initial``): in 1-D the values at
    the nodes ``initial_x`` (default: equally spaced from one end of the
    domain to the other). Array data have no formula: ``expr("initial")`` is
    ``None`` and ``has_field("initial")`` is true.
    """

    kind: str
    domain: list[tuple[float, float]]
    t_final: float | None = None
    coefficients: dict[str, float] = field(default_factory=dict)
    source: str = "0"
    boundary: str = "dirichlet"
    boundary_value: str | None = None
    initial: str | tuple[float, ...] | None = None
    initial_velocity: str | None = None
    exact: str | None = None
    equation: str = ""
    name: str = ""
    description: str = ""
    initial_x: tuple[float, ...] | None = None
    components: tuple[str, ...] | None = None  # a multi-field problem's unknowns, e.g. ("b", "u", "v", "p")
    robin: tuple[float, float] | None = None  # k of u_n + k u = g at the two ends (boundary "robin")
    walls: dict[str, tuple[str, str]] | None = None  # channel: field -> (bottom, top); box: axis -> its two ends
    _exprs: dict[str, sp.Expr] = field(default_factory=dict, init=False, repr=False, compare=False)
    _fields: dict[str, Field] = field(default_factory=dict, init=False, repr=False, compare=False)
    _view: PDEProblem | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.kind or not re.fullmatch(r"[a-z][a-z0-9_]*", self.kind):
            raise ValueError(f"kind must be a snake_case name, got {self.kind!r}")
        self.domain = [(float(a), float(b)) for a, b in self.domain]
        if not 1 <= len(self.domain) <= 3:
            raise ValueError("domain must have 1 to 3 spatial dimensions")
        for a, b in self.domain:
            if not (math.isfinite(a) and math.isfinite(b) and a < b):
                raise ValueError(f"invalid interval [{a}, {b}]")
        if self.t_final is not None:
            self.t_final = float(self.t_final)
            if not (math.isfinite(self.t_final) and self.t_final > 0):
                raise ValueError("t_final must be positive")
        if self.boundary not in BOUNDARY_KINDS:
            raise ValueError(f"boundary must be one of {BOUNDARY_KINDS}")
        if self.boundary in ("neumann", "robin") and self.dim != 1:
            raise ValueError(f"{self.boundary} boundaries are only supported in 1-D")
        if self.boundary == "robin":
            ks = (self.robin, self.robin) if isinstance(self.robin, (int, float)) else self.robin
            if ks is None or isinstance(ks, str) or len(ks) != 2:
                raise ValueError("a robin boundary needs robin = [k at the left end, k at the right end] (u_n + k u = g)")
            self.robin = (float(ks[0]), float(ks[1]))
            if not all(math.isfinite(k) and k >= 0 for k in self.robin):
                raise ValueError("the robin factors k must be finite and not negative (a negative one feeds the solution)")
        elif self.robin is not None:
            raise ValueError("robin factors go with a robin boundary only")
        if self.walls is not None:
            self._check_walls()
        elif self.boundary == "box":
            raise ValueError('a box needs walls: {"x": [left, right], "y": [bottom, top]} (leave out a periodic direction)')
        if self.components is not None:
            if isinstance(self.components, str):
                raise ValueError("components must be a sequence of field names, not a string")
            self.components = tuple(str(c) for c in self.components)
            if not self.components or any(not re.fullmatch(r"[a-z][a-z0-9_]*", c) for c in self.components) \
                    or len(set(self.components)) != len(self.components):
                raise ValueError("components must be distinct snake_case names")
        self.coefficients = {str(k): float(v) for k, v in (self.coefficients or {}).items()}
        for name, value in self.coefficients.items():
            if not re.fullmatch(r"[A-Za-z][A-Za-z0-9]*", name) or name in _CONSTANTS or name in _FUNCTIONS:
                raise ValueError(f"invalid coefficient name {name!r}")
            if not math.isfinite(value):
                raise ValueError(f"coefficient {name} must be finite")
        if self.initial is not None and not isinstance(self.initial, str) and self.dim == 2:
            self._plane_initial()
        elif self.initial is not None and not isinstance(self.initial, str):
            if self.dim != 1:
                raise ValueError("array initial data are only supported in 1-D and 2-D")
            self.initial = _as_values(self.initial, "initial values")
            a, b = self.domain[0]
            if self.initial_x is None:
                nodes = np.linspace(a, b, len(self.initial))
            else:
                nodes = np.asarray(_as_values(self.initial_x, "initial_x"))
                if nodes.size != len(self.initial):
                    raise ValueError(f"initial_x has {nodes.size} nodes but there are {len(self.initial)} initial values")
                if np.any(np.diff(nodes) <= 0):
                    raise ValueError("initial_x must be strictly increasing")
                span = b - a
                if nodes[0] > a + 1e-9 * span or nodes[-1] < b - 1e-9 * span:
                    raise ValueError(f"initial_x must cover the domain [{a}, {b}]")
                self.initial_x = tuple(float(v) for v in nodes)
            self._fields["initial"] = array_field(nodes, np.asarray(self.initial))
        elif self.initial_x is not None:
            raise ValueError("initial_x goes with array initial values only")
        for name in _EXPR_FIELDS:
            text = getattr(self, name)
            if name == "initial" and self.initial_is_array:
                continue
            if name == "initial" and text is not None and self.components is not None and ";" in text:
                parts = [part.strip() for part in text.split(";") if part.strip()]
                if len(parts) != len(self.components):
                    raise ValueError(f"{len(self.components)} components but {len(parts)} initial formulas")
                for k, part in enumerate(parts):
                    self._exprs[f"initial:{k}"] = parse_expr(part, self.coefficients)
                self._exprs["initial"] = self._exprs["initial:0"]
                continue
            if text is not None:
                self._exprs[name] = parse_expr(text, self.coefficients)
        exact = self._exprs.get("exact")
        if exact is not None and self.t_final is None and T in exact.free_symbols:
            raise ValueError("a steady problem cannot have a time-dependent exact solution")

    def _check_walls(self) -> None:
        if self.boundary not in ("channel", "box") or self.dim != 2:
            raise ValueError("walls go with a 2-D channel (periodic in x, walls at the bottom and the top) or box only")
        if not isinstance(self.walls, dict):
            raise ValueError("walls must map a field to its conditions at the bottom and at the top")
        clean = {}
        for name, pair in self.walls.items():
            if name not in (("x", "y") if self.boundary == "box" else self.components or ("u",)):
                raise ValueError(f"walls name an unknown field {name!r}")
            if isinstance(pair, str) or len(pair) != 2:
                raise ValueError(f"walls[{name!r}] needs two conditions: [bottom, top]")
            clean[name] = tuple(str(c).strip() for c in pair)
            for text in clean[name]:
                wall_condition(text, {k: float(v) for k, v in (self.coefficients or {}).items()})
        if self.boundary == "box" and not clean:
            raise ValueError('a box needs walls on at least one axis; without any it is boundary = "periodic"')
        self.walls = clean

    def _plane_initial(self) -> None:
        """2-D array data (v3.13.0): ``values[y][x]``, or ``values[component][y][x]``, on equally spaced nodes that
        include both ends of the box."""
        try:
            values = np.asarray(self.initial, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"initial values must be numbers: {exc}") from exc
        if values.ndim == 2 and self.components is None:
            values = values[None]
        if values.ndim != 3 or values.shape[0] != len(self.components or ("u",)) or min(values.shape[1:]) < 2:
            raise ValueError(f"2-D initial values must be [y][x] (or [component][y][x]), got shape {np.shape(self.initial)}")
        if not np.all(np.isfinite(values)):
            raise ValueError("initial values must be finite")
        if self.initial_x is not None:
            raise ValueError("initial_x goes with 1-D initial values only")
        self.initial = _nested(values if self.components is not None else values[0])
        (a, b), (c, d) = self.domain
        gx, gy = np.linspace(a, b, values.shape[2]), np.linspace(c, d, values.shape[1])
        for k, part in enumerate(values):
            self._fields[f"initial:{k}"] = plane_field(gx, gy, part)
        self._fields["initial"] = self._fields["initial:0"]

    def initial_fields(self) -> list[Field]:
        """The initial data of every component, as functions of (x, y, t)."""
        count = len(self.components or ("u",))
        if count == 1:
            return [self.fn("initial")]
        if "initial:0" not in self._exprs and "initial:0" not in self._fields:
            raise ValueError("a problem with several components needs initial data for each (formulas separated by ;)")
        return [self.fn(f"initial:{k}") for k in range(count)]

    @property
    def dim(self) -> int:
        return len(self.domain)

    @property
    def initial_is_array(self) -> bool:
        """Are the initial data an array of values (no formula)?"""
        return self.initial is not None and not isinstance(self.initial, str)

    def has_field(self, name: str) -> bool:
        """Does the problem give this field (as a formula, an array or through the documented fallbacks)?"""
        return (name == "initial" and self.initial_is_array) or self.expr(name) is not None

    @property
    def time_dependent(self) -> bool:
        return self.t_final is not None

    def signature(self) -> str:
        """Coarse problem class used to share experience between problems."""
        return f"{self.kind}/{self.dim}d/{self.boundary}"

    def has_exact(self) -> bool:
        return "exact" in self._exprs

    def expr(self, name: str) -> sp.Expr | None:
        """Parsed expression for a field, applying the documented fallbacks."""
        if name in self._exprs:
            return self._exprs[name]
        if name == "initial" and self.initial_is_array:
            return None
        exact = self._exprs.get("exact")
        if name == "boundary_value":
            if exact is not None and self.boundary in ("neumann", "robin"):
                return self._normal_data(exact)
            return exact if exact is not None else sp.Integer(0)
        if name == "initial":
            return exact.subs(T, 0) if exact is not None else None
        if name == "initial_velocity":
            if exact is None:
                return sp.Integer(0)
            velocity = sp.diff(exact, T).subs(T, 0)
            return velocity.replace(sp.DiracDelta, lambda *args: sp.Integer(0)) if velocity.has(sp.DiracDelta) else velocity
        if name == "source":
            return sp.Integer(0)
        return None

    def _normal_data(self, exact: sp.Expr) -> sp.Expr:
        """``u_n + k u`` of ``exact`` at the two ends, joined by a straight line (its interior means nothing)."""
        a, b = self.domain[0]
        left, right = self.robin or (0.0, 0.0)
        slope = sp.diff(exact, X)
        at_a = (-slope + left * exact).subs(X, a)
        at_b = (slope + right * exact).subs(X, b)
        s = (X - a) / (b - a)
        return (1 - s) * at_a + s * at_b

    def for_solver(self) -> PDEProblem:
        """The problem as a solver gets it: a copy without ``exact``, made once and cached.

        A problem without an exact solution is returned as it is. The copy
        shares the parsed expressions of the fields the problem gives (they are
        not parsed again) and holds no reference to the original. Missing
        fields are rebuilt from ``exact`` as far as a solver may know them:
        initial data at ``t = 0`` and Dirichlet data through the boundary
        values alone. Periodic problems get no boundary data and read zero.
        """
        exact = self._exprs.get("exact")
        if exact is None:
            return self
        if self._view is None:
            view = copy.copy(self)
            view.exact = None
            view.coefficients, view.domain = dict(self.coefficients), list(self.domain)
            view._exprs = {name: expr for name, expr in self._exprs.items() if name != "exact"}
            view._fields, view._view = {}, None
            if self.initial_is_array:
                view._fields.update({name: fn for name, fn in self._fields.items() if name.startswith("initial")})
            filled: dict[str, sp.Expr] = {}
            if self.time_dependent:
                if "initial" not in view._exprs and not self.initial_is_array:
                    filled["initial"] = exact.subs(T, 0)
                if "initial_velocity" not in view._exprs:
                    # a jump in the exact solution differentiates to DiracDelta, which no field can hold or parse
                    # back: the derivative almost everywhere drops it (v3.1.1: a copy of the view could not be read)
                    velocity = sp.diff(exact, T).subs(T, 0)
                    if velocity.has(sp.DiracDelta):
                        velocity = velocity.replace(sp.DiracDelta, lambda *args: sp.Integer(0))
                    filled["initial_velocity"] = velocity
            if self.boundary == "dirichlet" and "boundary_value" not in view._exprs:
                filled["boundary_value"] = _boundary_interpolant(exact, self.domain)
            if self.boundary in ("neumann", "robin") and "boundary_value" not in view._exprs:
                filled["boundary_value"] = self._normal_data(exact)
            for name, expr in filled.items():
                view._exprs[name] = expr
                setattr(view, name, str(expr))  # the strings only serve debugging
            self._view = view
        return self._view

    def fn(self, name: str) -> Field:
        """Numpy-callable ``f(x, y=0, t=0)`` for a field (cached)."""
        if name not in self._fields:
            expr = self.expr(name)
            if expr is None:
                raise ValueError(f"problem {self.name or self.kind!r} has no {name.replace('_', ' ')}")
            self._fields[name] = lambdify_field(expr)
        return self._fields[name]

    def with_initial(self, values) -> PDEProblem:
        """Copy of a 1-D problem that starts from ``values`` on equally spaced nodes (the first and the last one are
        the ends of the domain). The formulas are not parsed again, so making thousands of members is cheap."""
        if self.dim != 1:
            raise ValueError("array initial data are only supported in 1-D")
        view = copy.copy(self.for_solver())
        view.initial, view.initial_x, view._view = _as_values(values, "initial values"), None, None
        view._exprs = {name: expr for name, expr in view._exprs.items() if name != "initial"}
        a, b = view.domain[0]
        view._fields = {**view._fields, "initial": array_field(np.linspace(a, b, len(view.initial)), view.initial)}
        return view

    def window(self, start: float, end: float) -> PDEProblem:
        """The problem on ``[start, end]`` with the clock set to 0 at ``start``: the source and the boundary data move
        along, the initial data are left as they are (give the state at ``start`` with ``with_initial``)."""
        if not (self.time_dependent and 0 <= start < end <= self.t_final * (1 + 1e-9)):
            raise ValueError(f"[{start}, {end}] is not a part of the problem's time span")
        base = self.for_solver()
        view = copy.copy(base)
        view.t_final, view._view = float(end - start), None
        if start == 0:
            return view
        moved = [name for name in ("source", "boundary_value") if name in base._exprs and T in base._exprs[name].free_symbols]
        view._exprs = {**base._exprs, **{name: base._exprs[name].subs(T, T + sp.Float(start)) for name in moved}}
        view._fields = {name: fn for name, fn in base._fields.items() if name not in moved}
        for name in moved:  # the strings travel to other processes
            setattr(view, name, str(view._exprs[name]))
        return view

    def with_coefficients(self, defaults: dict[str, float]) -> PDEProblem:
        """Copy with missing coefficients filled in from ``defaults``."""
        merged = {**defaults, **self.coefficients}
        if merged == self.coefficients:
            return self
        data = self.to_dict()
        data["coefficients"] = merged
        return PDEProblem.from_dict(data)

    def to_dict(self) -> dict[str, Any]:
        data = {f.name: getattr(self, f.name) for f in fields(self) if f.init}
        data["domain"] = [list(d) for d in self.domain]
        data["coefficients"] = dict(self.coefficients)
        if self.initial_is_array:
            data["initial"] = np.asarray(self.initial).tolist()
        if self.initial_x is not None:
            data["initial_x"] = list(self.initial_x)
        else:
            data.pop("initial_x")  # keeps the stored form of formula problems as it was
        if self.components is None:
            data.pop("components")
        else:
            data["components"] = list(self.components)
        if self.robin is None:
            data.pop("robin")
        else:
            data["robin"] = list(self.robin)
        if self.walls is None:
            data.pop("walls")
        else:
            data["walls"] = {name: list(pair) for name, pair in self.walls.items()}
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PDEProblem:
        known = {f.name for f in fields(cls) if f.init}
        return cls(**{k: v for k, v in data.items() if k in known})
