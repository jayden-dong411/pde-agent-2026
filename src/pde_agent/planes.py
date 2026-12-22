"""A solver for smooth 2-D time-dependent equations and small systems written as text, on a box that is periodic or has walls (v3.13.0; walls: v4.0.0).

The 2-D counterpart of ``lines``: it reads ``u_t = D*(u_xx + u_yy) + r*u*(1 - u) + f`` or, for a problem with
``components``, one equation per component separated by semicolons (Gray-Scott: ``u_t = ...; v_t = ...``), and runs it for
many initial states and many values of the coefficients at once.

- space: Fourier collocation on n x n points. In a direction with walls (boundary "box") cosines or sines take the place of
  the Fourier modes: whole waves between two walls of the same sort (held at a value: sines, held flux: cosines), quarter
  waves between two different ones. Values and fluxes other than zero are carried by a polynomial that is taken off first;
- time: every component's own linear part with constant coefficients is diagonal in mode space and goes through its
  exponential; the rest (reactions, products, terms that couple the components, the source) through the fourth-order
  exponential Runge-Kutta scheme of Cox and Matthews. A linear equation without source or coupling is stepped exactly.

``PlaneModel`` has the interface of ``lines.LineModel`` (states are flat vectors: component, then y, then x), so finding
coefficients, questioning the equation and the assimilation itself work on both without knowing which one they got.

Limits: walls with constant conditions, the same for every component, first order in time, derivatives up to the second, smooth solutions.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np
import scipy.fft as sfft
import sympy as sp
from sympy.codegen.rewriting import create_expand_pow_optimization

from .equations import repeats
from .problem import PDEProblem, T, X, Y, lambdify_field, parse_expr, wall_condition

SIZES = (16, 24, 32, 48, 64, 96)
BLOW_UP = 1e8
ACCEPT = 2e-3
DERIVATIVES = ("", "x", "y", "xx", "yy", "xy")
_products = create_expand_pow_optimization(4)  # u*u*u is many times faster than u**3


def symbol(component: str, axes: str = "") -> sp.Symbol:
    return sp.Symbol(f"{component}_{axes}_" if axes else f"{component}__", real=True)


@dataclass(frozen=True)
class PlaneReading:
    """``component_t = rhs`` for every component, in ``symbol(component, axes)``, x, y, t and the coefficients' names."""

    components: tuple[str, ...]
    rhs: tuple[sp.Expr, ...]
    names: tuple[str, ...]
    order: int = 1

    def plus(self, terms: dict[str, tuple[int, sp.Expr]]) -> PlaneReading:
        """With ``name * term`` added to the equation of component number ``terms[name][0]``."""
        rhs = list(self.rhs)
        for name, (which, term) in terms.items():
            rhs[which] = rhs[which] + sp.Symbol(name) * term
        return PlaneReading(self.components, tuple(rhs), self.names + tuple(terms), self.order)


def read_plane(text: str, names, components: tuple[str, ...] | None = None) -> PlaneReading:
    """One equation per component, ``;`` or a new line between them. ``f`` (the source) is allowed in a single equation."""
    parts = [p.strip() for p in re.split(r"[;\n]", text) if p.strip()]
    components = tuple(components or ("u",))
    if len(parts) != len(components):
        raise ValueError(f"有 {len(components)} 个未知量，却写了 {len(parts)} 个方程（用分号隔开）")
    names = tuple(names)
    clash = {f"{c}_{a}" if a else c for c in components for a in DERIVATIVES + ("t",)} & set(names)
    if clash:
        raise ValueError(f"系数不能叫 {'、'.join(sorted(clash))}")
    # names with an underscore are derivatives: give each a plain name the checked parser knows
    table, plain = {}, {}
    for i, c in enumerate(components):
        for axes in DERIVATIVES:
            key = f"q{i}{axes or 'o'}"
            plain[f"{c}_{axes}" if axes else c] = key
            table[key] = symbol(c, axes)
        plain[f"{c}_yx"] = plain[f"{c}_xy"]
    symbols = {n: sp.Symbol(n) for n in names}
    found: dict[str, sp.Expr] = {}
    for part in parts:
        left, eq, right = part.partition("=")
        lead = re.fullmatch(r"\s*([A-Za-z][A-Za-z0-9]*)_t\s*", left)
        if not eq or "=" in right or lead is None or lead.group(1) not in components:
            raise ValueError(f"请把方程写成 {components[0]}_t = … 的形式：{part!r}")
        if lead.group(1) in found:
            raise ValueError(f"{lead.group(1)}_t 写了两次")

        def swap(m):
            word = m.group(0)
            if word in plain:
                return plain[word]
            if "_" in word:
                raise ValueError(f"通用二维求解器不认识 {word}（支持一阶、二阶空间导数）")
            return word

        body = re.sub(r"[A-Za-z][A-Za-z0-9_]*", swap, right)
        if re.search(r"\bf\b", body) and "f" not in names:
            if len(components) > 1:
                raise ValueError("多个未知量的方程里不能写源项 f")
            body = re.sub(r"\bf\b", "0", body)  # the source field is added by the model
        found[lead.group(1)] = sp.expand(parse_expr(body, None, {**table, **symbols}))
    rhs = tuple(found[c] for c in components)
    used = {s.name for e in rhs for s in e.free_symbols}
    return PlaneReading(components, rhs, tuple(n for n in names if n in used))


def interpolation(size: int, at: np.ndarray) -> np.ndarray:
    """Matrix of the trigonometric interpolant through ``size`` equal points on [0, 1), evaluated ``at``."""
    k = np.fft.fftfreq(size, 1.0 / size)
    phase = np.exp(2j * math.pi * np.outer(at, k))
    if size % 2 == 0:
        phase[:, size // 2] = np.cos(math.pi * size * at)
    return np.real(phase @ np.fft.fft(np.eye(size), axis=0)) / size


def lifting(problem: PDEProblem) -> dict[str, sp.Expr]:
    """``g`` and its derivatives: a polynomial that meets every wall condition, so that the unknown minus ``g`` has zeros on
    the walls."""
    if problem.boundary != "box":
        return {}
    ends = {axis: [wall_condition(t, problem.coefficients) for t in pair] for axis, pair in problem.walls.items()}
    every = [c for pair in ends.values() for c in pair]
    held = [axis for axis, pair in ends.items() if any(kind == "value" for kind, _ in pair)]
    if len(held) == 2:
        values = {v for kind, v in every if kind == "value"}
        if len(values) > 1 or any(v for kind, v in every if kind == "flux"):
            raise ValueError("四条边里左右和上下都有固定值时，这些值要相同，绝热以外的热流也不支持（否则角上不连续）")
        g = sp.Float(values.pop())
    else:
        g = sp.Integer(0)
        for axis, (first, last) in ends.items():
            if held and axis not in held and (first[1] or last[1]):
                raise ValueError("一个方向是固定值时，另一个方向只支持绝热或周期")
            (a, b), z = problem.domain["xy".index(axis)], X if axis == "x" else Y
            s, length = z - a, b - a
            kinds, p, q = first[0] + last[0], first[1], last[1]
            g += {"valuevalue": p + (q - p) * s / length, "fluxflux": p * s + (q - p) * s**2 / (2 * length),
                  "valueflux": p + q * s, "fluxvalue": q + p * (s - length)}[kinds]
    return {"": g, **{a: sp.diff(g, *(X if c == "x" else Y for c in a)) for a in DERIVATIVES[1:]}}


class _Side:
    """One direction with walls: its modes, and what a derivative does to them. ``family`` of the unknown itself: ``s``ines or
    ``c``osines, ``h`` for quarter waves; each derivative swaps sines and cosines."""

    def __init__(self, conditions, length: float, n: int):
        self.family = {("value", "value"): "s", ("flux", "flux"): "c", ("value", "flux"): "sh", ("flux", "value"): "ch"}[
            tuple(wall_condition(c)[0] for c in conditions)]
        self.length, self.n = length, n

    def after(self, count: int) -> str:
        return self.family if count % 2 == 0 else ("c" if self.family[0] == "s" else "s") + self.family[1:]

    def waves(self, family: str) -> np.ndarray:
        """Half waves in the length, for every mode."""
        return np.arange(self.n) + {"s": 1.0, "c": 0.0, "sh": 0.5, "ch": 0.5}[family]

    def forward(self, values, axis: int, family: str | None = None):
        family = family or self.family
        return (sfft.dst if family[0] == "s" else sfft.dct)(values, type=4 if family[1:] else 2, axis=axis)

    def project(self, values, axis: int):
        """``forward`` for a right-hand side, which need not vanish where the unknown is held. Sampling the sines of a function
        with a jump at the wall is off by (k / n)^2 in every one of them; so a straight line through its wall values is taken
        off, and that line's own coefficients, known exactly, are put back."""
        if self.n < 4 or self.family == "c":
            return self.forward(values, axis)
        values = np.moveaxis(values, axis, -1)
        near = np.array([35.0, -35.0, 21.0, -5.0]) / 16  # the value at the wall from the four nearest points
        s, k = (np.arange(self.n) + 0.5) / self.n, math.pi * self.waves(self.family)
        first, last = values[..., :4] @ near, values[..., : -5 : -1] @ near
        flip = (-1.0) ** np.arange(self.n)
        lines = {"s": [(first, 1 - s, 2 / k), (last, s, 2 * flip / k)], "sh": [(first, np.ones(self.n), 2 / k)],
                 "ch": [(last, np.ones(self.n), 2 * flip / k)]}[self.family]
        rest, known = values, 0.0
        for wall, line, waves in lines:
            rest = rest - wall[..., None] * line
            known = known + wall[..., None] * self.n * waves
        return np.moveaxis(self.forward(rest, -1) + known, -1, axis)

    def back(self, state, axis: int, family: str):
        return (sfft.idst if family[0] == "s" else sfft.idct)(state, type=4 if family[1:] else 2, axis=axis)

    def derive(self, state, axis: int, family: str):
        """The modes of the derivative (of the other family)."""
        state = np.moveaxis(state, axis, -1)
        k = math.pi / self.length * self.waves(family)
        if family[1:]:
            out = (k if family[0] == "s" else -k) * state
        elif family == "s":  # sin k -> cos k; the last sine has a cosine that vanishes on the points
            out = np.concatenate([np.zeros_like(state[..., :1]), (k * state)[..., :-1]], axis=-1)
        else:
            out = np.concatenate([(-k * state)[..., 1:], np.zeros_like(state[..., :1])], axis=-1)
        return np.moveaxis(out, -1, axis)

    def interpolation(self, at: np.ndarray) -> np.ndarray:
        k = self.waves(self.family)
        shapes = (np.sin if self.family[0] == "s" else np.cos)(math.pi * np.outer(at, k)) / self.n
        if self.family == "s":
            shapes[:, -1] /= 2
        elif self.family == "c":
            shapes[:, 0] /= 2
        return shapes @ self.forward(np.eye(self.n), 0)


def sides(problem: PDEProblem, n: int) -> dict[str, _Side]:
    """The directions with walls."""
    if problem.boundary != "box":
        return {}
    return {axis: _Side(pair, problem.domain["xy".index(axis)][1] - problem.domain["xy".index(axis)][0], n)
            for axis, pair in problem.walls.items()}


def axis_points(problem: PDEProblem, axis: int, n: int) -> np.ndarray:
    """``n`` equal points: from the near end in a periodic direction, the middles of ``n`` cells between walls."""
    a, b = problem.domain[axis]
    walled = problem.boundary == "box" and "xy"[axis] in problem.walls
    return a + (b - a) * (np.arange(n) + (0.5 if walled else 0.0)) / n


class PlaneModel:
    """The equation on ``size x size`` points; see ``lines.LineModel`` for ``run``.

    With walls a state holds the unknown minus the polynomial of ``lifting``, and a last entry 1 that ``values`` multiplies
    that polynomial with: reading a state gives the unknown itself, and the difference of two states has zeros there."""

    periodic = True

    def __init__(self, problem: PDEProblem, reading: PlaneReading, size: int = 32):
        view = problem.for_solver()
        if view.dim != 2 or not view.time_dependent:
            raise ValueError("通用二维求解器只解二维时变方程")
        if view.boundary not in ("periodic", "box"):
            raise ValueError(f"通用二维求解器只支持周期边界和 box（固定值或给定热流的边），不支持 {view.boundary}")
        self.view, self.reading, self.names, self.size = view, reading, reading.names, int(size)
        (a, b), (c, d) = view.domain
        self.lengths = np.array([b - a, d - c])
        self.sides, self.lift = sides(view, self.size), lifting(view)
        self.gx, self.gy = axis_points(view, 0, self.size), axis_points(view, 1, self.size)
        self.X, self.Y = np.meshgrid(self.gx, self.gy)  # [y, x]
        self.fields = len(reading.components)
        self.lifted = bool(self.sides)
        self.x = np.empty(self.fields * size * size + self.lifted)  # only its size is asked for
        self.half = None if len(self.sides) == 2 else "y" if "x" in self.sides else "x"  # the direction of the real transform
        factors = {}
        for i, axis in enumerate("xy"):
            if axis in self.sides:
                k = math.pi / self.lengths[i] * self.sides[axis].waves(self.sides[axis].family)
                factors[axis], factors[2 * axis] = None, -(k**2) + 0j  # an odd derivative changes the family
                continue
            k = 2 * math.pi / self.lengths[i] * (np.fft.rfftfreq if self.half == axis else np.fft.fftfreq)(size, 1.0 / size)
            odd = k.copy()
            if size % 2 == 0:
                odd[-1 if self.half == axis else size // 2] = 0.0
            factors[axis], factors[2 * axis] = 1j * odd, -(k**2) + 0j
        one = np.ones((factors["yy"].size, factors["xx"].size))
        self.factors = {"": one + 0j, "xx": factors["xx"] * one, "yy": factors["yy"][:, None] * one}
        if factors["x"] is not None:
            self.factors["x"] = factors["x"] * one
        if factors["y"] is not None:
            self.factors["y"] = factors["y"][:, None] * one
        if not self.sides:
            self.factors["xy"] = (factors["x"] * factors["y"][:, None]) * one
        self._split()
        f = view.expr("source")
        alone = reading.rhs[0].xreplace({s: 0 for s in reading.rhs[0].free_symbols if s.name.endswith("_")})
        alone = alone.xreplace({sp.Symbol(n): sp.Float(view.coefficients.get(n, 0.0)) for n in reading.names})
        self.source = None if f is None or f == 0 or (alone != 0 and repeats(alone, view)) else view.fn("source")
        self.on_nodes = {a: np.asarray(lambdify_field(g)(self.X, self.Y), dtype=float) for a, g in self.lift.items() if g != 0}
        self._steps: tuple = (None, None)

    # --- between the points and the modes ---

    def modes(self, values, project: bool = False):
        """``values[..., y, x]`` of the unknown, or (``project``) of an equation's right-hand side -> modes."""
        if not self.sides:
            return sfft.rfft2(values, axes=(-2, -1))
        for axis, side in self.sides.items():
            values = (side.project if project else side.forward)(values, -1 if axis == "x" else -2)
        return values if self.half is None else sfft.rfft(values, axis=-1 if self.half == "x" else -2)

    def points(self, state, axes: str = ""):
        """The derivative ``axes`` of a state, on the points."""
        n = self.size
        if axes in self.factors:
            state = self.factors[axes] * state if axes else state
            if self.half is None:
                state = state.real
            odd = {}
        else:
            odd = {}
            for axis in axes:
                if axis in self.sides:
                    state = self.sides[axis].derive(state, -1 if axis == "x" else -2, self.sides[axis].family)
                    odd[axis] = 1
                else:
                    state = self.factors[axis] * state
        if not self.sides:
            return sfft.irfft2(state, s=(n, n), axes=(-2, -1))
        if self.half is not None:
            state = sfft.irfft(state, n=n, axis=-1 if self.half == "x" else -2)
        for axis, side in self.sides.items():
            state = side.back(state, -1 if axis == "x" else -2, side.after(odd.get(axis, 0)))
        return state

    def _split(self) -> None:
        reading = self.reading
        names = [sp.Symbol(n) for n in self.names]
        state = [symbol(c, a) for c in reading.components for a in DERIVATIVES]
        zero = {s: 0 for s in state}
        self.linear, rests, used = [], [], set()
        self.is_linear = True
        for c, rhs in zip(reading.components, reading.rhs):
            own, rest = {}, rhs
            for axes in DERIVATIVES:
                if axes not in self.factors or (not axes and self.lift.get("", 0) != 0):
                    continue
                s = symbol(c, axes)
                constant = sp.diff(rhs, s).xreplace(zero)
                if constant.free_symbols & {X, Y, T}:
                    constant = sp.Integer(0)
                if constant != 0:
                    own[axes] = sp.lambdify(names, constant, "numpy")
                    rest = rest - constant * s
            rest = sp.expand(rest)
            self.linear.append(own)
            rests.append(rest)
            used |= rest.free_symbols & set(state)
            if any(sp.diff(rest, s).free_symbols & set(state) for s in state):
                self.is_linear = False
        self.needed = [(i, a) for i, c in enumerate(reading.components) for a in DERIVATIVES if symbol(c, a) in used]
        args = [symbol(reading.components[i], a) for i, a in self.needed]
        self.rest = None if all(r == 0 for r in rests) else [
            None if r == 0 else sp.lambdify([*args, X, Y, T, *names], _products(r), ["scipy", "numpy"]) for r in rests]

    def run(self, starts: np.ndarray, theta: np.ndarray, levels: np.ndarray, ends=None, substeps: int = 1,
            watch: np.ndarray | None = None) -> np.ndarray:
        """``out[level, group, node or watched point, member]``."""
        theta = np.atleast_2d(np.asarray(theta, dtype=float))
        groups, n, q = theta.shape[0], self.size, self.fields
        starts = np.broadcast_to(starts, (groups,) + starts.shape[-2:])
        members = starts.shape[2]
        coef = [theta[:, j] for j in range(theta.shape[1])]
        wide = [c[:, None, None, None] for c in coef]  # [group, member, y, x]
        steps = (levels.size - 1) * substeps
        dt = float(levels[-1] - levels[0]) / steps
        curved = [a for a in ("xx", "yy") if a in self.on_nodes and any(a in own for own in self.linear)]
        forced = self.rest is not None or self.source is not None or bool(curved)
        key = (theta.tobytes(), forced, float(f"{dt:.10e}"))
        if self._steps[0] != key:
            L = np.zeros((groups, q) + self.factors[""].shape, dtype=complex)
            for i, own in enumerate(self.linear):
                for axes, value in own.items():
                    L[:, i] += np.broadcast_to(np.asarray(value(*coef), dtype=float), (groups,))[:, None, None] \
                        * self.factors[axes]
            parts = _etd(L[:, :, None], dt, forced)
            self._steps = key, tuple(p.real for p in parts) if self.half is None else parts
        parts = self._steps[1]
        steady = None
        if self.source is not None and T not in self.view.expr("source").free_symbols:
            steady = self.modes(np.asarray(self.source(self.X, self.Y, 0.0), dtype=float), True)

        bent = None
        if curved:  # the linear part acts on the unknown without its polynomial: here is what it does to that
            bent = np.zeros((groups, q, 1) + self.factors[""].shape, dtype=float if self.half is None else complex)
            for i, own in enumerate(self.linear):
                for a in curved:
                    if a in own:
                        scale = np.broadcast_to(np.asarray(own[a](*coef), dtype=float), (groups,))
                        bent[:, i] += scale[:, None, None, None] * self.modes(self.on_nodes[a], True)

        def push(state, t):
            out = np.zeros_like(state)
            if self.source is not None:
                out[:, 0] += steady if steady is not None else self.modes(
                    np.asarray(self.source(self.X, self.Y, t), dtype=float), True)
            if bent is not None:
                out += bent
            if self.rest is not None:
                values = [self.points(state[:, i], a) + self.on_nodes.get(a, 0.0) for i, a in self.needed]
                for i, term in enumerate(self.rest):
                    if term is not None:
                        got = np.broadcast_to(term(*values, self.X, self.Y, t, *wide), (groups, members, n, n))
                        out[:, i] += self.modes(np.asarray(got), True)
            return out

        fields = starts[:, :-1] if self.lifted else starts
        u0 = np.moveaxis(fields, 2, 1).reshape(groups, members, q, n, n).swapaxes(1, 2)  # [group, field, member, y, x]
        state = self.modes(u0)

        def seen(state):
            u = self.points(state).swapaxes(1, 2).reshape(groups, members, -1)
            if self.lifted:
                u = np.concatenate([u, np.moveaxis(starts[:, -1:], 2, 1)], axis=2)
            return np.moveaxis(u if watch is None else u @ watch.T, 1, 2)

        first = np.asarray(starts, dtype=float)
        first = first if watch is None else watch @ first
        out = np.full((levels.size,) + first.shape, np.nan)
        out[0] = first
        with np.errstate(all="ignore"):
            for k in range(steps):
                t = levels[0] + k * dt
                if forced:
                    E, E2, Q, f1, f2, f3 = parts
                    N0 = push(state, t)
                    half = E2 * state
                    s1 = half + Q * N0
                    N1 = push(s1, t + dt / 2)
                    s2 = half + Q * N1
                    N2 = push(s2, t + dt / 2)
                    s3 = E2 * s1 + Q * (2 * N2 - N0)
                    N3 = push(s3, t + dt)
                    state = E * state + f1 * N0 + 2 * f2 * (N1 + N2) + f3 * N3
                else:
                    state = parts[0] * state
                if (k + 1) % substeps == 0:
                    now = seen(state)
                    good = np.all(np.isfinite(now) & (np.abs(now) < BLOW_UP), axis=1, keepdims=True)
                    now = np.where(good, now, np.nan)
                    out[(k + 1) // substeps] = now
        return out

    def initial(self) -> np.ndarray:
        """The background's initial data as one vector."""
        g = self.on_nodes.get("", 0.0)
        parts = [(np.asarray(fn(self.X, self.Y, 0.0), dtype=float) - g).ravel() for fn in self.view.initial_fields()]
        return np.concatenate(parts + [np.ones(1)] * self.lifted)

    def unknowns(self, state: np.ndarray) -> np.ndarray:
        """``[component, point]`` of one state."""
        if not self.lifted:
            return state.reshape(self.fields, -1)
        return state[:-1].reshape(self.fields, -1) + state[-1] * np.ravel(self.on_nodes.get("", 0.0))

    def theta(self) -> np.ndarray:
        return np.array([self.view.coefficients.get(name, 0.0) for name in self.names])

    def values(self, at: np.ndarray, field: int = 0) -> np.ndarray:
        """Matrix that reads component number ``field`` of a state vector at the points ``at[point, (x, y)]``."""
        at = np.atleast_2d(at)
        px, py = (self.sides[name].interpolation(s) if name in self.sides else interpolation(self.size, s) for name, s in
                  zip("xy", ((at[:, i] - self.view.domain[i][0]) / self.lengths[i] for i in (0, 1))))
        out = np.zeros((len(at), self.x.size))
        block = self.size**2
        out[:, field * block:(field + 1) * block] = (py[:, :, None] * px[:, None, :]).reshape(len(at), -1)
        if "" in self.on_nodes:
            out[:, -1] = lambdify_field(self.lift[""])(at[:, 0], at[:, 1])
        return out


def _etd(L: np.ndarray, h: float, forced: bool):
    """The factors of ETDRK4 for a diagonal ``L``: phi functions by a contour mean (Kassam and Trefethen), which has no
    cancellation at small ``h L``."""
    E = np.exp(h * L)
    if not forced:
        return (E,)
    r = np.exp(2j * math.pi * (np.arange(32) + 0.5) / 32)
    z = (h * L)[..., None] + r
    Q = h * np.mean((np.exp(z / 2) - 1) / z, axis=-1)
    f1 = h * np.mean((-4 - z + np.exp(z) * (4 - 3 * z + z**2)) / z**3, axis=-1)
    f2 = h * np.mean((2 + z + np.exp(z) * (-2 + z)) / z**3, axis=-1)
    f3 = h * np.mean((-4 - 3 * z - z**2 + np.exp(z) * (4 - z)) / z**3, axis=-1)
    return E, np.exp(h * L / 2), Q, f1, f2, f3


def converged_plane(problem: PDEProblem, reading: PlaneReading, levels: np.ndarray, tol: float, start=None,
                    sizes=SIZES, max_substeps: int = 64) -> tuple[PlaneModel, int, float]:
    """``(model, substeps, change)`` of the smallest grid and largest step whose run moves by at most ``tol`` when either is
    refined; see ``lines.converged``."""
    (a, b), (c, d) = problem.domain
    s = (np.arange(20) + 0.37) / 20
    probe = np.stack([g.ravel() for g in np.meshgrid(a + (b - a) * s, c + (d - c) * s)], axis=1)

    def run(size, substeps):
        model = PlaneModel(problem, reading, size)
        u0 = model.initial() if start is None else start(model)
        watch = np.concatenate([model.values(probe, i) for i in range(model.fields)])
        out = model.run(u0[None, :, None], model.theta()[None], levels, None, substeps, watch=watch)[:, 0, :, 0]
        # between walls the start may jump at a wall held at another value: that is not the solver's doing, and it is gone
        # as soon as there is diffusion
        return model, out[int(model.lifted):].reshape(levels.size - model.lifted, model.fields, -1)

    def moved(coarse, fine):
        size, gap = np.sqrt(np.sum(fine**2, axis=(0, 2))), np.sqrt(np.sum((coarse - fine) ** 2, axis=(0, 2)))
        if not np.all(np.isfinite(gap)):
            return math.inf
        return float(np.max(gap / np.maximum(size, 1e-300)))

    substeps, k, last, best = 1, 0, math.inf, math.inf
    model, now = run(sizes[0], substeps)
    while True:
        _, short = run(sizes[k], 2 * substeps)
        in_time = moved(now, short)
        if in_time > tol / 2 and 2 * substeps <= max_substeps:
            substeps, now = 2 * substeps, short
            continue
        if k + 1 == len(sizes):
            break
        if in_time > tol / 2:  # no step helps on this grid: it was the grid, so the small steps are not carried along
            substeps = 1
        finer, following = run(sizes[k + 1], substeps)
        last = math.hypot(in_time, moved(now, following))
        best = min(best, last)
        if last <= tol:
            return model, substeps, last
        k, model, now = k + 1, finer, following
    if last <= ACCEPT:
        return model, substeps, last
    raise ValueError(f"通用二维求解器在 {sizes[-1]}×{sizes[-1]} 个点上还没收敛（最小变化 {best:.2g}）：解里可能有很薄的层或激波")
