"""A solver for smooth 2-D time-dependent equations and small systems written as text, on a periodic box (v3.13.0).

The 2-D counterpart of ``lines``: it reads ``u_t = D*(u_xx + u_yy) + r*u*(1 - u) + f`` or, for a problem with
``components``, one equation per component separated by semicolons (Gray-Scott: ``u_t = ...; v_t = ...``), and runs it for
many initial states and many values of the coefficients at once.

- space: Fourier collocation on n x n points;
- time: every component's own linear part with constant coefficients is diagonal in Fourier space and goes through its
  exponential; the rest (reactions, products, terms that couple the components, the source) through the fourth-order
  exponential Runge-Kutta scheme of Cox and Matthews. A linear equation without source or coupling is stepped exactly.

``PlaneModel`` has the interface of ``lines.LineModel`` (states are flat vectors: component, then y, then x), so finding
coefficients, questioning the equation and the assimilation itself work on both without knowing which one they got.

Limits: periodic boxes, first order in time, derivatives up to the second, smooth solutions.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np
import scipy.fft as sfft
import sympy as sp
from sympy.codegen.rewriting import create_expand_pow_optimization

from .problem import PDEProblem, T, X, Y, parse_expr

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


class PlaneModel:
    """The equation on ``size x size`` points; see ``lines.LineModel`` for ``run``."""

    periodic = True

    def __init__(self, problem: PDEProblem, reading: PlaneReading, size: int = 32):
        view = problem.for_solver()
        if view.dim != 2 or not view.time_dependent:
            raise ValueError("通用二维求解器只解二维时变方程")
        if view.boundary != "periodic":
            raise ValueError(f"通用二维求解器目前只支持周期边界，不支持 {view.boundary}")
        self.view, self.reading, self.names, self.size = view, reading, reading.names, int(size)
        (a, b), (c, d) = view.domain
        self.lengths = np.array([b - a, d - c])
        self.gx, self.gy = a + (b - a) * np.arange(size) / size, c + (d - c) * np.arange(size) / size
        self.X, self.Y = np.meshgrid(self.gx, self.gy)  # [y, x]
        self.fields = len(reading.components)
        self.x = np.empty(self.fields * size * size)  # only its size is asked for
        k = 2 * math.pi * np.fft.fftfreq(size, 1.0 / size)
        kx, ky = 2 * math.pi * np.fft.rfftfreq(size, 1.0 / size) / (b - a), k / (d - c)
        odd_x, odd_y = kx.copy(), ky.copy()
        if size % 2 == 0:
            odd_x[-1] = odd_y[size // 2] = 0.0
        one = np.ones((size, kx.size))
        self.factors = {"": one + 0j, "x": 1j * odd_x * one, "y": 1j * odd_y[:, None] * one, "xx": -(kx**2) * one + 0j,
                        "yy": -(ky**2)[:, None] * one + 0j, "xy": -odd_x * odd_y[:, None] * one + 0j}
        self._split()
        f = view.expr("source")
        self.source = None if f is None or f == 0 else view.fn("source")
        self._steps: tuple = (None, None)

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
        forced = self.rest is not None or self.source is not None
        key = (theta.tobytes(), forced, float(f"{dt:.10e}"))
        if self._steps[0] != key:
            L = np.zeros((groups, q, n, n // 2 + 1), dtype=complex)
            for i, own in enumerate(self.linear):
                for axes, value in own.items():
                    L[:, i] += np.broadcast_to(np.asarray(value(*coef), dtype=float), (groups,))[:, None, None] \
                        * self.factors[axes]
            self._steps = key, _etd(L[:, :, None], dt, forced)
        parts = self._steps[1]
        axes = (-2, -1)
        steady = None
        if self.source is not None and T not in self.view.expr("source").free_symbols:
            steady = sfft.rfft2(np.asarray(self.source(self.X, self.Y, 0.0), dtype=float))

        def push(state, t):
            out = np.zeros_like(state)
            if self.source is not None:
                out[:, 0] += steady if steady is not None else sfft.rfft2(
                    np.asarray(self.source(self.X, self.Y, t), dtype=float))
            if self.rest is not None:
                values = [sfft.irfft2(self.factors[a] * state[:, i] if a else state[:, i], s=(n, n), axes=axes)
                          for i, a in self.needed]
                for i, term in enumerate(self.rest):
                    if term is not None:
                        got = np.broadcast_to(term(*values, self.X, self.Y, t, *wide), (groups, members, n, n))
                        out[:, i] += sfft.rfft2(got, axes=axes)
            return out

        u0 = np.moveaxis(starts, 2, 1).reshape(groups, members, q, n, n).swapaxes(1, 2)  # [group, field, member, y, x]
        state = sfft.rfft2(u0, axes=axes)

        def seen(state):
            u = sfft.irfft2(state, s=(n, n), axes=axes).swapaxes(1, 2).reshape(groups, members, -1)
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
        return np.concatenate([np.asarray(fn(self.X, self.Y, 0.0), dtype=float).ravel()
                               for fn in self.view.initial_fields()])

    def theta(self) -> np.ndarray:
        return np.array([self.view.coefficients.get(name, 0.0) for name in self.names])

    def values(self, at: np.ndarray, field: int = 0) -> np.ndarray:
        """Matrix that reads component number ``field`` of a state vector at the points ``at[point, (x, y)]``."""
        at = np.atleast_2d(at)
        (a, b), (c, d) = self.view.domain
        px, py = interpolation(self.size, (at[:, 0] - a) / (b - a)), interpolation(self.size, (at[:, 1] - c) / (d - c))
        out = np.zeros((len(at), self.x.size))
        block = self.size**2
        out[:, field * block:(field + 1) * block] = (py[:, :, None] * px[:, None, :]).reshape(len(at), -1)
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
        return model, out.reshape(levels.size, model.fields, -1)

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
