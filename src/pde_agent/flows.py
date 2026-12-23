"""Incompressible flow between two walls, with any transported fields, read from the equations' text (v4.0.0).

    b_t + u*b_x + v*b_y = K*(b_xx + b_yy);
    u_t + u*u_x + v*u_y = -p_x + N*(u_xx + u_yy);
    v_t + u*v_x + v*v_y = -p_y + N*(v_xx + v_yy) + b;
    u_x + v_y = 0

The components are the velocity ``u``, ``v``, optionally the pressure ``p``, and any number of other fields (temperature,
salinity, dye). Terms may stand on either side of the equals sign. Nothing here knows convection: buoyancy, heating,
reactions or a body force are whatever the text says.

The box is periodic in x with a wall at the bottom and at the top (``boundary`` "channel"): no slip for the velocity, and for
every other field a fixed value or a fixed normal derivative on each wall (``walls``). The pressure is taken out by the curl:
the model steps the vorticity ``w = v_x - u_y`` and gets the velocity from the stream function, so it is free of divergence.

Space and time as in ``boussinesq``, whose operators are used: Fourier in x, second-order differences on nodes clustered at
the walls, Crank-Nicolson for diffusion, second-order Adams-Bashforth for everything else, an implicit wall vorticity.

Limits: one viscosity and one diffusivity per field (the same in both directions), no net flow through the box, walls that do
not move. States carry leading batch axes (an ensemble).
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field

import numpy as np
import sympy as sp

from .boussinesq import Channel
from .planes import DERIVATIVES, _products, symbol
from .problem import PDEProblem, T, X, Y, parse_expr, wall_condition

FLOW = ("u", "v")


@dataclass(frozen=True)
class FlowReading:
    """``field_t = diffusivity * lap field + rest`` and the same for the momentum without its pressure."""

    fields: tuple[str, ...]  # the transported fields, without u, v, p
    diffusivity: dict  # field, or "momentum" -> expression in the coefficients
    rest: dict  # field, "u", "v" -> expression in symbol(component, axes), x, y, t and the coefficients
    advected: bool  # the momentum carries -(u . grad) u (stepped as -(u . grad) w, not through the curl)
    names: tuple[str, ...]


def is_flow(problem: PDEProblem) -> bool:
    """Does the text describe an incompressible flow (momentum for u and v and a divergence condition)?"""
    parts = [p for p in re.split(r"[;\n]", problem.equation or "") if p.strip()]
    return (problem.dim == 2 and problem.time_dependent and set(FLOW) <= set(problem.components or ())
            and any(re.search(r"\bu_x\b", p) and re.search(r"\bv_y\b", p) and "_t" not in p for p in parts))


def read_flow(text: str, names, components) -> FlowReading:
    names, components = tuple(names), tuple(components or ())
    if not set(FLOW) <= set(components):
        raise ValueError("流动方程的未知量要有 u 和 v")
    clash = {f"{c}_{a}" if a else c for c in components for a in DERIVATIVES + ("t",)} & set(names)
    if clash:
        raise ValueError(f"系数不能叫 {'、'.join(sorted(clash))}")
    table, plain = {}, {}
    for i, c in enumerate(components):
        for axes in DERIVATIVES + ("t",):
            key = f"q{i}{axes or 'o'}"
            plain[f"{c}_{axes}" if axes else c] = key
            table[key] = symbol(c, axes)
        plain[f"{c}_yx"] = plain[f"{c}_xy"]
    symbols = {n: sp.Symbol(n) for n in names}

    def swap(m):
        word = m.group(0)
        if word in plain:
            return plain[word]
        if "_" in word:
            raise ValueError(f"通用流动求解器不认识 {word}（支持一阶、二阶空间导数）")
        return word

    evolve, closed = {}, False
    for part in (p.strip() for p in re.split(r"[;\n]", text)):
        if not part:
            continue
        left, eq, right = part.partition("=")
        if not eq or "=" in right:
            raise ValueError(f"方程要有且只有一个等号：{part!r}")
        expr = sp.expand(parse_expr(re.sub(r"[A-Za-z][A-Za-z0-9_]*", swap, f"({left}) - ({right})"), None,
                                    {**table, **symbols}))
        rates = [c for c in components if expr.has(symbol(c, "t"))]
        if not rates:
            ratio = sp.simplify(expr / (symbol("u", "x") + symbol("v", "y")))
            if ratio.free_symbols or closed:
                raise ValueError(f"没有时间导数的方程只能是不可压条件 u_x + v_y = 0：{part!r}")
            closed = True
            continue
        c = rates[0]
        lead = sp.diff(expr, symbol(c, "t"))
        if len(rates) > 1 or lead.free_symbols - set(symbols.values()) or c in evolve or c == "p":
            raise ValueError(f"每个方程只能有一个时间导数，系数要是常数：{part!r}")
        evolve[c] = sp.expand(symbol(c, "t") - expr / lead)
    if not closed:
        raise ValueError("缺少不可压条件 u_x + v_y = 0")
    missing = [c for c in components if c not in evolve and c != "p"]
    if missing:
        raise ValueError(f"没有写 {'、'.join(missing)} 的方程")

    fields = tuple(c for c in components if c not in (*FLOW, "p"))
    states = {symbol(c, a) for c in components for a in DERIVATIVES}
    zero = dict.fromkeys(states, 0)
    diffusivity, rest = {}, {}
    pull = []
    for c, rhs in evolve.items():
        if "p" in components:
            axes = {"u": "x", "v": "y"}.get(c)
            push = sp.diff(rhs, symbol("p", axes)) if axes else sp.Integer(0)
            rhs = sp.expand(rhs - push * symbol("p", axes)) if axes else rhs
            if rhs.free_symbols & {symbol("p", a) for a in DERIVATIVES} or push.free_symbols - set(symbols.values()):
                raise ValueError("压力只能以 -p_x、-p_y（可以乘常数）出现在 u、v 的方程里")
            if axes:
                pull.append(push)
        along, across = (sp.diff(rhs, symbol(c, a)).xreplace(zero) for a in ("xx", "yy"))
        if sp.simplify(along - across) != 0 or along.free_symbols - set(symbols.values()):
            raise ValueError(f"{c} 的扩散在两个方向上要相同，并且是常数")
        diffusivity[c] = along
        rhs = sp.expand(rhs - along * (symbol(c, "xx") + symbol(c, "yy")))
        if rhs.free_symbols & {symbol(q, a) for q in components for a in ("xx", "yy", "xy")}:
            raise ValueError(f"{c} 的方程里，二阶导数只能是它自己的扩散项")
        rest[c] = rhs
    if pull and (sp.simplify(pull[0] - pull[1]) != 0 or pull[0] == 0):
        raise ValueError("u 和 v 的方程里压力梯度的系数要相同")
    if sp.simplify(diffusivity["u"] - diffusivity["v"]) != 0:
        raise ValueError("u 和 v 的黏性要相同")
    diffusivity = {**{c: diffusivity[c] for c in fields}, "momentum": diffusivity["u"]}
    u, v = symbol("u"), symbol("v")
    carried = {c: -(u * symbol(c, "x") + v * symbol(c, "y")) for c in FLOW}
    without = {c: sp.expand(rest[c] - carried[c]) for c in FLOW}
    speeds = {symbol(c, a) for c in FLOW for a in ("x", "y")}
    advected = not any(e.free_symbols & speeds for e in without.values())
    if advected:
        rest.update(without)
    used = {s.name for e in (*rest.values(), *diffusivity.values()) for s in e.free_symbols}
    return FlowReading(fields, diffusivity, rest, advected, tuple(n for n in names if n in used))


@dataclass
class FlowState:
    """x-spectral fields ``c[name][..., k, y]`` and vorticity ``w``, plus the last explicit terms (for AB2)."""

    c: dict
    w: np.ndarray
    t: float = 0.0
    last: tuple | None = field(default=None, repr=False)

    def copy(self) -> FlowState:
        return FlowState({k: a.copy() for k, a in self.c.items()}, self.w.copy(), float(self.t), self.last)

    def member(self, k: int) -> FlowState:
        return FlowState({n: a[k] for n, a in self.c.items()}, self.w[k], self.t)


class FlowModel(Channel):
    """The equations on ``nx`` x ``ny`` nodes. ``thicker`` multiplies every diffusivity (a biased model on purpose)."""

    def __init__(self, problem: PDEProblem, reading: FlowReading | None = None, nx: int = 64, ny: int | None = None,
                 coefficients: dict | None = None, thicker: float = 1.0):
        view = problem.for_solver()
        if view.boundary != "channel":
            raise ValueError("通用流动求解器需要 boundary = \"channel\"：x 方向周期，上下是固壁")
        self.view = view
        self.values_of = {**view.coefficients, **(coefficients or {})}
        self.reading = reading or read_flow(view.equation, view.coefficients, view.components)
        (a, b), (c, d) = view.domain
        self.origin = (a, c)
        numbers = {sp.Symbol(n): float(self.values_of[n]) for n in self.reading.names}
        self.thicker = float(thicker)
        self.diff = {k: float(sp.N(e.xreplace(numbers))) * self.thicker for k, e in self.reading.diffusivity.items()}
        if any(not (math.isfinite(k) and k > 0) for k in self.diff.values()):
            raise ValueError("黏性和扩散系数都要是正数")
        super().__init__(nx, ny or nx // 2 + 1, 1.0, 1.0, b - a, d - c)
        self.nu = self.diff["momentum"]
        self.walls = {}
        given = view.walls or {}
        for name in self.reading.fields:
            pair = given.get(name)
            if pair is None:
                raise ValueError(f"没有说明 {name} 在上下壁面的条件（walls）")
            self.walls[name] = tuple(wall_condition(text, self.values_of) for text in pair)
        self._compile(numbers)

    def _compile(self, numbers: dict) -> None:
        r = self.reading
        wanted = [*r.fields, *FLOW]
        state = {symbol(c, a): (c, a) for c in wanted for a in ("", "x", "y")}
        exprs = {c: r.rest[c].xreplace(numbers) for c in wanted}
        self.needed = sorted({state[s] for e in exprs.values() for s in e.free_symbols if s in state})
        args = [symbol(*k) for k in self.needed]
        self.terms = {c: None if e == 0 else sp.lambdify([*args, X, Y, T], _products(e), ["scipy", "numpy"])
                      for c, e in exprs.items()}
        self.GX, self.GY = np.meshgrid(self.x + self.origin[0], self.y + self.origin[1], indexing="ij")

    # --- states --------------------------------------------------------------------------------------------

    def from_physical(self, c: dict, w: np.ndarray, t: float = 0.0) -> FlowState:
        mask = self.dealias[:, None]
        return FlowState({k: self.spectral(np.asarray(a, dtype=float)) * mask for k, a in c.items()},
                         self.spectral(np.asarray(w, dtype=float)) * mask, t)

    def background(self) -> tuple[dict, np.ndarray]:
        """The problem's initial data on the nodes: the fields and the vorticity."""
        parts = dict(zip(self.view.components, self.view.initial_fields()))
        on = {k: fn(self.GX, self.GY, 0.0) for k, fn in parts.items() if k != "p"}
        w = self.dx(self.spectral(on["v"])) - self.dy_wall(on["u"])
        return {k: on[k] for k in self.reading.fields}, w

    def on_nodes(self, s: FlowState) -> dict:
        """Every component in physical space, ``[..., x, y]``, and the vorticity ``w``."""
        u, v = self.velocity(s.w)
        return {**{k: self.physical(a) for k, a in s.c.items()}, "u": u, "v": v, "w": self.physical(s.w)}

    # --- stepping ------------------------------------------------------------------------------------------

    def _explicit(self, s: FlowState) -> tuple[dict, np.ndarray, float, float]:
        P = self.streamfunction(s.w)
        u = self.dy_wall(self.physical(P))
        u[..., 0] = u[..., -1] = 0.0
        v = -self.dx(P)
        have = {("u", ""): u, ("v", ""): v}
        for name, axes in self.needed:
            if (name, axes) in have:
                continue
            if name in FLOW:
                F = self.spectral(have[name, ""])
                have[name, axes] = self.dx(F) if axes == "x" else self.dy_wall(have[name, ""])
            else:
                f = self.physical(s.c[name]) if axes != "x" else None
                have[name, axes] = self.dx(s.c[name]) if axes == "x" else self.dy_wall(f) if axes == "y" else f
        args = [have[k] for k in self.needed]
        mask = self.dealias[:, None]

        def term(name):
            fn = self.terms[name]
            if fn is None:
                return None
            return np.broadcast_to(np.asarray(fn(*args, self.GX, self.GY, s.t), dtype=float), u.shape)

        out = {}
        for name in self.reading.fields:
            got = term(name)
            N = np.zeros_like(s.w) if got is None else self.spectral(got) * mask
            N[..., 0] = N[..., -1] = 0
            out[name] = N
        fu, fv = term("u"), term("v")
        N = np.zeros_like(s.w)
        if fv is not None:
            N = N + 1j * self.k[:, None] * self.spectral(fv)
        turn = np.zeros_like(u) if fu is None else -self.dy_wall(fu)
        if self.reading.advected:
            turn = turn - u * self.dx(s.w) - v * self.dy(self.physical(s.w))
        N = (N + self.spectral(turn)) * mask
        N[..., 0] = N[..., -1] = 0
        return out, N, float(max(np.max(np.abs(u)), 1e-9)), float(max(np.max(np.abs(v)), 1e-9))

    def _bounded(self, name: str, rhs: np.ndarray, dt: float) -> np.ndarray:
        """The implicit diffusion step of a field with its conditions on the two walls."""
        kappa, key = self.diff[name], round(dt, 14)
        factors = self._factor((name, key), 1.0 + dt / 2 * kappa * self.k**2, dt / 2 * kappa)
        lo = np.zeros(rhs.shape[:-1], dtype=complex)
        hi = lo.copy()
        (kind0, v0), (kind1, v1) = self.walls[name]
        if kind0 == "value":
            lo[..., 0] = v0
        if kind1 == "value":
            hi[..., 0] = v1
        c = self._solve(factors, rhs, lo, hi)
        if kind0 == kind1 == "value":
            return c
        # a wall value that gives the wanted slope: superpose the responses to unit wall values
        cache = ("flux", name, key)
        if cache not in self._factors:
            one, nil = np.ones(self.nk, dtype=complex), np.zeros(self.nk, dtype=complex)
            empty = np.zeros((self.nk, self.ny), dtype=complex)
            a = self._solve(factors, empty, one if kind0 == "flux" else nil, nil)
            b = self._solve(factors, empty, nil, one if kind1 == "flux" else nil)
            da, db = self.dy_wall(a), self.dy_wall(b)
            m = np.zeros((self.nk, 2, 2), dtype=complex)
            m[:, 0] = np.stack([da[:, 0], db[:, 0]], 1) if kind0 == "flux" else [1, 0]
            m[:, 1] = np.stack([da[:, -1], db[:, -1]], 1) if kind1 == "flux" else [0, 1]
            self._factors[cache] = (a, b, np.linalg.inv(m))
        a, b, inv = self._factors[cache]
        slope = self.dy_wall(c)
        r0 = -slope[..., 0] if kind0 == "flux" else np.zeros_like(lo)
        r1 = -slope[..., -1] if kind1 == "flux" else np.zeros_like(lo)
        if kind0 == "flux":
            r0[..., 0] += v0
        if kind1 == "flux":
            r1[..., 0] += v1
        g0, g1 = inv[:, 0, 0] * r0 + inv[:, 0, 1] * r1, inv[:, 1, 0] * r0 + inv[:, 1, 1] * r1
        return c + g0[..., None] * a + g1[..., None] * b

    def advance(self, s: FlowState, dt: float) -> FlowState:
        NC, NW, _, _ = self._explicit(s)
        if s.last is not None and s.last[2] > 0.0 and dt / s.last[2] <= 2.0:
            r = dt / s.last[2]
            AC = {k: (1 + r / 2) * NC[k] - r / 2 * s.last[0][k] for k in NC}
            AW = (1 + r / 2) * NW - r / 2 * s.last[1]
        else:
            AC, AW = NC, NW
        mask = self.dealias[:, None]
        new = {k: self._bounded(k, s.c[k] + dt / 2 * self.diff[k] * self._lap(s.c[k]) + dt * AC[k], dt) * mask
               for k in NC}
        fw, wa, wb, inv = self._wall_basis(dt)
        rhs = s.w + dt / 2 * self.nu * self._lap(s.w) + dt * AW
        zero = np.zeros(s.w.shape[:-1], dtype=complex)
        wp = self._solve(fw, rhs, zero, zero)
        pp = self.streamfunction(wp)
        h0, h1 = self.h_wall
        r0, r1 = -2 / h0**2 * pp[..., 1], -2 / h1**2 * pp[..., -2]
        w0, w1 = inv[:, 0, 0] * r0 + inv[:, 0, 1] * r1, inv[:, 1, 0] * r0 + inv[:, 1, 1] * r1
        return FlowState(new, (wp + w0[..., None] * wa + w1[..., None] * wb) * mask, s.t + dt, (NC, NW, dt))

    def step_limit(self, s: FlowState, cfl: float) -> float:
        _, _, umax, vmax = self._explicit(s)
        return cfl / (umax / (self.Lx / self.nx) + vmax / float(np.min(self.h)))

    def march(self, state: FlowState, times, cfl: float = 0.35, dt_max: float | None = None, check: int = 8,
              deadline: float | None = None) -> list[FlowState]:
        """Advance to every one of ``times``; the step comes from a ladder of values so that the factors are reused.
        FloatingPointError when the run blows up (its step collapses or a value is not finite)."""
        times = np.atleast_1d(np.asarray(times, dtype=float))
        top = float(dt_max or 0.02 * self.Ly / max(self.speed_scale(), 1e-12))
        out, s, count, dt = [], state.copy(), 0, None
        for target in times:
            while target - s.t > 1e-12 * max(1.0, abs(target)):
                if deadline is not None and count % check == 0 and time.perf_counter() > deadline:
                    raise TimeoutError("the flow run passed its time budget")
                if dt is None or count % check == 0:
                    limit, natural = self.step_limit(s, cfl), top
                    if dt_max is None and (now := self._pushed(s)) > 2 * self.speed_scale():
                        natural = 0.02 * self.Ly / now  # driven from inside: far faster than the initial data tell
                    if not limit >= natural * 2.0**-9:  # also catches NaN
                        raise FloatingPointError("the flow run is blowing up (its time step collapsed)")
                    dt = top / 2 ** (max(0, math.ceil(4 * math.log2(top / min(natural, limit)) - 1e-9)) / 4)
                step = min(dt, target - s.t)
                if target - s.t - step < 0.05 * dt:
                    step = target - s.t
                s = self.advance(s, step)
                count += 1
            if not (np.all(np.isfinite(s.w)) and all(np.all(np.isfinite(a)) for a in s.c.values())):
                raise FloatingPointError("the flow run blew up")
            s.t = float(target)
            out.append(s.copy())
        return out

    def _push(self, fields: dict) -> float:
        """The speed that the force of these fields (their spread across the box) gives a parcel over the height."""
        zero, size = np.zeros_like(self.GX), 0.0
        args = [fields[k] if k in fields and a == "" else zero for k, a in self.needed]
        for fn in (self.terms["v"], self.terms["u"]):
            if fn is not None:
                f = np.asarray(fn(*args, self.GX, self.GY, 0.0), dtype=float)
                size = max(size, float(np.ptp(f)) or float(np.max(np.abs(f))))
        return math.sqrt(size * self.Ly)

    def _pushed(self, s: FlowState) -> float:
        return self._push({k: self.physical(a) for k, a in s.c.items()})

    def speed_scale(self) -> float:
        """A velocity of the problem's own: the momentum's push on the initial fields' range, over the height."""
        if not hasattr(self, "_speed"):
            c, w = self.background()
            own = np.max(np.abs(np.stack(self.velocity(self.spectral(w)))))
            self._speed = max(self._push(c), float(own), self.nu / self.Ly)
        return self._speed


__all__ = ["FlowModel", "FlowReading", "FlowState", "is_flow", "read_flow"]
