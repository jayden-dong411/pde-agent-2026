"""Is the stated equation the right one? A question to the readings (v3.12.0).

A wrong equation can still fit: the initial correction bends until the sensors are matched, and between them the answer
is wrong. ``generic_verdict`` cannot see that, since every member of its ensemble runs the same wrong equation. Here
the stated equation is one of many: a library of terms it might lack (transport, diffusion, reactions, damping, a
constant source), its own coefficients being off, its boundary data being off. For each of these the readings are asked
twice:

1. **is it there?** The likelihood of ``parameters`` with the term's amplitude free against amplitude 0 (the initial
   data and the size of their correction refitted both times). ``gain`` is the drop of -2 log L; for a right equation it
   exceeds ``ALARM`` in about one case in a hundred, all terms taken together. A chi-square test of the readings under
   the stated equation catches what the library has no name for;
2. **would we know?** If the readings leave room for an amplitude that would change the field by more than the tolerance
   allows, the equation is not confirmed: nothing contradicts it, but nothing would (``blind``).

The answer names the terms that make the readings most likely, with their amplitude, best first (``rank``).
``compare_equations`` does the same for whole equations the user has in mind.

It does not say that the equation is right: only that none of the listed changes is needed, and that each would have been
seen. Several of them can explain the same readings; then all are listed.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
import sympy as sp

from .equations import EquationBook
from .inversion import IDENTIFIED
from .lines import U, UT, UX, UXX, LineModel, Reading, equation_text, read_equation
from .observation import ObservationSet
from .parameters import (
    END_NAMES,
    MAX_UNKNOWN,
    RANGE,
    Axis,
    Likelihood,
    ParameterFit,
    Readout,
    _hessian,
    _spread,
    best_fit,
    find_coefficients,
    goodness,
    minimise,
)
from .problem import PDEProblem, T, X

OK, WRONG, BLIND, UNCHECKED = "ok", "wrong", "blind", "unchecked"
CHECK_NAMES = {OK: "没有发现问题", WRONG: "方程和读数对不上", BLIND: "读数分辨不了", UNCHECKED: "没能检查"}
ALARM = 10.0  # drop of -2 log L that calls a term needed
SURPRISE = 1e-3  # p-value of the readings under the stated equation below which it is wrong, whatever the terms say
NAMED = 3  # changes named at most
CLOSE = 6.0  # changes whose -2 log L differ by less than this fit about as well
FOLLOW = 3  # changes refitted to the end when something is wrong, after a coarse look at all of them
REACH = 30.0  # amplitudes searched, in units of the one that changes u by its own size within the run
LOOK = 8  # amplitudes looked at on either side
SECONDS = 40.0  # no new refit is started after this: the finding stands, only its explanation is less complete
LIBRARY = {  # order in time -> (term, how it is written)
    1: ((UX, "u_x"), (UXX, "u_xx"), (U, "u"), (U * UX, "u*u_x"), (U**2, "u^2"), (U**3, "u^3"), (sp.Integer(1), "1")),
    2: ((UT, "u_t"), (U, "u"), (UXX, "u_xx"), (UX, "u_x"), (U**3, "u^3"), (sp.Integer(1), "1")),
}


@dataclass
class Suspect:
    """One way the stated equation could be wrong."""

    name: str  # the unknown's name in the refitted equation
    what: str  # in words
    kind: str  # "term", "coefficient" or "boundary"
    expr: sp.Expr | None = field(default=None, repr=False)
    stated: float = 0.0  # the value the problem gives
    amplitude: float = math.nan  # estimate, as a change of the stated value
    sd: float = math.nan
    gain: float = 0.0  # drop of -2 log L with it (score test; the full refit where ``refitted``)
    effect: float = math.nan  # relative change of the field the readings still allow (one std of the amplitude)
    refitted: bool = False
    shown: str = ""  # how to write the term; empty: looked up

    def text(self) -> str:
        within = f" ± {self.sd:.2g}" if math.isfinite(self.sd) else ""
        if self.kind == "coefficient":
            return f"{self.what}：题目给 {self.stated:.4g}，读数更支持 {self.stated + self.amplitude:.4g}{within}"
        if self.kind == "boundary":
            return f"{self.what}：读数更支持加上 {self.amplitude:.3g}{within}"
        return f"{self.what}：右端加上 ({self.amplitude:.3g}{within})·{self.shown or _shown(self.name, self.expr)}"

    def to_dict(self) -> dict:
        def number(v):
            return float(v) if v is not None and math.isfinite(v) else None

        return {"what": self.what, "kind": self.kind, "stated": number(self.stated), "amplitude": number(self.amplitude),
                "sd": number(self.sd), "gain": number(self.gain), "effect": number(self.effect), "text": self.text()}


@dataclass
class EquationCheck:
    state: str
    equation: str
    suspects: list[Suspect]  # the likeliest first
    surprise: float = math.nan
    reasons: list[str] = field(default_factory=list)
    runtime: float = 0.0
    allowed: float = math.nan  # the largest field change a term the readings allow would make
    limit: float = math.nan

    @property
    def ok(self) -> bool:
        return self.state == OK

    def to_dict(self) -> dict:
        def number(v):
            return float(v) if math.isfinite(v) else None

        return {"state": self.state, "name": CHECK_NAMES[self.state], "equation": self.equation,
                "surprise": number(self.surprise), "allowed": number(self.allowed), "limit": number(self.limit),
                "reasons": self.reasons, "close": CLOSE, "suspects": [s.to_dict() for s in self.suspects], "runtime": self.runtime}


def _shown(name: str, expr) -> str:
    return next((text for terms in LIBRARY.values() for term, text in terms if term == expr), str(expr))


def suspects_for(reading: Reading, view: PDEProblem, unknown=()) -> list[Suspect]:
    """The stated coefficients, the library's terms that no single coefficient already covers, the boundary data."""
    out, covered = [], []
    for name in reading.names:
        shape = sp.expand(sp.diff(reading.rhs, sp.Symbol(name)))
        covered.append(shape)
        if name not in unknown:
            out.append(Suspect(name, f"系数 {name} 不准", "coefficient", shape, float(view.coefficients.get(name, 0.0))))
    for k, (term, text) in enumerate(LIBRARY[reading.order]):
        if any(sp.simplify(shape / term).is_number for shape in covered if shape != 0):
            continue
        present = sp.diff(reading.rhs, term).is_number and sp.diff(reading.rhs, term) != 0 if term in (U, UX, UXX, UT) else False
        what = f"{text} 项的系数不准" if present else ("少了一个常数源项" if term == 1 else f"少了 {text} 项")
        out.append(Suspect(f"extra{k}_", what, "term", term))
    if view.boundary != "periodic":
        out += [Suspect(END_NAMES[0], "左端边界数据不准", "boundary"), Suspect(END_NAMES[1], "右端边界数据不准", "boundary")]
    return out


def _sizes(readout: Readout, suspects: list[Suspect], reading: Reading) -> np.ndarray:
    """For every suspect the amplitude that would change u by about its own size within the run."""
    model, view = readout.model, readout.view
    theta = model.theta()
    levels = readout.levels
    u = model.run(readout.background[None, :, None], theta[None], levels, None, readout.substeps)[:, 0, :, 0]
    u = u[np.isfinite(u).all(axis=1)]
    ux, uxx = u @ model.D1.T, u @ model.D2.T
    ut = np.gradient(u, levels[: len(u)], axis=0) if len(u) > 2 else np.zeros_like(u)
    size = max(float(np.sqrt(np.mean(u**2))), 1e-3 * readout.scale)
    span = view.t_final if reading.order == 1 else view.t_final**2 / 2
    out = []
    for s in suspects:
        if s.kind == "boundary":
            out.append(size)
            continue
        shape = sp.lambdify([U, UX, UXX, UT, X, T, *[sp.Symbol(n) for n in model.names]], s.expr, ["scipy", "numpy"])
        values = np.broadcast_to(shape(u, ux, uxx, ut, model.x, levels[: len(u), None], *theta), u.shape)
        out.append(size / max(float(np.sqrt(np.mean(values[1:] ** 2))) * span, 1e-12 * size))
    return np.array(out)


def check_equation(problem: PDEProblem, obs: ObservationSet, tol: float = 0.1, equations: EquationBook | None = None,
                   options: dict | None = None, unknown: dict[str, float] | None = None) -> EquationCheck:
    """Look for a change of the stated equation that the readings ask for, or could not rule out.

    ``unknown``: coefficients that were estimated from the same readings, with their estimates; their uncertainty is
    projected out, and they are no suspects themselves."""
    started = time.perf_counter()
    unknown = dict(unknown or {})
    if unknown:
        problem = PDEProblem.from_dict({**problem.to_dict(), "coefficients": {**problem.coefficients, **unknown}})
    view = problem.for_solver()
    text = ""
    try:
        text = equation_text(problem, equations)
        reading = read_equation(text, tuple(view.coefficients))
        readout = Readout(problem, obs, reading, options)
        found = best_fit(readout, readout.model.theta())
        if math.isfinite(found.value[0]) and readout.refine(readout.model.theta(), found.best(readout.linear)[0]):
            found = best_fit(readout, readout.model.theta(), [found.at[:1]])
        if not math.isfinite(found.value[0]):
            raise ValueError("按题目的方程算不出和读数相配的解")
    except ValueError as exc:
        return EquationCheck(UNCHECKED, text, [], reasons=[f"方程检查没有做成：{exc}"],
                             runtime=time.perf_counter() - started)
    out = EquationCheck(OK, text, [], limit=tol / 2)
    while True:
        suspects = suspects_for(reading, view, tuple(unknown))
        sizes = _sizes(readout, suspects, reading)
        _score(readout, reading, found, suspects, sizes, list(unknown))
        _, surprise = goodness(readout, found)
        if max(s.gain for s in suspects) <= ALARM and surprise >= SURPRISE:
            break
        # the stated coefficients first: the likeliest mistake, and the look may run out of time
        order = sorted(range(len(suspects)), key=lambda k: (suspects[k].kind != "coefficient", -suspects[k].gain))
        looks, ways = [], []
        for k in order:
            if time.perf_counter() - started < 0.7 * SECONDS:
                look = _look(problem, obs, reading, readout, found, suspects[k], sizes[k], options)
                if look is not None:
                    looks.append((look[0], k, look[1]))
        for rank, (_, k, finish) in enumerate(sorted(looks, key=lambda item: item[0])[:FOLLOW]):
            if rank == 0 or time.perf_counter() - started < SECONDS:
                ways.append(finish())
        if readout.linear or not ways or time.perf_counter() - started > SECONDS:
            break
        # a detour through another equation may have found a better fit of the stated one: then ask again
        again = best_fit(readout, readout.model.theta(), ways)
        if not again.value[0] < found.value[0] - 0.5:
            break
        found = again
    out.surprise = surprise
    out.suspects = sorted(suspects, key=lambda s: (not s.refitted, -s.gain))
    best = max((s.gain for s in suspects), default=0.0)
    out.allowed = max((s.effect for s in suspects if math.isfinite(s.effect)), default=math.nan)
    if any(not math.isfinite(s.effect) for s in suspects):
        out.allowed = math.inf
    if best > ALARM or surprise < SURPRISE:
        out.state = WRONG
        named = [s for s in out.suspects if s.refitted and s.gain > ALARM]
        named = [s for s in named if s.gain > named[0].gain - CLOSE]
        if named:
            out.reasons.append("读数和题目的方程对不上。更符合读数的改法：" + "；".join(s.text() for s in named[:NAMED]))
            if len(named) > 1:
                out.reasons.append("这几种改法都说得通，读数分不出是哪一种")
        else:
            out.reasons.append(f"读数和题目的方程对不上（只靠噪声出现这种偏差的概率约 {surprise:.1g}），"
                               "常见的缺项里也没有哪一项能解释")
    elif not out.allowed <= out.limit:
        out.state = BLIND
        worst = max(suspects, key=lambda s: s.effect if math.isfinite(s.effect) else math.inf)
        out.reasons.append(f"读数没有和方程矛盾，但也分辨不了：{worst.what}的话，场可以差到 {out.allowed:.2g} 而读数看不出来"
                           f"（要 ≤ {out.limit:.2g}）")
    else:
        out.reasons.append(f"方程检查：{len(suspects)} 种可能的写错都没有发现，"
                           f"读数看不出来的改动最多让场变 {out.allowed:.2g}")
    out.runtime = time.perf_counter() - started
    return out


def _extended(reading: Reading, suspects: list[Suspect]) -> Reading:
    return reading.plus({s.name: s.expr for s in suspects if s.kind == "term"})


def _score(readout: Readout, reading: Reading, found, suspects: list[Suspect], sizes: np.ndarray, free: list[str]) -> None:
    """Score test and remaining freedom of every suspect, linearised at the fit of the stated equation."""
    terms = _extended(reading, suspects)
    model = LineModel(readout.view, terms, readout.model.x.size - (0 if readout.model.periodic else 1))
    watch_sensors, probe = model.values(readout.places), np.linspace(*readout.view.domain[0], 65)
    watch = np.vstack([watch_sensors, model.values(probe)])
    base = model.theta()
    rows = [*suspects, *(Suspect(n, n, "coefficient") for n in free)]
    steps = np.concatenate([sizes, [1e-2 * max(abs(readout.view.coefficients.get(n, 0.0)), 1e-2) for n in free]]) * 1e-3
    theta, ends = np.repeat(base[None], 2 * len(rows) + 1, axis=0), np.zeros((2 * len(rows) + 1, 2))
    for k, (s, step) in enumerate(zip(rows, steps)):
        for sign, row in ((1, 2 * k + 1), (-1, 2 * k + 2)):
            if s.kind == "boundary":
                ends[row, END_NAMES.index(s.name)] = sign * step
            else:
                theta[row, model.names.index(s.name)] += sign * step
    w = found.best(readout.linear)[0]
    start = (readout.background + (w * readout.size) @ readout.basis)[None, :, None]
    substeps = max(readout.substeps, 2)
    out = model.run(start, theta, readout.levels, ends, substeps, watch=watch)
    n = watch_sensors.shape[0]
    at_sensors, in_field = readout.at_sensors(out[:, :, :n])[:, :, 0], out[:, :, n:, 0]
    G = (at_sensors[1::2] - at_sensors[2::2]).T / (2 * steps)  # [reading, row]
    F = np.moveaxis(in_field[:, 1::2] - in_field[:, 2::2], 1, 2) / (2 * steps)  # [level, point, row]
    bumps = readout.model.run(readout.starts(found.best(readout.linear)[:1]), readout.model.theta()[None], readout.levels, None,
                              readout.substeps, watch=readout.model.values(probe))[:, 0]
    K = (bumps[:, :, 1:] - bumps[:, :, :1]) / (1.0 if readout.linear else 1e-3)  # field per mode
    size = float(np.sqrt(np.mean(bumps[:, :, 0] ** 2)))
    # joint normal model in units of the noise: d = A w + G a + e, w ~ N(0, s^2), a free
    sigma, s2 = readout.sigma, float(found.s[0]) ** 2
    A, d = found.J[0] / sigma[:, None], (readout.obs.values - found.h[0] + found.J[0] @ found.at[0]) / sigma
    G = G / sigma[:, None]
    inner = np.linalg.inv(np.eye(A.shape[1]) / s2 + A.T @ A)

    def white(v):  # S^-1 v
        return v - A @ (inner @ (A.T @ v))

    m = len(suspects)
    known = G[:, m:]
    if known.shape[1]:
        inverse = np.linalg.pinv(known.T @ white(known))
    for k, suspect in enumerate(suspects):
        g, f = G[:, k], F[:, :, k]
        if known.shape[1]:
            mix = inverse @ (known.T @ white(g))
            g, f = g - known @ mix, f - F[:, :, m:] @ mix
        info = float(g @ white(g))
        if not math.isfinite(info) or not np.all(np.isfinite(f)):
            suspect.gain, suspect.effect = 0.0, math.inf
            continue
        if info <= 1e-14:
            suspect.gain, suspect.sd = 0.0, math.inf
            suspect.effect = 0.0 if np.max(np.abs(f)) * sizes[k] < 1e-6 * size else math.inf
            continue
        suspect.amplitude, suspect.sd = float(g @ white(d)) / info, 1 / math.sqrt(info)
        suspect.gain = suspect.amplitude**2 * info
        # the field with this much more of the term and the initial data refitted to the same readings
        moved = f - K @ (inner @ (A.T @ g))
        suspect.effect = suspect.sd * float(np.sqrt(np.mean(moved**2))) / size


def _look(problem: PDEProblem, obs: ObservationSet, reading: Reading, readout: Readout, found, suspect: Suspect,
          size: float, options: dict | None):
    """A coarse look at the amplitudes of one change: ``(lowest -2 log L seen, function that refines it)``."""
    more = reading.plus({suspect.name: suspect.expr}) if suspect.kind == "term" else reading
    view = readout.view
    if suspect.kind == "coefficient" and suspect.stated != 0:
        sign = 1 if suspect.stated > 0 else -1
        low, high = math.log(abs(suspect.stated) / RANGE), math.log(abs(suspect.stated) * RANGE)
        axis = Axis(suspect.name, suspect.stated, sign, low, high)
        points = np.linspace(low, high, 4 * LOOK + 1)
    else:
        low, high = -REACH * size, REACH * size
        share = sp.diff(suspect.expr, UXX) if suspect.kind == "term" else sp.Integer(0)
        if share != 0:  # the equation stays parabolic
            there = sp.diff(reading.rhs, UXX).subs({n: view.coefficients.get(n, 0.0) for n in reading.names})
            low = -0.98 * float(there) if there.is_number else 0.0
        axis = Axis(suspect.name, 0.0, 0, low, high)
        side = size * np.geomspace(0.05, REACH, LOOK)
        points = np.concatenate([-side[::-1], [0.0], side, [np.nan_to_num(suspect.amplitude)]])
        points = np.unique(np.clip(points, low, high))
    try:
        # good enough to tell which change fits best, and several times cheaper
        other = Readout(problem, obs, more, {**(options or {}), "solver_tol": 1e-3})
    except ValueError:
        return None
    if other.model.x.size < min(readout.model.x.size, 49):
        intervals = min(readout.model.x.size - (0 if readout.model.periodic else 1), 48)
        other._use(LineModel(view, more, intervals), max(other.substeps, min(readout.substeps, 4)), other.change)
    steps, other.opts["newton"] = other.opts["newton"], 3
    f = Likelihood(other, [axis])
    f.w = found.best(readout.linear)[0]
    values = f(points[:, None])
    values = np.where(np.isfinite(values), values, np.inf)
    if not np.isfinite(values).any():
        return None
    order, starts = np.argsort(values), f.last.best(other.linear)
    picks = [order[0], *[k for k in order[1:] if 0 < k < len(points) - 1 and math.isfinite(values[k])
                         and values[k] <= min(values[k - 1], values[k + 1])][:2]]

    def finish() -> np.ndarray:
        other.opts["newton"] = steps
        best = None
        for k in picks:
            f.w = starts[k]
            gap = np.max(np.abs(points[max(0, k - 1):k + 2] - points[k]))
            z, value = minimise(f, points[k:k + 1], [0], np.array([gap / 4]))
            if best is None or value < best[1]:
                best = z, value, f.w
        z, value, f.w = best
        H, _ = _hessian(f, z, np.array([max(abs(float(z[0])), size) / 20 if axis.sign == 0 else 0.05]))
        sd = float(_spread(H)[0])
        estimate = float(axis.forward(z[0]))
        suspect.amplitude = estimate - suspect.stated
        suspect.sd = sd * abs(estimate) if axis.sign else sd
        suspect.gain, suspect.refitted = max(0.0, float(found.value[0]) - value), True
        return f.w

    return float(values[order[0]]), finish


# --- whole equations against each other ------------------------------------------------------------------


@dataclass
class Comparison:
    """Candidate equations ranked by how well they explain the same readings."""

    fits: list  # ``ParameterFit``, best first
    failed: dict[str, str] = field(default_factory=dict)  # equation -> why it could not be fitted

    @property
    def best(self):
        """The one the readings single out; None when others do about as well or none fits."""
        if not self.fits or self.fits[0].surprise < SURPRISE:
            return None
        return self.fits[0] if len(self.fits) == 1 or self.fits[1].bic - self.fits[0].bic > CLOSE else None

    def text(self) -> str:
        lines = ["候选方程比较（每个方程的系数都用读数重新估计；BIC 越小越符合读数，差 6 以内算分不出）："]
        for k, f in enumerate(self.fits, start=1):
            values = "，".join(f"{c.name} = {c.value:.4g} [{c.interval[0]:.4g}, {c.interval[1]:.4g}]" for c in f.coefficients)
            bad = "，和读数对不上" if f.surprise < SURPRISE else ""
            lines.append(f"  {k}. {f.equation}　BIC 差 {f.bic - self.fits[0].bic:.3g}，读数拟合 {f.misfit:.3g}σ{bad}"
                         + (f"　{values}" if values else ""))
        lines += [f"  · {equation}：没法比较，{why}" for equation, why in self.failed.items()]
        if self.best is not None:
            lines.append(f"  读数更支持 {self.best.equation}")
        elif self.fits and self.fits[0].surprise < SURPRISE:
            lines.append("  这几个方程都和读数对不上")
        elif self.fits:
            close = [f.equation for f in self.fits if f.bic - self.fits[0].bic <= CLOSE]
            lines.append("  这些读数分不出：" + "；".join(close))
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {"best": None if self.best is None else self.best.equation, "fits": [f.to_dict() for f in self.fits],
                "failed": self.failed, "text": self.text()}


def compare_equations(problem: PDEProblem, obs: ObservationSet, texts, options: dict | None = None) -> Comparison:
    """Fit every equation of ``texts`` (its coefficients and the initial data) to the same readings and rank them.

    A coefficient the problem gives a value for starts from it; any other is looked for over a wide range."""
    out = Comparison([])
    for text in dict.fromkeys(t.strip() for t in texts if t and t.strip()):
        try:
            out.fits.append(_fit_equation(problem, obs, text, options))
        except (ValueError, FloatingPointError) as exc:
            out.failed[text] = str(exc)
    out.fits.sort(key=lambda f: f.bic)
    return out


def coefficient_names(text: str) -> tuple[str, ...]:
    """The names in an equation's text that are neither the unknown, its derivatives, the source nor a coordinate."""
    from .equations import _names

    known = {"u", "f", "x", "t", "pi"} | set(dir(math)) - {"e", "gamma"}
    return tuple(sorted(n for n in _names(text) if n not in known and not n.startswith("u_")))


def _fit_equation(problem: PDEProblem, obs: ObservationSet, text: str, options: dict | None) -> ParameterFit:
    names = coefficient_names(text)
    given = {n: v for n, v in problem.coefficients.items() if n in names}
    data = {**problem.to_dict(), "equation": text, "kind": "candidate", "coefficients": given}
    data.pop("exact", None)
    trial = PDEProblem.from_dict({**data, "coefficients": {**dict.fromkeys(names, 0.0), **given}})
    reading = read_equation(text, names)
    names = tuple(n for n in names if n in reading.names)
    if len(names) > MAX_UNKNOWN:
        raise ValueError(f"有 {len(names)} 个系数，最多同时估计 {MAX_UNKNOWN} 个")
    if not names:
        readout = Readout(trial, obs, reading, options)
        found = best_fit(readout, readout.model.theta())
        misfit, surprise = goodness(readout, found)
        return ParameterFit(text, [], IDENTIFIED, [], misfit, surprise, float(found.value[0]), len(obs))
    length, span, search = problem.domain[0][1] - problem.domain[0][0], problem.t_final, {}
    values = dict(given)
    for name in names:
        if given.get(name):
            continue
        spread = sp.diff(reading.rhs, UXX)
        if sp.Symbol(name) in spread.free_symbols:  # diffusion, or a wave speed: positive, over three decades
            squared = reading.order == 2 and sp.degree(spread, sp.Symbol(name)) == 2
            size = length / span if squared else length**2 / span ** reading.order
            values[name] = (1.0 if reading.order == 2 else 0.03) * size
            search[name] = (values[name] / 30, values[name] * 30) if reading.order == 1 else (
                values[name] / 10, values[name] * 10)
    trial = PDEProblem.from_dict({**data, "coefficients": {**dict.fromkeys(names, 0.0), **values}})
    others = [Suspect(n, n, "coefficient", sp.diff(reading.rhs, sp.Symbol(n))) for n in names if n not in values]
    if others:
        sizes = _sizes(Readout(trial, obs, reading, options), others, reading)
        for suspect, size in zip(others, sizes):
            reach = 6 * size if size < 1e6 else 5.0
            search[suspect.name] = (-reach, reach)
    return find_coefficients(trial, obs, names, options=options, search=search, reading=reading, field_wanted=False)
