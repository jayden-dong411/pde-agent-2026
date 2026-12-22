"""From a description and a table of readings to a problem the agent can assimilate (v4.0.0).

The language model reads the description and the head of the table and fills in a form (``STUDY_SCHEMA``): the equation, its
domain and boundaries, which column is what, the unit of every number, and the questions it cannot answer from what it was
given. It never does arithmetic that matters: this module converts every number itself (``units``) and then checks the form,

- the equation is one a solver here can read, with every coefficient's value given (or named as unknown);
- every term of the equation has the same dimensions;
- the readings lie inside the domain and the time span, and are of the size the initial and boundary data suggest;
- the noise level is known, given in the table, or can be estimated from the readings themselves.

What the language model got wrong goes back to it with the reason. What only the person can know becomes a question
(``StudyPlan.questions``); nothing is computed until those are answered.
"""

from __future__ import annotations

import csv
import io
import math
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import sympy as sp

from .flows import is_flow, read_flow
from .lines import read_equation
from .observation import ObservationSet
from .planes import DERIVATIVES, lifting, read_plane
from .problem import PDEProblem, parse_expr
from .units import Unit, convert, dimensions, parse_unit

MAX_BYTES = 20_000_000
MAX_ROWS = 400_000
ATTEMPTS = 3
OUTSIDE = 1e-6  # of the box: readings this far out are a rounding matter
SIZE_GAP = 30.0  # readings this many times larger or smaller than what the initial and boundary data allow: ask

_TEXT = {"type": "string"}
_NUMBER = {"type": "number"}


def _object(properties: dict, optional=()) -> dict:
    return {"type": "object", "properties": properties, "required": [k for k in properties if k not in optional],
            "additionalProperties": False}


def _list(items: dict) -> dict:
    return {"type": "array", "items": items}


STUDY_SCHEMA: dict[str, Any] = _object({
    "status": {"type": "string", "enum": ["ready", "ask", "unsupported"]},
    "questions": _list(_object({"about": {"type": "string", "enum": [
        "equation", "coefficient", "boundary", "initial", "domain", "column", "unit", "noise", "time", "other"]},
        "question": _TEXT, "why": _TEXT, "options": _list(_TEXT)})),
    "title": _TEXT,
    "equation": _TEXT,
    "components": _list(_object({"name": _TEXT, "meaning": _TEXT, "unit": _TEXT})),
    "length_unit": _TEXT,
    "time_unit": _TEXT,
    "domain": _list(_object({"lower": _NUMBER, "upper": _NUMBER})),
    "t_final": _NUMBER,
    "coefficients": _list(_object({"name": _TEXT, "value": _NUMBER, "unit": _TEXT, "unknown": {"type": "boolean"}})),
    "source": _TEXT,
    "boundary": {"type": "string", "enum": ["dirichlet", "periodic", "neumann", "robin", "channel", "box"]},
    "boundary_value": _TEXT,
    "robin": _list(_NUMBER),
    "walls": _list(_object({"of": _TEXT, "first": _TEXT, "second": _TEXT})),
    "initial": _TEXT,
    "columns": _list(_object({"column": _TEXT, "role": {"type": "string", "enum": ["x", "y", "t", "value", "sigma", "ignore"]},
                              "field": _TEXT, "unit": _TEXT, "x": _NUMBER, "y": _NUMBER})),
    "wide": {"type": "boolean"},
    "noise": _NUMBER,
    "noise_unit": _TEXT,
    "tolerance": _NUMBER,
    "data_origin": {"type": "string", "enum": ["measured", "simulated", "unknown"]},
    "assumptions": _list(_TEXT),
})

STUDY_EXAMPLE: dict[str, Any] = {
    "status": "ready", "questions": [], "title": "铜棒的温度", "equation": "u_t = alpha*u_xx",
    "components": [{"name": "u", "meaning": "温度", "unit": "°C"}], "length_unit": "cm", "time_unit": "s",
    "domain": [{"lower": 0, "upper": 20}], "t_final": 60,
    "coefficients": [{"name": "alpha", "value": 1.17, "unit": "cm^2/s", "unknown": False}], "source": "0",
    "boundary": "dirichlet", "boundary_value": "100 - 5*x", "robin": [], "walls": [], "initial": "20",
    "columns": [{"column": "pos_mm", "role": "x", "field": "", "unit": "mm", "x": 0, "y": 0},
                {"column": "time", "role": "t", "field": "", "unit": "min", "x": 0, "y": 0},
                {"column": "T", "role": "value", "field": "u", "unit": "°C", "x": 0, "y": 0}],
    "wide": False, "noise": 0.5, "noise_unit": "°C", "tolerance": 0, "data_origin": "measured", "assumptions": ["初始温度按室温 20 °C 估计"],
}

STUDY_SYSTEM = """You prepare a sparse-data assimilation study for pde-agent. A person describes, usually in Chinese, a physical system and gives a CSV table of sensor readings. Fill in the form so that pde-agent can reconstruct the whole space-time field from the readings and the governing equation. You see the header, the first rows and the range of every column, not the whole table.

pde-agent converts every unit itself. Never convert a number: copy it and say which unit it is in.

The equation
- One evolution equation per unknown, separated by semicolons, each written as `name_t = right-hand side`. Derivatives: u_t, u_tt (1-D only), u_x, u_xx, and in 2-D also u_y, u_yy, u_xy. Every product with *, powers with **. Allowed names: the unknowns, x, y, t, pi, sin, cos, exp, tanh, sqrt, log and the coefficients you list.
- No other derivatives (u_xxx, ...). 1-D: one unknown u. 2-D: one or more unknowns.
- An incompressible flow (2-D, v is the velocity along +y, up): unknowns u, v, p and any transported fields; momentum equations with -p_x and -p_y, the condition "u_x + v_y = 0", and the forces written out. Example, natural convection in dimensionless form with buoyancy b: "b_t + u*b_x + v*b_y = (Ra*Pr)**(-1/2)*(b_xx + b_yy); u_t + u*u_x + v*u_y = -p_x + (Ra/Pr)**(-1/2)*(u_xx + u_yy); v_t + u*v_x + v*v_y = -p_y + (Ra/Pr)**(-1/2)*(v_xx + v_yy) + b; u_x + v_y = 0" with coefficients Ra and Pr. List the components in the order b, u, v, p.
- Every physical constant in the equation is a named coefficient with its value and unit, also an ambient temperature or a source strength: write "- h*(u - Ta)", never "- 0.1*(u - 20)". Coefficient names: letters and digits only.
- A coefficient the person does not know and wants found: value = your best guess, unknown = true (1-D only, at most 3). A coefficient they do not mention and that is no standard property of a named material: ask.
- A well-known property of a named material (thermal diffusivity of copper) may be filled in; say so in `assumptions`.
- source: a formula in x, y, t added to the first equation, or "0".

Units
- length_unit and time_unit: the units you use for domain, t_final, x, y and t in every formula. components[].unit: the unit you use for that unknown in every formula (initial, boundary_value, walls). Choose the units the person uses. For a dimensionless problem write "1" everywhere.
- coefficients[].unit: the unit the person gave it in, e.g. "mm^2/s", "1/min", "W/(m*K)"; "1" for a pure number.
- columns[].unit: the unit of that column in the table, from its name, the description or the values; if it is not stated and the values do not settle it, ask.

Domain and boundaries
- domain: one interval per space dimension in length_unit. t_final: at least the last reading time, in time_unit.
- boundary, 1-D: "dirichlet" (boundary_value g(x, t); for two different ends the straight line through them), "neumann" (outward normal derivative u_n = g; insulated: 0; u_n = -u_x at the left end), "robin" (u_n + k*u = g, robin = [k left, k right] in 1/length_unit), "periodic".
- boundary, 2-D without flow: "periodic" in both directions, or "box": one entry in walls for every direction that has sides, of = "x" (first: left side, second: right side) or of = "y" (first: bottom, second: top); a direction without an entry is periodic. A condition is a constant: "value 100" holds the unknown at 100, "flux 0" holds its derivative along +x or +y (0 = insulated, nothing passes). With values on the sides of both directions, all of them must be the same value.
- boundary, 2-D flow: "channel": periodic in x, solid walls at the bottom and the top. walls then has one entry per transported field (of = its name, first: bottom, second: top; the same conditions), none for u, v and p. The velocity is zero at the walls.
- Other 2-D boundaries are not supported.
- If the person does not say what happens at the boundary and it is not obvious from the description, ask.

Initial data
- initial: the best guess of the state at t = 0 as a formula per unknown, separated by semicolons (all components, p too: "0"). It is only a background: the readings correct it. If nothing is said, write "" and pde-agent takes it from the earliest readings.
- t = 0 is the beginning of the time column's clock.

The table
- columns: one entry for every column. role "value" with `field` = the unknown it measures. A table with one row per reading: wide = false, positions in the x (and y) columns; x and y of the entries are then 0.
- A table with one column per sensor: wide = true; every sensor column is a "value" with its position x (and y) in length_unit.
- role "sigma": the standard deviation of the reading in the same row.
- noise: the standard deviation of a single reading if the person gives it (an accuracy of ±0.3 counts as 0.3), in noise_unit; 0 if not given: pde-agent then estimates it. If the accuracy is a percentage of a known range, give the resulting number in that range's unit.

Asking
- status "ready": the form is complete. status "ask": something needed is missing, ambiguous or contradictory and a wrong guess would change the answer; put short, concrete questions in Chinese in `questions` (with likely answers in options), and still fill in the rest as well as you can. Do not ask about what the description or the table already settles, nor about what you can state as a harmless assumption.
- Contradictions to look for: a material property off by orders of magnitude, sensors outside the stated size, a quantity in the table that the equation does not contain, a steady problem with a time column, two different values for one thing.
- status "unsupported": the system cannot be put in the form above at all (3-D, a moving boundary, an equation without a time derivative); say why in `assumptions`.
- data_origin: "simulated" when the person says the readings come from a numerical simulation, "measured" when they come from instruments, else "unknown".
- tolerance: the relative error the person asks for, 0 if they do not say. assumptions: every assumption you made, in Chinese, one per entry. title: a short Chinese title."""


@dataclass
class Question:
    about: str
    question: str
    why: str = ""
    options: list[str] = field(default_factory=list)
    source: str = "llm"  # llm | check

    def text(self) -> str:
        tail = f"（{self.why}）" if self.why else ""
        return self.question + tail + (f"  可选：{' / '.join(self.options)}" if self.options else "")

    def to_dict(self) -> dict:
        return {"about": self.about, "question": self.question, "why": self.why, "options": self.options,
                "source": self.source}


class FormError(ValueError):
    """The form cannot be used as it is: a matter for the language model."""


@dataclass
class Table:
    """The readings file: a header and the text of every cell."""

    header: list[str]
    rows: list[list[str]]

    @classmethod
    def read(cls, text: str) -> Table:
        if len(text) > MAX_BYTES:
            raise ValueError("CSV 太大了")
        lines = text.lstrip("\ufeff")
        body = "\n".join(line for line in lines.splitlines() if line.strip() and not line.lstrip().startswith("#"))
        if not body:
            raise ValueError("CSV 是空的")
        first = body.splitlines()[0]
        delimiter = max(",;\t", key=first.count)
        if first.count(delimiter) == 0:
            delimiter = ","
        rows = [[c.strip() for c in row] for row in csv.reader(io.StringIO(body), delimiter=delimiter)]
        header, rows = rows[0], rows[1:]
        if not rows:
            raise ValueError("CSV 里只有表头，没有读数")
        if len(rows) > MAX_ROWS:
            raise ValueError(f"CSV 有 {len(rows)} 行，最多 {MAX_ROWS} 行")
        if all(_number(c) is not None for c in header if c):
            raise ValueError("CSV 第一行要是表头（每一列的名字），这里全是数字")
        if len(set(header)) != len(header) or not all(header):
            raise ValueError("CSV 的表头里有重名或空的列")
        short = next((i for i, r in enumerate(rows, start=2) if len(r) != len(header)), None)
        if short is not None:
            raise ValueError(f"CSV 第 {short} 行有 {len(rows[short - 2])} 格，表头有 {len(header)} 格")
        return cls(header, rows)

    def column(self, name: str) -> np.ndarray:
        """The numbers of a column; an empty cell is NaN."""
        if name not in self.header:
            raise FormError(f"the table has no column {name!r}; it has {self.header}")
        j = self.header.index(name)
        out = np.empty(len(self.rows))
        for i, row in enumerate(self.rows):
            value = _number(row[j]) if row[j] else math.nan
            if value is None:
                raise FormError(f"column {name!r} holds text ({row[j]!r} in row {i + 2}), so it cannot be a number column")
            out[i] = value
        return out

    def summary(self, head: int = 6) -> str:
        """What the language model gets to see."""
        lines = [f"{len(self.rows)} rows. Header and first rows:", ",".join(self.header)]
        lines += [",".join(r) for r in self.rows[:head]]
        lines.append("Columns:")
        for j, name in enumerate(self.header[:60]):
            cells = [r[j] for r in self.rows]
            numbers = [v for c in cells if c and (v := _number(c)) is not None]
            filled = sum(bool(c) for c in cells)
            if numbers and len(numbers) == filled:
                text = f"min {min(numbers):g}, max {max(numbers):g}, {len(set(numbers))} distinct"
            else:
                text = f"text, {len(set(cells))} distinct, e.g. {sorted(set(cells))[:3]}"
            lines.append(f"- {name}: {text}" + (f", {len(cells) - filled} empty" if filled < len(cells) else ""))
        return "\n".join(lines)


def _number(text: str) -> float | None:
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


@dataclass
class StudyPlan:
    """What is going to be computed, or the questions that come first."""

    description: str
    form: dict
    problem: PDEProblem | None = None
    obs: ObservationSet | None = None
    questions: list[Question] = field(default_factory=list)
    unknown: tuple[str, ...] = ()
    tol: float | None = None
    assumptions: list[str] = field(default_factory=list)
    conversions: list[str] = field(default_factory=list)
    route: str = ""  # lines | planes | flow | learn
    title: str = ""
    unsupported: str = ""
    units: dict = field(default_factory=dict)  # x, t and every component -> unit

    @property
    def ready(self) -> bool:
        return self.problem is not None and self.obs is not None and not self.questions and not self.unsupported

    def to_dict(self) -> dict:
        return {"ready": self.ready, "title": self.title, "questions": [q.to_dict() for q in self.questions],
                "assumptions": self.assumptions, "conversions": self.conversions, "route": self.route,
                "unsupported": self.unsupported, "unknown": list(self.unknown), "tol": self.tol, "units": self.units,
                "equation": self.form.get("equation", ""),
                "problem": None if self.problem is None else self.problem.to_dict(),
                "readings": None if self.obs is None else len(self.obs),
                "sensors": None if self.obs is None else int(len(self.obs.sensors()))}


# --- from the form to a problem ----------------------------------------------------------------------------


class _System:
    """The numbers of the study: lengths in ``length_unit``, times in ``time_unit``, every unknown in its own unit. Those
    units fix a factor for each base unit (metre, second, ...), which a coefficient given in other units is divided by."""

    def __init__(self, length: str, time: str, components: dict[str, str]):
        self.length, self.time, self.components = length, time, components
        wanted = [parse_unit(length), parse_unit(time), *(parse_unit(u) for u in components.values())]
        for unit, base, what in ((wanted[0], "m", "length_unit"), (wanted[1], "s", "time_unit")):
            if unit.dims and dict(unit.dims) != {base: 1}:
                raise FormError(f"{what} is not a unit of {'length' if base == 'm' else 'time'}")
        self.plain = all(u.plain for u in wanted)
        bases = sorted({name for u in wanted for name, _ in u.dims})
        A = np.array([[float(dict(u.dims).get(b, 0)) for b in bases] for u in wanted]).reshape(len(wanted), len(bases))
        y = np.log([u.factor for u in wanted])
        logs = np.linalg.lstsq(A, y, rcond=None)[0] if bases else np.zeros(0)
        self.apart = False  # the one unknown has a scale of its own (a string's displacement in mm along x in m)
        if np.max(np.abs(A @ logs - y), initial=0.0) > 1e-9:
            if len(components) > 1:
                raise FormError("the units of the unknowns do not fit together; give related unknowns in the same system of units")
            self.apart = True
            logs = np.linalg.lstsq(A[:2], y[:2], rcond=None)[0]
        self.factor = {b: math.exp(v) for b, v in zip(bases, logs)}

    def number(self, value: float, unit: str) -> float:
        u = parse_unit(unit)
        scale = 1.0
        for base, power in u.dims:
            scale *= self.factor.get(base, 1.0) ** float(power)
        if u.offset:
            # a temperature in the equation next to the unknown: on the unknown's own scale
            mates = [c for c in self.components.values() if parse_unit(c).dims == u.dims]
            return float(convert(value, unit, mates[0])) if mates else value * u.factor / scale
        return float(f"{value * u.factor / scale:.13g}")  # the factors went through a logarithm


def _pieces(equation: str) -> list[str]:
    return [p.strip() for p in re.split(r"[;\n]", equation) if p.strip()]


def check_dimensions(equation: str, components: dict[str, str], coefficients: dict[str, str], length: str, time: str) -> None:
    """FormError when two terms of an equation do not have the same dimensions."""
    names = {}
    L, Q = parse_unit(length), parse_unit(time)
    table = {"x": sp.Symbol("x", real=True), "y": sp.Symbol("y", real=True), "t": sp.Symbol("t", real=True)}
    known = {table["x"]: L, table["y"]: L, table["t"]: Q}
    fixed = {}
    for i, (name, unit) in enumerate(components.items()):
        own = parse_unit(unit)
        for axes in ("", *DERIVATIVES[1:], "yx", "t", "tt"):
            u = Unit(1.0, own.dims)
            for a in axes:
                u = u * (Q if a == "t" else L) ** -1
            key = f"q{i}{axes or 'o'}"
            names[f"{name}_{axes}" if axes else name] = key
            fixed[key] = sp.Symbol(key, positive=True)
            known[fixed[key]] = u
    for i, (name, unit) in enumerate(coefficients.items()):
        fixed[f"k{i}k"] = sp.Symbol(f"k{i}k", positive=True)
        names[name] = f"k{i}k"
        known[fixed[f"k{i}k"]] = parse_unit(unit)
    readable = {v: k for k, v in names.items()}
    for part in _pieces(equation):
        left, _, right = part.partition("=")
        body = re.sub(r"[A-Za-z][A-Za-z0-9_]*", lambda m: names.get(m.group(0), m.group(0)), f"({left}) - ({right})")
        body = re.sub(r"\bf\b", "0", body)
        expr = sp.expand(parse_expr(body, None, fixed))
        try:
            dimensions(expr, known)
        except ValueError as exc:
            said = re.sub(r"[qk]\d+[a-z]+", lambda m: readable.get(m.group(0), m.group(0)), str(exc))
            raise FormError(f"the terms of {part!r} do not have the same dimensions: {said}") from exc


def _readings(form: dict, table: Table, system: _System, components: dict[str, str], dim: int, notes: list[str]
              ) -> tuple[ObservationSet | None, list[Question]]:
    roles: dict[str, list[dict]] = {}
    for entry in form["columns"]:
        roles.setdefault(entry["role"], []).append(entry)
    values = roles.get("value", [])
    if not values:
        raise FormError("no column has the role value")
    fields = {e["field"] or next(iter(components)) for e in values}
    if fields - set(components):
        raise FormError(f"a value column measures {sorted(fields - set(components))}, which is not among the unknowns")
    if len(fields) > 1:
        raise FormError("readings of several unknowns at once are not supported: give one of them the role value and the "
                        "others ignore, and say in assumptions which readings are not used")
    name = fields.pop()
    questions: list[Question] = []

    def read(entry, target: str, what: str, difference=False) -> np.ndarray:
        raw = table.column(entry["column"])
        try:
            out = convert(raw, entry["unit"], target, difference)
        except ValueError as exc:
            raise FormError(f"column {entry['column']!r}: {exc}") from exc
        if parse_unit(entry["unit"]) != parse_unit(target):
            notes.append(f"{what}（{entry['column']} 列）从 {entry['unit'] or '1'} 换成 {target or '1'}")
        return out

    times = roles.get("t", [])
    if len(times) != 1:
        if not times:
            return None, [Question("time", "表里哪一列是时间？没有时间列就没法用随时间变化的方程。", source="check")]
        raise FormError("exactly one column can have the role t")
    t = read(times[0], system.time, "时间")
    unit = components[name]
    if form["wide"]:
        at = [[e["x"]] + ([e["y"]] if dim == 2 else []) for e in values]
        blocks = [read(e, unit, "读数") for e in values]
        coords = np.repeat(np.asarray(at, dtype=float), t.size, axis=0)
        stamp, value = np.tile(t, len(values)), np.concatenate(blocks)
        if len({tuple(p) for p in at}) != len(at):
            raise FormError("two sensor columns have the same position")
        notes[:] = list(dict.fromkeys(re.sub(r"（.*? 列）", "", n) if n.startswith("读数") else n for n in notes))
    else:
        if len(values) != 1:
            raise FormError("a table with one row per reading has exactly one value column (or set wide = true)")
        axes = []
        for axis in "xy"[:dim]:
            found = roles.get(axis, [])
            if len(found) != 1:
                return None, [Question("column", f"表里哪一列是传感器的 {axis} 坐标？", source="check")]
            axes.append(read(found[0], system.length, f"{axis} 坐标"))
        coords, stamp, value = np.stack(axes, axis=1), t, read(values[0], unit, "读数")
    sigma = None
    if roles.get("sigma"):
        if len(roles["sigma"]) > 1 or form["wide"]:
            raise FormError("one sigma column at most, and only in a table with one row per reading")
        sigma = read(roles["sigma"][0], unit, "噪声", True)
    keep = np.isfinite(value) & np.isfinite(stamp) & np.all(np.isfinite(coords), axis=1)
    if sigma is not None:
        keep &= np.isfinite(sigma) & (sigma > 0)
    if not keep.all():
        notes.append(f"丢掉了 {int((~keep).sum())} 个缺值的读数")
    if keep.sum() < 2:
        raise ValueError("能用的读数不到 2 个")
    obs = ObservationSet(coords[keep], value[keep], stamp[keep], 0.0 if sigma is None else sigma[keep], (name,))
    if sigma is None:
        if form["noise"] > 0:
            try:
                level = float(convert(form["noise"], form["noise_unit"] or unit, unit, True))
            except ValueError as exc:
                raise FormError(f"noise_unit: {exc}") from exc
        else:
            level = estimate_noise(obs)
            if level is None:
                questions.append(Question("noise", "传感器的读数误差大概有多大（一个标准差）？",
                                          "没有说明，读数又太少，估计不出来", source="check"))
                level = 0.0
            else:
                notes.append(f"没有说明噪声：按同一传感器前后读数的起伏，估计标准差约 {level:.2g}"
                             + (f" {unit}" if unit not in ("", "1") else ""))
        obs.noise_std = level
    return obs, questions


def estimate_noise(obs: ObservationSet) -> float | None:
    """The noise from second differences of each sensor's record in time: a smooth signal nearly vanishes there. None with
    fewer than 12 of them. Errs high when the signal turns within three readings, which makes the verdict stricter."""
    index, found = obs.sensor_index(), []
    for k in range(int(index.max()) + 1):
        here = np.nonzero(index == k)[0]
        order = here[np.argsort(obs.times[here], kind="stable")]
        t, v = obs.times[order], obs.values[order]
        if t.size < 3 or np.any(np.diff(t) <= 0):
            continue
        a = (t[2:] - t[1:-1]) / (t[2:] - t[:-2])
        found.append((v[1:-1] - a * v[:-2] - (1 - a) * v[2:]) / np.sqrt(1 + a**2 + (1 - a) ** 2))
    if not found or sum(f.size for f in found) < 12:
        return None
    every = np.concatenate(found)
    level = 1.4826 * float(np.median(np.abs(every)))  # turns of the signal are outliers here
    return max(level, 1e-3 * float(np.std(obs.values)), 1e-12)


def _route(view: PDEProblem) -> str:
    """Which solver reads the equation; FormError says why none does."""
    if view.dim == 1:
        try:
            read_equation(view.equation, tuple(view.coefficients))
            return "lines"
        except ValueError as exc:
            from .equations import operator_from_text

            try:
                operator_from_text(view.equation, tuple(view.coefficients))
            except ValueError:
                raise FormError(f"the equation cannot be read: {exc}") from exc
            if view.boundary in ("dirichlet", "periodic"):
                return "learn"  # a solver has to be written and pass its exam first
            raise FormError(f"the equation cannot be read: {exc}") from exc
    try:
        if is_flow(view):
            read_flow(view.equation, tuple(view.coefficients), view.components)
            if view.boundary != "channel":
                raise FormError("a flow needs boundary channel (periodic in x, walls at the bottom and the top)")
            return "flow"
        read_plane(view.equation, tuple(view.coefficients), view.components)
        if view.boundary == "channel":
            raise FormError("the boundary channel is for flows; without one use box")
        lifting(view)
    except ValueError as exc:
        raise FormError(f"the equation cannot be read: {exc}") from exc
    return "planes"


def _first_guess(obs: ObservationSet, problem: PDEProblem) -> str | tuple:
    """Initial data nobody described: a smooth curve near the earliest readings that meets the boundary values (1-D), the mean
    of those readings (2-D)."""
    early = obs.times <= np.min(obs.times) + 0.02 * max(float(np.ptp(obs.times)), 1e-300)
    if problem.dim == 2:
        return repr(float(np.mean(obs.values[early])))
    a, b = problem.domain[0]
    waves, ends = np.arange(1, 7), (0.0, 0.0)
    if problem.boundary == "dirichlet":  # a jump at an end would stay in a wave for ever
        ends = tuple(float(problem.fn("boundary_value")(x, 0.0, 0.0)) for x in (a, b))

    def shapes(x):
        s = (np.asarray(x) - a) / (b - a)
        if problem.boundary == "periodic":
            angle = 2 * math.pi * np.outer(s, waves[:3])
            return np.concatenate([np.ones((s.size, 1)), np.cos(angle), np.sin(angle)], axis=1)
        if problem.boundary == "dirichlet":
            return np.sin(math.pi * np.outer(s, waves))
        return np.concatenate([np.ones((s.size, 1)), np.cos(math.pi * np.outer(s, waves))], axis=1)

    def line(x):
        return ends[0] + (ends[1] - ends[0]) * (np.asarray(x) - a) / (b - a)

    rough = {"periodic": np.r_[1e-9, np.tile(waves[:3], 2) ** 2.0], "dirichlet": waves**2.0}.get(
        problem.boundary, np.r_[1e-9, waves**2.0])
    spots = obs.coords[early, 0]
    A = shapes(spots)
    w = np.linalg.solve(A.T @ A + 0.02 * np.diag(rough**2), A.T @ (obs.values[early] - line(spots)))  # short waves held back
    nodes = np.linspace(a, b, 129)
    low, high = min(*ends, float(np.min(obs.values))), max(*ends, float(np.max(obs.values)))
    if problem.boundary != "dirichlet":
        low, high = float(np.min(obs.values)), float(np.max(obs.values))
    if -5.0 * float(np.max(obs.sigma())) < low < 0.0 < high:
        low = 0.0  # below zero only by noise: a density or a concentration, and a front runs away from negative values
    return tuple(np.clip(line(nodes) + shapes(nodes) @ w, low, high).tolist())


def build(form: dict, table: Table, description: str = "") -> StudyPlan:
    """The plan a form stands for. ``FormError``: the language model has to correct the form."""
    plan = StudyPlan(description, form, title=form.get("title", ""), assumptions=list(form.get("assumptions", [])))
    if form["status"] == "unsupported":
        plan.unsupported = "；".join(plan.assumptions) or "这个问题写不成支持的方程"
        return plan
    asked = [Question(q["about"], q["question"], q.get("why", ""), list(q.get("options", []))) for q in form["questions"]
             if q["question"].strip()]
    if form["status"] == "ask":
        if not asked:
            raise FormError("status is ask but there is no question")
        plan.questions = asked
        return plan
    if asked:
        plan.questions = asked  # a question is a question, whatever the status says
        return plan
    dim = len(form["domain"])
    if dim not in (1, 2):
        raise FormError("the domain must have one or two space dimensions")
    components = {c["name"]: c["unit"] for c in form["components"]}
    if not components:
        raise FormError("components is empty")
    if dim == 1 and set(components) != {"u"}:
        raise FormError("in one dimension there is exactly one unknown and it is called u")
    try:
        flowing = {"u", "v"} <= set(components) and dim == 2 and any("_t" not in p for p in _pieces(form["equation"]))
        system = _System(form["length_unit"], form["time_unit"],
                         {k: v for k, v in components.items() if not (flowing and k in ("u", "v", "p"))} or components)
        check_dimensions(form["equation"], {k: "own" for k in components} if system.apart else components,
                         {c["name"]: c["unit"] for c in form["coefficients"]}, form["length_unit"], form["time_unit"])
        coefficients, notes = {}, plan.conversions
        for c in form["coefficients"]:
            coefficients[c["name"]] = value = system.number(float(c["value"]), c["unit"])
            if not c["unknown"] and not math.isclose(value, float(c["value"]), rel_tol=1e-12):
                notes.append(f"{c['name']} = {c['value']:g} {c['unit']} 换成 {value:.6g}（长度 {form['length_unit']}，"
                             f"时间 {form['time_unit']}）")
        plan.unknown = tuple(c["name"] for c in form["coefficients"] if c["unknown"])
        if plan.unknown and dim != 1:
            raise FormError("unknown coefficients can only be found in one dimension; ask for their values")
        obs, questions = _readings(form, table, system, components, dim, notes)
        plan.questions += questions
        if obs is None:
            return plan
        domain = [(float(d["lower"]), float(d["upper"])) for d in form["domain"]]
        t_final = max(float(form["t_final"]), float(np.max(obs.times)))
        if dim == 2 and form["boundary"] not in ("periodic", "box", "channel"):
            raise FormError("in two dimensions the boundary is periodic, box (conditions on the sides in walls) or, for a flow, "
                            "channel; if none of them describes the system, set status unsupported")
        walls = {w["of"]: (w["first"], w["second"]) for w in form["walls"]} or None
        many = dim == 2 and (len(components) > 1)
        initial = form["initial"].strip()
        if not initial:
            if many:
                raise FormError("give initial data for every unknown, separated by semicolons")
            plan.assumptions.append("没有说明初始状态：先用最早的读数当作初步猜测，再由全部读数修正")
        problem = PDEProblem(
            kind="flow" if flowing else "study", domain=domain, t_final=t_final, coefficients=coefficients,
            source=form["source"].strip() or "0", boundary=form["boundary"],
            boundary_value=form["boundary_value"].strip() or None if form["boundary"] in ("dirichlet", "neumann", "robin") else None,
            robin=tuple(form["robin"]) if form["boundary"] == "robin" else None,
            walls=walls if form["boundary"] in ("channel", "box") else None,
            initial=initial or None, equation="; ".join(_pieces(form["equation"])), name=form["title"], description=description,
            components=tuple(components) if dim == 2 and (many or set(components) != {"u"}) else None)
        if not initial:
            problem = PDEProblem.from_dict({**problem.to_dict(), "initial": _first_guess(obs, problem)})
    except FormError:
        raise
    except (ValueError, KeyError, TypeError) as exc:
        raise FormError(str(exc)) from exc
    plan.route = _route(problem)
    if problem.kind == "study" and problem.dim == 1:
        problem = _known_kind(problem)
    plan.questions += _doubts(problem, obs, form)
    if form["tolerance"] < 0 or form["tolerance"] >= 1:
        raise FormError("tolerance is a relative error between 0 and 1 (0: not given)")
    plan.tol = float(form["tolerance"]) or None
    plan.units = {"x": form["length_unit"], "t": form["time_unit"], **components}
    plan.problem, plan.obs = problem, obs
    return plan


def _known_kind(problem: PDEProblem) -> PDEProblem:
    """A plain heat equation keeps its dedicated method: rename it when the text is exactly that."""
    reading = read_equation(problem.equation, tuple(problem.coefficients)) if problem.dim == 1 else None
    from .lines import UXX

    if reading is None or reading.order != 1 or problem.boundary != "dirichlet":
        return problem
    ratio = sp.simplify(reading.rhs / UXX)
    if not (ratio.is_Symbol and str(ratio) in problem.coefficients) or len(problem.coefficients) != 1:
        return problem
    data = problem.to_dict()
    name = str(ratio)
    if name != "alpha":
        return problem
    data.update(kind="heat", equation="")
    return PDEProblem.from_dict(data)


def _doubts(problem: PDEProblem, obs: ObservationSet, form: dict) -> list[Question]:
    """What does not fit together and only the person can settle."""
    out = []
    for axis, (a, b) in enumerate(problem.domain):
        x, margin = obs.coords[:, axis], OUTSIDE * (b - a)
        if np.min(x) < a - margin or np.max(x) > b + margin:
            unit = form["length_unit"]
            out.append(Question("domain", f"传感器的 {'xy'[axis]} 坐标在 {np.min(x):g} 到 {np.max(x):g} {unit} 之间，"
                                f"超出了区域 {a:g} 到 {b:g} {unit}。是区域的大小还是坐标的单位弄错了？", source="check"))
        else:
            obs.coords[:, axis] = np.clip(x, a, b)
    if np.min(obs.times) < 0:
        out.append(Question("time", f"有读数的时刻是负的（最小 {np.min(obs.times):g} {form['time_unit']}）。时间从哪里算起？",
                            source="check"))
    if out:
        return out
    name = obs.variables[0]
    sizes = []
    try:
        if form["initial"].strip():
            fields = dict(zip(problem.components or ("u",), problem.initial_fields()))
            grid = np.meshgrid(*(np.linspace(a, b, 41) for a, b in problem.domain))
            sizes.append(np.max(np.abs(fields[name](*grid))))
        if problem.boundary == "dirichlet":
            ends = np.asarray(problem.domain[0])
            times = np.linspace(0, problem.t_final, 21)
            sizes.append(np.max(np.abs([problem.fn("boundary_value")(ends, 0.0, t) for t in times])))
        pairs = [] if not problem.walls else list(problem.walls.values()) if problem.boundary == "box" else \
            [problem.walls[name]] if name in problem.walls else []
        if pairs:
            from .problem import wall_condition

            sizes += [abs(v) for k, v in (wall_condition(c, problem.coefficients) for pair in pairs for c in pair) if k == "value"]
    except (ValueError, TypeError, KeyError):
        return out
    stated, seen = max(sizes, default=0.0), float(np.max(np.abs(obs.values)))
    driven = (problem.source or "0").strip() != "0" or problem.boundary in ("neumann", "robin") or any(
        c.startswith("flux") for pair in (problem.walls or {}).values() for c in pair)
    if stated > 0 and not driven and (seen > SIZE_GAP * stated or (seen > 0 and stated > SIZE_GAP * seen)):
        out.append(Question("unit", f"读数最大约 {seen:.3g}，初始和边界给的却在 {stated:.3g} 左右，差了 {max(seen / stated, stated / seen):.0f} 倍。"
                            "读数和描述用的是同一个单位吗？", source="check"))
    return out


# --- the conversation --------------------------------------------------------------------------------------


def prompt(description: str, table: Table, answers=()) -> str:
    text = f"描述：\n{description.strip()}\n\nCSV:\n{table.summary()}"
    for question, answer in answers:
        text += f"\n\n你问过：{question}\n回答：{answer}"
    return text


def plan_study(brain, description: str, table: Table, answers=(), attempts: int = ATTEMPTS) -> StudyPlan:
    """Have the language model fill in the form; what the checks here object to goes back to it."""
    from .llm import LLMError

    if not description.strip():
        raise ValueError("请先用一两句话描述这是什么系统")
    messages: list[dict] = [{"role": "user", "content": prompt(description, table, answers)}]
    for attempt in range(attempts):
        form, content = brain.complete_json(STUDY_SYSTEM, messages, STUDY_SCHEMA, effort="medium", example=STUDY_EXAMPLE)
        try:
            return build(form, table, description)
        except (FormError, KeyError, TypeError) as exc:
            if attempt + 1 == attempts:
                raise LLMError(f"大模型填的题目 {attempts} 次都没通过核对：{exc}") from exc
            messages.append({"role": "assistant", "content": content})
            messages.append({"role": "user", "content": f"That form cannot be used: {exc}. Please correct it and send the whole form again."})
    raise AssertionError("unreachable")


# --- running it --------------------------------------------------------------------------------------------


def run_study(plan: StudyPlan, agent, seconds: float | None = None, options: dict | None = None):
    """Assimilate, judge and advise: a ``da_agent.DAReport``. ``ValueError`` when it cannot be done.

    ``seconds``: refuse to start another round after this (``da_budget``); None: as long as it takes."""
    if not plan.ready:
        raise ValueError("题目还没定下来：" + "；".join(q.question for q in plan.questions) if plan.questions else
                         plan.unsupported or "题目还没定下来")
    options = dict(options or {})
    if plan.route == "flow" and seconds is not None:
        options["time_budget"] = float(seconds)
    return agent.assimilate(plan.problem, plan.obs, plan.tol, options=options, learn=plan.route == "learn",
                            unknown=plan.unknown or None)


__all__ = ["STUDY_SCHEMA", "STUDY_EXAMPLE", "STUDY_SYSTEM", "Question", "FormError", "Table", "StudyPlan", "build",
           "plan_study", "run_study", "estimate_noise", "check_dimensions"]
