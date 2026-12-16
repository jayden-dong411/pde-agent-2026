"""Self-directed learning: the agent looks for harder problems on its own and remembers what worked.

The curriculum (``curriculum.py``) is a fixed list someone wrote. Exploration
is the agent's own search:

* **Topics** are families of problems with a difficulty knob: a higher
  frequency, a stiffer coefficient, a tighter tolerance, a longer time, a
  stronger shock, a new nonlinear term. Each topic is a ladder of levels;
  the agent climbs one rung at a time and only moves up after the level below
  was solved *and verified*. Every rung is a manufactured problem (the exact
  solution is known), so a success can be checked, not just claimed. Each
  visit draws a fresh variant (a phase, an offset) so the agent does not
  learn a single answer by heart.
* Some topics have no built-in method (reaction-diffusion with a stiff
  reaction, convection-diffusion at high Péclet number, Fisher-KPP, viscous
  Burgers, 2-D heat). With a language model attached the agent writes a new
  solver for them; the solver only joins the skill library after the same
  manufactured-solution exam every skill passes.
* With a language model the agent can also **propose new problems** itself
  (``Brain.propose_problem``): one equation a step beyond what the notebook
  says it has mastered. The proposal must come with an exact solution; the
  source term is computed from it here, so the problem is consistent whatever
  the model wrote.
* **The notebook** (``explore.json`` next to the experience file) remembers,
  per topic and level, which method solved it, on which grid, with what error
  and work, and which skill was learned for it. The episodes themselves go
  to the experience memory like any solve, which is what makes the agent pick
  the same method straight away the next time it meets a similar problem.
* **Galloping**: a level solved easily (one or two solver runs, nothing to learn)
  doubles the next jump, up to four levels; a failed jump falls back to the
  level right above the hardest one solved. So the edge of what the agent
  can do is found in a few steps, not by grinding every easy rung.
* A level failed twice (three times when the agent may learn) is **stuck**:
  the agent leaves it alone until its set of methods for that problem class
  changes (it learned or was given a new one), then tries again.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterator

import numpy as np
import sympy as sp

from .equations import EquationBook, builtin_equations, manufactured_problem, operator_from_text
from .problem import PDEProblem, parse_expr

NOTEBOOK_VERSION = 1
MAX_TRIES = 2  # failures at a level before it is stuck (one more when the agent may learn)
MAX_FOUND = 200
EASY_RUNS = 2  # a level solved in this many solver runs was easy: skip ahead next time
SKIP_MAX = 4  # the farthest jump up a ladder  # problems proposed by the language model kept in the notebook


@dataclass
class Level:
    """One rung of a topic: the problem it makes and the tolerance it asks for."""

    label: str  # what makes this rung harder, in Chinese ("频率 k = 8")
    make: Callable[[random.Random], PDEProblem]
    tol: float = 1e-3


@dataclass
class Topic:
    key: str
    title: str
    kind: str
    rung: Callable[[int], Level]  # level (from 0) -> what to solve
    max_levels: int
    new_method: bool = False  # no built-in method: the agent has to learn one first
    note: str = ""  # what gets harder up the ladder


def _phase(rng: random.Random) -> float:
    return round(rng.uniform(0.0, math.pi), 3)


def _builtin(kind: str, exact: str, domain, t_final=None, coefficients=None, boundary="dirichlet") -> PDEProblem:
    return manufactured_problem(builtin_equations().get(kind), exact, domain, t_final, coefficients or {}, boundary)


def text_problem(kind: str, equation: str, exact: str, domain, t_final, coefficients: dict, boundary: str = "dirichlet",
                 name: str = "", description: str = "") -> PDEProblem:
    """A manufactured problem for an equation stated as text (``"u_t = D*u_xx - r*u + f"``): source = L(exact)."""
    operator = operator_from_text(equation, coefficients)
    u = parse_expr(exact, coefficients)
    if t_final is None and operator.time_order:
        raise ValueError(f"{equation!r} is time dependent; give t_final")
    if t_final is not None and not operator.time_order:
        raise ValueError(f"{equation!r} has no time derivative, but t_final is given")
    source = sp.simplify(operator.apply(u, coefficients)) if len(str(u)) < 200 else operator.apply(u, coefficients)
    return PDEProblem(kind=kind, domain=domain, t_final=t_final, coefficients=coefficients, source=str(source),
                      boundary=boundary, exact=exact, equation=equation, name=name, description=description)


UNIT = [(0.0, 1.0)]
SQUARE = [(0.0, 1.0), (0.0, 1.0)]


def _poisson_frequency(k: int) -> Callable[[random.Random], PDEProblem]:
    return lambda rng: _builtin("poisson", f"sin({k}*pi*x + {_phase(rng)!r})", UNIT)


def _poisson_2d(k: int) -> Callable[[random.Random], PDEProblem]:
    return lambda rng: _builtin("poisson", f"sin({k}*pi*x)*sin({k}*pi*y) + {round(rng.uniform(0, 1), 3)!r}*x*y", SQUARE)


def _heat_stiff(alpha: float) -> Callable[[random.Random], PDEProblem]:
    t_final = min(1.0, 1.0 / alpha)
    return lambda rng: _builtin("heat", f"sin(pi*x)*exp(-{alpha!r}*pi**2*t) + {round(rng.uniform(0, 1), 3)!r}*x",
                                UNIT, t_final, {"alpha": alpha})


def _heat_forced(rng: random.Random) -> PDEProblem:
    return _builtin("heat", f"sin(2*pi*x + {_phase(rng)!r})*cos(t) + x", UNIT, 1.0, {"alpha": 0.5})


def _advection_long(periods: float) -> Callable[[random.Random], PDEProblem]:
    return lambda rng: _builtin("advection", f"sin(2*pi*(x - t) + {_phase(rng)!r})", UNIT, float(periods),
                                {"c": 1.0}, "periodic")


def _wave_frequency(k: int) -> Callable[[random.Random], PDEProblem]:
    return lambda rng: _builtin("wave", f"sin({k}*pi*x)*cos({k}*pi*t) + {round(rng.uniform(0, 1), 3)!r}*x",
                                UNIT, 1.0, {"c": 1.0})


def _shock(u_left: float) -> Callable[[random.Random], PDEProblem]:
    """A Riemann problem of inviscid Burgers whose shock ends near x = 0.4 whatever its strength."""
    def make(rng: random.Random) -> PDEProblem:
        speed = u_left / 2
        t_final = round(0.4 / speed, 4)
        jump = f"{u_left!r} - {u_left!r}*Heaviside(x)"
        return PDEProblem(kind="burgers_inviscid", domain=[(-1.0, 1.0)], t_final=t_final, coefficients={},
                          source="0", initial=jump, boundary_value=jump,
                          exact=f"{u_left!r} - {u_left!r}*Heaviside(x - {speed!r}*t)")
    return make


def _square_wave(rng: random.Random) -> PDEProblem:
    left = round(rng.uniform(0.1, 0.3), 3)
    right = round(left + 0.4, 3)
    s = "(x - t - floor(x - t))"
    return PDEProblem(kind="advection", domain=UNIT, t_final=1.0, coefficients={"c": 1.0}, source="0",
                      boundary="periodic", initial=f"Heaviside(x - {left!r}) - Heaviside(x - {right!r})",
                      exact=f"Heaviside({s} - {left!r}) - Heaviside({s} - {right!r})")


REACTION = "u_t = D*u_xx - r*u + f"
CONVECTION = "u_t + a*u_x = D*u_xx + f"
FISHER = "u_t = D*u_xx + r*u*(1 - u) + f"
BURGERS = "u_t + u*u_x = nu*u_xx + f"


def _reaction(r: float) -> Callable[[random.Random], PDEProblem]:
    return lambda rng: text_problem("reaction_diffusion", REACTION,
                                    f"sin(pi*x)*exp(-t) + {round(rng.uniform(0.2, 0.8), 3)!r}*x",
                                    UNIT, 1.0, {"D": 0.5, "r": r})


def _convection(diffusion: float) -> Callable[[random.Random], PDEProblem]:
    return lambda rng: text_problem("convection_diffusion", CONVECTION,
                                    f"exp(-{4 * math.pi**2 * diffusion!r}*t)*sin(2*pi*(x - t) + {_phase(rng)!r})",
                                    UNIT, 1.0, {"a": 1.0, "D": diffusion}, "periodic")


def _fisher(r: float) -> Callable[[random.Random], PDEProblem]:
    return lambda rng: text_problem("fisher_kpp", FISHER,
                                    f"0.5 + 0.25*sin(pi*x + {_phase(rng)!r})*exp(-t)", UNIT, 1.0, {"D": 0.1, "r": r})


def _burgers(nu: float) -> Callable[[random.Random], PDEProblem]:
    return lambda rng: text_problem("burgers", BURGERS,
                                    f"1 + 0.5*sin(2*pi*x + {_phase(rng)!r})*exp(-t)", UNIT, 0.5, {"nu": nu},
                                    "periodic")


def _heat_2d(alpha: float) -> Callable[[random.Random], PDEProblem]:
    return lambda rng: _builtin("heat", f"sin(pi*x)*sin(pi*y)*exp(-{2 * alpha!r}*pi**2*t) + "
                                        f"{round(rng.uniform(0, 1), 3)!r}*x*y", SQUARE, 0.5, {"alpha": alpha})


def _ladder(label: Callable[[float], str], make: Callable[[float], Callable], values, tol=1e-3) -> Callable[[int], Level]:
    """A rung for each level from a knob value; ``values(level)`` gives the knob, ``tol`` may depend on it too."""
    def rung(level: int) -> Level:
        value = values(level)
        return Level(label(value), make(value), tol(value) if callable(tol) else tol)
    return rung


def topics() -> list[Topic]:
    """Every topic the agent explores, built-in methods first.

    The ladders are open-ended: each level turns the knob one notch further (twice the frequency, ten times
    the stiffness, a tolerance ten times tighter, ...) up to ``max_levels``. Where the agent first fails for
    good is the edge of what it can do today.
    """
    return [
        Topic("poisson-frequency", "Poisson：越来越高的频率", "poisson",
              _ladder(lambda k: f"频率 k = {k:g}", _poisson_frequency, lambda i: 2 ** (i + 1)), 10,
              note="解振荡得越快，网格要越细"),
        Topic("poisson-2d", "二维 Poisson：越来越高的频率", "poisson",
              _ladder(lambda k: f"频率 k = {k:g}", _poisson_2d, lambda i: 2 ** i), 7,
              note="二维网格的点数是 n²，最细只到 256"),
        Topic("heat-stiff", "热方程：越来越刚性", "heat",
              _ladder(lambda a: f"α = {a:g}", _heat_stiff, lambda i: 10.0 ** (i - 1)), 7,
              note="α 越大，显式方法的步长被 dx²/2α 卡得越死"),
        Topic("heat-precision", "热方程：越来越严的精度", "heat",
              _ladder(lambda tol: f"精度 {tol:.0e}", lambda tol: _heat_forced, lambda i: 10.0 ** -(3 + i),
                      tol=lambda tol: tol), 8,
              note="精度每严 10 倍，二阶方法的网格要细约 3 倍"),
        Topic("advection-long", "对流：越来越长的时间", "advection",
              _ladder(lambda p: f"转 {p:g} 圈", _advection_long, lambda i: 4 ** i), 6,
              note="时间越长，相位误差积累越多，高阶方法越划算"),
        Topic("wave-frequency", "波动方程：越来越高的频率", "wave",
              _ladder(lambda k: f"频率 k = {k:g}", _wave_frequency, lambda i: 2 ** i), 9),
        Topic("burgers-shock", "无黏 Burgers 激波：越来越严的精度", "burgers_inviscid",
              _ladder(lambda tol: f"L1 精度 {tol:.1g}", lambda tol: _shock(1.0), lambda i: 1e-2 * 10 ** (-i / 2),
                      tol=lambda tol: tol), 7,
              note="间断处 L1 误差只能一阶下降"),
        Topic("advection-square", "对流方波：越来越严的 L1 精度", "advection",
              _ladder(lambda tol: f"L1 精度 {tol:.2g}", lambda tol: _square_wave, lambda i: 0.1 * 0.6 ** i,
                      tol=lambda tol: tol), 8,
              note="间断不能被分辨，又不许出现新的极值"),
        Topic("reaction-diffusion", "反应扩散：越来越刚性的反应项", "reaction_diffusion",
              _ladder(lambda r: f"r = {r:g}", _reaction, lambda i: 2.0 * 10 ** i), 5,
              new_method=True, note="新方程，没有内置方法；r 越大越刚性"),
        Topic("convection-diffusion", "对流扩散：越来越高的 Péclet 数", "convection_diffusion",
              _ladder(lambda d: f"D = {d:g}", _convection, lambda i: 0.1 * 10.0 ** -i), 5,
              new_method=True, note="新方程；扩散越弱越接近纯对流，中心差分越容易振荡"),
        Topic("fisher-kpp", "Fisher–KPP：越来越快的非线性增长", "fisher_kpp",
              _ladder(lambda r: f"r = {r:g}", _fisher, lambda i: 10.0 ** i), 4,
              new_method=True, note="新方程，非线性反应项 r·u(1 − u)"),
        Topic("viscous-burgers", "黏性 Burgers：越来越小的黏性", "burgers",
              _ladder(lambda nu: f"ν = {nu:g}", _burgers, lambda i: 0.05 * 0.3 ** i), 5,
              new_method=True, note="新方程；黏性越小，梯度越陡"),
        Topic("heat-2d", "二维热方程：越来越刚性", "heat",
              _ladder(lambda a: f"α = {a:g}", _heat_2d, lambda i: 0.1 * 10 ** i), 4,
              new_method=True, note="已知方程，新维度：内置热方程方法只有一维"),
    ]


# --- the notebook -------------------------------------------------------------------


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Notebook:
    """What exploration found out, per topic and level, plus the problems the language model proposed.

    Stored as one JSON file, written atomically after each step.
    """

    def __init__(self, path: Path | str | None):
        self.path = Path(path) if path else None
        self.data = {"version": NOTEBOOK_VERSION, "topics": {}, "found": []}
        if self.path is not None and self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    self.data["topics"] = data.get("topics") if isinstance(data.get("topics"), dict) else {}
                    self.data["found"] = data.get("found") if isinstance(data.get("found"), list) else []
            except (OSError, ValueError):
                pass  # a broken notebook starts over; the experience memory still has every episode

    def save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, self.path)

    def topic(self, key: str) -> dict:
        entry = self.data["topics"].setdefault(key, {})
        entry.setdefault("mastered", -1)
        entry.setdefault("levels", {})
        entry.setdefault("visits", 0)
        return entry

    def level(self, key: str, level: int) -> dict:
        entry = self.topic(key)["levels"].setdefault(str(level), {})
        entry.setdefault("tries", 0)
        entry.setdefault("failures", 0)
        return entry

    @property
    def found(self) -> list[dict]:
        return self.data["found"]


def _record(report) -> dict:
    """The parts of a solve report worth remembering about a level."""
    return {
        "status": report.status,
        "method": report.method if report.success else None,
        "n": report.n,
        "error": report.error,
        "error_kind": report.error_kind,
        "solver_runs": report.solver_runs,
        "work": report.work,
        "learned": [o.solver for o in report.learned if o.success],
        "message": "" if report.success else report.message[:300],
        "at": _now(),
    }


# --- choosing the next problem ------------------------------------------------------


@dataclass
class Pick:
    origin: str  # ladder | proposal | retry
    topic: Topic | None
    level: int
    problem: PDEProblem
    tol: float
    label: str
    found: dict | None = None  # the notebook entry of a proposed problem


def _methods_for(agent, problem: PDEProblem) -> list[str]:
    try:
        return sorted(s.name for s in agent.registry.for_problem(agent.equations.complete(problem)))
    except ValueError:
        return []


def _seed(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:12], 16)


def _make(topic: Topic, level: int, visit: int) -> PDEProblem:
    rung = topic.rung(level)
    problem = rung.make(random.Random(_seed(topic.key, level, visit)))
    problem.name = f"explore:{topic.key}:L{level + 1}"
    problem.description = f"{topic.title}（第 {level + 1} 级：{rung.label}）"
    return problem


def topic_state(agent, notebook: Notebook, topic: Topic, can_learn: bool) -> dict:
    """Where the agent stands on a topic: the next level and whether it can try it now."""
    entry = notebook.topic(topic.key)
    mastered = int(entry["mastered"])
    nxt = mastered + 1
    if nxt < topic.max_levels:  # galloping: after easy wins skip ahead, to find the edge in few steps
        nxt = min(mastered + int(entry.get("stride", 1)), topic.max_levels - 1)
    state = {"key": topic.key, "title": topic.title, "levels": topic.max_levels, "mastered": mastered,
             "next": nxt if nxt < topic.max_levels else None, "status": "open", "reason": ""}
    if nxt >= topic.max_levels:
        state.update(status="done", reason="全部学完")
        return state
    probe = _make(topic, nxt, 0)
    methods = _methods_for(agent, probe)
    if not methods and not can_learn:
        state.update(status="needs_llm", reason="没有能解这类题的方法，要接入大模型才能学")
        return state
    rec = notebook.level(topic.key, nxt)
    limit = MAX_TRIES + (1 if can_learn else 0)
    if rec["failures"] >= limit and rec.get("methods") == methods:
        state.update(status="stuck", reason=f"第 {nxt + 1} 级失败了 {rec['failures']} 次；学会新方法后会自动再试")
    return state


def plan(agent, notebook: Notebook, can_learn: bool, chosen: dict[str, int] | None = None,
         only: list[str] | None = None) -> Pick | None:
    """The next ladder problem: an open topic, the least visited first (this session, then overall)."""
    chosen = chosen or {}
    options = []
    for order, topic in enumerate(topics()):
        if only and topic.key not in only:
            continue
        state = topic_state(agent, notebook, topic, can_learn)
        if state["status"] != "open":
            continue
        entry = notebook.topic(topic.key)
        progress = (entry["mastered"] + 1) / topic.max_levels
        options.append(((chosen.get(topic.key, 0), progress, entry.get("last", ""), order), topic, state["next"]))
    if not options:
        return None
    _, topic, level = min(options, key=lambda item: item[0])
    visit = notebook.level(topic.key, level)["tries"]
    problem = _make(topic, level, visit)
    rung = topic.rung(level)
    return Pick("ladder", topic, level, problem, rung.tol, rung.label)


def _retry_found(agent, notebook: Notebook, can_learn: bool) -> Pick | None:
    """A proposed problem that failed before, once the agent's methods for it have changed."""
    for entry in notebook.found:
        if entry.get("status") == "verified":
            continue
        try:
            problem = PDEProblem.from_dict(entry["problem"])
            agent.equations.complete(problem)  # one saved by an earlier version may break the equation's rules
        except (KeyError, TypeError, ValueError):
            continue
        methods = _methods_for(agent, problem)
        if not methods and not can_learn:
            continue
        if entry.get("failures", 0) >= MAX_TRIES + (1 if can_learn else 0) and entry.get("methods") == methods:
            continue
        return Pick("retry", None, 0, problem, float(entry["tol"]), entry.get("title", ""), entry)
    return None


# --- problems proposed by the language model ------------------------------------------


def context_for_proposal(agent, notebook: Notebook) -> str:
    """What the agent can already do, for the model to propose something just beyond it."""
    lines = ["Topics explored so far (level reached / levels):"]
    for topic in topics():
        entry = notebook.topic(topic.key)
        mastered = entry["mastered"]
        reached = topic.rung(mastered).label if mastered >= 0 else "none"
        lines.append(f"- {topic.title} [{topic.kind}]: {mastered + 1}/{topic.max_levels}, hardest solved: {reached}")
    lines.append("Equation kinds the agent knows: " + ", ".join(f"{eq.kind} ({eq.form})" for eq in agent.equations))
    lines.append("Methods: " + ", ".join(s.name for s in agent.registry if s.kind != "ode"))
    if notebook.found:
        lines.append("Problems already proposed (do not repeat):")
        for entry in notebook.found[-15:]:
            p = entry.get("problem", {})
            lines.append(f"- {entry.get('title', '')}: {p.get('equation') or p.get('kind')}, exact {p.get('exact')}, "
                         f"tol {entry.get('tol')}, result {entry.get('status')}")
    return "\n".join(lines)


_KIND = re.compile(r"[^a-z0-9_]+")


def problem_from_proposal(data: dict, equations: EquationBook) -> tuple[PDEProblem, float]:
    """A verifiable problem from a model's proposal: the source is computed here from the exact solution.

    Raises ``ValueError`` when the proposal cannot be checked (no exact solution, an ODE, a bad domain,
    an exact solution that is not finite on the domain).
    """
    p = data.get("problem")
    if not isinstance(p, dict):
        raise ValueError("the proposal has no problem")
    kind = _KIND.sub("_", str(p.get("kind", "")).strip().lower()).strip("_")
    if not kind or kind == "ode" or not kind[0].isalpha():
        raise ValueError("kind must name a PDE, e.g. reaction_diffusion")
    exact = str(p.get("exact") or "").strip()
    if not exact:
        raise ValueError("the problem needs a closed-form exact solution, so that the answer can be verified")
    domain = [(float(d["lower"]), float(d["upper"])) for d in p.get("domain") or []]
    if not 1 <= len(domain) <= 2:
        raise ValueError("use a 1-D interval or a 2-D rectangle")
    t_final = float(p.get("t_final") or 0.0)
    t_final = t_final if t_final > 0 else None
    if t_final is not None and t_final > 100:
        raise ValueError("t_final must be at most 100")
    coefficients = {str(c["name"]): float(c["value"]) for c in p.get("coefficients") or []}
    boundary = p.get("boundary") if p.get("boundary") in ("dirichlet", "periodic") else "dirichlet"
    try:
        tol = float(data.get("tol") or 1e-3)
    except (TypeError, ValueError):
        tol = 1e-3
    tol = min(1e-1, max(1e-6, tol)) if math.isfinite(tol) else 1e-3
    title = str(data.get("title") or "").strip()[:80]
    eq = equations.get(kind)
    if eq is not None:
        coefficients = {k: v for k, v in coefficients.items() if k in eq.defaults}
        if (eq.time_order > 0) != (t_final is not None):
            raise ValueError(f"{kind} {'needs' if eq.time_order else 'has no'} t_final")
        problem = manufactured_problem(eq, exact, domain, t_final, coefficients, boundary)
    else:
        problem = text_problem(kind, str(p.get("equation") or ""), exact, domain, t_final, coefficients, boundary)
    _check_finite(problem)
    # the equation's own rules (heat needs alpha > 0, ...) before the proposal is ever written down: a bad one
    # used to be saved first, then crash agent.solve on every restart of exploration (v3.1.1)
    equations.complete(problem)
    problem.name = "explore:proposal"
    problem.description = title
    return problem, tol


def _check_finite(problem: PDEProblem) -> None:
    exact, source = problem.fn("exact"), problem.fn("source")
    xs = np.linspace(*problem.domain[0], 17)
    ys = np.linspace(*problem.domain[1], 17) if problem.dim > 1 else np.array([0.0])
    ts = np.linspace(0.0, problem.t_final, 5) if problem.t_final else np.array([0.0])
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    with np.errstate(all="ignore"):
        for t in ts:
            for f in (exact, source):
                values = np.broadcast_to(np.asarray(f(gx, gy, t), dtype=float), gx.shape)
                if not np.all(np.isfinite(values)) or np.max(np.abs(values)) > 1e8:
                    raise ValueError("the exact solution or its source is not finite (or huge) on the domain")


def _problem_key(problem: PDEProblem) -> str:
    data = problem.to_dict()
    data.pop("name", None)
    data.pop("description", None)
    data.pop("source", None)
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:16]


def propose(agent, notebook: Notebook, attempts: int = 2) -> Pick:
    """Ask the language model for one new, harder problem (raises ``LLMError`` or ``ValueError``)."""
    from .llm import LLMError

    context = context_for_proposal(agent, notebook)
    known = {e.get("key") for e in notebook.found}
    feedback = ""
    for attempt in range(attempts):
        data = agent.brain.propose_problem(context + feedback)
        try:
            problem, tol = problem_from_proposal(data, agent.equations)
            key = _problem_key(problem)
            if key in known:
                raise ValueError("this problem was proposed before")
        except (ValueError, KeyError, TypeError) as exc:
            if attempt + 1 == attempts:
                raise LLMError(f"大模型出的题没法用：{exc}") from exc
            feedback = f"\n\nYour last proposal was rejected: {exc}. Propose a different, valid problem."
            continue
        entry = {"key": key, "title": problem.description or problem.kind, "why": str(data.get("why", ""))[:400],
                 "tol": tol, "problem": problem.to_dict(), "status": "new", "tries": 0, "failures": 0,
                 "at": _now()}
        notebook.found.append(entry)
        del notebook.found[:-MAX_FOUND]
        return Pick("proposal", None, 0, problem, tol, entry["title"], entry)
    raise AssertionError("unreachable")


# --- a session ------------------------------------------------------------------------


@dataclass
class ExploreStep:
    origin: str
    topic: str | None
    title: str
    level: int | None  # 1-based
    levels: int | None
    label: str
    tol: float
    status: str  # verified | candidate | failed
    method: str | None = None
    n: int | None = None
    error: float | None = None
    error_kind: str = "exact"
    solver_runs: int = 0
    work: float = 0.0
    seconds: float = 0.0
    learned: list[str] = field(default_factory=list)
    message: str = ""
    climbed: bool = False  # this step mastered a new level
    equation: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    def line(self) -> str:
        where = f"{self.title} 第 {self.level}/{self.levels} 级（{self.label}）" if self.level else f"新题：{self.title}"
        if self.status == "verified":
            text = f"{where}：用 {self.method}（n = {self.n}）达到 {self.tol:.2g}"
        elif self.status == "candidate":
            text = f"{where}：得到候选解，但验证没完成"
        else:
            text = f"{where}：没解出来（{self.message[:120]}）"
        if self.learned:
            text += f"；学会了 {', '.join(self.learned)}"
        return text


def explore(agent, steps: int = 4, learn: bool | None = None, propose_new: int | None = None,
            only: list[str] | None = None, time_limit: float | None = None) -> Iterator[ExploreStep]:
    """Run ``steps`` exploration steps, yielding each as it finishes.

    ``learn``: let the language model write new methods (default: when the agent has a brain).
    ``propose_new``: how many of the steps are problems the language model proposes (default 1 with a brain,
    else 0); they come after the ladder steps, or earlier when every ladder is done or stuck.
    """
    can_learn = agent.brain is not None if learn is None else bool(learn and agent.brain is not None)
    # proposing needs the language model, not the permission to learn methods (v3.1.1: learn=False with
    # propose_new=2 silently proposed nothing)
    has_brain = agent.brain is not None
    proposals = (1 if can_learn else 0) if propose_new is None else (max(0, int(propose_new)) if has_brain else 0)
    notebook = Notebook(Path(agent.home) / "explore.json" if agent.memory.update else None)
    chosen: dict[str, int] = {}
    started = time.monotonic()
    for index in range(max(0, int(steps))):
        if time_limit is not None and time.monotonic() - started > time_limit:
            return
        ladder_left = steps - index - proposals
        pick = None
        if ladder_left > 0:
            pick = plan(agent, notebook, can_learn, chosen, only) or _retry_found(agent, notebook, can_learn)
        if pick is None and proposals > 0 and not only:
            agent._emit("explore", "请大模型出一道更难的新题")
            proposals -= 1
            try:
                pick = propose(agent, notebook)
            except Exception as exc:  # the model failing to propose is a step without a problem, not a crash
                yield ExploreStep("proposal", None, "大模型出题", None, None, "", 0.0, "failed",
                                  message=str(exc)[:300])
                continue
            notebook.save()
        if pick is None:
            return
        yield _run(agent, notebook, pick, can_learn, chosen)


def _run(agent, notebook: Notebook, pick: Pick, can_learn: bool, chosen: dict[str, int]) -> ExploreStep:
    where = (f"{pick.topic.title} 第 {pick.level + 1}/{pick.topic.max_levels} 级：{pick.label}" if pick.topic
             else f"新题：{pick.label}")
    agent._emit("explore", f"自我探索 → {where}（精度 {pick.tol:g}）")
    started = time.perf_counter()
    report = agent.solve(pick.problem, pick.tol, learn=can_learn)
    seconds = time.perf_counter() - started
    record = {**_record(report), "tol": pick.tol, "seconds": round(seconds, 3)}
    methods = _methods_for(agent, pick.problem)
    climbed = False
    if pick.topic is not None:
        topic = pick.topic
        entry = notebook.topic(topic.key)
        rec = notebook.level(topic.key, pick.level)
        rec["tries"] += 1
        rec["label"] = pick.label
        rec["last"] = record
        if report.status == "verified":
            rec["solved"] = record
            if pick.level > entry["mastered"]:
                entry["mastered"] = pick.level
                climbed = True
            # easy (a run or two, nothing learned): the next jump is twice as far, up to SKIP_MAX levels
            easy = report.solver_runs <= EASY_RUNS and not record["learned"]
            entry["stride"] = min(SKIP_MAX, 2 * int(entry.get("stride", 1))) if easy else 1
        else:
            rec["failures"] += 1
            rec["methods"] = methods
            entry["stride"] = 1  # a jump too far: go back to the level right above the last one solved
        entry["visits"] += 1
        entry["last"] = record["at"]
        chosen[topic.key] = chosen.get(topic.key, 0) + 1
    else:
        found = pick.found
        found["tries"] = found.get("tries", 0) + 1
        found["last"] = record
        if report.status == "verified":
            found["status"] = "verified"
            found["solved"] = record
            climbed = True
        else:
            found["status"] = report.status
            found["failures"] = found.get("failures", 0) + 1
            found["methods"] = methods
    notebook.save()
    return ExploreStep(
        origin=pick.origin, topic=pick.topic.key if pick.topic else None,
        title=pick.topic.title if pick.topic else pick.label, level=pick.level + 1 if pick.topic else None,
        levels=pick.topic.max_levels if pick.topic else None, label=pick.label, tol=pick.tol, status=report.status,
        method=record["method"], n=report.n, error=report.error, error_kind=report.error_kind,
        solver_runs=report.solver_runs, work=report.work, seconds=round(seconds, 3), learned=record["learned"],
        message=record["message"], climbed=climbed, equation=pick.problem.equation or pick.problem.kind,
    )


# --- what the notebook says ---------------------------------------------------------------


def summary(agent, can_learn: bool | None = None) -> dict:
    """The notebook for people: per topic the level reached and the method that solved each level."""
    can_learn = agent.brain is not None if can_learn is None else can_learn
    notebook = Notebook(Path(agent.home) / "explore.json" if agent.memory.update else None)
    rows = []
    for topic in topics():
        state = topic_state(agent, notebook, topic, can_learn)
        entry = notebook.topic(topic.key)
        levels = []
        for i in range(topic.max_levels):
            rung = topic.rung(i)
            rec = entry["levels"].get(str(i), {})
            solved = rec.get("solved")
            levels.append({"level": i + 1, "label": rung.label, "tol": rung.tol, "tries": rec.get("tries", 0),
                           "failures": rec.get("failures", 0),
                           "method": solved.get("method") if solved else None,
                           "n": solved.get("n") if solved else None,
                           "error": solved.get("error") if solved else None,
                           "work": solved.get("work") if solved else None,
                           "learned": solved.get("learned", []) if solved else [],
                           "last_status": (rec.get("last") or {}).get("status")})
        rows.append({**state, "mastered": entry["mastered"] + 1, "next": None if state["next"] is None
                     else state["next"] + 1, "note": topic.note, "kind": topic.kind, "new_method": topic.new_method,
                     "visits": entry.get("visits", 0), "levels_detail": levels})
    found = [{"title": e.get("title"), "why": e.get("why"), "tol": e.get("tol"), "status": e.get("status"),
              "tries": e.get("tries", 0), "equation": e.get("problem", {}).get("equation") or e.get("problem", {}).get("kind"),
              "exact": e.get("problem", {}).get("exact"),
              "method": (e.get("solved") or {}).get("method"), "n": (e.get("solved") or {}).get("n"),
              "learned": (e.get("solved") or {}).get("learned", [])} for e in notebook.found]
    mastered = sum(r["mastered"] for r in rows)
    total = sum(r["levels"] for r in rows)
    return {"topics": rows, "found": found, "mastered": mastered, "total": total,
            "file": str(notebook.path) if notebook.path else None}


def explore_job(agent, options: dict) -> dict:
    """An exploration session for the web app's job runner: the steps, the skills learned and the new notebook."""
    steps = []
    for step in explore(agent, int(options.get("steps", 3)), learn=bool(options.get("learn")),
                        propose_new=options.get("propose"), only=options.get("only")):
        steps.append(step.to_dict())
        agent._emit("explore_step", ("✓ " if step.status == "verified" else "✗ ") + step.line(), step=step.to_dict())
    learned = sorted({name for step in steps for name in step["learned"]})
    return {"steps": steps, "learned": learned, "summary": summary(agent, bool(options.get("learn")))}
