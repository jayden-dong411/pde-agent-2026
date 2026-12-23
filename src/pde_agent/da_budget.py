"""Compute and sensors on one budget: is refining the LF model or adding a sensor worth more right now? (v3.8.0)

The v3.0 agent decides by a fixed rule: refine the LF grid while doubling it still moves the LF field, then ask
for a sensor. It never weighs the two, never adds a sensor itself, and spends rounds, not seconds. Here the agent
gets a ``Budget``: compute seconds and a number of sensors that may still be placed (and read: ``measure``).
Every round it

1. assimilates and judges (the verdict of the problem's kind); VERIFIED ends it;
2. lists what it could do next (``Option``): refine the LF grid, or add the sensor ``active_sensing`` /
   ``convection_sensing`` recommends, each with the error it expects afterwards and what it costs;
3. picks the option with the largest expected gain per share of budget used:
   ``log(predicted now / expected after) / (seconds / seconds budget + sensors / sensor budget)``, among the
   options the budget left can pay for and that are expected to help; with no such option it stops and says why.

Expected errors:

- 1-D heat, both options are look-aheads of the verdict's own posterior (no truth, no extra fit):
  a sensor by the Kalman update of the posterior with that sensor's readings (``recommend``'s
  ``predicted_after``); a refinement by re-running the empirical-Bayes prior scale with the LF field of the
  doubled grid as background (the verdict's predicted error moves with that scale: a coarse LF background makes
  the readings disagree with it, which widens the prior the verdict uses).
- Convection (``rayleigh_benard``): a refined filter cannot be had without running it, and v3.5.0 found the
  ensemble's own sensor gain G(s) not predictive. Both come from measured ratios of predicted error after /
  before (``CONVECTION_PRIORS``, set from this version's synthetic runs), shrunk toward what this machine's
  assimilation memory has seen for the same action (``learned_ratio``). Unlike the v3.3.0 agent, refining is
  offered with holes too (it measured x0.73 there, against about x0.96 for a sensor), at a smaller expected gain
  than with full coverage; as in v3.3.0 only when the finer LF can run the true Ra.

Costs: the seconds of the round just run, times the expected growth for a refinement (measured per kind);
a sensor uses one sensor of the budget plus one more round at the same grid.

Every other equation (v4.0.0): the generic routes pick their own grid while they run, so there is one option, a sensor where
the route itself advises it, with the error it expects from it. Seconds are watched between rounds; a flow stops within one.

Without ``measure`` (the sensors cannot be read here) the sensor option is still priced: when it is the best
next step the agent stops and recommends it, with the error it expects; that is the request a person acts on.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np

from .identifiability import CANDIDATE, SAFETY, UNVERIFIED, VERIFIED

MIN_GAIN = 0.02  # log(predicted now / expected after) below this: not worth anything
# measured seconds of a round after doubling the LF grid (convection 64 -> 128: 12.0x covered, 11.0x with holes)
REFINE_GROWTH = {"heat": 1.3, "rayleigh_benard": 11.5}
# convection: measured ratios predicted-after / predicted-before, geometric means over the 8 synthetic Ra 1e6
# cases of ``eval --da --schedule --convection`` (4 covered, 4 with holes). Refining 64 -> 128: x0.28 covered
# (true error x0.12, 3/4 VERIFIED), x0.73 with holes (true x0.59); one geometric-hole sensor: x1.01 covered,
# x1.10 with holes, two: x0.92 / x0.93, i.e. about x0.96 a sensor
CONVECTION_PRIORS = {"refine": 0.28, "refine_holes": 0.73, "sensor": 0.96}
PRIOR_WEIGHT = 3.0  # the prior ratio counts as this many observed actions when the memory has some
CONVECTION_MAX_N = 128  # the finest convection LF the agent refines to (v3.3.0)


@dataclass
class Budget:
    """What the agent may spend: ``seconds`` of compute (None: no limit, compute is then nearly free next to a
    sensor) and ``sensors`` more sensors (each one also needs ``measure`` to be read)."""

    seconds: float | None = None
    sensors: int = 0
    goal: str = "verified"  # verified: spend sensors only while they can still make it VERIFIED; error: the lowest error

    def __post_init__(self):
        if self.goal not in ("verified", "error"):
            raise ValueError("goal must be verified or error")
        if self.seconds is not None and not (math.isfinite(float(self.seconds)) and float(self.seconds) > 0):
            raise ValueError("the compute budget must be a positive number of seconds")
        if int(self.sensors) < 0:
            raise ValueError("the sensor budget must be >= 0")
        self.sensors = int(self.sensors)

    def share(self, seconds: float, sensors: int) -> float:
        """The share of the budget an action uses (compute share + sensor share)."""
        s = 0.0
        if self.seconds is not None:
            s += seconds / float(self.seconds)
        else:
            s += 1e-3 * seconds  # unlimited compute: nearly free, still not entirely
        if sensors:
            s += sensors / max(self.sensors, 1)
        return s

    def to_dict(self) -> dict:
        return {"seconds": self.seconds, "sensors": self.sensors, "goal": self.goal}


@dataclass
class Spent:
    seconds: float = 0.0
    sensors: int = 0

    def to_dict(self) -> dict:
        return {"seconds": self.seconds, "sensors": self.sensors}


@dataclass
class Option:
    """One thing the agent could do next, with what it expects and what it costs."""

    kind: str  # refine | sensor
    expected: float  # the predicted error expected afterwards
    seconds: float  # expected compute
    sensors: int = 0
    where: object = None  # the new grid (refine) or the sensor position
    why: str = ""
    gain: float = 0.0  # log(predicted now / expected)
    share: float = 0.0  # of the budget
    affordable: bool = True

    @property
    def value(self) -> float:
        return self.gain / max(self.share, 1e-12)

    def to_dict(self) -> dict:
        where = self.where
        if isinstance(where, np.ndarray):
            where = where.tolist()
        return {"kind": self.kind, "expected": self.expected, "seconds": self.seconds, "sensors": self.sensors,
                "where": where, "why": self.why, "gain": self.gain, "share": self.share, "value": self.value,
                "affordable": self.affordable}

    def text(self) -> str:
        what = f"加密 LF 到 {self.where}" if self.kind == "refine" else f"在 {_fmt_where(self.where)} 补一个传感器"
        return (f"{what}：预计误差估计 → {self.expected:.3g}，花 {self.seconds:.1f} 秒"
                + (f" + {self.sensors} 个传感器" if self.sensors else "") + f"，占预算 {self.share:.0%}，"
                f"每份预算的收益 {self.value:.2f}" + ("" if self.affordable else "（预算付不起）"))


def demo_measure(case, already: int = 0, tell: Callable[[object], None] | None = None) -> Callable:
    """For a demo or an exam: ``measure(obs, where)`` that reads a new noisy sensor from the hidden truth of ``case``
    (``already``: how many were added before, so that the same position gives the same readings again)."""
    count = [int(already)]

    def measure(obs, where):
        k, count[0] = count[0], count[0] + 1
        if tell is not None:
            tell(where)
        if case.problem.dim == 1:
            from .da_eval import with_sensor

            return with_sensor(case, obs, float(where), added=k)
        point = (float(where[0]), float(where[1]))
        if case.problem.kind == "kolmogorov":
            from .da_eval import with_sensor_2d

            return with_sensor_2d(case, obs, *point, added=k)
        return case.with_sensor(obs, point, seed=k)

    return measure


def _fmt_where(where) -> str:
    if where is None:
        return "?"
    if np.ndim(where) == 0:
        return f"x = {float(where):.3g}"
    return "(" + ", ".join(f"{float(v):.2f}" for v in where) + ")"


def price(options: list[Option], predicted: float, budget: Budget, spent: Spent) -> list[Option]:
    """Fill in each option's gain, budget share and whether what is left can pay for it."""
    for o in options:
        o.gain = math.log(max(predicted, 1e-300) / max(o.expected, 1e-300)) if o.expected > 0 else 0.0
        o.share = budget.share(o.seconds, o.sensors)
        left_s = None if budget.seconds is None else float(budget.seconds) - spent.seconds
        o.affordable = (left_s is None or o.seconds <= left_s) and spent.sensors + o.sensors <= budget.sensors
    return options


POLICIES = ("schedule", "rules", "sensors")  # the exam's baselines: v3.0's fixed rule, sensors only


def choose(options: list[Option], policy: str = "schedule", refine_needed: bool | None = None) -> Option | None:
    """The option to take. ``schedule``: the affordable option with the largest gain per share of budget, if any
    is expected to help. The exam's baselines: ``rules`` (v3.0/v3.3: refine while the LF model has not converged
    (``refine_needed``), then add sensors), ``sensors`` (never refine, add sensors)."""
    if policy == "schedule":
        good = [o for o in options if o.affordable and o.gain >= MIN_GAIN]
        return max(good, key=lambda o: o.value) if good else None
    if policy not in POLICIES:
        raise ValueError(f"policy must be one of {POLICIES}")
    refine = next((o for o in options if o.kind == "refine" and o.affordable), None)
    sensor = next((o for o in options if o.kind == "sensor" and o.affordable), None)
    if policy == "rules" and refine is not None and refine_needed:
        return refine
    return sensor


@dataclass
class BudgetRound:
    lf_n: int
    sensors: int
    state: str
    predicted: float | None
    seconds: float
    options: list[Option] = field(default_factory=list)
    chosen: str | None = None
    reach: float | None = None  # the predicted error the whole budget left could reach (1-D)
    covered: bool | None = None  # convection: the sensors cover the box (refining is worth less with holes)

    def to_dict(self) -> dict:
        return {"lf_n": self.lf_n, "sensors": self.sensors, "state": self.state, "predicted": self.predicted,
                "seconds": self.seconds, "options": [o.to_dict() for o in self.options], "chosen": self.chosen,
                "reach": self.reach, "covered": self.covered}


@dataclass
class BudgetReport:
    """What the agent did on its budget: the last answer, its verdict, every round and why it stopped."""

    state: str
    action: str  # done | request_sensor | out_of_budget | model_mismatch | no_gain
    result: object
    verdict: object
    obs: object  # the readings at the end (the added sensors included)
    lf_n: int
    budget: Budget
    spent: Spent
    rounds: list[BudgetRound] = field(default_factory=list)
    added: list = field(default_factory=list)  # positions of the sensors the agent added
    reasons: list[str] = field(default_factory=list)
    next_step: Option | None = None  # what it would do with more budget (the request, when sensors ran out)
    runtime: float = 0.0
    posterior: object = field(default=None, repr=False)  # 1-D heat: the verdict's

    @property
    def predicted(self) -> float | None:
        return self.rounds[-1].predicted if self.rounds else None

    def as_report(self, problem, tol: float | None = None):
        """v4.0.0: the same answer as a ``da_agent.DAReport`` (what the page draws), with this budget's rounds and text."""
        from .da_agent import DAReport, DARound
        from .verdict_calibration import verdict_window

        view = problem.for_solver()
        inner = self.result if isinstance(self.result, DAReport) else None
        rounds = [DARound(r.lf_n, r.state, r.predicted, None, None, None,
                          f"{r.sensors} 个传感器，{r.seconds:.1f} 秒" + (f"；{r.chosen}" if r.chosen else "")) for r in self.rounds]
        if inner is not None:
            report = replace(inner, state=self.state, action=self.action, rounds=rounds, reasons=self.reasons + inner.reasons)
        elif self.result is None:
            raise ValueError("预算太少，一轮都没算完：" + "；".join(self.reasons))
        elif view.kind == "rayleigh_benard":
            v = self.verdict
            report = DAReport(view, tol if tol is not None else 0.0, self.state, self.action, self.result, rounds=rounds,
                              reasons=list(self.reasons), lf_n=self.lf_n, window=v.get("window"), scales=v.get("scales"))
        else:
            report = DAReport(view, 0.1 if tol is None else tol, self.state, self.action, self.result, self.verdict,
                              self.posterior, rounds=rounds, reasons=list(self.reasons), lf_n=self.lf_n,
                              window=verdict_window("heat", t_final=float(view.t_final)))
        if self.next_step is not None and self.next_step.kind == "sensor":
            from .generic_verdict import NextSensor

            o, at = self.next_step, np.atleast_1d(np.asarray(self.next_step.where, dtype=float))
            report.recommendation = NextSensor(float(at[0]), self.predicted, o.expected, o.why,
                                               float(at[1]) if at.size > 1 else None)
        elif self.action != "request_sensor":
            report.recommendation = None
        report.runtime = self.runtime
        report.budget = self
        return report

    def text(self) -> str:
        from .da_agent import ACTION_NAMES
        from .identifiability import STATE_NAMES

        b = self.budget
        lines = [f"判定：{STATE_NAMES.get(self.state, self.state)}；下一步：{ACTION_NAMES.get(self.action, self.action)}",
                 f"  预算：计算 {'不限' if b.seconds is None else f'{b.seconds:g} 秒'}，传感器 {b.sensors} 个；"
                 f"用了 {self.spent.seconds:.1f} 秒、{self.spent.sensors} 个传感器"]
        for k, r in enumerate(self.rounds, start=1):
            pred = "–" if r.predicted is None else f"{r.predicted:.3g}"
            lines.append(f"  第 {k} 轮：LF {r.lf_n}，{r.sensors} 个传感器，{STATE_NAMES.get(r.state, r.state)}，"
                         f"误差估计 {pred}，{r.seconds:.1f} 秒" + (f" → {r.chosen}" if r.chosen else ""))
            for o in r.options:
                lines.append(f"      · {o.text()}")
        lines += [f"  · {r}" for r in self.reasons]
        if self.next_step is not None:
            lines.append(f"  再给预算的话下一步：{self.next_step.text()}")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {"state": self.state, "action": self.action, "lf_n": self.lf_n, "budget": self.budget.to_dict(),
                "spent": self.spent.to_dict(), "rounds": [r.to_dict() for r in self.rounds],
                "added": [np.asarray(p).tolist() if np.ndim(p) else float(p) for p in self.added],
                "reasons": self.reasons, "next_step": None if self.next_step is None else self.next_step.to_dict(),
                "runtime": self.runtime, "predicted": self.predicted}


# --- 1-D heat: look-aheads of the verdict's posterior ------------------------------------------------------


def refine_lookahead(problem, obs, result, lf_n: int, lf_coefficients: dict | None, options: dict,
                     tol: float) -> float:
    """The verdict's predicted error if the LF grid were ``lf_n`` (doubled), with no new fit: the empirical-Bayes
    prior scale is recomputed with that LF field as the background, and the posterior error follows it."""
    from dataclasses import replace

    from .assimilate import low_fidelity
    from .identifiability import PRIOR_SLACK, posterior, prior_scale

    view = problem.for_solver()
    lf = low_fidelity(view, result.times, lf_n, lf_coefficients)
    trial = replace(result, lf=lf.on(result.x))
    base = posterior(view, obs, trial, options)
    _, high = prior_scale(view, obs, trial, options, post=base, upper=PRIOR_SLACK)
    judged = posterior(view, obs, trial, {**options, "sigma_b": options["sigma_b"] * high})
    return judged.predicted_error(result.u)


def reachable(judged, mean: np.ndarray, obs, sensors: int, count: int = 49) -> float:
    """The smallest predicted error ``sensors`` more sensors can be expected to reach: greedy, each one where the
    Kalman update of the verdict's posterior lowers the predicted error most, the next one after it."""
    from dataclasses import replace

    from .active_sensing import candidates

    post = judged
    times = np.unique(np.round(obs.times, 12))
    sigma = float(np.median(post.sigma))
    taken = list(np.unique(np.round(obs.coords[:, 0], 12)))
    best = post.predicted_error(mean)
    for _ in range(int(sensors)):
        xs = candidates(post, np.asarray(taken), count)
        if xs.size == 0:
            break
        trials = [(post.predicted_error(mean, C), x, C) for x in xs
                  for C in [post.updated(post.readings_matrix([x], times), sigma)]]
        best, x, C = min(trials, key=lambda t: t[0])
        post = replace(post, C=C)
        taken.append(x)
    return best


def _heat(problem, obs, tol, budget: Budget, measure, lf_coefficients, options, start_lf_n, say,
          policy: str = "schedule") -> BudgetReport:
    from .active_sensing import recommend
    from .assimilate import DEFAULTS
    from .da_agent import DONE, MISFIT_BAD, MODEL_MISMATCH, OUT_OF_BUDGET, REQUEST_SENSOR
    from .identifiability import assess, posterior

    opts = {**DEFAULTS, **(options or {})}
    lf_n = max(2, min(int(start_lf_n or opts.get("lf_n") or DEFAULTS["lf_n"]), int(opts["n"])))
    spent, rounds, added, reasons = Spent(), [], [], []
    action, nxt = OUT_OF_BUDGET, None
    result = verdict = None
    while True:
        say("assimilate", f"第 {len(rounds) + 1} 轮：LF {lf_n}，{len(obs.sensors())} 个传感器")
        t0 = time.perf_counter()
        result, verdict, judged = assess(problem, obs, tol, lf_coefficients, {**opts, "lf_n": lf_n})
        ev = verdict.evidence
        seconds = time.perf_counter() - t0
        spent.seconds += seconds
        r = BudgetRound(lf_n, int(len(obs.sensors())), verdict.state, ev.predicted, seconds)
        rounds.append(r)
        if verdict.state == VERIFIED:
            action = DONE
            break
        if ev.misfit > MISFIT_BAD or ev.residual > 1e-3 or ev.boundary > 1e-3:
            action = MODEL_MISMATCH
            reasons.append(f"读数只拟合到 {ev.misfit:.3g} 倍噪声：模型和数据对不上，加密和补测都不该花预算")
            break
        t1 = time.perf_counter()
        options_now: list[Option] = []
        if 2 * lf_n <= int(opts["n"]):
            expected = refine_lookahead(problem, obs, result, 2 * lf_n, lf_coefficients, {**opts, "lf_n": lf_n}, tol)
            options_now.append(Option("refine", expected, seconds * REFINE_GROWTH["heat"], 0, 2 * lf_n,
                                      "后验前瞻：用加密后的 LF 当背景重估先验尺度"))
        try:
            own = posterior(problem, obs, result, {**opts, "lf_n": lf_n})
            rec = recommend(own, result.u, obs, r_need=ev.r_need, report=judged)
            options_now.append(Option("sensor", rec.predicted_after, seconds, 1, rec.x,
                                      "后验前瞻：加上这个传感器的读数做一次卡尔曼更新"))
        except ValueError as exc:  # no free position left
            reasons.append(str(exc))
        r.options = price(options_now, ev.predicted, budget, spent)
        if policy == "schedule" and measure is not None and budget.goal == "verified":
            # v3.8.0: spend sensors only when they can still make the answer VERIFIED: the whole sensor budget
            # left, placed greedily (and the refinement, if it is expected to help) must reach SAFETY x tol
            left = budget.sensors - spent.sensors
            refine = next((o for o in r.options if o.kind == "refine"), None)
            factor = min(1.0, refine.expected / ev.predicted) if refine is not None and ev.predicted > 0 else 1.0
            reach = reachable(judged, result.u, obs, left) * factor if left > 0 else ev.predicted * factor
            r.reach = reach
            if reach > SAFETY * tol:
                for o in r.options:
                    if o.kind == "sensor":
                        o.affordable = False
                        if left > 0:
                            o.why += f"；可是把剩下 {left} 个传感器都补上，预计也只到 {reach:.3g} > {SAFETY * tol:.3g}，判不了可信：先不花"
        spent.seconds += time.perf_counter() - t1  # looking ahead is part of the bill
        needed = None
        if policy == "rules" and 2 * lf_n <= int(opts["n"]):
            from .da_agent import LF_REFINE, lf_change

            needed = lf_change(problem, lf_n, lf_coefficients, {**opts, "lf_n": lf_n}) > LF_REFINE * tol
        pick = choose(r.options, policy, needed)
        if pick is not None and pick.kind == "sensor" and measure is None:
            pick, nxt, action = None, pick, REQUEST_SENSOR
            reasons.append("补测最划算，但这里读不到新传感器：请按建议补测")
            break
        if pick is None:
            helpful = [o for o in r.options if o.gain >= MIN_GAIN]
            nxt = max(helpful, key=lambda o: o.value) if helpful else None
            if nxt is not None:
                action = REQUEST_SENSOR if nxt.kind == "sensor" else OUT_OF_BUDGET
                reasons.append("预算付不起下一步" + ("（传感器用完了）" if nxt.kind == "sensor" else "（计算时间不够）"))
            else:
                action = REQUEST_SENSOR if not added and measure is None else OUT_OF_BUDGET
                reasons.append("加密和补测都预计帮不上忙了（预计收益 < 2%）：停在这里")
            break
        r.chosen = pick.text()
        say("decide", r.chosen)
        if pick.kind == "refine":
            lf_n = int(pick.where)
        else:
            obs = measure(obs, pick.where)
            added.append(pick.where)
            spent.sensors += 1
    return BudgetReport(verdict.state, action, result, verdict, obs, lf_n, budget, spent, rounds, added, reasons, nxt,
                        posterior=judged)


# --- convection: measured ratios, learned from the memory --------------------------------------------------


def learned_ratio(memory, kind: str, signature: str | None = None) -> float:
    """The expected ratio predicted-after / predicted-before of an action on convection: the prior
    (``CONVECTION_PRIORS``) shrunk toward the geometric mean of what the memory has seen (``budget_actions``)."""
    prior = CONVECTION_PRIORS[kind]
    seen = []
    for e in getattr(memory, "episodes", []) or []:
        if signature is not None and e.get("signature") != signature:
            continue
        for a in e.get("budget_actions", []) or []:
            b, c = a.get("before"), a.get("after")
            if a.get("kind") == kind and b and c and b > 0 and c > 0:
                seen.append(math.log(c / b))
    if not seen:
        return prior
    return math.exp((PRIOR_WEIGHT * math.log(prior) + sum(seen)) / (PRIOR_WEIGHT + len(seen)))


def _convection(problem, obs, tol, budget: Budget, measure, options, start_lf_n, memory, say,
                policy: str = "schedule") -> BudgetReport:
    from .convection_da import TOL as CTOL
    from .convection_da import AssimilationFailed, assimilate_convection, coefficients, ra_cap
    from .da_agent import DONE, MODEL_MISMATCH, OUT_OF_BUDGET, REQUEST_SENSOR, _convection_grid

    tol = CTOL if tol is None else float(tol)
    opts = dict(options or {})
    lf_n = int(start_lf_n or opts.pop("lf_n", None) or 64)
    signature = problem.signature()
    spent, rounds, added, reasons = Spent(), [], [], []
    action, nxt = OUT_OF_BUDGET, None
    result = verdict = None
    best = None
    while True:
        say("assimilate", f"第 {len(rounds) + 1} 轮：LF {lf_n}×{lf_n // 2 + 1}，{len(obs.sensors())} 个浮力传感器")
        t0 = time.perf_counter()
        run_opts = {**opts, **_convection_grid(lf_n)}
        if budget.seconds is not None:
            run_opts["time_budget"] = max(1.0, float(budget.seconds) - spent.seconds)
        try:
            res = assimilate_convection(problem, obs, "mf_enkf", run_opts, verify=True, tol=tol)
        except AssimilationFailed as exc:
            spent.seconds += time.perf_counter() - t0
            reasons.append(f"LF {lf_n} 这一轮没算完：{exc}")
            rounds.append(BudgetRound(lf_n, int(len(obs.sensors())), UNVERIFIED, None, time.perf_counter() - t0))
            action = OUT_OF_BUDGET
            break
        seconds = time.perf_counter() - t0
        spent.seconds += seconds
        v = res.info["verdict"]
        r = BudgetRound(lf_n, int(len(obs.sensors())), v["state"], v["predicted"], seconds)
        rounds.append(r)
        rank = {VERIFIED: 0, CANDIDATE: 1, UNVERIFIED: 2}
        if best is None or (rank[v["state"]], v["predicted"] if v["predicted"] is not None else math.inf) < \
                (rank[best[1]["state"]], best[1]["predicted"] if best[1]["predicted"] is not None else math.inf):
            best = (res, v, lf_n)
        result, verdict = res, v
        if v["state"] == VERIFIED:
            action = DONE
            break
        if v["action"] == "model_mismatch":
            action = MODEL_MISMATCH
            reasons.append("读数和集合预报对不上：加密和补测都不该花预算")
            break
        pred = v["predicted"]
        if pred is None:
            pred = 2.0 * tol  # too few sensors for the held-out check: a sensor is what it needs
        covered = v["coverage"] is not None and v["coverage"] <= v["coverage_needed"]
        r.covered = covered
        options_now: list[Option] = []
        fine = {**opts, **_convection_grid(2 * lf_n)}
        if 2 * lf_n <= CONVECTION_MAX_N and ra_cap(fine) >= coefficients(problem)["Ra"]:
            kind = "refine" if covered else "refine_holes"
            options_now.append(Option("refine", pred * learned_ratio(memory, kind, signature),
                                      seconds * REFINE_GROWTH["rayleigh_benard"], 0, 2 * lf_n,
                                      "实测比例：加密一倍，误差估计平均降到这个比例（" +
                                      ("传感器覆盖全域" if covered else "有空洞时降得少") + "）"))
        if v.get("recommend") is not None:
            options_now.append(Option("sensor", pred * learned_ratio(memory, "sensor", signature), seconds, 1,
                                      list(v["recommend"]), "实测比例：补一个几何空洞传感器平均降到这个比例"))
        r.options = price(options_now, pred, budget, spent)
        pick = choose(r.options, policy, covered)  # v3.3.0's rule: refine when the sensors cover the box
        if pick is not None and pick.kind == "sensor" and measure is None:
            pick, nxt, action = None, pick, REQUEST_SENSOR
            reasons.append("补测最划算，但这里读不到新传感器：请按建议补测")
            break
        if pick is None:
            helpful = [o for o in r.options if o.gain >= MIN_GAIN]
            nxt = max(helpful, key=lambda o: o.value) if helpful else None
            action = REQUEST_SENSOR if nxt is not None and nxt.kind == "sensor" else OUT_OF_BUDGET
            reasons.append("预算付不起下一步" if nxt is not None else "加密和补测都预计帮不上忙了：停在这里")
            break
        r.chosen = pick.text()
        say("decide", r.chosen)
        if pick.kind == "refine":
            lf_n = int(pick.where)
        else:
            obs = measure(obs, tuple(pick.where))
            added.append(tuple(pick.where))
            spent.sensors += 1
    if best is not None and best[0] is not result:
        reasons.insert(0, f"最后一轮的判定反而更差，交回 LF {best[2]} 那一轮的答案")
        result, verdict, lf_n = best
    state = verdict["state"] if verdict is not None else UNVERIFIED
    return BudgetReport(state, action, result, verdict, obs, lf_n, budget, spent, rounds, added, reasons, nxt)


def _any(problem, obs, tol, budget: Budget, measure, options, say, runner) -> BudgetReport:
    """Every other equation (v4.0.0). The generic routes choose their own grid, so the choice left is whether another sensor is
    worth it: its expected error comes from the route's own advice, its cost from the round just done."""
    from .da_agent import DONE, MODEL_MISMATCH, NO_VERDICT, OUT_OF_BUDGET, REQUEST_SENSOR

    spent, rounds, added, reasons = Spent(), [], [], []
    report = best = nxt = None
    while True:
        say("assimilate", f"第 {len(rounds) + 1} 轮：{len(obs.sensors())} 个传感器")
        left = None if budget.seconds is None else float(budget.seconds) - spent.seconds
        started = time.perf_counter()
        try:
            report = runner(obs, left)
        except (ValueError, FloatingPointError) as exc:
            if best is None:
                raise
            spent.seconds += time.perf_counter() - started
            reasons.append(f"补测以后这一轮没算完：{exc}")
            action = OUT_OF_BUDGET
            break
        seconds = time.perf_counter() - started
        spent.seconds += seconds
        predicted = next((r.predicted for r in reversed(report.rounds) if r.predicted is not None), None)
        r = BudgetRound(int(report.lf_n), int(len(obs.sensors())), report.state, predicted, seconds)
        rounds.append(r)
        rank = {VERIFIED: 0, CANDIDATE: 1, UNVERIFIED: 2}[report.state], math.inf if predicted is None else predicted
        if best is None or rank < best[0]:
            best = rank, report, obs
        action = report.action
        if report.state == VERIFIED or action in (DONE, MODEL_MISMATCH):
            if action == MODEL_MISMATCH:
                reasons.append("读数和方程对不上：补测不该花预算")
            break
        rec = report.recommendation
        if action == NO_VERDICT:
            reasons.append("这种算法没有误差估计，没法衡量补测值不值")
            break
        if rec is None:
            reasons.append("没有值得补的位置了：停在这里")
            break
        where = float(rec.x) if getattr(rec, "y", None) is None else (float(rec.x), float(rec.y))
        now = predicted if predicted is not None else 2.0 * tol
        after = getattr(rec, "predicted_after", None)
        expected = float(after) if after else now * CONVECTION_PRIORS["sensor"]
        why = "同化算法自己估计的收益" if after else "以往实测：补一个传感器平均降到这个比例"
        r.options = price([Option("sensor", expected, seconds, 1, where, why)], now, budget, spent)
        nxt = r.options[0]
        pick = choose(r.options)
        if pick is None or measure is None:
            action = REQUEST_SENSOR if nxt.gain >= MIN_GAIN else OUT_OF_BUDGET
            reasons.append("补测预计帮不上多少忙了：停在这里" if nxt.gain < MIN_GAIN else
                           "这里读不到新传感器：请按建议补测" if nxt.affordable else "预算付不起下一步")
            nxt = nxt if nxt.gain >= MIN_GAIN else None
            break
        r.chosen, nxt = pick.text(), None
        say("decide", r.chosen)
        obs = measure(obs, where)
        added.append(where)
        spent.sensors += 1
    if best[1] is not report:
        reasons.insert(0, f"最后一轮的判定反而更差，交回 {len(best[2].sensors())} 个传感器那一轮的答案")
    report = best[1]
    return BudgetReport(report.state, action, report, report.verdict, obs, int(report.lf_n), budget, spent, rounds, added,
                        reasons, nxt)


def _actions_for_memory(report: BudgetReport) -> list[dict]:
    """The executed actions with the predicted error before and after (what the next run learns from)."""
    out = []
    for a, b in zip(report.rounds, report.rounds[1:]):
        if a.chosen is None or a.predicted is None or b.predicted is None:
            continue
        kind = ("refine_holes" if a.covered is False else "refine") if b.lf_n != a.lf_n else "sensor"
        out.append({"kind": kind, "before": a.predicted, "after": b.predicted, "seconds": b.seconds})
    return out


def assimilate_on_budget(problem, obs, tol: float | None = None, budget: Budget | None = None,
                         measure: Callable | None = None, lf_coefficients: dict | None = None,
                         options: dict | None = None, start_lf_n: int | None = None, memory=None,
                         emit: Callable[[str, str], None] | None = None, policy: str = "schedule",
                         runner: Callable | None = None) -> BudgetReport:
    """Assimilate and judge, then spend the budget on whichever of refining the LF grid and adding a sensor is
    expected to cut the predicted error most per share of budget (see the module notes). ``measure(obs, where)``
    returns the readings with one more sensor at ``where``; without it the agent can only recommend sensors.

    v4.0.0: any equation the agent takes. ``result`` is then the best round's ``da_agent.DAReport``. ``runner(obs, options)``
    replaces the assimilation itself (the agent passes its own, with its solvers and equations)."""
    from .identifiability import TOL

    started = time.perf_counter()
    say = emit or (lambda stage, text: None)
    budget = budget or Budget()
    view = problem.for_solver()
    if policy not in POLICIES:
        raise ValueError(f"policy must be one of {POLICIES}")
    if view.kind == "heat":
        report = _heat(view, obs, TOL if tol is None else float(tol), budget, measure, lf_coefficients, options,
                       start_lf_n, say, policy)
    elif view.kind == "rayleigh_benard":
        report = _convection(view, obs, tol, budget, measure, options, start_lf_n, memory, say, policy)
    else:
        from .da_agent import assimilate_with_agent
        from .flows import is_flow

        if policy != "schedule":
            raise ValueError("the baseline policies are for the heat equation and rayleigh_benard")

        def run(readings, left):
            given = dict(options or {})
            if left is not None and is_flow(view):
                given["time_budget"] = max(1.0, left)
            if runner is not None:
                return runner(readings, given)
            return assimilate_with_agent(view, readings, tol, lf_coefficients=lf_coefficients, options=given, emit=emit)

        report = _any(view, obs, 0.1 if tol is None else float(tol), budget, measure, options, say, run)
    report.runtime = time.perf_counter() - started
    if memory is not None:
        memory.add({"signature": view.signature(), "tol": tol, "lf_n": report.lf_n, "state": report.state,
                    "action": report.action, "rounds": len(report.rounds), "budget": budget.to_dict(),
                    "spent": report.spent.to_dict(), "budget_actions": _actions_for_memory(report),
                    "sensors": int(len(report.obs.sensors())), "readings": len(report.obs)})
    return report


__all__ = ["POLICIES", "Budget", "BudgetReport", "Option", "assimilate_on_budget", "choose", "demo_measure", "learned_ratio", "price",
           "refine_lookahead"]
