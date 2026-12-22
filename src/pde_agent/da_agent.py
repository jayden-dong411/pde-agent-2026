"""The honest assimilation agent: it decides by itself whether to refine the LF model or to ask for a sensor.

``assimilate_with_agent`` (``PDEAgent.assimilate`` calls it) runs rounds of assimilate-and-judge:

1. start from the LF grid the assimilation memory suggests for this kind of problem (else ``START_LF_N``);
2. assimilate and judge (``identifiability.assess``); VERIFIED ends it;
3. otherwise, is the LF model too coarse? The test needs no truth: run the LF model on a twice finer grid and
   compare (``lf_change``, relative L2 over the space-time field). If the LF model still moves by more than
   ``LF_REFINE`` x tol, its own discretisation error sits in the prior: refine (double ``lf_n``) and go again;
4. if the LF model has converged and the answer still is not VERIFIED, refining will not help: the readings
   lack the information. The agent says so and recommends where the next sensor should go
   (``active_sensing``). If instead the readings contradict the model (misfit above ``MISFIT_OK``), a sensor
   will not help either, and it says that.

The rounds are bounded (``budget``, default ``BUDGET``; the LF grid never exceeds the fine grid). The verdict
keeps its three states: a CANDIDATE answer stays CANDIDATE (it is still the best estimate) and the action
says what is missing.

2-D Kolmogorov flow (v3.1.0) goes to ``kolmogorov_da``: 4D-Var in rolling windows on the medium grid, and the
three-state verdict on the last window from held-out sensor refits and sensor coverage (no LF refinement
round: the LF model is only a baseline there). Its tolerance is its own (``kolmogorov_da.TOL``), because a
point reading of vorticity sees eddies no affordable grid carries.

Burgers (nonlinear) has no posterior yet, so it is never VERIFIED: the agent runs one window, and when the
readings are not fitted to the noise (the model is off) it switches to rolling short windows and keeps them
if they fit better. If the registry also holds a solver for it (a learned skill), the ensemble smoother runs too,
and the method that predicts held-out sensors better is kept.

Every other 1-D time-dependent equation (v3.10.0) goes to the ensemble smoother (``ensemble_da``), which only needs
a solver in the registry. Its verdict (v3.11.0, ``generic_verdict``) knows nothing of the equation: left-out sensors,
the ensemble's spread and the solver's own error. When only the solver's error is in the way the grid is doubled and
the round repeated; when the information is, a sensor is recommended.
``options["method"]`` can force ``ensemble`` or ``dedicated``; ``auto`` keeps the dedicated method for the heat
equation, whose posterior is what the verdict is made of.

The equation itself is questioned too (v3.12.0, ``equation_check``): an answer is VERIFIED only if the readings ask
for no change of the stated equation and would have shown one that matters. Coefficients named in ``unknown`` are
estimated from the readings first (``parameters``), and their uncertainty counts in the error estimate.

What was done is remembered (``AssimilationMemory``, a file of its own, kept apart from the solve experience):
the LF grid that sufficed, the sparsity, the outcome. Next time the agent starts from that grid. The
regularisation stays fixed: refitting it from the data was tried in v2.8.0 and made the answers noisier.
"""

from __future__ import annotations

import json
import math
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import equation_check as ec
from .assimilate import DEFAULTS, AssimilationResult, grid, low_fidelity
from .equation_check import EquationCheck, check_equation
from .flows import is_flow
from .identifiability import (
    CANDIDATE,
    FAR,
    MISFIT_BAD,
    MISFIT_OK,
    RESIDUAL_OK,
    STATE_NAMES,
    TOL,
    UNVERIFIED,
    VERIFIED,
    Posterior,
    Verdict,
    assess,
    posterior,
)
from .inversion import UNIDENTIFIABLE
from .observation import ObservationSet, relative_l2
from .parameters import ParameterFit, find_coefficients
from .problem import PDEProblem
from .verdict_calibration import verdict_window
from .verify import SHOCK_KINDS

START_LF_N = DEFAULTS["lf_n"]
BUDGET = 3  # assimilate-and-judge rounds at most
LF_REFINE = 0.1  # refine the LF grid while doubling it still moves the LF field by more than this x tol
DONE, REQUEST_SENSOR, MODEL_MISMATCH, OUT_OF_BUDGET, NO_VERDICT = (
    "done", "request_sensor", "model_mismatch", "out_of_budget", "no_verdict")
ACTION_NAMES = {DONE: "可信，结束", REQUEST_SENSOR: "信息不足：请按建议补测", MODEL_MISMATCH: "模型和数据对不上：补测也帮不了",
                OUT_OF_BUDGET: "预算用完，停在这里", NO_VERDICT: "这种算法没有可信判定，答案只供参考"}
METHOD_CHOICES = ("auto", "dedicated", "ensemble")  # options["method"] for the 1-D equations (v3.10.0)
DEDICATED = {"heat", "burgers", "kolmogorov", "rayleigh_benard"}  # kinds with an assimilation method of their own


# --- memory ---------------------------------------------------------------------------------------------


class AssimilationMemory:
    """Assimilation episodes in a JSON-lines file of their own (never mixed with the solve experience)."""

    def __init__(self, path: Path | str | None = None, update: bool = True):
        self.path = Path(path) if path else None
        self.update = update
        self.episodes: list[dict] = []
        if self.path and self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(item, dict):
                    self.episodes.append(item)

    def add(self, episode: dict) -> None:
        if not self.update:
            return
        episode = {"id": uuid.uuid4().hex, "time": datetime.now(timezone.utc).isoformat(timespec="seconds"), **episode}
        self.episodes.append(episode)
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(episode, ensure_ascii=False, default=float) + "\n")

    def suggest_lf_n(self, signature: str, sensors: int, tol: float | None = None) -> int | None:
        """The LF grid that sufficed before on this kind of problem with about as many sensors (the median).

        Only runs whose LF grid had converged count (not those stopped by the budget while still refining), and
        only those at the same or a stricter tolerance: a grid that sufficed for a looser one may not (v3.1.1)."""
        def fits(e: dict) -> bool:
            if e.get("action") not in (DONE, REQUEST_SENSOR, MODEL_MISMATCH):
                return False
            past = e.get("tol")
            return tol is None or (isinstance(past, (int, float)) and past <= tol * (1 + 1e-9))

        near = [int(e["lf_n"]) for e in self.episodes
                if e.get("signature") == signature and isinstance(e.get("lf_n"), int) and fits(e)
                and abs(int(e.get("sensors", 0)) - sensors) <= max(2, sensors // 2)]
        return sorted(near)[(len(near) - 1) // 2] if near else None  # the lower median: a grid that was used

    def summary(self) -> dict:
        states: dict[str, int] = {}
        for e in self.episodes:
            states[e.get("state", "?")] = states.get(e.get("state", "?"), 0) + 1
        return {"episodes": len(self.episodes), "states": states}


# --- the report -----------------------------------------------------------------------------------------


@dataclass
class DARound:
    lf_n: int
    state: str
    predicted: float | None
    loso: float | None
    misfit: float
    lf_change: float | None  # relative change of the LF field when its grid is doubled
    decision: str

    def to_dict(self) -> dict:
        out = {k: getattr(self, k) for k in ("lf_n", "state", "predicted", "loso", "misfit", "lf_change",
                                              "decision")}
        if out["misfit"] is not None and not math.isfinite(out["misfit"]):
            out["misfit"] = None  # a blown-up round has no fit; NaN is not valid JSON
        return out


@dataclass
class DAReport:
    problem: PDEProblem
    tol: float
    state: str
    action: str
    result: AssimilationResult
    verdict: Verdict | None = None  # or a ``generic_verdict.GenericVerdict``
    posterior: Posterior | None = field(default=None, repr=False)  # the verdict's (its std is the band)
    recommendation: object | None = None
    rounds: list[DARound] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    runtime: float = 0.0
    lf_n: int = START_LF_N
    memory_hint: int | None = None
    window: dict | None = None  # v3.7.0: the time window the verdict speaks about (verdict_calibration.verdict_window)
    scales: dict | None = None  # v3.9.0 (convection): the per-scale verdicts (large-scale circulation, Nu, KE)
    equation: EquationCheck | None = None  # v3.12.0 (1-D): is the stated equation the right one?
    estimate: ParameterFit | None = field(default=None, repr=False)  # v3.12.0: the coefficients found from the readings
    budget: object | None = field(default=None, repr=False)  # v4.0.0: the ``da_budget.BudgetReport`` it came from

    def std(self) -> np.ndarray | None:
        """Posterior std of every point of the field (levels, nodes), or an ensemble's spread, if there is one."""
        if self.posterior is None:
            return getattr(self.result, "std", None)
        return np.sqrt(np.maximum(self.posterior.field_variance(), 0.0))

    def text(self) -> str:
        lines = [f"判定：{STATE_NAMES.get(self.state, self.state)}；下一步：{ACTION_NAMES[self.action]}"]
        if self.window:
            lines.append(f"  判定时间窗：{self.window['text']}")
        for k, r in enumerate(self.rounds, start=1):
            generic = r.decision.startswith(("通用集合平滑", "通用二维同化"))  # its grid is the solver's, its ``loso`` a ratio
            parts = [f"{'求解网格' if generic else 'LF 网格'} {r.lf_n}", STATE_NAMES.get(r.state, r.state)]
            if r.predicted is not None:
                parts.append(f"{'误差估计' if generic else '预测误差'} {r.predicted:.3g}")
            if generic and r.loso is not None:
                parts.append(f"留出偏差 {r.loso:.3g}σ")
            if r.misfit is not None and math.isfinite(r.misfit):
                if self.problem.kind == "rayleigh_benard":
                    parts.append(f"新息一致性 {r.misfit:.3g}")
                else:
                    parts.append(f"读数拟合 {r.misfit:.3g}σ")
            if r.lf_change is not None:
                parts.append(f"LF 加密一倍的变化 {r.lf_change:.2g}")
            lines.append(f"  第 {k} 轮：{'，'.join(parts)} → {r.decision}")
        if self.budget is not None:
            b, spent = self.budget.budget, self.budget.spent
            lines.insert(1, f"  预算：计算 {'不限' if b.seconds is None else f'{b.seconds:g} 秒'}，传感器 {b.sensors} 个；"
                            f"用了 {spent.seconds:.1f} 秒、{spent.sensors} 个传感器")
        if self.estimate is not None:
            lines += [f"  系数 {c.text()}" for c in self.estimate.coefficients]
        lines += [f"  · {r}" for r in self.reasons]
        if self.scales:
            lines.append("  分尺度判定（同一时间窗）：")
            for q in self.scales.values():
                est = f"，估计值 {q['estimate']:.4g}" if q.get("estimate") is not None else ""
                pred = f"误差估计 {q['predicted']:.3g}" if q.get("predicted") is not None else "没有误差估计"
                why = f"（{q['reasons'][-1]}）" if q["state"] != VERIFIED and q.get("reasons") else ""
                lines.append(f"    {q['name']}：{STATE_NAMES.get(q['state'], q['state'])}，{pred}，"
                             f"tol {q['tol']:g}{est}{why}")
        if self.recommendation is not None:
            lines.append("  " + self.recommendation.text())
        return "\n".join(lines)

    def to_dict(self) -> dict:
        rec = self.recommendation
        return {"state": self.state, "action": self.action, "tol": self.tol, "lf_n": self.lf_n,
                "rounds": [r.to_dict() for r in self.rounds], "reasons": self.reasons, "runtime": self.runtime,
                "memory_hint": self.memory_hint, "window": self.window, "scales": self.scales,
                "equation": None if self.equation is None else self.equation.to_dict(),
                "estimate": None if self.estimate is None else self.estimate.to_dict(),
                "budget": None if self.budget is None else self.budget.to_dict(),
                "verdict": None if self.verdict is None else {
                    **self.verdict.evidence.to_dict(), "loso": None, "r_star": None, "r_need": None,
                    "reasons": self.verdict.reasons} if hasattr(self.verdict.evidence, "held") else {
                    "predicted": self.verdict.evidence.predicted, "loso": self.verdict.evidence.loso,
                    "misfit": self.verdict.evidence.misfit, "r_star": self.verdict.evidence.r_star,
                    "r_need": self.verdict.evidence.r_need, "reasons": self.verdict.reasons},
                "recommendation": None if rec is None else {
                    "x": rec.x, "y": getattr(rec, "y", None), "why": getattr(rec, "why", None),
                    "predicted_before": rec.predicted_before, "predicted_after": rec.predicted_after}}


# --- the loop -------------------------------------------------------------------------------------------


def lf_change(problem: PDEProblem, lf_n: int, lf_coefficients: dict | None, options: dict) -> float:
    """Relative L2 change of the LF field (on the fine grid, all levels) when its grid is doubled."""
    view = problem.for_solver()
    x, times = grid(view, options["n"], options["nt"])
    coarse = low_fidelity(view, times, lf_n, lf_coefficients).on(x)
    fine = low_fidelity(view, times, 2 * lf_n, lf_coefficients).on(x)
    return relative_l2(coarse, fine)


def _sparsity(obs: ObservationSet) -> dict:
    xs = obs.sensors()[:, 0]
    return {"sensors": int(xs.size), "readings": len(obs),
            "spread": float(np.ptp(xs)) if xs.size > 1 else 0.0}


def assimilate_with_agent(problem: PDEProblem, obs: ObservationSet, tol: float | None = None, budget: int = BUDGET,
                          lf_coefficients: dict | None = None, options: dict | None = None,
                          memory: AssimilationMemory | None = None, start_lf_n: int | None = None,
                          loso: bool = True, emit: Callable[[str, str], None] | None = None,
                          registry=None, time_order: int = 1, equations=None, unknown=None) -> DAReport:
    """Assimilate, judge, and decide: refine the LF model, ask for a sensor, or stop (see the module notes).

    ``unknown``: names of coefficients to estimate from the readings (1-D; their values in the problem are guesses).
    ``equations``: the equation book that knows the text of the problem's kind (default: the built-in one).
    ``options["question"] = False`` skips the check of the equation (1-D): VERIFIED then rests on it being right.

    ``registry``: the solvers the ensemble smoother may call (default: the built-in ones); ``time_order``: the
    equation's order in time."""
    started = time.perf_counter()
    say = emit or (lambda stage, text: None)
    view = problem.for_solver()  # never the exact solution
    if unknown and (view.dim != 1 or view.kind in ("kolmogorov", "rayleigh_benard")):
        raise ValueError("未知系数目前只能在一维时变方程里反演")
    if view.kind == "kolmogorov":
        return _kolmogorov(view, obs, tol, lf_coefficients, options, memory, say, started)
    if view.kind == "rayleigh_benard":
        return _convection(view, obs, tol, options, memory, say, started, budget, start_lf_n=start_lf_n)
    if is_flow(view):
        return _flow(view, obs, tol, options, memory, say, started)
    tol = TOL if tol is None else float(tol)  # None: the default of the problem's own kind (2-D has its own)
    options = dict(options or {})
    if view.dim == 2:
        return _plane(view, obs, tol, lf_coefficients, options, memory, say, started, loso)
    method = options.pop("method", None) or "auto"
    question = bool(options.pop("question", True))
    if method not in METHOD_CHOICES:
        raise ValueError(f"method must be one of {', '.join(METHOD_CHOICES)}")
    own_method = view.kind in ("heat", "burgers") and view.dim == 1 and view.boundary == "dirichlet"
    estimate = None
    if unknown:
        say("inversion", "先用读数反演未知系数：" + "、".join([unknown] if isinstance(unknown, str) else unknown))
        estimate = find_coefficients(view, obs, unknown, equations)
        for c in estimate.coefficients:
            say("inversion", c.text())
        view = PDEProblem.from_dict({**view.to_dict(), "coefficients": {**view.coefficients, **estimate.values}})
    if estimate is not None or method == "ensemble" or (method == "auto" and not own_method):
        if not loso:
            options.setdefault("folds", 0)  # no left-out sensors: a candidate at best
        return _ensemble(view, obs, tol, lf_coefficients, options, memory, say, started, registry, time_order,
                         budget, equations, estimate, question)
    if view.kind == "burgers":
        return _burgers(view, obs, tol, lf_coefficients, options, memory, say, started,
                        registry if method == "auto" else None, equations, question)
    opts = {**DEFAULTS, **(options or {})}
    sparsity = _sparsity(obs)
    signature = view.signature()
    hint = memory.suggest_lf_n(signature, sparsity["sensors"], tol) if memory else None
    lf_n = int(start_lf_n or hint or opts.get("lf_n") or START_LF_N)
    lf_n = max(2, min(lf_n, int(opts["n"])))
    if hint and not start_lf_n:
        say("memory", f"经验：同类题（{sparsity['sensors']} 个传感器左右）以前用 LF 网格 {hint} 就够了，从它开始")
    rounds: list[DARound] = []
    reasons: list[str] = []
    budget = max(1, int(budget))
    action = OUT_OF_BUDGET
    for k in range(budget):
        say("assimilate", f"第 {k + 1} 轮：LF 网格 {lf_n}，多保真变分同化并判定")
        result, verdict, judged = assess(view, obs, tol, lf_coefficients, {**opts, "lf_n": lf_n}, loso)
        ev = verdict.evidence
        if verdict.state == VERIFIED:
            rounds.append(DARound(lf_n, verdict.state, ev.predicted, ev.loso, ev.misfit, None, "可信，停"))
            action = DONE
            break
        change = lf_change(view, lf_n, lf_coefficients, opts) if 2 * lf_n <= int(opts["n"]) else None
        coarse = change is not None and change > LF_REFINE * tol
        if coarse and k + 1 < budget:
            rounds.append(DARound(lf_n, verdict.state, ev.predicted, ev.loso, ev.misfit, change,
                                  f"LF 还没收敛（加密一倍变化 {change:.2g} > {LF_REFINE * tol:.2g}），加密到 {2 * lf_n}"))
            say("refine", rounds[-1].decision)
            lf_n *= 2
            continue
        if coarse:
            rounds.append(DARound(lf_n, verdict.state, ev.predicted, ev.loso, ev.misfit, change,
                                  "LF 还没收敛，但预算用完"))
            reasons.append(f"用了 {budget} 轮的预算，LF 模型还没收敛；停在这里，不再加密")
            action = OUT_OF_BUDGET
            break
        if ev.residual > RESIDUAL_OK or ev.boundary > 1e-3:
            # the reconstruction itself breaks the equation or the boundary data: a sensor cannot mend that (v3.1.1)
            rounds.append(DARound(lf_n, verdict.state, ev.predicted, ev.loso, ev.misfit, change,
                                  "重构场不满足方程或边界"))
            reasons.append("同化结果不满足方程或边界条件：先核对方程、系数和边界，补测解决不了")
            action = MODEL_MISMATCH
            break
        if ev.misfit > MISFIT_OK:
            rounds.append(DARound(lf_n, verdict.state, ev.predicted, ev.loso, ev.misfit, change,
                                  "LF 已收敛，但读数拟合不到噪声水平"))
            reasons.append(f"LF 网格已经收敛，读数却只拟合到 {ev.misfit:.3g} 倍噪声：方程、系数或边界和数据对不上，"
                           "加密和补测都解决不了，先核对模型")
            action = MODEL_MISMATCH
            break
        rounds.append(DARound(lf_n, verdict.state, ev.predicted, ev.loso, ev.misfit, change,
                              "LF 已收敛，缺的是信息：请求补测"))
        reasons.append("LF 网格已经收敛，再加密也不会让答案可信：传感器给的信息不够")
        action = REQUEST_SENSOR
        break
    report = DAReport(view, tol, verdict.state, action, result, verdict, judged, rounds=rounds, reasons=reasons,
                      lf_n=lf_n, memory_hint=hint, window=verdict_window("heat", t_final=float(view.t_final)))
    if question and view.boundary == "dirichlet" and (verdict.state == VERIFIED or action == MODEL_MISMATCH):
        _question(report, obs, equations, say)
        action = report.action
    contradicted = verdict.evidence.misfit > MISFIT_BAD  # out of budget with the data contradicting the model
    if action in (REQUEST_SENSOR, OUT_OF_BUDGET) and report.state != VERIFIED and not contradicted:
        from .active_sensing import recommend

        own = posterior(view, obs, result, {**opts, "lf_n": lf_n})
        try:
            report.recommendation = recommend(own, result.u, obs, r_need=verdict.evidence.r_need, report=judged)
            say("sensor", report.recommendation.text())
        except ValueError as exc:  # no free position left
            report.reasons.append(str(exc))
    report.runtime = time.perf_counter() - started
    if memory is not None:
        memory.add({"signature": signature, "tol": tol, "lf_n": lf_n, "state": report.state, "action": action,
                    "rounds": len(rounds), "predicted": verdict.evidence.predicted, "misfit": verdict.evidence.misfit,
                    "prior_scale": list(result.info.get("prior_scale", (1.0, 1.0))), **sparsity})
    return report


def _question(report: DAReport, obs, equations, say) -> None:
    """v3.12.0, for the dedicated heat verdict: an answer that would be VERIFIED has to pass the check of the equation
    as well, and one the readings contradict gets told which change of the equation would fit them."""
    say("equation", "检查方程：读数有没有要求改方程，方程写错的话看不看得出来")
    check = report.equation = check_equation(report.problem, obs, report.tol, equations)
    report.reasons += check.reasons
    if check.ok or report.state != VERIFIED:
        return
    wrong = check.state == ec.WRONG
    report.state = UNVERIFIED if wrong else CANDIDATE
    report.action = MODEL_MISMATCH if wrong else REQUEST_SENSOR if check.state == ec.BLIND else NO_VERDICT
    if report.verdict is not None:
        report.verdict.state = report.state
        report.verdict.reasons = check.reasons
    if report.rounds:
        report.rounds[-1].state, report.rounds[-1].decision = report.state, ec.CHECK_NAMES[check.state]


def _ensemble(view, obs, tol, lf_coefficients, options, memory, say, started, registry, time_order,
              budget: int = BUDGET, equations=None, estimate=None, question: bool = True) -> DAReport:
    """Any 1-D time-dependent equation with a solver in the registry (v3.10.0), judged by ``generic_verdict`` (v3.11.0).

    Rounds: while the solver's own error takes too much of the tolerance, the grid is
    doubled and everything done again, up to ``max_n`` and ``budget`` rounds."""
    from . import generic_verdict as gv
    from .ensemble_da import DEFAULTS as ENSEMBLE
    from .ensemble_da import assimilate_ensemble
    from .lines import with_general
    from .solvers import builtin_registry

    registry = with_general(view, registry if registry is not None else builtin_registry(), equations)
    say("assimilate", "通用同化：先量一遍现有求解器，再用集合平滑器只调用求解器来重构")
    options = {"folds": gv.FOLDS, "numerics": True, **options}
    # the solver has to be good enough for this tolerance; a stricter default would only cost time
    options.setdefault("numerical_tol", min(ENSEMBLE["numerical_tol"], gv.NUMERICAL_SHARE * tol / gv.NUMERICAL_LEFT))
    max_n = int(options.get("max_n", ENSEMBLE["max_n"]))
    rounds: list[DARound] = []
    k = 0
    check = None
    if question and view.kind not in SHOCK_KINDS:
        say("equation", "检查方程：读数有没有要求改方程，方程写错的话看不看得出来")
        check = check_equation(view, obs, tol, equations, unknown=estimate.values if estimate is not None else None)
    while True:
        result = assimilate_ensemble(view, obs, registry, "ensemble", lf_coefficients, {**options, "_progress": say},
                                     time_order)
        info, ev = result.info, gv.evidence(result, obs, tol)
        ev.equation = check
        ev.coefficients = estimate.field_error if estimate is not None else 0.0
        verdict = gv.judge(ev)
        predicted = ev.predicted if math.isfinite(ev.predicted) else None
        if estimate is not None and estimate.state == UNIDENTIFIABLE and verdict.state == VERIFIED:
            verdict.state = CANDIDATE
            verdict.reasons = ["有系数不可辨识：场拟合得上读数，但方程没有定下来"]
        coarse = ev.numerical > ev.numerical_limit  # readings that do not fit prove nothing yet: the solver may be why
        again = coarse and k + 1 < max(1, int(budget)) and 2 * int(info["n"]) <= max_n
        decision = f"通用集合平滑，{info['solver']}"
        if coarse:
            decision += "，求解器误差占容差太多" + (f"，网格加密到 {2 * int(info['n'])}" if again else "，不能再加密")
        rounds.append(DARound(int(info["n"]), verdict.state, predicted, ev.held_ratio, result.obs_misfit, None, decision))
        if not again:
            break
        say("refine", decision)
        options["n"] = 2 * int(info["n"])
        k += 1
    learned = "（大模型写的技能）" if info["origin"] == "learned" else ""
    reasons = [f"求解器 {info['solver']}{learned}，n = {info['n']}，{info['members']} 个成员 × {info['iterations']} 次更新"]
    reasons += verdict.reasons
    if estimate is not None:
        reasons += estimate.reasons
        if ev.coefficients > 0:
            reasons.append(f"系数不确定带来的场误差约 {ev.coefficients:.2g}，已算进误差估计")
    if view.kind in SHOCK_KINDS:
        reasons.append("解里可能有激波：各成员的激波位置不同，平均后会抹平；激波题没有校准过判定，最多判候选")
        if verdict.state == VERIFIED:
            verdict.state = CANDIDATE
    if ev.held is not None:
        reasons.append(f"留出检查：{ev.held['folds']} 组传感器轮流不用，偏差是预期的 {ev.held_ratio:.2f} 倍；"
                       f"预测误差 {ev.held_error:.3g}；集合离散度 {ev.spread:.3g}")
    n = ev.numerics or {}
    if n.get("space") is not None:
        reasons.append(f"求解器误差：网格加密一次变 {n['space']:.2g}（空间），时间步减半变 {n['time']:.2g}（时间）")
    elif n:
        reasons.append(f"求解器误差：网格加密一次共变 {n['total']:.2g}；这个求解器不接受步长上限，分不开空间和时间")
    if info["retried"]:
        reasons.append(f"有 {info['retried']} 次成员求解发散，拉回集合中心后重算")
    if time_order == 2:
        reasons.append("时间二阶的方程只修正初始位移，初速度按题目给的用")
    if check is None:
        reasons.append("没有检查方程本身：前提是方程、系数和边界写对了")
    if verdict.state == VERIFIED:
        action = DONE
    elif coarse and (verdict.contradicted or verdict.unconverged or ev.predicted <= FAR * tol):
        action = OUT_OF_BUDGET
    elif verdict.contradicted:
        action = MODEL_MISMATCH
    else:
        action = REQUEST_SENSOR
    report = DAReport(view, tol, verdict.state, action, result, verdict, rounds=rounds, reasons=reasons,
                      lf_n=int(info["n"]), window=verdict_window("generic", t_final=float(view.t_final)),
                      equation=check, estimate=estimate)
    if action == REQUEST_SENSOR:
        report.recommendation = gv.next_sensor(result, ev)
        if report.recommendation is not None:
            say("sensor", report.recommendation.text())
    report.runtime = time.perf_counter() - started
    if memory is not None:  # no ``lf_n``: the grid here is the solver's, not an LF grid to start the heat rounds from
        memory.add({"signature": view.signature(), "tol": tol, "state": report.state, "action": action,
                    "rounds": len(rounds), "method": "ensemble", "solver": info["solver"], "n": int(info["n"]),
                    "predicted": predicted, "spread": ev.spread if math.isfinite(ev.spread) else None,
                    "misfit": result.obs_misfit, **_sparsity(obs)})
    return report


def _plane(view, obs, tol, lf_coefficients, options, memory, say, started, loso: bool = True) -> DAReport:
    """Any smooth 2-D equation or small system on a periodic box (v3.13.0), judged by the same ``generic_verdict``."""
    from . import generic_verdict as gv
    from .plane_da import DEFAULTS as PLANE
    from .plane_da import assimilate_plane

    options.pop("method", None)
    options.setdefault("solver_tol", min(PLANE["solver_tol"], gv.NUMERICAL_SHARE * tol / gv.NUMERICAL_LEFT / 4))
    if not loso:
        options["folds"] = 0
    result = assimilate_plane(view, obs, tol, "ensemble", lf_coefficients, {**options, "_progress": say})
    info, ev = result.info, gv.evidence(result, obs, tol)
    ev.equation = info["equation"]
    verdict = gv.judge(ev)
    predicted = ev.predicted if math.isfinite(ev.predicted) else None
    reasons = [f"二维通用求解器，{info['n']}×{info['n']} 个点；初值修正 {info['modes']} 个模态，方程一共跑了 {info['runs']} 次",
               *verdict.reasons]
    if ev.held is not None:
        reasons.append(f"留出检查：{ev.held['folds']} 组传感器轮流不用，偏差是预期的 {ev.held_ratio:.2f} 倍；"
                       f"预测误差 {ev.held_error:.3g}；场的不确定度 {ev.spread:.3g}")
    n = ev.numerics or {}
    reasons.append(f"求解器误差：网格加密一次变 {n['space']:.2g}（空间），时间步减半变 {n['time']:.2g}（时间）")
    others = [c for c in result.components if c != info["observed"]]
    if others:
        reasons.append(f"{'、'.join(others)} 没有读数，靠方程从 {info['observed']} 的读数推出来；误差估计是所有未知量合起来的")
    if ev.equation is None:
        reasons.append("没有检查方程本身：前提是方程、系数和边界写对了")
    if verdict.state == VERIFIED:
        action = DONE
    elif verdict.contradicted:
        action = MODEL_MISMATCH
    elif ev.numerical > ev.numerical_limit:
        action = OUT_OF_BUDGET
    else:
        action = REQUEST_SENSOR
    rounds = [DARound(int(info["n"]), verdict.state, predicted, ev.held_ratio, result.obs_misfit, None,
                      f"通用二维同化，{info['solver']}")]
    report = DAReport(view, tol, verdict.state, action, result, verdict, rounds=rounds, reasons=reasons,
                      lf_n=int(info["n"]), window=verdict_window("generic", t_final=float(view.t_final)),
                      equation=ev.equation)
    if action == REQUEST_SENSOR:
        report.recommendation = gv.next_sensor(result, ev)
        if report.recommendation is not None:
            say("sensor", report.recommendation.text())
    report.runtime = time.perf_counter() - started
    if memory is not None:
        memory.add({"signature": view.signature(), "tol": tol, "state": report.state, "action": action, "rounds": 1,
                    "method": "ensemble", "solver": info["solver"], "n": int(info["n"]), "predicted": predicted,
                    "spread": ev.spread if math.isfinite(ev.spread) else None, "misfit": result.obs_misfit,
                    **_sparsity(obs)})
    return report


def _flow(view, obs, tol, options, memory, say, started) -> DAReport:
    """Any incompressible flow between two walls, from its equation text (v4.0.0), judged by the convection rules."""
    from .flow_da import TOL as FTOL
    from .flow_da import assimilate_flow
    from .kolmogorov_da import SensorAdvice

    tol = FTOL if tol is None else float(tol)
    options = {k: v for k, v in (options or {}).items() if k != "method"}
    say("assimilate", f"通用流动同化：从方程直接建模型，只用 {obs.variables[0]} 的读数，反推速度和其他没测的量")
    result = assimilate_flow(view, obs, tol, "filter", {**options, "_progress": say})
    info, v = result.info, result.info["verdict"]
    rounds = []
    for g in info["grids"][:-1]:
        moved = "算到一半就发散" if not math.isfinite(g["change"]) else f"加密一次速度就变 {g['change']:.2g}"
        thick = "" if g["thicker"] == 1 else f"（{g['thicker']:g} 倍扩散）"
        rounds.append(DARound(g["nx"], UNVERIFIED, None, None, math.nan, None,
                              f"{g['nx']}×{g['ny']} 网格{thick}：{moved}，换一个"))
    rounds.append(DARound(info["nx"], v["state"], v["predicted"], v["held_out"], result.obs_misfit, None,
                          f"通用流动同化，{info['nx']}×{info['ny']} 网格，{info['frames']} 帧滤波"))
    others = [c for c in (*[n for n in result.fields if n not in ("u", "v")], "速度") if c != result.observed]
    reasons = [f"网格加密一次，预报一个读数间隔后速度变 {info['resolution']:.2g}", *v["reasons"],
               f"{'、'.join(others)}没有读数，靠方程从 {result.observed} 的读数推出来",
               "流动方程本身没有单独检查：前提是方程、系数和边界写对了，写错的话只有差得多才会在预报里露出来"]
    share = info["judge_share"]
    window = verdict_window("convection", t0=info["judged_from"], t1=info["judged_to"], frames=info["judged_frames"],
                            total=info["frames"], share=share)
    report = DAReport(view, tol, v["state"], v["action"], result, rounds=rounds, reasons=reasons, lf_n=int(info["nx"]),
                      window=window)
    if v["recommend"] is not None:
        report.recommendation = SensorAdvice(v["recommend"][0], v["recommend"][1], v["recommend_why"] or "", v["predicted"])
        say("sensor", report.recommendation.text())
    report.runtime = time.perf_counter() - started
    if memory is not None:
        memory.add({"signature": view.signature(), "tol": tol, "state": report.state, "action": report.action,
                    "rounds": len(rounds), "method": "flow_filter", "n": int(info["nx"]), "predicted": v["predicted"],
                    "misfit": result.obs_misfit, **_sparsity(obs)})
    return report


def _against_ensemble(view, obs, result, dedicated, lf_coefficients, say, registry):
    """The dedicated answer or the ensemble smoother's, whichever predicts held-out sensors better.

    Returns ``(result, reason)``; ``(result, None)`` when the registry has no solver for the equation."""
    from .ensemble_da import assimilate_ensemble, candidates, held_out_errors

    if registry is None or not candidates(view, registry):
        return result, None

    def ensemble(part):
        return assimilate_ensemble(view, part, registry, "ensemble", lf_coefficients)

    say("assimilate", "技能库里有这个方程的求解器：用留出的传感器比较专用算法和通用集合平滑")
    errors = held_out_errors(obs, {"dedicated": dedicated, "ensemble": ensemble})
    if not errors:
        return result, None
    text = f"留出传感器的预测误差：专用算法 {errors['dedicated']:.3g}，通用集合平滑 {errors['ensemble']:.3g}"
    if errors["ensemble"] < errors["dedicated"]:
        try:
            return ensemble(obs), text + "，采用通用集合平滑"
        except ValueError as exc:
            return result, f"{text}；通用算法用全部读数时失败（{exc}），仍用专用算法"
    return result, text + "，采用专用算法"


def _burgers(view, obs, tol, lf_coefficients, options, memory, say, started, registry=None, equations=None,
             question: bool = True) -> DAReport:
    from .burgers_da import assimilate_burgers, rolling

    opts = dict(options or {})
    windows = int(opts.pop("windows", 4))
    if windows < 1:
        raise ValueError("windows must be >= 1")
    say("assimilate", "Burgers：先用一个窗口（全时段）同化")
    single = assimilate_burgers(view, obs, lf_coefficients, {**opts, "nt": int(opts.get("nt", 64)) * windows})
    rounds = [DARound(int(single.info.get("lf_n", START_LF_N)), "candidate", None, None, single.obs_misfit, None,
                      "单窗口")]
    result = single
    reasons = ["非线性问题还没有后验，判定不了可信：给出候选答案"]
    if single.obs_misfit > MISFIT_OK:
        say("refine", f"单窗口只拟合到 {single.obs_misfit:.3g} 倍噪声：模型可能不准，改用 {windows} 段滚动窗口")
        roll = rolling(view, obs, windows, lf_coefficients, opts)
        keep = roll.obs_misfit < single.obs_misfit
        rounds.append(DARound(rounds[0].lf_n, "candidate", None, None, roll.obs_misfit, None,
                              f"滚动 {windows} 段" + ("，拟合更好，采用" if keep else "，没有更好，仍用单窗口")))
        if keep:
            result = roll
            reasons.append(f"单窗口读数拟合 {single.obs_misfit:.3g}σ，滚动窗口 {roll.obs_misfit:.3g}σ："
                           "模型有误差，短窗口让它每段重新对齐读数")

    def dedicated(part):
        if result.method == "burgers_rolling":
            return rolling(view, part, windows, lf_coefficients, opts)
        return assimilate_burgers(view, part, lf_coefficients, {**opts, "nt": int(opts.get("nt", 64)) * windows})

    picked, why = _against_ensemble(view, obs, result, dedicated, lf_coefficients, say, registry)
    if why:
        reasons.append(why)
        rounds.append(DARound(int(picked.info.get("n", rounds[0].lf_n)), "candidate", None, None, picked.obs_misfit,
                              None, "留出传感器比较后" + ("换成通用集合平滑" if picked is not result else "仍用专用算法")))
    if picked.method == "ensemble":  # v3.11.0: this answer can be judged
        report = _ensemble(view, obs, tol, lf_coefficients, {}, memory, say, started, registry, 1,
                           equations=equations, question=question)
        report.rounds = rounds + report.rounds
        report.reasons = [why] + report.reasons
        return report
    report = DAReport(view, tol, "candidate", NO_VERDICT, picked, rounds=rounds, reasons=reasons,
                      lf_n=rounds[0].lf_n, runtime=time.perf_counter() - started)
    if memory is not None:
        memory.add({"signature": view.signature(), "tol": tol, "lf_n": report.lf_n, "state": report.state,
                    "action": NO_VERDICT, "rounds": len(rounds), "method": picked.method,
                    "misfit": picked.obs_misfit, **_sparsity(obs)})
    return report



def _kolmogorov(view, obs, tol, lf_coefficients, options, memory, say, started) -> DAReport:
    from .kolmogorov_da import TOL as KTOL
    from .kolmogorov_da import SensorAdvice, assimilate_kolmogorov

    # None means the 2-D default; an explicit tolerance is kept as given, 0.1 included (v3.1.1: 0.1 used to be
    # read as "not given" and silently became 0.5)
    tol = KTOL if tol is None else float(tol)
    opts = dict(options or {})
    say("assimilate", "2D Kolmogorov：4D-Var 滚动窗口同化，最后一个窗口做留出传感器重拟合")
    result = assimilate_kolmogorov(view, obs, "mfvar", lf_coefficients, opts, verify=True, tol=tol)
    v = result.info["verdict"]
    last = result.info["per_window"][-1]
    misfit = float(v["misfit"]) if v["misfit"] is not None else math.nan  # None: no reading in the last window
    rounds = [DARound(int(result.info["lf_n"]), v["state"], v["predicted"], None, misfit, None,
                      f"{len(result.info['per_window'])} 个窗口，末窗 L-BFGS {last['iterations']} 步")]
    rec = None
    if v["state"] != VERIFIED and v["action"] == REQUEST_SENSOR and v["recommend"] is not None:
        rec = SensorAdvice(v["recommend"][0], v["recommend"][1], v["recommend_why"] or "", v["predicted"])
    reasons = list(v["reasons"]) or [f"留出估计误差 {v['predicted']:.3g} ≤ tol/2，读数拟合 {v['misfit']:.3g}σ，"
                                     f"传感器覆盖全域（最大空洞 {v['coverage']:.2f}）"]
    action = DONE if v["state"] == VERIFIED else v["action"]
    report = DAReport(view, tol, v["state"], action, result, recommendation=rec, rounds=rounds, reasons=reasons,
                      lf_n=int(result.info["lf_n"]), runtime=time.perf_counter() - started, window=v.get("window"))
    if memory is not None:
        memory.add({"signature": view.signature(), "tol": tol, "lf_n": report.lf_n, "state": report.state,
                    "action": action, "rounds": 1, "method": result.method, "misfit": result.obs_misfit,
                    "sensors": int(obs.sensors().shape[0]), "readings": len(obs),
                    "coverage": float(v["coverage"]) if v["coverage"] is not None and math.isfinite(v["coverage"]) else None})
    return report


def _convection_grid(nx: int) -> dict:
    return {"nx": int(nx), "ny": int(nx) // 2 + 1}


def _convection(view, obs, tol, options, memory, say, started, budget: int = BUDGET,
                start_lf_n: int | None = None) -> DAReport:
    """Rayleigh-Benard: only the buoyancy is read; the LF ensemble filter infers the velocity, and the verdict on
    the last frames is built from held-out sensors (see ``convection_da``).

    v3.3.0: rounds over the LF grid, like the 1-D agent. Start on 64 x 33 (or ``lf_n``); when the answer is not
    VERIFIED although the sensors cover the box, the LF model is the suspect: refine to twice the grid (up to
    ``max_lf_n``, default 128 x 65) and go again. When the sensors leave a hole, ask for a sensor instead: a finer
    model cannot see where nobody measures. A blown-up LF also moves to the finer grid."""
    from .convection_da import TOL as CTOL
    from .convection_da import AssimilationFailed, assimilate_convection, coefficients, lf_ra, ra_cap
    from .kolmogorov_da import SensorAdvice

    tol = CTOL if tol is None else float(tol)
    opts = dict(options or {})
    nx = int(start_lf_n or opts.pop("lf_n", 0) or opts.get("nx") or 64)
    ny_first = opts.pop("ny", None)
    max_nx = int(opts.pop("max_lf_n", 0) or 128)
    budget = max(1, int(budget))
    total_budget = opts.get("time_budget")
    deadline = (started + float(total_budget)) if total_budget is not None else None
    rounds, result, v = [], None, None
    answers = []  # (result, verdict) of every round that produced an answer
    for k in range(budget):
        grid = _convection_grid(nx) if (k > 0 or ny_first is None) else {"nx": nx, "ny": int(ny_first)}
        say("assimilate", f"第 {k + 1} 轮：Rayleigh–Bénard，只测浮力，{grid['nx']}×{grid['ny']} 低保真集合卡尔曼滤波反推速度")
        can_refine = 2 * nx <= max_nx and k + 1 < budget
        round_opts = {**opts, **grid, "_progress": say}
        if deadline is not None:
            rem = deadline - time.perf_counter()
            if rem <= 0:
                exc = AssimilationFailed(f"超出时间预算（{total_budget:g} s）")
                exc.lf_n, exc.rounds = nx, len(rounds) + 1
                if result is not None:
                    rounds.append(DARound(nx, UNVERIFIED, None, None, math.nan, None,
                                          f"{grid['nx']}×{grid['ny']} 超出时间预算，保留上一轮答案"))
                    break
                raise exc
            round_opts["time_budget"] = rem
        try:
            result = assimilate_convection(view, obs, "mf_enkf", round_opts, verify=True, tol=tol)
        except AssimilationFailed as exc:
            is_timeout = isinstance(exc.__cause__, TimeoutError) or "超出时间预算" in str(exc)
            if result is not None:  # keep the previous working answer
                why_stop = "超出时间预算" if is_timeout else "的低保真发散了"
                rounds.append(DARound(nx, UNVERIFIED, None, None, math.nan, None,
                                      f"{grid['nx']}×{grid['ny']} {why_stop}，保留上一轮 {result.info['nx']}×{result.info['ny']} 的答案（{exc}）"))
                break
            if is_timeout or not can_refine:
                if rounds:  # every grid tried failed: say which, for the exam's row
                    why_all = "都未能完成" if is_timeout else "的低保真都发散了"
                    exc = AssimilationFailed(f"{'、'.join(f'{r.lf_n}×{r.lf_n // 2 + 1}' for r in rounds)} 和 "
                                             f"{grid['nx']}×{grid['ny']} {why_all}（{exc}）")
                exc.lf_n, exc.rounds = nx, len(rounds) + 1
                raise exc
            rounds.append(DARound(nx, UNVERIFIED, None, None, math.nan, None,
                                  f"{grid['nx']}×{grid['ny']} 的低保真发散了，加密到 {2 * nx}×{nx + 1}（{exc}）"))
            nx *= 2
            continue
        v = result.info["verdict"]
        answers.append((result, v))
        consistency = float(v["consistency"]) if v["consistency"] is not None else math.nan
        where = f"{result.info['frames']} 帧滤波，{grid['nx']}×{grid['ny']} 低保真"
        covered = v["coverage"] is not None and v["coverage"] <= v["coverage_needed"]
        if v["state"] == VERIFIED:
            rounds.append(DARound(nx, v["state"], v["predicted"], v["held_out_b"], consistency, None, f"{where}：可信，停"))
            break
        if not covered:
            rounds.append(DARound(nx, v["state"], v["predicted"], v["held_out_b"], consistency, None,
                                  f"{where}：传感器有空洞，加密模型也看不到没测的地方，请求补测"))
            break
        # refining only pays when the finer LF can run the true Ra: on The Well's Ra 1e8 a 128 x 65 LF still runs
        # capped (2.4e7), was worse than 64 x 33 and blew up on 4 of 12 cases (v3.3.0 real-data trial)
        Ra = coefficients(view)["Ra"]
        fine_grid = _convection_grid(2 * nx)
        fine_cap = ra_cap({**opts, **fine_grid})
        fine_ra = lf_ra(view, {**opts, **fine_grid})
        if can_refine and fine_cap >= Ra:
            rounds.append(DARound(nx, v["state"], v["predicted"], v["held_out_b"], consistency, None,
                                  f"{where}：传感器覆盖了全域但还不可信，怀疑低保真太粗，加密到 {2 * nx}×{nx + 1}"))
            nx *= 2
            continue
        if can_refine:
            why = (f"加密到 {2 * nx}×{nx + 1} 的网格上限也只有 Ra = {fine_cap:.1e}（真实 Ra = {Ra:.0e}，"
                   f"运行 Ra = {fine_ra:.1e}），换来的仍是有偏的模型，不加密")
        else:
            why = "已是最细的低保真网格" if 2 * nx > max_nx else "轮数用完"
        rounds.append(DARound(nx, v["state"], v["predicted"], v["held_out_b"], consistency, None, f"{where}：{why}，停"))
        break
    # hand back the answer the agent's own verdict rates best (state first, then actionable over mismatch, then smaller error)
    rank = {VERIFIED: 2, CANDIDATE: 1}
    best = max(answers, key=lambda a: (rank.get(a[1]["state"], 0),
                                       1 if a[1]["action"] != MODEL_MISMATCH else 0,
                                       -(a[1]["predicted"] if a[1]["predicted"] is not None else math.inf)))
    picked = None
    if best[0] is not result:
        result, v = best
        picked = f"细网格的答案按判定反而更差，交回 {result.info['nx']}×{result.info['ny']} 的答案"
    rec = None
    if v["state"] != VERIFIED and v["action"] == REQUEST_SENSOR and v["recommend"] is not None:
        rec = SensorAdvice(v["recommend"][0], v["recommend"][1], v["recommend_why"] or "速度集合分歧最大的地方",
                           v["predicted"])
    reasons = list(v["reasons"]) or [(f"速度误差估计 {v['predicted']:.3g} ≤ tol/2，留出浮力误差 {v['held_out_b']:.3g}，"
                                      f"传感器覆盖全域（最大空洞 {v['coverage']:.2f}）")]
    if picked:
        reasons.insert(0, picked)
    action = DONE if v["state"] == VERIFIED else v["action"]
    report = DAReport(view, tol, v["state"], action, result, recommendation=rec, rounds=rounds, reasons=reasons,
                      lf_n=int(result.info["nx"]), runtime=time.perf_counter() - started, window=v.get("window"),
                      scales=v.get("scales"))
    if memory is not None:
        memory.add({"signature": view.signature(), "tol": tol, "lf_n": report.lf_n, "state": report.state,
                    "action": action, "rounds": len(rounds), "method": result.method, "misfit": result.obs_misfit,
                    "sensors": int(obs.sensors().shape[0]), "readings": len(obs),
                    "Ra": float(result.info["Ra"]), "coverage": float(v["coverage"])})
    return report
