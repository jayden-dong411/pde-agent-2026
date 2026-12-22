"""The three-state verdict for any equation (v3.11.0): VERIFIED / CANDIDATE / UNVERIFIED without a word about the PDE.

``ensemble_da`` answers; this module says how far the answer can be trusted. It never sees the truth and uses only
three kinds of evidence, all measured on the problem at hand:

1. **sensors left out**: the ensemble is run again without a third of the sensors, three times. Each run predicts the
   readings it did not get, and the miss is compared with what the run itself expected (its spread and the noise).
   ``ratio`` = 1 is an honest spread; a larger one means the ensemble is too sure of itself. The check says something
   only if those runs still know the field: one that expects to miss by half the field is right whatever happens;
2. **the ensemble's spread**: its own error estimate over the whole space-time field;
3. **the solver's own error** (``ensemble_da.numerical_errors``): the grid doubled at a fixed time step, and the step
   halved on a fixed grid, both on the answer.

The predicted error is ``hypot(spread x inflation, numerical)``: the spread is inflated when the left-out sensors or
the fit say it is too small, never deflated; the numerical part is twice the change seen when refining (what is left
for a method of first order; less for a better one).

VERIFIED asks for all of: ``ceiling`` = ``CHANCE`` x the inflated spread + the numerical part <= tol, the left-out sensors within ``HELD_OK`` and
missed by at most ``FAR`` x tol, the readings fitted
to the noise within what chance allows for their number, the solver's error a small part of the tolerance, and at
least two sensors (with one there is nothing to leave out). UNVERIFIED: the readings contradict the model, the solver
has not converged, or the predicted error is beyond ``FAR`` x tol. Everything else is CANDIDATE.

An error shared by every ensemble, such as a wrong equation that still fits the readings, is invisible to all of the
above. v3.12.0 asks about it separately (``equation_check``): VERIFIED also needs that no change of the equation is
called for by the readings, and that they would have shown one that matters.
The thresholds were chosen on four equations and checked on two others (``generic_exam``). The first check (240 cases)
let one answer through that was wrong: two sensors, and without either one the ensemble knew next to nothing, so its
left-out check could not fail. The limit on that miss was added then, and the check repeated on new cases.
v3.12.0 drew new cases again and found another one: nothing was broken, but the reading that mattered most, at the edge
of a gap between the sensors, was off by 3.4 of its standard deviations. Until then VERIFIED asked for predicted <=
tol / 2, which leaves two standard deviations at most and less with a solver error on top; now it is ``CHANCE`` = 2.5
with the solver's error, which is no matter of luck, added in full.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .equation_check import WRONG
from .identifiability import CANDIDATE, FAR, MISFIT_OK, UNVERIFIED, VERIFIED

FOLDS = 3
# thresholds chosen on 256 cases of the four ``generic_exam.TUNE_FAMILIES``; no case of the other two was used
HELD_OK = 1.3  # rms miss at left-out sensors, in units of the expected miss
NUMERICAL_SHARE = 0.25  # the solver's error may take this share of the tolerance
NUMERICAL_LEFT = 2.0  # error left / change seen when refining, for a first-order method
CHANCE = 2.5  # standard deviations of bad luck in the readings that a VERIFIED answer has to survive (v3.12.0)
FIT_SIGMAS = 3.0  # how many of its own standard deviations the misfit may lie above 1


@dataclass
class GenericEvidence:
    tol: float
    readings: int
    sensors: int
    misfit: float  # rms residual of the readings / their std
    spread: float  # the ensemble's rms spread / rms field, whole space-time
    held: dict | None  # ``ensemble_da._held_out``; None with a single sensor
    numerics: dict | None  # ``ensemble_da.numerical_errors``
    equation: object | None = None  # ``equation_check.EquationCheck``; None: not asked
    coefficients: float = 0.0  # error of the field from coefficients that were estimated too, relative (one std)

    @property
    def misfit_limit(self) -> float:
        """The rms of N unit normal numbers scatters by about 1 / sqrt(2 N) around 1."""
        return min(MISFIT_OK, 1.0 + FIT_SIGMAS / math.sqrt(2.0 * max(1, self.readings)))

    @property
    def held_ratio(self) -> float | None:
        return None if self.held is None else float(self.held["ratio"])

    @property
    def held_error(self) -> float | None:
        """How far the runs without some sensors miss their readings, beyond the noise, relative to the readings."""
        return None if self.held is None else float(self.held.get("error", math.nan))

    @property
    def held_error_limit(self) -> float:
        return FAR * self.tol

    @property
    def numerical(self) -> float:
        if not self.numerics:
            return math.inf
        parts = math.hypot(self.numerics.get("space") or 0.0, self.numerics.get("time") or 0.0)
        return NUMERICAL_LEFT * max(float(self.numerics["total"]), parts)

    @property
    def numerical_limit(self) -> float:
        return NUMERICAL_SHARE * self.tol

    @property
    def inflation(self) -> float:
        """How much too small the spread is, by the sensors left out; at least 1."""
        if self.held is None:
            return 1.0
        return max(1.0, float(self.held["ratio"]))

    @property
    def predicted(self) -> float:
        return math.hypot(self.spread * self.inflation, self.coefficients * self.inflation, self.numerical)

    @property
    def ceiling(self) -> float:
        """What the error may still be when the noise is unlucky: luck goes with the spread, not with the solver."""
        return CHANCE * math.hypot(self.spread, self.coefficients) * self.inflation + self.numerical

    def to_dict(self) -> dict:
        def number(v):
            return float(v) if v is not None and math.isfinite(v) else None

        n = self.numerics or {}
        return {"generic": True, "predicted": number(self.predicted), "ceiling": number(self.ceiling), "spread": number(self.spread),
                "inflation": number(self.inflation), "held_ratio": number(self.held_ratio), "held_limit": HELD_OK,
                "held_error": number(self.held_error), "held_error_limit": self.held_error_limit,
                "folds": (self.held or {}).get("folds"),
                "misfit": number(self.misfit), "misfit_limit": self.misfit_limit, "numerical": number(self.numerical),
                "numerical_limit": self.numerical_limit, "space": number(n.get("space")), "time": number(n.get("time")),
                "coefficients": number(self.coefficients),
                "equation": None if self.equation is None else self.equation.to_dict()}


@dataclass
class GenericVerdict:
    state: str
    evidence: GenericEvidence
    reasons: list[str]
    contradicted: bool = False  # the readings do not fit the model: another sensor would not help
    unconverged: bool = False  # the solver's own error is too large: another sensor would not help either

    @property
    def verified(self) -> bool:
        return self.state == VERIFIED


@dataclass
class NextSensor:
    """Where one more sensor cuts the ensemble's spread the most (a virtual update, no reading made up)."""

    x: float
    predicted_before: float
    predicted_after: float
    why: str = "能让各成员的差别缩得最多"
    y: float | None = None  # 2-D

    def text(self) -> str:
        where = f"x = {self.x:.3g}" if self.y is None else f"({self.x:.3g}, {self.y:.3g})"
        return (f"建议下一个传感器放在 {where}（{self.why}）："
                f"误差估计 {self.predicted_before:.3g} → {self.predicted_after:.3g}")


def evidence(result, obs, tol: float) -> GenericEvidence:
    """The evidence in an ``ensemble_da`` result that was run with ``folds`` and ``numerics``."""
    info = result.info
    return GenericEvidence(float(tol), len(obs), len(obs.sensors()), float(result.obs_misfit), float(info["spread"]),
                           info.get("held_out"), info.get("numerics"))


def next_sensor(result, ev: GenericEvidence) -> NextSensor | None:
    advice = result.info.get("advice")
    if not advice or not math.isfinite(ev.predicted):
        return None
    after = math.hypot(float(advice["spread_after"]) * ev.inflation, ev.numerical)
    if "y" in advice:
        return NextSensor(float(advice["x"]), ev.predicted, after, "能让场的不确定度缩得最多", float(advice["y"]))
    return NextSensor(float(advice["x"]), ev.predicted, after)


def judge(ev: GenericEvidence) -> GenericVerdict:
    reasons: list[str] = []
    tol = ev.tol
    broken = [name for name, value in (("集合离散度", ev.spread), ("读数拟合", ev.misfit), ("求解器误差", ev.numerical))
              if not math.isfinite(value)]
    if broken:  # every comparison with NaN is False: it would slip past the rules below
        return GenericVerdict(UNVERIFIED, ev, [f"{'、'.join(broken)}算不出有限的数：判定不了"], unconverged=True)
    contradicted = ev.misfit > MISFIT_OK
    unconverged = ev.numerical > tol
    if contradicted:
        reasons.append(f"读数只拟合到 {ev.misfit:.3g} 倍噪声：方程、系数、边界或求解器和数据对不上")
    asked = ev.equation
    if asked is not None and asked.state == WRONG:
        contradicted = True
        reasons += asked.reasons
    if unconverged:
        reasons.append(f"求解器自身的误差约 {ev.numerical:.2g}，超过容差 {tol:g}：网格或时间步不够细")
    if ev.predicted > FAR * tol:
        reasons.append(f"误差估计 {ev.predicted:.3g}，远超精度要求 {tol:g}")
    if reasons:
        return GenericVerdict(UNVERIFIED, ev, reasons, contradicted, unconverged)
    if ev.ceiling > tol:
        reasons.append(f"误差估计 {ev.predicted:.3g}，运气不好时可能到 {ev.ceiling:.3g}（离散度的 {CHANCE:g} 倍加求解器误差，要 ≤ {tol:g}）")
    if ev.held_ratio is None:
        reasons.append("只有一个传感器，做不了留出检查" if ev.sensors < 2 else "没有做留出检查")
    elif not ev.held_ratio <= HELD_OK:
        reasons.append(f"留出的传感器偏差是预期的 {ev.held_ratio:.3g} 倍（要 ≤ {HELD_OK:g}）：集合对自己的误差估得太小")
    elif not ev.held_error <= ev.held_error_limit:
        reasons.append(f"拿掉一部分传感器后，读数预测误差有 {ev.held_error:.3g}（要 ≤ {ev.held_error_limit:.3g}）："
                       "剩下的传感器几乎定不出这个场，留出检查说明不了答案准不准")
    if ev.misfit > ev.misfit_limit:
        reasons.append(f"读数拟合 {ev.misfit:.3g} 倍噪声，{ev.readings} 个读数只靠运气到不了这么大（上限 {ev.misfit_limit:.3g}）："
                       "可能有集合修正不了的细节")
    if ev.numerical > ev.numerical_limit:
        reasons.append(f"求解器自身的误差约 {ev.numerical:.2g}，占容差太多（要 ≤ {ev.numerical_limit:.2g}）")
    if asked is not None and not asked.ok:
        reasons += asked.reasons
    if reasons:
        return GenericVerdict(CANDIDATE, ev, reasons)
    return GenericVerdict(VERIFIED, ev, ["误差估计有余量、留出的传感器预测得准、读数拟合到噪声水平、求解器误差够小",
                                         *(asked.reasons if asked is not None else [])])
