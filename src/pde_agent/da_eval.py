"""``pde-agent eval --da``: the assimilation exam. Hidden truths, honest verdicts, useful sensor advice.

Two groups of heat cases (``da_exam.heat_case``): enough sensors (6 uniform, 8 random, 6 around a gap) and
under-observed ones (6 or 4 crowded into the first 30% of the interval, or only 2). For each case:

1. assimilate and judge (``identifiability.assess``) without the truth; then score with it: a VERIFIED answer
   whose hidden error exceeds the tolerance is a false VERIFIED, the number that must stay 0;
2. for every case that is not VERIFIED, ask where the next sensor should go (``active_sensing.recommend``),
   measure there (from the hidden truth, same noise), and compare the error with a sensor at each of
   ``RANDOM_DRAWS`` random positions: the recommendation wins when it beats the median of them;
3. judge again with the recommended sensor: does the answer become VERIFIED?

The truth is used only after the verdict and the recommendation are fixed.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np

from .active_sensing import DEFAULT_STRATEGY, random_positions, recommend
from .assimilate import assimilate
from .da_exam import heat_case
from .identifiability import TOL, VERIFIED, assess, posterior
from .observation import ObservationSet, sample

SUFFICIENT = (("uniform", 6), ("random", 8), ("occluded", 6))
UNDER = (("eccentric", 6), ("eccentric", 4), ("uniform", 2))
SEEDS = range(4)
RANDOM_DRAWS = 8
NEW_SENSOR_SEED = 7  # the same noise for the recommended and the random sensors


@dataclass
class DACaseResult:
    name: str
    group: str  # sufficient | under
    state: str
    error: float  # hidden relative L2 error over the space-time field
    predicted: float
    loso: float | None
    false_verified: bool
    recommended_x: float | None = None
    error_after: float | None = None  # with the recommended sensor
    random_median: float | None = None  # median error with one random sensor instead
    beats_random: bool | None = None
    state_after: str | None = None
    runtime: float = 0.0


def with_sensor(case, obs: ObservationSet, x: float) -> ObservationSet:
    """The readings plus one more sensor at x (read from the hidden truth at the same times, same noise level)."""
    times = np.unique(obs.times)
    new = sample(case.truth, [x], times, float(np.max(obs.sigma())), seed=NEW_SENSOR_SEED)
    return ObservationSet(np.vstack([obs.coords, new.coords]), np.concatenate([obs.values, new.values]),
                          np.concatenate([obs.times, new.times]),
                          obs.noise_std if np.ndim(obs.noise_std) == 0 else np.concatenate([obs.sigma(), new.sigma()]))


def run_case(kind: str, sensors: int, seed: int, group: str, tol: float = TOL) -> DACaseResult:
    start = time.perf_counter()
    case = heat_case(seed=seed, kind=kind, sensors=sensors)
    result, verdict, judged = assess(case.problem, case.obs, tol, case.lf_coefficients)
    error = case.score(result)["space_time"]  # the truth, only now
    out = DACaseResult(case.name, group, verdict.state, error, verdict.evidence.predicted, verdict.evidence.loso,
                       verdict.state == VERIFIED and error > tol)
    if verdict.state != VERIFIED:
        own = posterior(case.problem, case.obs, result)
        rec = recommend(own, result.u, case.obs, DEFAULT_STRATEGY, r_need=verdict.evidence.r_need, report=judged)
        added = with_sensor(case, case.obs, rec.x)
        after, verdict_after, _ = assess(case.problem, added, tol, case.lf_coefficients)
        randoms = []
        for x in random_positions(own, case.obs, RANDOM_DRAWS, seed=seed):
            fit = assimilate(case.problem, with_sensor(case, case.obs, float(x)), "mfvar",
                             lf_coefficients=case.lf_coefficients)
            randoms.append(case.score(fit)["space_time"])
        out.recommended_x = rec.x
        out.error_after = case.score(after)["space_time"]
        out.random_median = float(np.median(randoms))
        out.beats_random = out.error_after < out.random_median
        out.state_after = verdict_after.state
    out.runtime = time.perf_counter() - start
    return out


def run_da_eval(tol: float = TOL, seeds=SEEDS, progress=None) -> dict:
    rows: list[DACaseResult] = []
    for group, layouts in (("sufficient", SUFFICIENT), ("under", UNDER)):
        for kind, sensors in layouts:
            for seed in seeds:
                row = run_case(kind, sensors, seed, group, tol)
                rows.append(row)
                if progress:
                    progress(row)
    return {"tol": tol, "cases": [asdict(r) for r in rows], "summary": summarize(rows)}


def summarize(rows: list[DACaseResult]) -> dict:
    verified = [r for r in rows if r.state == VERIFIED]
    under = [r for r in rows if r.group == "under"]
    enough = [r for r in rows if r.group == "sufficient"]
    asked = [r for r in rows if r.beats_random is not None]
    return {
        "cases": len(rows),
        "verified": len(verified),
        "false_verified": sum(r.false_verified for r in rows),
        "under_flagged": sum(r.state != VERIFIED for r in under),
        "under": len(under),
        "sufficient_verified": sum(r.state == VERIFIED for r in enough),
        "sufficient": len(enough),
        "sensor_asked": len(asked),
        "sensor_beats_random": sum(bool(r.beats_random) for r in asked),
        "flipped_to_verified": sum(r.state_after == VERIFIED for r in asked),
        "flipped_false": sum(r.state_after == VERIFIED and r.error_after > 0 and r.error_after > TOL for r in asked),
    }
