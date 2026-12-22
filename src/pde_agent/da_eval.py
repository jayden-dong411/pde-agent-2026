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
from .identifiability import TOL, UNVERIFIED, VERIFIED, assess, posterior
from .observation import ObservationSet, relative_l2, sample
from .verdict_calibration import verdict_window

SUFFICIENT = (("uniform", 6), ("random", 8), ("occluded", 6))
UNDER = (("eccentric", 6), ("eccentric", 4), ("uniform", 2))
SEEDS = range(4)
RANDOM_DRAWS = 8
NEW_SENSOR_SEED = 7  # the same noise for the recommended and the random sensors (added to the same readings)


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


def with_sensor(case, obs: ObservationSet, x: float, added: int = 0) -> ObservationSet:
    """The readings plus one more sensor at x (read from the hidden truth at the same times, same noise level)."""
    times = np.unique(obs.times)
    # ``added``: how many sensors were added before this one. Candidates for the same next sensor share its
    # noise (a fair comparison), while a second and third added sensor get noise of their own (v3.1.1: every
    # added sensor used to repeat the first one's noise exactly)
    new = sample(case.truth, [x], times, float(np.max(obs.sigma())), seed=_new_sensor_seed(added))
    return ObservationSet(np.vstack([obs.coords, new.coords]), np.concatenate([obs.values, new.values]),
                          np.concatenate([obs.times, new.times]),
                          obs.noise_std if np.ndim(obs.noise_std) == 0 else np.concatenate([obs.sigma(), new.sigma()]))


def _new_sensor_seed(added: int) -> int:
    return NEW_SENSOR_SEED + 104_729 * int(added)  # the first added sensor keeps the seed of earlier versions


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
    cases = [asdict(r) for r in rows]
    return {"tol": tol, "cases": cases, "summary": summarize(rows, tol),
            "calibration": regression_calibration(cases, "error", tol)}


def summarize(rows: list[DACaseResult], tol: float = TOL) -> dict:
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
        "flipped_false": sum(r.state_after == VERIFIED and r.error_after > 0 and r.error_after > tol for r in asked),
    }


# --- v2.9.0: alpha inversion coverage, Burgers rolling windows ------------------------------------------------

INVERSION_TRUTHS = (0,)  # the hidden truths (heat_case seeds) read again with fresh noise
INVERSION_REPS = 100
INVERSION_GUESS = 0.1  # what the inversion is told (the truth is 0.05)
COVERAGE_BAND = (0.90, 0.98)  # the 95% intervals' coverage must land here
STEADY_SEEDS = range(4)  # near-steady exams: readings only in (10, 12]
BURGERS_SEEDS = range(6)
BURGERS_MODEL_ERRORS = (0.3, -0.3)  # the assimilator's viscosity is off by this much
BURGERS_WINDOWS = 4


def _inversion_job(job):
    """One inversion of the exam (run in a worker process)."""
    from .inversion import IDENTIFIED, invert_alpha

    kind, truth, r, guess = job
    if kind == "coverage":
        case = heat_case(seed=truth, noise_seed=10_000 + 1_000 * truth + r, alpha_guess=guess)
        inv = invert_alpha(case.problem, case.obs)
        return {"truth": truth, "rep": r, "alpha": inv.alpha, "interval": list(inv.interval),
                "fisher": list(inv.fisher), "covers": inv.covers(case.alpha),
                "covers_fisher": inv.covers(case.alpha, "fisher"), "state": inv.state, "inflate": inv.inflate}
    case = heat_case(seed=truth, t_final=12.0, read_from=10.0, alpha_guess=guess)
    inv = invert_alpha(case.problem, case.obs)
    return {"seed": truth, "alpha": inv.alpha, "interval": list(inv.interval), "state": inv.state,
            "near_steady": inv.near_steady, "flagged": inv.state != IDENTIFIED and inv.near_steady,
            "signal": inv.signal}


def run_inversion_eval(truths=INVERSION_TRUTHS, reps: int = INVERSION_REPS, guess: float = INVERSION_GUESS,
                       progress=None, workers: int | None = None) -> dict:
    """Coverage of the 95% intervals for alpha over ``reps`` noise draws per hidden truth, and the near-steady
    exams (which must not come out as identified).

    v3.4.1: the draws run in ``workers`` processes (default: every core), each with one BLAS thread; one draw
    takes about 2 s single-threaded but about 11 s when BLAS spreads its small solves over 4 threads, which
    kept this exam out of the release gate. The result is the same in any order (every draw has its own seed)."""
    import os
    from concurrent.futures import ProcessPoolExecutor

    from .inversion import IDENTIFIED

    jobs = [("coverage", t, r, guess) for t in truths for r in range(int(reps))]
    jobs += [("steady", seed, 0, guess) for seed in STEADY_SEEDS]
    workers = max(1, workers or min(len(jobs), os.cpu_count() or 1))
    if workers <= 1:
        out = []
        for job in jobs:
            out.append(_inversion_job(job))
            if progress:
                progress(job[0], out[-1])
    else:
        import multiprocessing as mp

        from .sandbox import ONE_THREAD

        saved = {k: os.environ.get(k) for k in ONE_THREAD}
        os.environ.update({k: "1" for k in ONE_THREAD})  # fresh (spawned) workers read these when numpy loads
        try:
            with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
                out = []
                for job, row in zip(jobs, pool.map(_inversion_job, jobs, chunksize=4)):
                    out.append(row)
                    if progress:
                        progress(job[0], row)
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
    rows = [row for job, row in zip(jobs, out) if job[0] == "coverage"]
    steady = [row for job, row in zip(jobs, out) if job[0] == "steady"]
    alpha = np.array([r["alpha"] for r in rows])
    summary = {
        "draws": len(rows),
        "coverage": float(np.mean([r["covers"] for r in rows])) if rows else None,
        "coverage_fisher": float(np.mean([r["covers_fisher"] for r in rows])) if rows else None,
        "per_truth": {str(t): float(np.mean([r["covers"] for r in rows if r["truth"] == t])) for t in truths},
        "alpha_mean": float(alpha.mean()) if rows else None,
        "alpha_sd": float(alpha.std()) if rows else None,
        "identified": sum(r["state"] == IDENTIFIED for r in rows),
        "steady_flagged": sum(r["flagged"] for r in steady),
        "steady": len(steady),
        "band": list(COVERAGE_BAND),
    }
    return {"cases": rows, "steady": steady, "summary": summary}


def run_burgers_eval(seeds=BURGERS_SEEDS, model_errors=BURGERS_MODEL_ERRORS, windows: int = BURGERS_WINDOWS,
                     perfect: bool = True, progress=None) -> dict:
    """One window over the whole period against rolling short windows, same fine grid, hidden Cole-Hopf truth.

    The groups with a model error (the assimilator's viscosity off) are the acceptance; the perfect-model group
    is reported too (there one long window, which uses every reading for the initial data, may well win)."""
    from .burgers_da import DEFAULTS as BDEFAULTS
    from .burgers_da import assimilate_burgers, rolling
    from .da_exam import burgers_case
    from .observation import relative_l2

    rows = []
    errors = list(model_errors) + ([0.0] if perfect else [])
    for err in errors:
        for seed in seeds:
            case = burgers_case(seed=seed, model_error=err)
            single = assimilate_burgers(case.problem, case.obs, case.lf_coefficients,
                                        {"nt": BDEFAULTS["nt"] * windows})
            roll = rolling(case.problem, case.obs, windows, case.lf_coefficients)
            truth = case.truth_on(single.x, single.times)
            row = {"seed": seed, "model_error": err, "single": relative_l2(single.u, truth),
                   "rolling": relative_l2(roll.u, truth), "lf": relative_l2(roll.lf, truth),
                   "single_misfit": single.obs_misfit, "rolling_misfit": roll.obs_misfit,
                   "single_time": single.runtime, "rolling_time": roll.runtime}
            row["rolling_wins"] = row["rolling"] < row["single"]
            rows.append(row)
            if progress:
                progress(row)

    def group(pick):
        part = [r for r in rows if pick(r)]
        if not part:
            return None
        return {"cases": len(part), "rolling_wins": sum(r["rolling_wins"] for r in part),
                "single_median": float(np.median([r["single"] for r in part])),
                "rolling_median": float(np.median([r["rolling"] for r in part])),
                "lf_median": float(np.median([r["lf"] for r in part]))}

    return {"cases": rows, "windows": windows,
            "summary": {"model_error": group(lambda r: r["model_error"] != 0.0),
                        "perfect": group(lambda r: r["model_error"] == 0.0)}}


# --- v3.0.0: the same exam under the agent's own scheduling -------------------------------------------------

AGENT_START_LF_N = 4  # start the agent on a deliberately coarse LF grid, so it has to decide to refine


def run_agent_eval(tol: float = TOL, seeds=SEEDS, budget: int | None = None, start_lf_n: int = AGENT_START_LF_N,
                   progress=None) -> dict:
    """The v2.8.0 exam (``SUFFICIENT`` and ``UNDER``) with ``da_agent.assimilate_with_agent`` deciding: refine the
    LF model or ask for a sensor, within the budget. The truth scores the answer only afterwards."""
    from .da_agent import BUDGET, REQUEST_SENSOR, assimilate_with_agent

    budget = budget or BUDGET
    rows = []
    for group, layouts in (("sufficient", SUFFICIENT), ("under", UNDER)):
        for kind, sensors in layouts:
            for seed in seeds:
                case = heat_case(seed=seed, kind=kind, sensors=sensors)
                report = assimilate_with_agent(case.problem, case.obs, tol, budget, case.lf_coefficients,
                                               start_lf_n=start_lf_n)
                error = case.score(report.result)["space_time"]  # the truth, only now
                row = {"name": case.name, "group": group, "state": report.state, "action": report.action,
                       "error": error, "rounds": len(report.rounds), "lf_n": report.lf_n,
                       "false_verified": report.state == VERIFIED and error > tol,
                       "recommended_x": report.recommendation.x if report.recommendation is not None else None,
                       "runtime": report.runtime}
                rows.append(row)
                if progress:
                    progress(row)
    under = [r for r in rows if r["group"] == "under"]
    enough = [r for r in rows if r["group"] == "sufficient"]
    actions: dict[str, int] = {}
    for r in rows:
        actions[r["action"]] = actions.get(r["action"], 0) + 1
    summary = {
        "cases": len(rows), "budget": budget, "start_lf_n": start_lf_n,
        "verified": sum(r["state"] == VERIFIED for r in rows),
        "false_verified": sum(r["false_verified"] for r in rows),
        "under_flagged": sum(r["state"] != VERIFIED for r in under), "under": len(under),
        "under_asked_sensor": sum(r["action"] == REQUEST_SENSOR for r in under),
        "sufficient_verified": sum(r["state"] == VERIFIED for r in enough), "sufficient": len(enough),
        "max_rounds": max((r["rounds"] for r in rows), default=0),
        "refined": sum(r["lf_n"] > start_lf_n for r in rows),
        "actions": actions,
    }
    return {"tol": tol, "cases": rows, "summary": summary}


def with_sensor_2d(case, obs: ObservationSet, x: float, y: float, added: int = 0) -> ObservationSet:
    """2-D: the readings plus one more vorticity sensor at (x, y), read from the hidden truth at the same times."""
    from .kolmogorov_da import operator

    times = np.unique(obs.times)
    row = operator(case.frames.shape[-1], np.array([[x, y]]))
    clean = np.array([float((row @ f.ravel())[0]) for f in case.truth_at(times)])
    sigma = float(np.max(obs.sigma()))
    values = clean + np.random.default_rng(_new_sensor_seed(added) + 7919).normal(0.0, sigma, clean.size)
    return ObservationSet(np.vstack([obs.coords, np.tile([x, y], (times.size, 1))]), np.concatenate([obs.values, values]),
                          np.concatenate([obs.times, times]),
                          obs.noise_std if np.ndim(obs.noise_std) == 0 else np.concatenate([obs.sigma(), np.full(times.size, sigma)]))


# --- v3.1.0: 2-D Kolmogorov flow ---------------------------------------------------------------------------

KOLMOGOROV_CASES = (  # (group, layout, sensors, seed)
    ("sufficient", "uniform", 256, 0),
    ("sufficient", "uniform", 256, 1),
    ("moderate", "uniform", 144, 0),
    ("under", "uniform", 36, 0),
    ("under", "random", 64, 1),
    ("under", "eccentric", 256, 0),
    ("under", "occluded", 256, 1),
)
KOLMOGOROV_T = 2.0  # two 4D-Var windows


def kolmogorov_row(spec: tuple, tol: float | None = None, t_final: float = KOLMOGOROV_T) -> dict:
    """One 2-D case: every method, the verdict on 4D-Var's last window, then (only then) the hidden truth."""
    from .da_exam import kolmogorov_case
    from .kolmogorov_da import TOL as KTOL
    from .kolmogorov_da import assimilate_kolmogorov

    group, kind, sensors, seed = spec
    tol = KTOL if tol is None else float(tol)
    case = kolmogorov_case(seed=seed, sensors=sensors, kind=kind, t_final=t_final)
    result = assimilate_kolmogorov(case.problem, case.obs, "mfvar", case.lf_coefficients, verify=True, tol=tol)
    verdict = result.info["verdict"]
    baselines = {m: assimilate_kolmogorov(case.problem, case.obs, m, case.lf_coefficients)
                 for m in ("lf", "interp", "gappy_pod")}
    score = case.score(result)  # the truth, only now
    row = {"name": case.name, "group": group, "layout": kind, "sensors": int(len(case.obs.sensors())),
           "seed": seed, "state": verdict["state"], "action": verdict["action"], "predicted": verdict["predicted"],
           "misfit": verdict["misfit"], "coverage": verdict["coverage"], "recommend": verdict["recommend"],
           "error": score["space_time"], "last_window": score["last_window"], "velocity": score["velocity"],
           "runtime": result.runtime, "seconds_per_frame": result.info["seconds_per_frame"]}
    for name, other in baselines.items():
        row[name] = case.score(other)["space_time"]
        row[f"{name}_velocity"] = case.score(other)["velocity"]
    row["false_verified"] = verdict["state"] == VERIFIED and score["last_window"] > tol
    row["beats_all"] = all(row["error"] < row[m] for m in baselines)
    return row


def run_kolmogorov_eval(tol: float | None = None, cases=KOLMOGOROV_CASES, workers: int | None = None,
                        progress=None) -> dict:
    """The 2-D exam: 4D-Var against LF, interpolation and LF-Gappy POD at Re 1000, and the three-state verdict.
    Cases run in parallel processes (each one is single-threaded numpy/scipy)."""
    import os
    from concurrent.futures import ProcessPoolExecutor

    from .kolmogorov_da import TOL as KTOL

    tol = KTOL if tol is None else float(tol)
    workers = workers or min(len(cases), os.cpu_count() or 1)
    rows = []
    start = time.perf_counter()
    if workers <= 1:
        for spec in cases:
            rows.append(kolmogorov_row(spec, tol))
            if progress:
                progress(rows[-1])
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for row in pool.map(kolmogorov_row, cases, [tol] * len(cases)):
                rows.append(row)
                if progress:
                    progress(row)
    under = [r for r in rows if r["group"] == "under"]

    def median(key):
        return float(np.median([r[key] for r in rows]))

    summary = {
        "cases": len(rows), "tol": tol, "wall_seconds": time.perf_counter() - start,
        "verified": sum(r["state"] == VERIFIED for r in rows),
        "false_verified": sum(r["false_verified"] for r in rows),
        "under_flagged": sum(r["state"] != VERIFIED for r in under), "under": len(under),
        "beats_all": sum(r["beats_all"] for r in rows),
        "median": {m: median(m) for m in ("error", "lf", "interp", "gappy_pod")},
        "median_velocity": {m: median(k) for m, k in (("mfvar", "velocity"), ("lf", "lf_velocity"),
                                                      ("interp", "interp_velocity"), ("gappy_pod", "gappy_pod_velocity"))},
        "max_seconds_per_frame": max(r["seconds_per_frame"] for r in rows),
    }
    return {"tol": tol, "cases": rows, "summary": summary,
            "calibration": regression_calibration(rows, "last_window", tol)}


# --- v3.2.0: Rayleigh-Benard convection, buoyancy readings only ---------------------------------------------

CONVECTION_CASES = (  # (group, layout, sensors, trajectory)
    ("sufficient", "uniform", 128, 0),
    ("sufficient", "uniform", 64, 0),
    ("sufficient", "random", 96, 0),
    ("under", "uniform", 16, 0),
    ("under", "eccentric", 64, 0),
    ("under", "occluded", 64, 0),
)
CONVECTION_HIGH = (  # above Ra 1e6 the 64 x 33 LF runs at a capped Ra: a stress test that must not be VERIFIED wrongly
    ("high", "uniform", 128, 0),
    ("high", "uniform", 64, 0),
)
CONVECTION_RA = (1e6, 1e7)  # the synthetic exam's Rayleigh numbers (1e8 works too: its file takes ~3 minutes)
CONVECTION_WINDOW = (20.0, 30.0)  # time units: 40 readings at The Well's 0.25
CONVECTION_BUDGET = 1800.0  # seconds per case for the filter and its refits; past it the case counts as refused


def beats_baseline(a: float | None, b: float | None) -> bool | None:
    """Whether the agent's error ``a`` beats a baseline's ``b``. v3.4.1: a baseline that produced no answer is
    left out of the comparison (None) instead of counting as beaten; an agent with no answer never wins."""
    if b is None:
        return None
    return a is not None and a < b


def convection_row(spec: tuple, path: str | None = None, tol: float | None = None,
                   window: tuple[float, float] = CONVECTION_WINDOW, budget: float | None = CONVECTION_BUDGET,
                   lf_n: int | None = None, agent: bool = False, closure: str | None = None) -> dict:
    """One case: the filter with its verdict, the baselines, then (only then) the hidden truth. ``lf_n``: the LF
    grid (lf_n x lf_n/2+1; default 64). ``agent``: the agent's rounds (v3.3.0): it starts on ``lf_n`` and refines
    the LF up to 128 x 65 when the sensors cover the box but the answer is not VERIFIED. ``closure``: the LF above
    its grid's Ra cap ("cap" or "smagorinsky", v3.4.0; default the assimilator's)."""
    from .convection_da import TOL as CTOL
    from .convection_da import AssimilationFailed, assimilate_convection
    from .da_exam import convection_case

    group, kind, sensors, trajectory = spec
    tol = CTOL if tol is None else float(tol)
    case = convection_case(path, trajectory, window[0], window[1], sensors, kind)
    from .da_agent import _convection_grid, assimilate_with_agent

    started = time.perf_counter()
    row = {"name": case.name, "group": group, "Ra": case.Ra, "layout": kind, "trajectory": trajectory,
           "sensors": int(len(case.obs.sensors())), "failed": None, "lf_n": int(lf_n or 64), "rounds": 1}
    options = {"time_budget": budget, **({"closure": closure} if closure else {})}
    try:
        if agent:
            report = assimilate_with_agent(case.problem, case.obs, tol, 3, None,
                                           {**options, "lf_n": int(lf_n or 64)})
            result = report.result
            row.update(lf_n=int(report.lf_n), rounds=len(report.rounds))
            for r in report.rounds:  # v3.4.1: every grid the agent tried, not only the one it handed back
                row.setdefault("grids", []).append(int(r.lf_n))
        else:
            result = assimilate_convection(case.problem, case.obs, "mf_enkf",
                                           {**options, **_convection_grid(lf_n or 64)}, verify=True, tol=tol)
    except AssimilationFailed as exc:  # v3.2.1: the LF blew up or the time ran out: no answer, so refused
        result = None
        row.update(lf_n=int(getattr(exc, "lf_n", row["lf_n"])), rounds=int(getattr(exc, "rounds", 1)),
                   grids=[int(getattr(exc, "lf_n", row["lf_n"]))])
        row.update(failed=str(exc), state=UNVERIFIED, action="model_mismatch", predicted=None, held_out_b=None,
                   consistency=None, coverage=None, velocity=None, velocity_judged=None, b=None, b_judged=None,
                   runtime=time.perf_counter() - started, seconds_per_frame=None)
    if result is not None:
        v = result.info["verdict"]
        s = case.score(result)  # the truth, only after the verdict
        row.update(state=v["state"], action=v["action"], predicted=v["predicted"], held_out_b=v["held_out_b"],
                   consistency=v["consistency"], coverage=v["coverage"], velocity=s["velocity"],
                   velocity_judged=s["velocity_judged"], b=s["b"], b_judged=s["b_judged"],
                   seconds_per_frame=result.info["seconds_per_frame"])
        if v.get("scales") and s.get("scales"):  # v3.9.0: per-scale verdicts, scored like the velocity's
            row["scales"] = {k: {"state": q["state"], "predicted": q["predicted"], "tol": q["tol"],
                                 "error": s["scales"][k]} for k, q in v["scales"].items()}
        # v3.4.1: the time of every round (and of the refits behind each verdict), not only the last answer's
        row["runtime"] = time.perf_counter() - started
    row["baselines_failed"] = []
    baseline_opts = {k: v for k, v in options.items() if k != "time_budget"}
    for name in ("lf", "interp", "gappy_pod"):  # on the answer's own LF grid
        try:
            sb = case.score(assimilate_convection(case.problem, case.obs, name,
                                                 {**baseline_opts, **_convection_grid(row["lf_n"])}))
        except AssimilationFailed:
            sb = {"b_judged": None, "velocity_judged": None}
            row["baselines_failed"].append(name)
        row[f"{name}_b"] = sb["b_judged"]
        if name != "interp":
            row[f"{name}_velocity"] = sb.get("velocity_judged")

    less = beats_baseline
    row["false_verified"] = row["state"] == VERIFIED and row["velocity_judged"] > tol
    row["beats_lf"] = less(row["velocity_judged"], row["lf_velocity"])
    parts = [row["beats_lf"], less(row["velocity_judged"], row["gappy_pod_velocity"]),
             less(row["b_judged"], row["interp_b"])]
    row["beats_all"] = None if any(p is None for p in parts) else all(parts)
    return row


def well_specs(folder: str, trajectories: int = 5) -> list[tuple[str, tuple]]:
    """Real-data cases for every Well file under ``folder`` (test split preferred): per trajectory, 64 and 128
    uniform sensors; for trajectory 0 also 16 uniform and 64 eccentric (should be refused)."""
    from pathlib import Path

    from .the_well import open_file

    root = Path(folder).expanduser()
    files = sorted(root.rglob("rayleigh_benard_*.hdf5"))
    tests = [f for f in files if "test" in f.relative_to(root).parts] or files
    specs = []
    for f in tests:
        n = min(trajectories, open_file(f).trajectories)
        for k in range(n):
            specs.append((str(f), ("sufficient", "uniform", 128, k)))
            specs.append((str(f), ("sufficient", "uniform", 64, k)))
        specs.append((str(f), ("under", "uniform", 16, 0)))
        specs.append((str(f), ("under", "eccentric", 64, 0)))
    return specs


def _convection_job(args):
    path, spec, tol, window, lf_n, agent, closure = args
    return convection_row(spec, path, tol, window, lf_n=lf_n, agent=agent, closure=closure)


def run_convection_eval(folder: str | None = None, tol: float | None = None, workers: int | None = None,
                        window: tuple[float, float] = CONVECTION_WINDOW, trajectories: int = 5, progress=None,
                        ras: tuple = CONVECTION_RA, lf_n: int | None = None, agent: bool = False,
                        closure: str | None = None) -> dict:
    """The Rayleigh-Benard exam. Without ``folder``: synthetic files from the own solver (cached), one per Ra in
    ``ras``: ``CONVECTION_CASES`` at Ra 1e6, ``CONVECTION_HIGH`` above. With ``folder``: The Well's files found
    there. One calibration row per Ra (median errors and the share of answers in each state)."""
    import os
    from concurrent.futures import ProcessPoolExecutor

    from .convection_da import TOL as CTOL
    from .da_exam import synthetic_convection_file

    tol = CTOL if tol is None else float(tol)
    if folder:
        jobs = [(p, spec, tol, window, lf_n, agent, closure) for p, spec in well_specs(folder, trajectories)]
        if not jobs:
            raise ValueError(f"no rayleigh_benard_*.hdf5 under {folder}")
    else:
        jobs = []
        for Ra in ras:
            # a 128 x 65 LF needs a truth finer than itself
            path = synthetic_convection_file(float(Ra), fine=True if agent or (lf_n or 64) > 64 else None)
            specs = CONVECTION_CASES if Ra <= 1.01e6 else CONVECTION_HIGH
            jobs += [(path, spec, tol, window, lf_n, agent, closure) for spec in specs]
    workers = workers or min(len(jobs), os.cpu_count() or 1)
    start = time.perf_counter()
    rows = []
    if workers <= 1:
        for job in jobs:
            rows.append(_convection_job(job))
            if progress:
                progress(rows[-1])
    else:
        from concurrent.futures import as_completed

        with ProcessPoolExecutor(max_workers=workers) as pool:  # shown as they finish, kept in job order
            futures = {pool.submit(_convection_job, job): k for k, job in enumerate(jobs)}
            done = {}
            for fut in as_completed(futures):
                done[futures[fut]] = fut.result()
                if progress:
                    progress(done[futures[fut]])
            rows = [done[k] for k in range(len(jobs))]

    def med(part, key):
        vals = [r[key] for r in part if r.get(key) is not None]
        return float(np.median(vals)) if vals else None

    curve = []
    for Ra in sorted({r["Ra"] for r in rows}):
        part = [r for r in rows if r["Ra"] == Ra]
        n = len(part)
        curve.append({"Ra": Ra, "cases": n, "velocity": med(part, "velocity_judged"), "lf": med(part, "lf_velocity"),
                      "gappy_pod": med(part, "gappy_pod_velocity"), "b": med(part, "b_judged"),
                      "verified": sum(r["state"] == VERIFIED for r in part) / n,
                      "refused": sum(r["state"] != VERIFIED for r in part) / n,
                      "unverified": sum(r["state"] == "unverified" for r in part) / n,
                      "false_verified": sum(r["false_verified"] for r in part),
                      "failed": sum(r["failed"] is not None for r in part),
                      "candidate": sum(r["state"] == "candidate" for r in part) / n})
    under = [r for r in rows if r["group"] == "under"]
    summary = {"cases": len(rows), "tol": tol, "wall_seconds": time.perf_counter() - start,
               "synthetic": not folder,
               "verified": sum(r["state"] == VERIFIED for r in rows),
               "false_verified": sum(r["false_verified"] for r in rows),
               "under_flagged": sum(r["state"] != VERIFIED for r in under), "under": len(under),
               "beats_lf": sum(bool(r["beats_lf"]) for r in rows), "beats_all": sum(bool(r["beats_all"]) for r in rows),
               "compared_lf": sum(r["beats_lf"] is not None for r in rows),
               "compared_all": sum(r["beats_all"] is not None for r in rows),
               "baselines_failed": sum(bool(r["baselines_failed"]) for r in rows),
               "agent_seconds": sum(r["runtime"] for r in rows),
               "failed": sum(r["failed"] is not None for r in rows),
               "refined": sum(len(r.get("grids", [])) > 1 for r in rows), "lf_n": lf_n or 64, "agent": agent,
               "closure": closure or "cap",
               "max_seconds_per_frame": max((r["seconds_per_frame"] for r in rows if r["seconds_per_frame"] is not None),
                                            default=None), "curve": curve}
    # v3.7.0: The Well's 24 cases (and the synthetic exam) are a regression set: these numbers check that the
    # verdict did not break, the rates themselves come from ``run_calibration``
    return {"tol": tol, "cases": rows, "summary": summary,
            "calibration": regression_calibration(rows, "velocity_judged", tol)}


# --- v3.5.0: convection active sensing, closed loop ----------------------------------------------------

SENSING_CASES = (  # (layout, sensors, layout seed): under-observed and thin layouts at Ra 1e6
    ("uniform", 16, 0), ("uniform", 16, 1), ("uniform", 16, 2),
    ("eccentric", 64, 0), ("eccentric", 64, 1), ("eccentric", 64, 2),
    ("occluded", 64, 0), ("occluded", 64, 1), ("occluded", 64, 2),
    ("uniform", 32, 0), ("uniform", 32, 1), ("uniform", 32, 2),
)
SENSING_ADD = 4  # sensors added per strategy
SENSING_FILTER_SEEDS = (0, 1)  # every reconstruction is the mean error over these EnKF seeds (one run is noisy)
SENSING_RANDOM = 2  # random layouts per case; the case's random score is their median


def sensing_row(spec: tuple, path: str | None = None, add: int = SENSING_ADD, seeds=SENSING_FILTER_SEEDS,
                randoms: int = SENSING_RANDOM, tol: float | None = None,
                budget: float | None = CONVECTION_BUDGET) -> dict:
    """One case of the closed loop: filter, plan ``add`` sensors by each strategy (from the filter's members,
    before any truth is seen), read them from the hidden truth, filter again and score the velocity on the
    judged frames (mean over ``seeds``). The advised strategy is also re-judged, for the verdict flips."""
    from .convection_da import DEFAULTS as CDEF
    from .convection_da import TOL as CTOL
    from .convection_da import AssimilationFailed, assimilate_convection, lf_channel
    from .convection_sensing import ADVISED, plan
    from .da_exam import convection_case

    kind, sensors, seed = spec
    tol = CTOL if tol is None else float(tol)
    case = convection_case(path, 0, CONVECTION_WINDOW[0], CONVECTION_WINDOW[1], sensors, kind, seed=seed)
    started = time.perf_counter()
    base = assimilate_convection(case.problem, case.obs, "mf_enkf", {"seed": seeds[0], "time_budget": budget},
                                 verify=True, tol=tol)
    ch = lf_channel(case.problem, {})
    sigma = float(np.median(case.obs.sigma()))
    frames = base.member_frames or [base.members]
    rng = np.random.default_rng(1000 + seed)
    plans = {name: plan(name, ch, case.obs.sensors(), frames, add, sigma, CDEF["localization"], rng)
             for name in ("hole", "variance", "gain")}
    for r in range(randoms):
        plans[f"random{r}"] = plan("random", ch, case.obs.sensors(), frames, add, sigma, CDEF["localization"], rng)

    def error(obs, first=None, verify_first=False):
        errs = [first] if first is not None else []
        first_res = None
        for idx, s in enumerate(seeds[len(errs):]):
            do_verify = verify_first and idx == 0 and first is None
            res = assimilate_convection(case.problem, obs, "mf_enkf", {"seed": s, "time_budget": budget},
                                        verify=do_verify, tol=tol if do_verify else None)
            if do_verify:
                first_res = res
            errs.append(case.score(res)["velocity_judged"])
        return float(np.mean(errs)), first_res

    row = {"name": case.name, "layout": kind, "sensors": int(len(case.obs.sensors())), "seed": seed, "add": add,
           "state_before": base.info["verdict"]["state"]}
    row["none"], _ = error(case.obs, case.score(base)["velocity_judged"])
    for name, picks in plans.items():
        obs = case.obs
        for k, p in enumerate(picks):
            obs = case.with_sensor(obs, p.point, seed=100 * seed + k)
        try:
            err, after = error(obs, verify_first=(name == ADVISED))
        except AssimilationFailed:
            err, after = float("nan"), None
        row[name] = err
        row[f"{name}_points"] = [p.point for p in picks]
        row[f"{name}_gain"] = float(sum(p.gain or 0.0 for p in picks))
        if name == ADVISED:
            if after is not None:
                row["state_after"] = after.info["verdict"]["state"]
                row["false_verified_after"] = row["state_after"] == VERIFIED and \
                    case.score(after)["velocity_judged"] > tol
            else:
                row["state_after"] = UNVERIFIED
                row["false_verified_after"] = False
    row["random"] = float(np.median([row[f"random{r}"] for r in range(randoms)]))
    row["runtime"] = time.perf_counter() - started
    return row


def _sensing_job(args):
    return sensing_row(*args)


def run_convection_sensing_eval(cases=SENSING_CASES, add: int = SENSING_ADD, workers: int | None = None,
                                progress=None, path: str | None = None) -> dict:
    """Five strategies on every case: none, random (median of ``SENSING_RANDOM``), hole, variance, gain. Per
    strategy: mean and median velocity error, cases where it beats no sensor and the random median, and for
    the advised one the verdicts that turn VERIFIED (and whether any of those is false)."""
    import os
    from concurrent.futures import ProcessPoolExecutor, as_completed

    from .convection_sensing import ADVISED
    from .da_exam import synthetic_convection_file

    path = path or synthetic_convection_file(1e6, fine=True)
    jobs = [(spec, path, add) for spec in cases]
    workers = workers or min(len(jobs), os.cpu_count() or 1)
    start = time.perf_counter()
    if workers <= 1:
        rows = []
        for job in jobs:
            rows.append(_sensing_job(job))
            if progress:
                progress(rows[-1])
    else:
        done = {}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_sensing_job, job): k for k, job in enumerate(jobs)}
            for fut in as_completed(futures):
                done[futures[fut]] = fut.result()
                if progress:
                    progress(done[futures[fut]])
        rows = [done[k] for k in range(len(jobs))]
    names = ("none", "random", "hole", "variance", "gain")
    table = {}
    for name in names:
        errs = [r[name] for r in rows]
        table[name] = {"mean": float(np.mean(errs)), "median": float(np.median(errs)),
                       "beats_none": sum(r[name] < r["none"] for r in rows),
                       "beats_random": sum(r[name] < r["random"] for r in rows),
                       "best": sum(min(names, key=lambda n: r[n]) == name for r in rows)}
    summary = {"cases": len(rows), "add": add, "advised": ADVISED, "table": table,
               "flipped": sum(r["state_before"] != VERIFIED and r.get("state_after") == VERIFIED for r in rows),
               "false_verified_after": sum(bool(r.get("false_verified_after")) for r in rows),
               "wall_seconds": time.perf_counter() - start}
    return {"cases": rows, "summary": summary}


# --- v3.7.0: calibration of the three-state verdict ------------------------------------------------------
#
# The exams above are regression sets: a few fixed cases, chosen by hand. Calibration needs many cases drawn
# apart from them (other seeds, layouts, sensor counts, noise levels, reading counts), each scored against its
# hidden truth only after the verdict is fixed. ``verdict_calibration.calibrate`` turns the rows into the
# false-verified rate (with its upper bound), verified recall, estimate coverage, reliability and the
# risk-coverage curve. Every set is split in halves (tune / test) by the case index, so a margin read off one
# half can be checked on the other.

CALIBRATION_SEED = 20_261_219  # draws the calibration cases (apart from every exam's seeds)
HEAT_CALIBRATION_CASES = 400
KOLMOGOROV_CALIBRATION_CASES = 24
CONVECTION_CALIBRATION_CASES = 32
CONVECTION_WINDOWS = ((10.0, 20.0), (20.0, 30.0), (30.0, 40.0))  # time windows of the synthetic file
JUDGE_SHARES = (0.25, 0.5, 1.0)  # convection: the verdict's time window, as a share of the last frames


def _split_of(index: int) -> str:
    return "tune" if index % 2 == 0 else "test"


def heat_calibration_specs(count: int = HEAT_CALIBRATION_CASES, seed: int = CALIBRATION_SEED) -> list[dict]:
    """``count`` 1-D heat cases at random: layout, 2-10 sensors, noise 0.5-5% of the scale, 10-40 readings per
    sensor, background error 0.15-0.5, LF coefficient bias 20-100%, 4-8 initial modes. Case seeds from 1000 on
    (the exams use 0-3)."""
    from .observation import LAYOUTS

    rng = np.random.default_rng(seed)
    specs = []
    for k in range(int(count)):
        specs.append({"index": k, "split": _split_of(k), "seed": 1000 + k,
                      "kind": str(rng.choice(LAYOUTS)), "sensors": int(rng.integers(2, 11)),
                      "noise": float(rng.choice([0.005, 0.01, 0.02, 0.05])),
                      "readings": int(rng.choice([10, 20, 40])),
                      "background_error": float(np.round(rng.uniform(0.15, 0.5), 3)),
                      "bias": float(np.round(rng.uniform(0.2, 1.0), 3)), "modes": int(rng.integers(4, 9))})
    return specs


def heat_calibration_row(spec: dict, tol: float = TOL) -> dict:
    """One 1-D heat calibration case: the verdict first, then (only then) the hidden error."""
    start = time.perf_counter()
    case = heat_case(seed=spec["seed"], sensors=spec["sensors"], kind=spec["kind"], noise=spec["noise"],
                     readings=spec["readings"], background_error=spec["background_error"], bias=spec["bias"],
                     modes=spec["modes"])
    result, verdict, _ = assess(case.problem, case.obs, tol, case.lf_coefficients)
    error = case.score(result)["space_time"]
    return {**spec, "family": "heat", "name": case.name, "state": verdict.state, "tol": tol, "error": error,
            "predicted": verdict.evidence.predicted, "loso": verdict.evidence.loso, "misfit": verdict.evidence.misfit,
            "window": verdict_window("heat", t_final=case.problem.t_final),
            "runtime": time.perf_counter() - start}


def kolmogorov_calibration_specs(count: int = KOLMOGOROV_CALIBRATION_CASES, seed: int = CALIBRATION_SEED) -> list[dict]:
    """``count`` 2-D Kolmogorov cases at random: layout, 36-256 sensors, noise 0.5-2%, background error
    0.2-0.4. Flow seeds from 100 on (the exam uses 0-1)."""
    from .observation import LAYOUTS

    rng = np.random.default_rng(seed + 1)
    return [{"index": k, "split": _split_of(k), "seed": 100 + k, "kind": str(rng.choice(LAYOUTS)),
             "sensors": int(rng.choice([36, 64, 100, 144, 196, 256])),
             "noise": float(rng.choice([0.005, 0.01, 0.02])),
             "background_error": float(np.round(rng.uniform(0.2, 0.4), 3))} for k in range(int(count))]


def kolmogorov_calibration_row(spec: dict, tol: float | None = None) -> dict:
    """One 2-D calibration case: 4D-Var with its verdict on the last window, then the hidden error there."""
    from .da_exam import kolmogorov_case
    from .kolmogorov_da import TOL as KTOL
    from .kolmogorov_da import assimilate_kolmogorov

    tol = KTOL if tol is None else float(tol)
    start = time.perf_counter()
    case = kolmogorov_case(seed=spec["seed"], sensors=spec["sensors"], kind=spec["kind"], noise=spec["noise"],
                           background_error=spec["background_error"], t_final=KOLMOGOROV_T)
    result = assimilate_kolmogorov(case.problem, case.obs, "mfvar", case.lf_coefficients, verify=True, tol=tol)
    v = result.info["verdict"]
    error = case.score(result)["last_window"]  # the truth, only now
    return {**spec, "family": "kolmogorov", "name": case.name, "state": v["state"], "tol": tol, "error": error,
            "predicted": v["predicted"], "misfit": v["misfit"], "coverage": v["coverage"], "window": v["window"],
            "runtime": time.perf_counter() - start}


def convection_calibration_specs(count: int = CONVECTION_CALIBRATION_CASES, seed: int = CALIBRATION_SEED) -> list[dict]:
    """``count`` convection cases at random on the synthetic files: two in three at Ra 1e6, the rest at Ra 1e7
    (where the 64 x 33 LF runs at a capped Ra), a 10-unit window of the 40, 32-192 buoyancy sensors, noise
    0.5-2% of the plate difference. The layouts lean to uniform and random (70%): a draw of 16-128 sensors in any
    layout put 20 of 24 cases far past the tolerance, where every verdict is an easy refusal; calibration needs
    cases near the decision. Layout seeds from 100 on (the exams use 0-2)."""
    rng = np.random.default_rng(seed + 2)
    specs = []
    for k in range(int(count)):
        window = CONVECTION_WINDOWS[int(rng.integers(len(CONVECTION_WINDOWS)))]
        specs.append({"index": k, "split": _split_of(k), "seed": 100 + k, "Ra": 1e6 if k % 3 != 2 else 1e7,
                      "start": window[0], "end": window[1],
                      "kind": str(rng.choice(["uniform", "random", "eccentric", "occluded"], p=[0.35, 0.35, 0.15, 0.15])),
                      "sensors": int(rng.choice([32, 64, 96, 128, 160, 192])),
                      "noise": float(rng.choice([0.005, 0.01, 0.02]))})
    return specs


def convection_calibration_row(spec: dict, tol: float | None = None, path: str | None = None,
                               shares=JUDGE_SHARES, budget: float | None = CONVECTION_BUDGET) -> dict:
    """One convection calibration case: the filter with its verdict on every window in ``shares`` (same refits),
    then the hidden velocity error over each window. The row's own state is the default window's (25%)."""
    from .convection_da import DEFAULTS as CDEF
    from .convection_da import TOL as CTOL
    from .convection_da import AssimilationFailed, assimilate_convection, verdicts_by_window
    from .convection_da import score as cscore
    from .da_exam import convection_case, synthetic_convection_file

    tol = CTOL if tol is None else float(tol)
    start = time.perf_counter()
    path = path or synthetic_convection_file(float(spec["Ra"]), fine=True)
    case = convection_case(path, int(spec.get("trajectory", 0)), spec["start"], spec["end"], spec["sensors"],
                           spec["kind"], noise=spec["noise"], seed=spec["seed"])
    row = {**spec, "family": "convection", "name": case.name, "tol": tol, "failed": None}
    try:
        result = assimilate_convection(case.problem, case.obs, "mf_enkf",
                                       {"time_budget": budget, "judge_shares": tuple(shares)}, verify=True, tol=tol)
    except AssimilationFailed as exc:
        windows = {f"{float(s):g}": {"state": UNVERIFIED, "predicted": None, "error": None} for s in shares}
        row.update(state=UNVERIFIED, predicted=None, error=None, failed=str(exc), by_window=windows,
                   window=None, runtime=time.perf_counter() - start)
        return row
    verdicts = verdicts_by_window(result, tol)
    truth = case.truth_on(result)
    windows = {}
    for key, v in verdicts.items():  # the truth, only now
        s = cscore(result, truth, judged_share=float(key))
        windows[key] = {"state": v["state"], "predicted": v["predicted"], "error": s["velocity_judged"],
                        "held_out_b": v["held_out_b"], "window": v["window"]}
    main = windows[f"{float(CDEF['judge_share']):g}"]
    row.update(state=main["state"], predicted=main["predicted"], error=main["error"], window=main["window"],
               consistency=result.info["verdict"]["consistency"], coverage=result.info["verdict"]["coverage"],
               by_window=windows, runtime=time.perf_counter() - start)
    return row


def well_calibration_specs(folder: str, count: int = CONVECTION_CALIBRATION_CASES,
                           seed: int = CALIBRATION_SEED) -> list[dict]:
    """Calibration cases on The Well's files under ``folder`` (test split preferred), drawn at random: file,
    trajectory, a 10-unit window after the first 10 units, layout, sensors, noise; layout seeds from 100 on, so
    none repeats a regression case (``well_specs``)."""
    from pathlib import Path

    from .observation import LAYOUTS
    from .the_well import open_file

    root = Path(folder).expanduser()
    files = sorted(root.rglob("rayleigh_benard_*.hdf5"))
    files = [f for f in files if "test" in f.relative_to(root).parts] or files
    if not files:
        raise ValueError(f"no rayleigh_benard_*.hdf5 under {folder}")
    rng = np.random.default_rng(seed + 3)
    specs = []
    for k in range(int(count)):
        f = files[k % len(files)]
        info = open_file(f)
        t_lo, t_hi = float(info.times[0]) + 10.0, float(info.times[-1]) - 10.0
        start = float(np.round(rng.uniform(t_lo, max(t_lo, t_hi)) * 4) / 4)
        specs.append({"index": k, "split": _split_of(k), "seed": 100 + k, "path": str(f), "Ra": None,
                      "trajectory": int(rng.integers(info.trajectories)), "start": start, "end": start + 10.0,
                      "kind": str(rng.choice(LAYOUTS)), "sensors": int(rng.choice([16, 24, 32, 48, 64, 96, 128])),
                      "noise": float(rng.choice([0.005, 0.01, 0.02]))})
    return specs


GENERIC_CALIBRATION_CASES = 40  # per equation
# Drawn apart from ``generic_exam.random_specs``'s default, which set the thresholds, and from 20_261_223 (cases seeded
# 10_000 on): that set found one wrong VERIFIED, a rule was added because of it, so it can no longer serve as a test.
# 20_261_224 was the v3.11.0 set; v3.12.0 made the verdict ask about the equation too, so it got cases of its own.
# 20_261_227 found a wrong VERIFIED (3.4 sigma of noise in the reading that mattered most): the margin for luck was
# widened, so that set is spent too.
GENERIC_TEST_SEED = 20_261_228


def generic_calibration_specs(count: int = GENERIC_CALIBRATION_CASES, seed: int = GENERIC_TEST_SEED,
                              families=None) -> list[dict]:
    """``count`` random cases of each equation in ``generic_exam`` (v3.11.0). ``split``: ``tune`` for the equations
    whose (other) cases set the verdict's thresholds, ``hidden`` for the two nobody tuned on."""
    from .generic_exam import FAMILIES, HIDDEN_FAMILIES, random_specs

    return [{**s, "equation": s["family"], "seed": s["seed"] + 10_000,
             "split": "hidden" if s["family"] in HIDDEN_FAMILIES else "tune"}
            for s in random_specs(count, families or FAMILIES, seed)]


def generic_calibration_row(spec: dict, tol: float = TOL) -> dict:
    """One case of any 1-D equation: the agent's own route (generic smoother and verdict), then the hidden errors of
    the answer and of the baselines; for the heat equation also the dedicated method's."""
    from .assimilate import assimilate
    from .da_agent import assimilate_with_agent
    from .ensemble_da import interpolate
    from .generic_exam import generic_case, shared_registry

    start = time.perf_counter()
    case = generic_case({**spec, "family": spec["equation"]})
    row = {**spec, "family": "generic", "name": case.name, "tol": tol, "failed": None}
    try:
        report = assimilate_with_agent(case.problem, case.obs, tol, lf_coefficients=case.lf_coefficients,
                                       options={"method": "ensemble"}, registry=shared_registry()[0],
                                       time_order=case.time_order)
    except (ValueError, FloatingPointError, RuntimeError) as exc:
        return {**row, "state": UNVERIFIED, "predicted": None, "error": None, "failed": str(exc)[:300],
                "runtime": time.perf_counter() - start}
    result, ev = report.result, report.verdict.evidence
    runtime = time.perf_counter() - start
    truth = case.truth_on(result.x, result.times)  # the truth, only now
    row.update(state=report.state, action=report.action, predicted=ev.to_dict()["predicted"],
               error=relative_l2(result.u, truth), evidence=ev.to_dict(), rounds=len(report.rounds),
               solver=result.info["solver"], origin=result.info["origin"], window=report.window, runtime=runtime,
               error_lf=None if result.lf is None else relative_l2(result.lf, truth),
               error_interp=relative_l2(interpolate(case.problem.for_solver(), case.obs, result.x, result.times), truth))
    if spec["equation"] == "heat":
        own = assimilate(case.problem, case.obs, "mfvar", lf_coefficients=case.lf_coefficients)
        row["error_dedicated"] = case.score(own)["space_time"]
    row["beats_baselines"] = all(e is None or row["error"] < e for e in (row["error_lf"], row["error_interp"]))
    return row


def generic_summary(rows: list[dict]) -> dict:
    """Per equation: the verdict's calibration, and how the answer does against the baselines and the dedicated method."""
    from .verdict_calibration import calibrate

    def middle(part, key):
        values = [r[key] for r in part if r.get(key) is not None]
        return float(np.median(values)) if values else None

    out = {}
    for name in dict.fromkeys(r["equation"] for r in rows):
        part = [r for r in rows if r["equation"] == name]
        out[name] = {"calibration": calibrate(part), "cases": len(part), "split": part[0]["split"],
                     "failed": sum(r["failed"] is not None for r in part),
                     "beats_baselines": sum(bool(r.get("beats_baselines")) for r in part),
                     "median": {k: middle(part, k) for k in ("error", "error_lf", "error_interp", "error_dedicated")}}
    return out


CALIBRATION_FAMILIES = ("heat", "kolmogorov", "convection")
ALL_CALIBRATION_FAMILIES = CALIBRATION_FAMILIES + ("generic",)  # v3.11.0; asked for by name (``--family generic``)


def _calibration_job(args):
    family, spec, path = args
    if family == "generic":
        return generic_calibration_row(spec)
    if family == "heat":
        return heat_calibration_row(spec)
    if family == "kolmogorov":
        return kolmogorov_calibration_row(spec)
    return convection_calibration_row(spec, path=spec.get("path") or path)


def calibration_summary(rows: list[dict]) -> dict:
    """``verdict_calibration.calibrate`` on all rows and on each split; for convection also on every window."""
    from .verdict_calibration import calibrate, split

    out = {"all": calibrate(rows), "splits": {k: calibrate(v) for k, v in sorted(split(rows).items())}}
    if rows and "equation" in rows[0]:
        out["equations"] = generic_summary(rows)
    if rows and "by_window" in rows[0]:
        keys = list(rows[0]["by_window"])
        out["windows"] = {k: calibrate([{**w["by_window"][k], "tol": w["tol"]} for w in rows]) for k in keys}
    return out


def run_calibration(families=CALIBRATION_FAMILIES, counts: dict | None = None, workers: int | None = None,
                    progress=None, folder: str | None = None) -> dict:
    """The calibration sets of ``families`` (heat, kolmogorov, convection, generic), run in parallel processes (each one
    single-threaded BLAS), and their calibration. ``counts`` overrides the number of cases per family;
    ``folder``: convection cases drawn on The Well's files there (``well_calibration_specs``) instead of the
    synthetic files."""
    path = None
    import os
    from concurrent.futures import ProcessPoolExecutor, as_completed

    makers = {"heat": heat_calibration_specs, "kolmogorov": kolmogorov_calibration_specs,
              "convection": convection_calibration_specs, "generic": generic_calibration_specs}
    counts = counts or {}
    jobs = []
    for family in families:
        if family not in makers:
            raise ValueError(f"family must be one of {ALL_CALIBRATION_FAMILIES}")
        if family == "convection" and folder:
            specs = well_calibration_specs(folder, counts.get(family, CONVECTION_CALIBRATION_CASES))
        else:
            specs = makers[family](counts[family]) if family in counts else makers[family]()
        if family == "convection" and not folder:
            from .da_exam import synthetic_convection_file

            for Ra in sorted({s["Ra"] for s in specs}):  # make the files once, before the workers start
                synthetic_convection_file(float(Ra), fine=True)
        jobs += [(family, spec, path) for spec in specs]
    workers = max(1, workers or min(len(jobs), os.cpu_count() or 1))
    start = time.perf_counter()
    done: dict[int, dict] = {}
    if workers <= 1:
        for k, job in enumerate(jobs):
            done[k] = _calibration_job(job)
            if progress:
                progress(done[k])
    else:
        import multiprocessing as mp

        from .sandbox import ONE_THREAD

        saved = {k: os.environ.get(k) for k in ONE_THREAD}
        os.environ.update({k: "1" for k in ONE_THREAD})
        try:
            with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
                # the slow families first, so the cheap heat cases fill the gaps at the end
                order = sorted(range(len(jobs)), key=lambda k: jobs[k][0] == "heat")
                futures = {pool.submit(_calibration_job, jobs[k]): k for k in order}
                for fut in as_completed(futures):
                    done[futures[fut]] = fut.result()
                    if progress:
                        progress(done[futures[fut]])
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
    rows = [done[k] for k in range(len(jobs))]
    report = {"families": {}, "wall_seconds": time.perf_counter() - start, "seed": CALIBRATION_SEED,
              "real_data": bool(folder)}
    for family in families:
        part = [r for r in rows if r["family"] == family]
        report["families"][family] = {"cases": part, "summary": calibration_summary(part)}
    return report


def regression_calibration(rows: list[dict], error_key: str, tol: float) -> dict:
    """The calibration numbers of a fixed exam (a regression set: a few hand-picked cases, so the numbers check
    that nothing broke, they do not estimate the rates). Rows without an answer count as missed."""
    from .verdict_calibration import calibrate

    mapped = [{"state": r["state"], "error": r.get(error_key), "predicted": r.get("predicted"), "tol": tol}
              for r in rows]
    return {"set": "regression", **calibrate(mapped)}


# --- v3.8.0: compute and sensors on one budget ---------------------------------------------------------------

BUDGET_SENSORS = 3  # sensors the agent may add (read from the hidden truth, with the exam's noise)
BUDGET_SECONDS = None  # 1-D compute is cheap next to a sensor: no compute limit by default
BUDGET_RANDOM_CASES = 48  # random heat cases (heat_calibration_specs, other seeds) next to the 24 exam cases


def _budget_heat_specs(random_cases: int = BUDGET_RANDOM_CASES) -> list[dict]:
    specs = [{"group": g, "kind": k, "sensors": s, "seed": seed}
             for g, layouts in (("sufficient", SUFFICIENT), ("under", UNDER)) for k, s in layouts for seed in SEEDS]
    for spec in heat_calibration_specs(random_cases, seed=CALIBRATION_SEED + 8):
        specs.append({"group": "random", **{k: spec[k] for k in ("kind", "sensors", "noise", "readings",
                                                                     "background_error", "bias", "modes")},
                      "seed": 5000 + spec["index"]})
    return specs


def budget_heat_row(spec: dict, policy: str, sensors: int = BUDGET_SENSORS, seconds: float | None = BUDGET_SECONDS,
                    tol: float = TOL, start_lf_n: int = AGENT_START_LF_N) -> dict:
    """One 1-D case under one policy: the agent spends its budget (sensors read from the hidden truth), then the
    truth scores the answer it ends with."""
    from .da_budget import Budget, assimilate_on_budget

    extra = {k: spec[k] for k in ("noise", "readings", "background_error", "bias", "modes") if k in spec}
    case = heat_case(seed=spec["seed"], kind=spec["kind"], sensors=spec["sensors"], **extra)
    count = [0]

    def measure(obs, x):
        count[0] += 1
        return with_sensor(case, obs, float(x), added=count[0] - 1)

    report = assimilate_on_budget(case.problem, case.obs, tol, Budget(seconds, sensors), measure,
                                  case.lf_coefficients, start_lf_n=start_lf_n, policy=policy)
    error = case.score(report.result)["space_time"]  # the truth, only now
    return {"name": case.name, "group": spec["group"], "policy": policy, "state": report.state,
            "action": report.action, "error": error, "predicted": report.predicted, "tol": tol,
            "false_verified": report.state == VERIFIED and error > tol, "sensors_added": report.spent.sensors,
            "seconds": report.spent.seconds, "rounds": len(report.rounds), "lf_n": report.lf_n,
            "refined": sum(1 for a, b in zip(report.rounds, report.rounds[1:]) if b.lf_n != a.lf_n)}


def _budget_heat_job(args):
    return budget_heat_row(*args)


def budget_summary(rows: list[dict], policies) -> dict:
    out = {}
    for policy in policies:
        part = [r for r in rows if r["policy"] == policy]
        if not part:
            continue
        verified = [r for r in part if r["state"] == VERIFIED]
        out[policy] = {
            "cases": len(part), "verified": len(verified),
            "false_verified": sum(r["false_verified"] for r in part),
            "within_tol": sum(r["error"] is not None and r["error"] <= r["tol"] for r in part),
            "sensors": sum(r["sensors_added"] for r in part),
            "sensors_per_verified": (sum(r["sensors_added"] for r in part) / len(verified)) if verified else None,
            "seconds": float(sum(r["seconds"] for r in part)),
            "median_error": float(np.median([r["error"] for r in part if r["error"] is not None]))
            if any(r["error"] is not None for r in part) else None,
            "mean_log_error": float(np.mean([np.log(r["error"]) for r in part if r["error"]]))
            if any(r["error"] for r in part) else None,
            "refined": sum(r["refined"] for r in part),
        }
    return out


def run_budget_eval(policies=("schedule", "rules", "sensors"), sensors: int = BUDGET_SENSORS,
                    seconds: float | None = BUDGET_SECONDS, random_cases: int = BUDGET_RANDOM_CASES,
                    workers: int | None = None, progress=None) -> dict:
    """1-D heat: every case under every policy with the same budget; how many answers end VERIFIED, with how many
    sensors and how much compute, and whether any is a false VERIFIED."""
    import os
    from concurrent.futures import ProcessPoolExecutor, as_completed

    specs = _budget_heat_specs(random_cases)
    jobs = [(spec, p, sensors, seconds) for spec in specs for p in policies]
    workers = max(1, workers or min(len(jobs), os.cpu_count() or 1))
    start = time.perf_counter()
    done: dict[int, dict] = {}
    if workers <= 1:
        for k, job in enumerate(jobs):
            done[k] = _budget_heat_job(job)
            if progress:
                progress(done[k])
    else:
        import multiprocessing as mp

        from .sandbox import ONE_THREAD

        saved = {k: os.environ.get(k) for k in ONE_THREAD}
        os.environ.update({k: "1" for k in ONE_THREAD})
        try:
            with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
                futures = {pool.submit(_budget_heat_job, job): k for k, job in enumerate(jobs)}
                for fut in as_completed(futures):
                    done[futures[fut]] = fut.result()
                    if progress:
                        progress(done[futures[fut]])
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
    rows = [done[k] for k in range(len(jobs))]
    return {"budget": {"sensors": sensors, "seconds": seconds}, "cases": rows,
            "summary": budget_summary(rows, policies),
            "groups": {g: budget_summary([r for r in rows if r["group"] == g], policies)
                       for g in ("sufficient", "under", "random")},
            "wall_seconds": time.perf_counter() - start}


# convection: what does a refinement buy against a sensor? (measured, then used as the scheduler's prior)
TRADEOFF_CASES = (  # (layout, sensors, layout seed, window start): Ra 1e6, mostly covered, two with holes
    ("uniform", 64, 200, 20.0), ("uniform", 96, 201, 30.0), ("random", 96, 202, 20.0), ("uniform", 128, 203, 30.0),
    ("random", 128, 204, 20.0), ("uniform", 160, 205, 30.0), ("eccentric", 96, 206, 20.0), ("occluded", 128, 207, 30.0),
)
TRADEOFF_SENSORS = 2


def convection_tradeoff_row(spec: tuple, path: str | None = None, add: int = TRADEOFF_SENSORS,
                            budget: float | None = CONVECTION_BUDGET) -> dict:
    """One convection case four ways, all judged and scored: the 64 x 33 filter; the same refined to 128 x 65;
    the 64 x 33 filter with 1 and with ``add`` geometric-hole sensors read from the hidden truth. Predicted and
    true velocity errors and seconds of each, so refinement and sensors can be compared per second and per
    sensor."""
    from .convection_da import DEFAULTS as CDEF
    from .convection_da import AssimilationFailed, assimilate_convection, lf_channel
    from .convection_sensing import ADVISED, plan
    from .da_agent import _convection_grid
    from .da_exam import convection_case

    kind, sensors, seed, start = spec
    case = convection_case(path, 0, start, start + 10.0, sensors, kind, seed=seed)
    row = {"name": case.name, "layout": kind, "sensors": int(len(case.obs.sensors())), "seed": seed}

    def run(obs, lf_n, label):
        t0 = time.perf_counter()
        try:
            res = assimilate_convection(case.problem, obs, "mf_enkf", {"time_budget": budget, **_convection_grid(lf_n)},
                                        verify=True)
        except AssimilationFailed as exc:
            row[label] = {"failed": str(exc), "seconds": time.perf_counter() - t0}
            return None
        v = res.info["verdict"]
        row[label] = {"state": v["state"], "predicted": v["predicted"], "coverage": v["coverage"],
                      "covered": v["coverage"] <= v["coverage_needed"], "error": case.score(res)["velocity_judged"],
                      "seconds": time.perf_counter() - t0}
        return res

    base = run(case.obs, 64, "base")
    if base is None:
        return row
    run(case.obs, 128, "refine")
    ch = lf_channel(case.problem, {})
    picks = plan(ADVISED, ch, case.obs.sensors(), base.member_frames or [base.members], add,
                 float(np.median(case.obs.sigma())), CDEF["localization"])
    obs = case.obs
    for k, p in enumerate(picks):
        obs = case.with_sensor(obs, p.point, seed=300 + 10 * seed + k)
        if k == 0 or k == len(picks) - 1:
            run(obs, 64, f"sensor{k + 1}")
    return row


def run_convection_tradeoff(cases=TRADEOFF_CASES, workers: int | None = None, progress=None,
                            path: str | None = None) -> dict:
    """``convection_tradeoff_row`` on every case, in parallel; the ratios after / before of the predicted and the
    true error for a refinement and for one and ``TRADEOFF_SENSORS`` sensors, split by sensor coverage."""
    import os
    from concurrent.futures import ProcessPoolExecutor, as_completed

    from .da_exam import synthetic_convection_file

    path = path or synthetic_convection_file(1e6, fine=True)
    workers = max(1, workers or min(len(cases), os.cpu_count() or 1))
    start = time.perf_counter()
    done: dict[int, dict] = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(convection_tradeoff_row, spec, path): k for k, spec in enumerate(cases)}
        for fut in as_completed(futures):
            done[futures[fut]] = fut.result()
            if progress:
                progress(done[futures[fut]])
    rows = [done[k] for k in range(len(cases))]

    def ratios(label, key, covered):
        out = []
        for r in rows:
            b, a = r.get("base"), r.get(label)
            if not b or not a or "failed" in b or "failed" in a or b.get("covered") != covered:
                continue
            if b.get(key) and a.get(key):
                out.append(a[key] / b[key])
        return out

    summary = {}
    labels = ("refine", "sensor1", f"sensor{TRADEOFF_SENSORS}")
    for covered in (True, False):
        part = {}
        for label in labels:
            pr, tr = ratios(label, "predicted", covered), ratios(label, "error", covered)
            secs = [r[label]["seconds"] / r["base"]["seconds"] for r in rows
                    if r.get(label) and r.get("base") and "failed" not in r[label] and "failed" not in r["base"]
                    and r["base"].get("covered") == covered]
            part[label] = {"cases": len(tr),
                           "predicted_ratio": float(np.exp(np.mean(np.log(pr)))) if pr else None,
                           "true_ratio": float(np.exp(np.mean(np.log(tr)))) if tr else None,
                           "seconds_ratio": float(np.mean(secs)) if secs else None,
                           "verified": sum(1 for r in rows if r.get(label, {}).get("state") == VERIFIED
                                           and r["base"].get("covered") == covered),
                           "false_verified": sum(1 for r in rows if r.get(label, {}).get("state") == VERIFIED
                                                 and r[label]["error"] > 0.5 and r["base"].get("covered") == covered)}
        summary["covered" if covered else "holes"] = part
    return {"cases": rows, "summary": summary, "wall_seconds": time.perf_counter() - start}


# --- v3.9.0: high-Ra ablation and per-scale verdicts (convection) -------------------------------------------

SCALE_RAS = (1e6, 1e7, 1e8)
SCALE_SENSORS = (64, 128)
SCALE_GRIDS = (64, 128)
SCALE_WINDOWS = ((20.0, 30.0), (30.0, 40.0))
SCALE_BUDGET = 3600.0  # a 128 x 65 run at Ra 1e8 with its refits takes 15-30 min on the cloud's cores
SCALE_RANDOM_CASES = 40  # random draws at 64 x 33 for the calibration (one in five at Ra 1e8)


def scale_ablation_specs(ras=SCALE_RAS, sensors=SCALE_SENSORS, grids=SCALE_GRIDS, windows=SCALE_WINDOWS) -> list[dict]:
    """The ablation grid: Ra x uniform sensors x LF grid x closure (``cap`` always, ``smagorinsky`` where the
    grid's cap is below Ra, else the two are the same run) x window. Layout seeds 400 on."""
    from .convection_da import DEFAULTS as CDEF
    from .da_agent import _convection_grid

    specs = []
    for Ra in ras:
        for n in sensors:
            for lf in grids:
                cap = float(CDEF["ra_cap"]) * ((_convection_grid(lf)["ny"] - 1) / 32.0) ** 3
                for closure in (("cap", "smagorinsky") if Ra > cap else ("cap",)):
                    for w, (t0, t1) in enumerate(windows):
                        specs.append({"set": "ablation", "Ra": Ra, "kind": "uniform", "sensors": n, "lf_n": lf,
                                      "closure": closure, "start": t0, "end": t1, "noise": 0.01,
                                      "seed": 400 + w})
    for k, s in enumerate(specs):
        s["index"] = k
    return specs


def scale_random_specs(count: int = SCALE_RANDOM_CASES, seed: int = CALIBRATION_SEED) -> list[dict]:
    """Random 64 x 33 cases for calibrating the per-scale verdicts: v3.7.0's convection draw (Ra 1e6 / 1e7),
    with every fifth case at Ra 1e8 instead. Layout seeds 100 on, as there (the same cases where Ra matches)."""
    specs = []
    for s in convection_calibration_specs(count, seed):
        s = dict(s, set="random", lf_n=64, closure="cap")
        if s["index"] % 5 == 4:
            s["Ra"] = 1e8
        specs.append(s)
    return specs


def scale_row(spec: dict, budget: float | None = SCALE_BUDGET, path: str | None = None) -> dict:
    """One case: the filter with the velocity verdict and the per-scale verdicts, the plain LF run on the same
    grid as the baseline, then the hidden truth's errors of the velocity and every quantity."""
    from .convection_da import AssimilationFailed, assimilate_convection
    from .convection_da import score as cscore
    from .convection_scales import SCALES
    from .da_agent import _convection_grid
    from .da_exam import convection_case, synthetic_convection_file

    t0 = time.perf_counter()
    path = path or synthetic_convection_file(float(spec["Ra"]), fine=True)
    case = convection_case(path, int(spec.get("trajectory", 0)), spec["start"], spec["end"], spec["sensors"],
                           spec["kind"], noise=spec["noise"], seed=spec["seed"])
    opts = {"time_budget": budget, "closure": spec.get("closure", "cap"), **_convection_grid(int(spec["lf_n"]))}
    row = {**spec, "name": case.name, "failed": None}
    try:
        lf = assimilate_convection(case.problem, case.obs, "lf", opts)
        row["lf"] = cscore(lf, case.truth_on(lf))
    except AssimilationFailed as exc:
        row["lf"] = {"failed": str(exc)}
    try:
        res = assimilate_convection(case.problem, case.obs, "mf_enkf", opts, verify=True)
    except AssimilationFailed as exc:
        row.update(failed=str(exc), runtime=time.perf_counter() - t0)
        return row
    v = res.info["verdict"]
    s = cscore(res, case.truth_on(res))
    row.update(Ra_lf=res.info["Ra_lf"], consistency=v["consistency"], coverage=v["coverage"],
               covered=v["coverage"] is not None and v["coverage"] <= v["coverage_needed"], held_out_b=v["held_out_b"],
               velocity={"state": v["state"], "predicted": v["predicted"], "error": s["velocity_judged"], "tol": v["tol"]},
               truth={"nu": s["scales"]["nu_true"], "ke": s["scales"]["ke_true"]},
               seconds_per_frame=res.info["seconds_per_frame"], runtime=time.perf_counter() - t0)
    for k in SCALES:
        q = v["scales"][k]
        row[k] = {"state": q["state"], "predicted": q["predicted"], "error": s["scales"][k], "tol": q["tol"],
                  "estimate": q["estimate"], "reasons": q["reasons"]}
    return row


def _scale_part(rows: list[dict], key: str) -> dict:
    """Verdict counts and estimate coverage of one quantity (``velocity`` or a scale) over ``rows``."""
    from .convection_scales import TOLS

    done = [r for r in rows if r.get(key) and r[key].get("error") is not None]
    out = {"cases": len(done), "failed": sum(1 for r in rows if r.get("failed"))}
    for state in (VERIFIED, "candidate", UNVERIFIED):
        sel = [r for r in done if r[key]["state"] == state]
        out[state] = len(sel)
        out[f"{state}_good"] = sum(1 for r in sel if r[key]["error"] <= r[key]["tol"])
    tol = TOLS.get(key, 0.5)
    out["false_verified"] = out[VERIFIED] - out[f"{VERIFIED}_good"]
    out["within_tol"] = sum(1 for r in done if r[key]["error"] <= r[key]["tol"])
    ratios = [r[key]["error"] / r[key]["predicted"] for r in done if r[key].get("predicted")]
    out["true_over_predicted"] = {"median": float(np.median(ratios)) if ratios else None,
                                  "max": float(np.max(ratios)) if ratios else None,
                                  "share_le_1": float(np.mean(np.asarray(ratios) <= 1.0)) if ratios else None}
    out["median_error"] = float(np.median([r[key]["error"] for r in done])) if done else None
    lf = [r["lf"].get("scales", {}).get(key) if key != "velocity" else r["lf"].get("velocity_judged")
          for r in done if r.get("lf") and "failed" not in r["lf"]]
    lf = [e for e in lf if e is not None]
    out["median_lf_error"] = float(np.median(lf)) if lf else None
    out["tol"] = tol if key != "velocity" else (done[0][key]["tol"] if done else None)
    return out


def scale_summary(rows: list[dict]) -> dict:
    """Per quantity: everything, then split by whether the LF ran the true Ra (``biased``: it ran a capped Ra),
    and the ablation table by (Ra, sensors, grid, closure)."""
    from .convection_scales import SCALES

    keys = ("velocity",) + SCALES
    out = {"all": {k: _scale_part(rows, k) for k in keys}}
    from .convection_scales import model_biased

    biased = [r for r in rows if r.get("Ra_lf") is not None and model_biased(r)]
    true_ra = [r for r in rows if r.get("Ra_lf") is not None and not model_biased(r)]
    out["biased"] = {k: _scale_part(biased, k) for k in keys}
    out["true_ra"] = {k: _scale_part(true_ra, k) for k in keys}
    for half in ("tune", "test"):
        sel = [r for r in rows if r.get("set") == "random" and r.get("split") == half]
        out[half] = {k: _scale_part(sel, k) for k in keys}
    table = {}
    for r in rows:
        if r.get("set") != "ablation":
            continue
        key = f"Ra {r['Ra']:.0e} | {r['sensors']} 传感器 | LF {r['lf_n']} | {r['closure']}"
        table.setdefault(key, []).append(r)
    out["ablation"] = {key: {k: _scale_part(rs, k) for k in keys} for key, rs in table.items()}
    return out


def run_scales(specs: list[dict] | None = None, workers: int | None = None, progress=None,
               log: str | None = None) -> dict:
    """``scale_row`` on every spec (default: the ablation grid then the random draw), in parallel; slowest
    first. ``log``: a JSON-lines file that gets each row as it finishes."""
    import json
    import os
    from concurrent.futures import ProcessPoolExecutor, as_completed

    from .da_exam import synthetic_convection_file

    specs = specs if specs is not None else scale_ablation_specs() + scale_random_specs()
    for Ra in sorted({float(s["Ra"]) for s in specs}):
        synthetic_convection_file(Ra, fine=True)  # once, before the workers race for it
    order = sorted(range(len(specs)), key=lambda k: -(specs[k]["lf_n"] ** 3 * (2 if specs[k]["Ra"] > 1e7 else 1)))
    workers = max(1, workers or min(len(specs), os.cpu_count() or 1))
    start = time.perf_counter()
    done: dict[int, dict] = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(scale_row, specs[k]): k for k in order}
        for fut in as_completed(futures):
            row = fut.result()
            done[futures[fut]] = row
            if log:
                with open(log, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row, ensure_ascii=False, default=float) + "\n")
            if progress:
                progress(row)
    rows = [done[k] for k in range(len(specs))]
    return {"cases": rows, "summary": scale_summary(rows), "wall_seconds": time.perf_counter() - start}
