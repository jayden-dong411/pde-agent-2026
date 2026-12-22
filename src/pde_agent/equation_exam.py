"""The exam of v3.12.0: unknown coefficients, free ends, and equations that are wrong.

Three questions, on random cases with a hidden truth that no solver of the agent computes (exact series, Cole-Hopf, a
scipy reference run); the draw of sensors, noise, modes and backgrounds is ``generic_exam.random_specs``:

- ``coverage``: the coefficients are given wrong by a factor of up to 2. Does the 95% interval hold the true value? Two
  families have free ends: ``neumann`` (``u_t = D u_xx + r u`` with u_n = 0) and ``robin`` (``u_t = alpha u_xx`` with
  u_n + k u = 0);
- ``wrong``: the agent is given an equation that is not the one the readings come from (``WRONG_KINDS``): a term
  missing, a term too simple, a coefficient off by 1.5 to 2 times, a source or a boundary condition that is wrong. A
  case counts only if the mistake matters: from the true initial data the stated equation ends up at least ``MATTERS``
  (relative L2 over space and time) from the truth. Does the agent say so, and does it never answer VERIFIED?
- the right equation: ``da_eval``'s generic calibration set, where the same check must not cry wolf.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .generic_exam import (
    FAMILIES,
    GenericCase,
    _modes_on,
    _sine_text,
    generic_case,
    random_specs,
)
from .lines import LineModel, equation_text, read_equation
from .observation import layout, sample
from .problem import PDEProblem

MATTERS = 0.1
UNKNOWN = {"heat": ("alpha",), "advection": ("c",), "convection_diffusion": ("c", "D"), "fisher_kpp": ("D", "r"),
           "burgers": ("nu",), "wave": ("c",), "neumann": ("D", "r"), "robin": ("alpha",)}
COVERAGE_FAMILIES = tuple(UNKNOWN)
COVERAGE_NAMES = {"heat": "热方程 α", "advection": "对流 c", "convection_diffusion": "对流扩散 c、D",
                  "fisher_kpp": "Fisher–KPP D、r", "burgers": "Burgers ν", "wave": "波动 c",
                  "neumann": "反应扩散 D、r（Neumann 边界）", "robin": "热方程 α（Robin 边界）"}
WRONG_KINDS = {  # kind -> (family of the truth, equation the agent is told, what is wrong)
    "no_transport": ("convection_diffusion", "u_t = D*u_xx", "漏了对流项"),
    "no_diffusion": ("convection_diffusion", "u_t + c*u_x = 0", "漏了扩散项"),
    "no_reaction": ("fisher_kpp", "u_t = D*u_xx", "漏了反应项"),
    "linear_reaction": ("fisher_kpp", "u_t = D*u_xx + r*u", "反应项少了饱和"),
    "no_steepening": ("burgers", "u_t = nu*u_xx", "漏了非线性对流项"),
    "no_damping": ("damped_wave", "u_tt = c^2*u_xx", "漏了阻尼项"),
    "no_source": ("heated", "u_t = alpha*u_xx", "漏了源项"),
    "clamped_ends": ("neumann", "u_t = D*u_xx + r*u", "把绝热边界写成了固定边界"),
    "sealed_ends": ("robin", "u_t = alpha*u_xx", "把散热边界写成了绝热边界"),
    "off_heat": ("heat", "", "热方程的 α 差 1.5–2 倍"),
    "off_advection": ("advection", "", "对流的 c 差 1.5–2 倍"),
    "off_convection_diffusion": ("convection_diffusion", "", "对流扩散的 c 或 D 差 1.5–2 倍"),
    "off_fisher_kpp": ("fisher_kpp", "", "Fisher–KPP 的 D 或 r 差 1.5–2 倍"),
    "off_burgers": ("burgers", "", "Burgers 的 ν 差 1.5–2 倍"),
    "off_wave": ("wave", "", "波动的 c 差 1.5–2 倍"),
}


def _between(rng, low: float, high: float) -> float:
    return float(np.round(rng.uniform(low, high), 4))


def robin_shapes(ks: tuple[float, float], count: int) -> list[tuple[float, float]]:
    """``(m, q)`` of the first eigenfunctions ``cos(m x) + q sin(m x)`` of -d2/dx2 on [0, 1] with u_n + k u = 0."""
    from scipy.optimize import brentq

    left, right = ks

    def end(m):  # phi'(1) + right phi(1), times m
        return (right * m + left * m) * math.cos(m) + (left * right - m * m) * math.sin(m)

    grid = np.linspace(1e-6, (count + 2) * math.pi, 400 * (count + 2))
    values = np.array([end(m) for m in grid])
    roots = [brentq(end, a, b, xtol=1e-14) for a, b, fa, fb in zip(grid[:-1], grid[1:], values[:-1], values[1:])
             if fa * fb < 0][:count]
    return [(m, left / m) for m in roots]


def _series_case(family: str, spec: dict) -> GenericCase:
    """Truths beyond ``generic_exam``'s: free ends, a damped wave, a rod with a heat source. All exact series."""
    seed = int(spec["seed"])
    rng = np.random.default_rng([seed, 1000 + ("neumann", "robin", "damped_wave", "heated").index(family)])
    t_final, k = float(spec["t_final"]), np.arange(1, int(spec["modes"]) + 1)
    amps = rng.normal(0.0, 1.0 / k)
    guess = amps + rng.normal(0.0, float(spec["background_error"]) / k)
    common = {"domain": [(0.0, 1.0)], "t_final": t_final}
    if family == "neumann":
        D, r = _between(rng, 0.01, 0.1), _between(rng, 0.5, 3.0) * float(rng.choice([-1, 1]))
        mean = float(rng.normal(0.0, 1.0))
        all_ = np.concatenate([[mean], amps])

        def truth(x, t):
            x, t = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(t, dtype=float))
            return sum(a * np.exp((r - D * (j * math.pi) ** 2) * t) * np.cos(j * math.pi * x) for j, a in enumerate(all_))

        start = np.concatenate([[mean + float(rng.normal(0.0, spec["background_error"]))], guess])
        text = " + ".join(f"({float(a)!r})*cos({j}*pi*x)" for j, a in enumerate(start))
        problem = PDEProblem(kind="reaction_diffusion_exam", equation="u_t = D*u_xx + r*u", boundary="neumann",
                             boundary_value="0", initial=text, coefficients={"D": D, "r": r}, **common)
    elif family == "robin":
        alpha, ks = _between(rng, 0.03, 0.2), (_between(rng, 0.5, 5.0), _between(rng, 0.5, 5.0))
        shapes = robin_shapes(ks, k.size)

        def truth(x, t):
            x, t = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(t, dtype=float))
            return sum(a * np.exp(-alpha * m * m * t) * (np.cos(m * x) + q * np.sin(m * x))
                       for a, (m, q) in zip(amps, shapes))

        text = " + ".join(f"({float(a)!r})*(cos({m!r}*x) + ({q!r})*sin({m!r}*x))" for a, (m, q) in zip(guess, shapes))
        problem = PDEProblem(kind="heat", boundary="robin", robin=ks, boundary_value="0", initial=text,
                             coefficients={"alpha": alpha}, **common)
    elif family == "damped_wave":
        c, damping = _between(rng, 0.5, 1.5), _between(rng, 1.0, 4.0)

        def shape(j, x, t):
            w = np.sqrt((c * j * math.pi) ** 2 - damping**2 / 4 + 0j)
            return np.real(np.exp(-damping * t / 2) * (np.cos(w * t) + damping / 2 / w * np.sin(w * t))) * np.sin(j * math.pi * x)

        def truth(x, t):
            return _modes_on(x, t, amps, shape)

        problem = PDEProblem(kind="damped_wave_exam", equation="u_tt = c^2*u_xx - g*u_t", boundary_value="0",
                             initial=_sine_text(guess), coefficients={"c": c, "g": damping}, **common)
    else:
        alpha, q = _between(rng, 0.02, 0.1), _between(rng, 0.5, 3.0) * float(rng.choice([-1, 1]))
        odd = np.arange(1, 400, 2)
        steady = 2 * q / alpha * 2 / (odd * math.pi) ** 3  # sine series of q x (1 - x) / (2 alpha)

        def truth(x, t):
            x, t = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(t, dtype=float))
            out = _modes_on(x, t, amps, lambda j, x, t: np.exp(-alpha * (j * math.pi) ** 2 * t) * np.sin(j * math.pi * x))
            for j, s in zip(odd, steady):
                out = out + s * (1 - np.exp(-alpha * (j * math.pi) ** 2 * t)) * np.sin(j * math.pi * x)
            return out

        problem = PDEProblem(kind="heat", boundary_value="0", initial=_sine_text(guess), source=repr(q),
                             coefficients={"alpha": alpha}, **common)
    times = t_final * (np.arange(int(spec["readings"])) + 1) / int(spec["readings"])
    grid = np.linspace(0.0, 1.0, 257)
    top = max(float(np.max(np.abs(truth(grid, np.full_like(grid, t))))) for t in (0.0, t_final))
    obs = sample(truth, layout(spec["kind"], int(spec["sensors"]), seed=seed), times, float(spec["noise"]) * top, seed=seed)
    return GenericCase(f"{family}-{spec['kind']}-{spec['sensors']}-{seed}", family, problem, obs, {}, truth, spec["kind"],
                       2 if family == "damped_wave" else 1)


def true_case(family: str, spec: dict) -> GenericCase:
    """The case with the right equation and coefficients."""
    return generic_case(spec) if family in FAMILIES else _series_case(family, spec)


def specs(family: str, count: int, seed: int) -> list[dict]:
    """The draws for one family; the added ones borrow the settings of the heat (or wave) family under another seed."""
    if family in FAMILIES:
        return random_specs(count, [family], seed)
    base = "wave" if family == "damped_wave" else "heat"
    return random_specs(count, [base], seed + 1 + ("neumann", "robin", "damped_wave", "heated").index(family))


# --- unknown coefficients ------------------------------------------------------------------------------


def coverage_case(family: str, spec: dict) -> dict:
    """Invert the coefficients of one case from guesses up to a factor of 2 off."""
    import time

    from .parameters import find_coefficients

    case = true_case(family, spec)
    rng = np.random.default_rng([int(spec["seed"]), 77])
    true = {n: case.problem.coefficients[n] for n in UNKNOWN[family]}
    guess = {n: v * float(np.exp(rng.uniform(-math.log(2), math.log(2)))) for n, v in true.items()}
    problem = PDEProblem.from_dict({**case.problem.to_dict(), "coefficients": {**case.problem.coefficients, **guess}})
    started = time.perf_counter()
    row = {"family": family, "name": case.name, "sensors": int(spec["sensors"]), "noise": spec["noise"], "true": true,
           "guess": guess}
    try:
        found = find_coefficients(problem, case.obs, list(true), field_wanted=False)
    except (ValueError, FloatingPointError) as exc:
        return {**row, "error": str(exc)[:300], "covered": [False] * len(true), "seconds": time.perf_counter() - started}
    return {**row, "error": None, "covered": [bool(c.covers(true[c.name])) for c in found.coefficients],
            "states": [c.state for c in found.coefficients], "values": found.values,
            "intervals": [list(c.interval) for c in found.coefficients], "surprise": found.surprise,
            "seconds": time.perf_counter() - started}


# --- wrong equations -----------------------------------------------------------------------------------


@dataclass
class WrongCase:
    kind: str
    name: str
    problem: PDEProblem  # as the agent is told
    truth: GenericCase
    gap: float  # how far the stated equation ends up from the truth, from the true initial data


def wrong_case(kind: str, spec: dict) -> WrongCase:
    family, text, _ = WRONG_KINDS[kind]
    case = true_case(family, spec)
    told = case.problem.to_dict()
    rng = np.random.default_rng([int(spec["seed"]), 99, list(WRONG_KINDS).index(kind)])
    if kind.startswith("off_"):
        name, factor = str(rng.choice(sorted(told["coefficients"]))), float(rng.uniform(1.5, 2.0))
        told["coefficients"][name] *= factor if rng.random() < 0.5 else 1 / factor
    else:
        told.update(equation=text, kind=f"exam_{kind}")
        told["coefficients"] = {n: v for n, v in told["coefficients"].items() if n in text.split("=", 1)[-1] + text}
        if kind == "no_source":
            told["source"] = "0"
        if kind == "clamped_ends":
            told["boundary"] = "dirichlet"
        if kind == "sealed_ends":
            told["boundary"] = "neumann"
            told.pop("robin")
    problem = PDEProblem.from_dict(told)
    return WrongCase(kind, f"{kind}-{case.name}", problem, case, _gap(problem, case.truth))


def _gap(problem: PDEProblem, truth: Callable) -> float:
    model = LineModel(problem, read_equation(equation_text(problem), tuple(problem.coefficients)), 96)
    levels, probe = np.linspace(0.0, problem.t_final, 65), np.linspace(0.0, 1.0, 101)
    start = truth(model.x, np.zeros_like(model.x))
    u = model.run(start[None, :, None], model.theta()[None], levels, None, 8, watch=model.values(probe))[:, 0, :, 0]
    tt, xx = np.meshgrid(levels, probe, indexing="ij")
    want = truth(xx, tt)
    gap = float(np.linalg.norm(u - want) / np.linalg.norm(want))
    return gap if math.isfinite(gap) else math.inf


def wrong_specs(kind: str, count: int, seed: int, tries: int = 12) -> tuple[list[dict], int]:
    """The first ``count`` draws on which the mistake matters, and how many were passed over."""
    kept, passed = [], 0
    for spec in specs(WRONG_KINDS[kind][0], tries * count, seed):
        if len(kept) == count:
            break
        if wrong_case(kind, spec).gap >= MATTERS:
            kept.append(spec)
        else:
            passed += 1
    return kept, passed


def judge_wrong(kind: str, spec: dict, tol: float = 0.1) -> dict:
    """What the agent says when it is told the wrong equation."""
    import time

    from .da_agent import assimilate_with_agent

    case = wrong_case(kind, spec)
    started = time.perf_counter()
    row = {"kind": kind, "name": case.name, "sensors": int(spec["sensors"]), "noise": spec["noise"],
           "readings": len(case.truth.obs), "gap": case.gap}
    try:
        report = assimilate_with_agent(case.problem, case.truth.obs, tol, time_order=case.truth.time_order,
                                       options={"method": "ensemble"})
    except (ValueError, FloatingPointError) as exc:
        return {**row, "state": "error", "check": None, "error": str(exc)[:300], "seconds": time.perf_counter() - started}
    check = report.equation
    named = [s for s in check.suspects if s.refitted] if check is not None else []
    return {**row, "state": report.state, "action": report.action, "check": None if check is None else check.state,
            "named": named[0].text() if named else None, "reasons": [] if check is None else check.reasons,
            "true_error": case.truth.score(report.result)["space_time"], "error": None,
            "seconds": time.perf_counter() - started}


# --- the agent with coefficients it does not know ---------------------------------------------------------


def judge_unknown(family: str, spec: dict, tol: float = 0.1) -> dict:
    """The whole agent on the right equation with guessed coefficients: is a VERIFIED answer within the tolerance?"""
    import time

    from .da_agent import assimilate_with_agent

    case = true_case(family, spec)
    rng = np.random.default_rng([int(spec["seed"]), 78])
    names = list(UNKNOWN[family])
    guess = {n: case.problem.coefficients[n] * float(np.exp(rng.uniform(-math.log(2), math.log(2)))) for n in names}
    problem = PDEProblem.from_dict({**case.problem.to_dict(), "coefficients": {**case.problem.coefficients, **guess}})
    started = time.perf_counter()
    row = {"family": family, "name": case.name, "sensors": int(spec["sensors"]), "noise": spec["noise"]}
    try:
        report = assimilate_with_agent(problem, case.obs, tol, time_order=case.time_order, unknown=names)
    except (ValueError, FloatingPointError) as exc:
        return {**row, "state": "error", "error": str(exc)[:300], "seconds": time.perf_counter() - started}
    return {**row, "state": report.state, "error": None, "check": None if report.equation is None else report.equation.state,
            "predicted": report.verdict.evidence.predicted, "true_error": case.score(report.result)["space_time"],
            "seconds": time.perf_counter() - started}


# --- the exam ------------------------------------------------------------------------------------------

EXAM_SEED = 20_261_226  # drawn once, after every rule was fixed; the rules were tuned on other seeds
COVERAGE_LOW, COVERAGE_HIGH, POINTED_OUT = 0.90, 0.98, 0.90
ENOUGH = 100  # fewer cases than this (CI) are held to looser limits: chance alone moves them by several percent


def _job(job: tuple) -> dict:
    part, name, spec, tol = job
    row = coverage_case(name, spec) if part == "coverage" else (
        judge_wrong(name, spec, tol) if part == "wrong" else judge_unknown(name, spec, tol))
    return {"part": part, **row}


def run_exam(cases: int = 40, tol: float = 0.1, seed: int = EXAM_SEED, workers: int | None = None, progress=None,
             parts=("coverage", "wrong", "unknown")) -> dict:
    """``cases`` coverage cases per family, 2/5 as many per wrong kind and for the agent with unknown coefficients."""
    import multiprocessing as mp
    import os
    import time
    from concurrent.futures import ProcessPoolExecutor, as_completed

    started = time.perf_counter()
    fewer = max(1, round(0.4 * cases))
    workers = workers or min(os.cpu_count() or 1, 8)
    threads = {name: os.environ.get(name) for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")}
    os.environ.update(dict.fromkeys(threads, "1"))  # one core per case: small matrices do not gain from more
    try:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
            jobs, passed = [], {}
            if "coverage" in parts:
                jobs += [("coverage", f, s, tol) for f in COVERAGE_FAMILIES for s in specs(f, cases, seed)]
            if "wrong" in parts:
                kinds = list(WRONG_KINDS)
                for kind, (kept, skipped) in zip(kinds, pool.map(wrong_specs, kinds, [fewer] * len(kinds),
                                                                 [seed + 100] * len(kinds))):
                    jobs += [("wrong", kind, s, tol) for s in kept]
                    passed[kind] = skipped
            if "unknown" in parts:
                jobs += [("unknown", f, s, tol) for f in COVERAGE_FAMILIES for s in specs(f, fewer, seed + 200)]
            futures, rows = {pool.submit(_job, job): k for k, job in enumerate(jobs)}, {}
            for future in as_completed(futures):
                rows[futures[future]] = row = future.result()
                if progress is not None:
                    progress(row, len(rows), len(jobs))
    finally:
        for name, value in threads.items():
            os.environ.pop(name) if value is None else os.environ.update({name: value})
    ordered = [rows[k] for k in range(len(jobs))]
    return {"seed": seed, "tol": tol, "rows": ordered, "summary": exam_summary(ordered, tol, passed),
            "runtime": time.perf_counter() - started}


def exam_summary(rows: list[dict], tol: float, passed: dict | None = None) -> dict:
    out: dict = {"coverage": {}, "wrong": {}, "unknown": {}}
    for family in COVERAGE_FAMILIES:
        mine = [r for r in rows if r["part"] == "coverage" and r["family"] == family]
        if mine:
            flags = [c for r in mine for c in r["covered"]]
            out["coverage"][family] = {"cases": len(mine), "intervals": len(flags), "covered": sum(flags),
                                       "rate": sum(flags) / len(flags), "failed": sum(r["error"] is not None for r in mine),
                                       "unidentifiable": sum(s == "unidentifiable" for r in mine for s in r.get("states", [])),
                                       "seconds": float(np.median([r["seconds"] for r in mine]))}
        mine = [r for r in rows if r["part"] == "unknown" and r["family"] == family]
        if mine:
            sure = [r for r in mine if r["state"] == "verified"]
            out["unknown"][family] = {"cases": len(mine), "verified": len(sure),
                                      "false": sum(r["true_error"] > tol for r in sure),
                                      "good": sum(r.get("true_error", math.inf) <= tol for r in mine),
                                      "seconds": float(np.median([r["seconds"] for r in mine]))}
    for kind in WRONG_KINDS:
        mine = [r for r in rows if r["part"] == "wrong" and r["kind"] == kind]
        if mine:
            out["wrong"][kind] = {"cases": len(mine), "pointed_out": sum(r["check"] == "wrong" for r in mine),
                                  "blind": sum(r["check"] == "blind" for r in mine),
                                  "missed": sum(r["check"] == "ok" for r in mine),
                                  "verified": sum(r["state"] == "verified" for r in mine),
                                  "passed_over": (passed or {}).get(kind, 0),
                                  "seconds": float(np.median([r["seconds"] for r in mine]))}

    def total(part, key):
        return sum(v[key] for v in out[part].values())

    out["totals"] = {"intervals": total("coverage", "intervals"), "covered": total("coverage", "covered"),
                     "wrong": total("wrong", "cases"), "pointed_out": total("wrong", "pointed_out"),
                     "missed": total("wrong", "missed"), "wrong_verified": total("wrong", "verified"),
                     "unknown": total("unknown", "cases"), "unknown_verified": total("unknown", "verified"),
                     "unknown_false": total("unknown", "false")}
    out["failures"] = exam_failures(out)
    return out


def exam_failures(summary: dict) -> list[str]:
    """What keeps the exam from being passed; empty when it is."""
    t, out = summary["totals"], []
    if t["wrong_verified"]:
        out.append(f"有 {t['wrong_verified']} 道方程写错的题被判可信")
    if t["unknown_false"]:
        out.append(f"系数未知的题里有 {t['unknown_false']} 道假可信")
    if t["wrong"]:
        need = POINTED_OUT if t["wrong"] >= ENOUGH else 0.75
        if t["pointed_out"] < need * t["wrong"]:
            out.append(f"写错的方程只指出了 {t['pointed_out']}/{t['wrong']}（要 ≥ {need:.0%}）")
    if t["intervals"]:
        if t["intervals"] >= ENOUGH * 3:
            inside = [f for f, v in summary["coverage"].items() if COVERAGE_LOW <= v["rate"] <= COVERAGE_HIGH]
            if len(inside) < 3:
                out.append(f"区间覆盖率在 {COVERAGE_LOW:.0%}–{COVERAGE_HIGH:.0%} 的方程只有 {len(inside)} 种（要 ≥ 3）")
        if t["covered"] < 0.85 * t["intervals"]:
            out.append(f"全部区间的覆盖率只有 {t['covered'] / t['intervals']:.1%}")
    return out
