"""Local web app: ``pde-agent app`` serves a page for solving problems in a browser.

Standard library only (``http.server``). The server listens on 127.0.0.1, so
only this computer can reach it: learned skills run as code on this machine,
and the page must not be a way for others to run things here.
"""

from __future__ import annotations

import base64
import json
import math
import os
import re
import threading
import webbrowser
from dataclasses import replace
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

import numpy as np

from . import __version__
from .agent import OUTCOMES, PDEAgent, SolveReport
from .jobs import Busy, Job, JobManager
from .curriculum import basic_curriculum, frontier_lessons, ode_curriculum, pde_stages
from .llm import PROVIDERS, LLMError
from .ode import ODEProblem
from .problem import PDEProblem
from .cloud import CloudError, HubClient, SyncState, sync
from .settings import DEFAULT_MODELS, MODELS, Settings, key_hint
from .memory import ExperienceStore
from .solvers import builtin_registry
from .equations import builtin_equations
from .verify import exact_values

PAGE = Path(__file__).parent / "templates" / "app.html"
JOB_TIMEOUT = 600.0  # seconds a web solve may take before its process is stopped
MAX_POINTS = 129  # per axis in the plotted solution
ODE_POINTS = 241  # times in a plotted ODE trajectory
ODE_CURVES = 8  # components drawn at most
MAX_BODY = 1 << 20  # bytes in a POST body (the largest, a chat with full history, is well under 100 KB)


class RequestError(Exception):
    def __init__(self, message: str, status: HTTPStatus = HTTPStatus.BAD_REQUEST):
        super().__init__(message)
        self.status = status
        self.public = message  # a job shows it as it is


GENERIC_DEMOS = ("advection", "wave", "convection_diffusion", "fisher_kpp")
PLANE_DEMOS = ("convection_diffusion_2d", "fisher_kpp_2d", "allen_cahn_2d", "gray_scott")
SKILL_DEMOS = ("convection_diffusion", "fisher_kpp")  # solved by the exam's learned skills, not the user's own


def _da_demo(demo: dict):
    from .da_exam import burgers_case, heat_case
    from .observation import LAYOUTS

    equation = demo.get("equation", "heat")
    layout = demo.get("layout", "uniform")
    if layout not in LAYOUTS:
        raise ValueError("布点只能是 uniform、random、eccentric、occluded")
    if equation == "rayleigh_benard":
        from .da_exam import convection_case

        sensors, seed = int(demo.get("sensors", 64)), int(demo.get("seed", 0))
        ra = float(demo.get("ra", 1e6))
        if not 8 <= sensors <= 256 or not 0 <= seed <= 9999:
            raise ValueError("对流传感器 8 到 256 个，种子 0 到 9999")
        if not (math.isfinite(ra) and 1e4 <= ra <= 1e9):
            raise ValueError("Ra 必须在 1e4 到 1e9 之间")
        # the synthetic file (own solver, The Well's layout; cached after the first time)
        return convection_case(None, 0, 20.0, 30.0, sensors, layout, seed=seed, Ra=ra)
    if equation == "kolmogorov":
        from .da_exam import kolmogorov_case

        sensors, seed = int(demo.get("sensors", 144)), int(demo.get("seed", 0))
        if not 9 <= sensors <= 400 or not 0 <= seed <= 9999:
            raise ValueError("2D 传感器 9 到 400 个，种子 0 到 9999")
        return kolmogorov_case(seed=seed, sensors=sensors, kind=layout, t_final=2.0)
    if equation in PLANE_DEMOS:  # v3.13.0
        from .plane_exam import demo_plane

        sensors, seed, told = int(demo.get("sensors", 36)), int(demo.get("seed", 0)), demo.get("told", "right")
        if not 4 <= sensors <= 100 or not 0 <= seed <= 9999:
            raise ValueError("二维通用算例传感器 4 到 100 个，种子 0 到 9999")
        if told not in ("right", "off"):
            raise ValueError("二维算例里告诉 agent 的系数只能是 right 或 off")
        return demo_plane(equation, seed, sensors, layout, told)
    sensors, seed = int(demo.get("sensors", 6)), int(demo.get("seed", 0))
    if not 1 <= sensors <= 20 or not 0 <= seed <= 9999:
        raise ValueError("传感器 1 到 20 个，种子 0 到 9999")
    if equation == "burgers":
        error = float(demo.get("model_error", 0.0))
        if not -0.5 <= error <= 0.5:
            raise ValueError("黏性误差在 -0.5 到 0.5 之间")
        return burgers_case(seed=seed, sensors=sensors, kind=layout, model_error=error)
    if equation == "inversion":  # v3.6.0: find alpha; the agent is told 0.1, the truth is 0.05
        steady = bool(demo.get("steady", False))
        return heat_case(seed=seed, sensors=sensors, kind=layout, t_final=12.0 if steady else 0.5,
                         read_from=10.0 if steady else 0.0, alpha_guess=0.1)
    if equation in GENERIC_DEMOS:  # v3.11.0: equations without an assimilation method of their own
        from .generic_exam import demo_case, misinformed

        told = demo.get("told", "right")
        if told not in ("right", "off", "unknown"):
            raise ValueError("告诉 agent 的系数只能是 right、off、unknown")
        case = demo_case(equation, seed, sensors, layout)
        return case if told == "right" else misinformed(case)  # v3.12.0: a wrong coefficient, or a guess of it
    if equation != "heat":
        raise ValueError(f"方程只能是 heat、burgers、kolmogorov、rayleigh_benard、inversion 或 {'、'.join(GENERIC_DEMOS + PLANE_DEMOS)}")
    return heat_case(seed=seed, sensors=sensors, kind=layout)


def _words(value, separator: str, what: str, most: int) -> list[str]:
    """The parts of a text field, or a list as it is."""
    if value in (None, ""):
        return []
    parts = re.split(separator, value) if isinstance(value, str) else value
    if not isinstance(parts, list) or not all(isinstance(p, str) and len(p) <= 300 for p in parts):
        raise RequestError(f"{what}要是文字")
    parts = [p.strip() for p in parts if p.strip()]
    if len(parts) > most:
        raise RequestError(f"{what}最多 {most} 个")
    return parts


DA_FRAMES = 9  # time levels drawn: t = 0 and up to 8 of the reading times


def da_report_json(report, obs, case=None) -> dict:
    """What the 稀疏同化 tab draws: at a few times, the LF field, the answer, its ±2σ band, the readings
    there and (demo) the hidden truth; plus the verdict, the rounds and the recommended sensor."""
    result = report.result
    x = result.x
    reading_times = np.unique(np.round(obs.times, 12))
    pick = reading_times[np.unique(np.linspace(0, reading_times.size - 1, DA_FRAMES - 1).round().astype(int))]
    times = pick if abs(pick[0] - result.times[0]) <= 1e-12 else np.concatenate([[result.times[0]], pick])
    std = report.std()
    frames = []
    for t in times:
        level = int(np.argmin(np.abs(result.times - t)))
        tt = np.full_like(x, t)
        u = result.at(x, tt)
        lf = None if result.lf is None else np.array([np.interp(t, result.times, result.lf[:, i]) for i in range(x.size)])
        near = np.abs(obs.times - t) <= 1e-9 * max(1.0, abs(t))
        frame = {"t": float(t), "u": _list(u), "lf": None if lf is None else _list(lf),
                 "std": None if std is None else _list(std[level]),
                 "readings": [[float(a), float(b)] for a, b in zip(obs.coords[near, 0], obs.values[near])]}
        if case is not None:
            frame["truth"] = _list(case.truth(x, tt))
        frames.append(frame)
    out = {"x": _list(x), "frames": frames, "sensors": [float(v) for v in obs.sensors()[:, 0]],
           "readings": len(obs), "text": report.text(), "report": report.to_dict(), "demo": case is not None,
           "method": result.method}
    if case is not None:
        out["true_error"] = float(case.score(result)["space_time"])
    out.update(_space_time(report, obs, case))
    return out


ST_LEVELS = 80  # time rows of the 1-D space-time map


def _space_time(report, obs, case=None) -> dict:
    """v3.6.0, 1-D: the space-time map (rows = time levels, at most ``ST_LEVELS``) of the answer, the LF field, the
    posterior std (heat) and (demo, hidden until revealed) the truth; every reading as (x, t, value); per level
    the errors against the truth (demo) and the mean std; per reading time the readings' rms misfit in sigmas."""
    result = report.result
    levels = np.unique(np.linspace(0, result.times.size - 1, min(ST_LEVELS, result.times.size)).round().astype(int))
    std = report.std()
    st = {"t": [float(t) for t in result.times[levels]], "u": _round_rows(result.u[levels]),
          "lf": None if result.lf is None else _round_rows(result.lf[levels]),
          "std": None if std is None else _round_rows(std[levels])}
    curves = {"t": st["t"], "std": None if std is None else [float(np.sqrt(np.mean(std[k] ** 2))) for k in levels]}
    if case is not None:
        truth = case.truth_on(result.x, result.times)
        st["truth"] = _round_rows(truth[levels])
        curves["error"] = [_rel(result.u[k], truth[k]) for k in levels]
        if result.lf is not None:
            curves["error_lf"] = [_rel(result.lf[k], truth[k]) for k in levels]
    fit = result.at(obs.coords[:, 0], obs.times)
    sigma = obs.sigma()
    rt = np.unique(np.round(obs.times, 12))
    curves["misfit_t"] = [float(t) for t in rt]
    curves["misfit"] = [float(np.sqrt(np.mean(((fit - obs.values) / sigma)[np.abs(obs.times - t) <= 1e-9] ** 2)))
                        for t in rt]
    return {"st": st, "curves": curves,
            "points": np.round(np.c_[obs.coords[:, 0], obs.times, obs.values], 4).tolist()}


def _round_rows(a: np.ndarray) -> list:
    return np.round(np.where(np.isfinite(a), a, 0.0), 4).tolist()


DA2_FRAMES = 6  # frames drawn for a 2-D answer: t = 0 and up to 5 reading times


def _grid(w: np.ndarray) -> list:
    return np.round(np.where(np.isfinite(w), w, 0.0), 2).tolist()


def da_report_json_2d(report, obs, case=None) -> dict:
    """What the 稀疏同化 tab draws for 2-D Kolmogorov flow: heat maps of the LF field, the answer and (demo) the
    hidden truth on the 64 x 64 grid's resolved band, at a few frames; the sensors; the verdict and advice."""
    from .kolmogorov import Grid
    from .kolmogorov_da import band

    result = report.result
    g = Grid(result.n, 1.0)
    pick = np.unique(np.linspace(0, result.times.size - 1, DA2_FRAMES).round().astype(int))
    truth = case.truth_at(result.times[pick]) if case is not None else None
    frames = []
    for k, f in enumerate(pick):
        frame = {"t": float(result.times[f]), "w": _grid(result.w[f]), "lf": _grid(result.lf[f])}
        if truth is not None:
            frame["truth"] = _grid(band(g, truth[k]))
        frames.append(frame)
    v = result.info["verdict"]
    out = {"dim": 2, "n": result.n, "L": float(2 * math.pi), "frames": frames,
           "sensors": obs.sensors().tolist(), "readings": len(obs), "text": report.text(), "report": report.to_dict(),
           "demo": case is not None, "method": result.method, "verdict": v,
           "windows": result.info["per_window"], "seconds_per_frame": result.info["seconds_per_frame"],
           "runtime": result.runtime}
    curves = {"t": [float(t) for t in result.times]}
    if case is not None:
        score = case.score(result)
        out["true_error"] = float(score["space_time"])
        out["true_last_window"] = float(score["last_window"])
        out["true_velocity"] = float(score["velocity"])
        every = case.truth_at(result.times)  # v3.6.0: the error at every frame, for the curves (revealed only)
        curves["error"] = [_rel(result.w[k], band(g, every[k])) for k in range(result.times.size)]
        if result.lf is not None:
            curves["error_lf"] = [_rel(result.lf[k], band(g, every[k])) for k in range(result.times.size)]
    out["curves"] = curves
    return out


def da_report_json_plane(report, obs, case=None) -> dict:
    """v3.13.0: what the tab draws for any 2-D equation: per component heat maps of the answer, its std, the low-fidelity
    run and (demo, hidden until revealed) the truth, at t = 0 and up to 5 reading times."""
    result, view = report.result, report.problem
    (x0, x1), (y0, y1) = view.domain
    at = np.unique(np.round(obs.times, 12))
    at = at[np.unique(np.linspace(0, at.size - 1, DA2_FRAMES - 1).round().astype(int))]
    levels = np.unique(np.concatenate([[0], [int(np.argmin(np.abs(result.times - t))) for t in at]]).astype(int))
    names, skip = result.components, max(1, result.x.size // 32)

    def small(field):
        return np.round(np.where(np.isfinite(field), field, 0.0)[::skip, ::skip], 4).tolist()

    frames = []
    for k in levels:
        fields = {}
        for i, c in enumerate(names):
            one = {"u": small(result.u[k, i]), "std": None if result.std is None else small(result.std[k, i]),
                   "lf": None if result.lf is None else small(result.lf[k, i])}
            if case is not None:
                one["truth"] = small(case.truth[k, i])
            fields[c] = one
        frames.append({"t": float(result.times[k]), "fields": fields})
    out = {"kind": "plane", "dim": 2, "origin": [x0, y0], "Lx": x1 - x0, "Ly": y1 - y0, "components": list(names),
           "observed": result.info["observed"], "frames": frames, "sensors": obs.sensors().tolist(), "readings": len(obs),
           "text": report.text(), "report": report.to_dict(), "demo": case is not None, "method": result.method,
           "runtime": report.runtime, "equation_text": view.equation}
    curves = {"t": [float(t) for t in result.times],
              "std": None if result.std is None else [float(np.sqrt(np.mean(s**2))) for s in result.std]}
    if case is not None:
        score = case.score(result)
        out["true_error"], out["true_components"] = float(score["space_time"]), [float(v) for v in score["components"]]
        curves["error"] = [_rel(result.u[k], case.truth[k]) for k in range(result.times.size)]
        if result.lf is not None:
            curves["error_lf"] = [_rel(result.lf[k], case.truth[k]) for k in range(result.times.size)]
    out["curves"] = curves
    return out


def _likelihood_zoom(problem, obs, inv, points: int = 41) -> dict | None:
    """-2 log L on a fine grid around the estimate (2.5 interval half-widths each side): a sharp curve is one
    spike on the searched range, so the page shows this close-up too. None when an end of the interval is open."""
    from .inversion import CHI2_95, DEFAULTS as IDEF, NT, _check, _Model

    if not all(inv.closed):
        return None
    t_hat, t_lo, t_hi = (math.log(v) for v in (inv.alpha, *inv.interval))
    theta = np.linspace(t_hat - 2.5 * (t_hat - t_lo), t_hat + 2.5 * (t_hi - t_hat), points)
    model = _Model(_check(problem, obs), obs, {**IDEF, "nt": NT})
    values = np.array([model.nll(math.exp(t))[0] for t in theta])
    best = min(float(values.min()), model.nll(inv.alpha)[0])
    return {"grid": [float(a) for a in np.exp(theta)], "curve": [float(v - best) for v in values],
            "level": float(CHI2_95 * inv.inflate)}


def inversion_json(inv, obs, case=None, problem=None) -> dict:
    """v3.6.0: the alpha inversion in the 稀疏同化 tab: the profile likelihood curve with both 95% intervals, the
    space-time field at the estimate with the readings, and (demo, hidden until revealed) the true alpha."""
    from .inversion import CHI2_95
    from .inversion import STATE_NAMES as INV_NAMES

    out = {"kind": "inversion", "dim": 1, "demo": case is not None, "inversion": inv.to_dict(),
           "state_name": INV_NAMES.get(inv.state, inv.state), "text": inv.text(),
           "level": float(CHI2_95 * inv.inflate),
           "grid": [float(a) for a in inv.grid], "curve": [float(c) for c in inv.curve],
           "points": np.round(np.c_[obs.coords[:, 0], obs.times, obs.values], 4).tolist(), "readings": len(obs),
           "sensors": [float(v) for v in obs.sensors()[:, 0]]}
    if inv.u is not None and inv.x is not None:
        levels = np.unique(np.linspace(0, inv.times.size - 1, min(ST_LEVELS, inv.times.size)).round().astype(int))
        out["st"] = {"x": _list(inv.x), "t": [float(t) for t in inv.times[levels]], "u": _round_rows(inv.u[levels])}
        if case is not None:
            out["st"]["truth"] = _round_rows(case.truth_on(inv.x, inv.times)[levels])
    if problem is not None:
        out["zoom"] = _likelihood_zoom(problem, obs, inv)
    if case is not None:
        out["true_alpha"] = float(case.alpha)
        out["covers_truth"] = bool(inv.covers(case.alpha))
        out["covers_truth_fisher"] = bool(inv.covers(case.alpha, "fisher"))
    return out


def _grid3(w: np.ndarray, step: int = 1) -> list:
    """A field for the page: rows = y (bottom first), columns = x, every ``step``-th x column, 3 decimals."""
    w = np.asarray(w)[::step].T
    return np.round(np.where(np.isfinite(w), w, 0.0), 3).tolist()


def _rel(a: np.ndarray, b: np.ndarray) -> float | None:
    den = float(np.sqrt(np.sum(b**2)))
    return None if den <= 0 else float(np.sqrt(np.sum((a - b) ** 2)) / den)


def da_report_json_convection(report, obs, case=None) -> dict:
    """The 稀疏同化 tab for Rayleigh-Benard. v3.6.0: every frame, for the replay: the readings of that frame, the
    filter's forecast (before the readings), the increment the readings made and the analysis, for b and v; the
    velocity ensemble spread; the free LF run; per frame the innovation consistency and the spreads; the
    distance to the nearest sensor. With a hidden truth (demo): the truth fields and the per-frame errors, which
    the page keeps hidden until the user reveals them. A grid finer than 64 columns is sent every other column."""
    from .convection_da import DEFAULTS as CDEF
    from .convection_da import MIN_SPACING, PLATE_MARGIN, _distance, _judged, _lf_run, lf_channel
    from .convection_sensing import expected_gain

    result = report.result
    nx, ny = int(result.x.size), int(result.y.size)
    step = max(1, nx // 64)
    truth = case.truth_on(result) if case is not None else None
    lf_opts = {"nx": nx, "ny": ny}
    if result.info.get("closure") == "smagorinsky":
        lf_opts["closure"] = "smagorinsky"
        if result.info.get("smagorinsky"):
            lf_opts["smagorinsky"] = float(result.info["smagorinsky"])
    lf = None
    ch = None
    try:  # the free LF run for comparison (seed of the filter's own spin-up; a few seconds)
        ch = lf_channel(report.problem, lf_opts)
        lf = _lf_run(report.problem, ch, result.times, 0)
    except (ValueError, FloatingPointError):
        lf = None
    gain_map = None
    if ch is not None and (result.member_frames or result.members is not None):
        try:
            mframes = result.member_frames or [result.members]
            g = expected_gain(ch, mframes, float(np.median(obs.sigma())), float(CDEF["localization"]))
            gain_map = _grid3(g.reshape(nx, ny), step)
        except (ValueError, FloatingPointError):
            gain_map = None
    tr = result.trace or {}
    frames = []
    for f, t in enumerate(result.times):
        near = np.abs(obs.times - t) <= 1e-9 * max(1.0, abs(t))
        frame = {"t": float(t), "b": _grid3(result.b[f], step), "u": _grid3(result.u[f], step),
                 "v": _grid3(result.v[f], step),
                 "readings": np.round(np.c_[obs.coords[near], obs.values[near]], 4).tolist()}
        if tr:
            frame.update(fb=_grid3(tr["forecast_b"][f], step), fv=_grid3(tr["forecast_v"][f], step),
                         db=_grid3(result.b[f] - tr["forecast_b"][f], step),
                         dv=_grid3(result.v[f] - tr["forecast_v"][f], step),
                         spread=_grid3(tr["spread_field"][f], step))
            if "forecast_u" in tr:
                frame.update(fu=_grid3(tr["forecast_u"][f], step),
                             du=_grid3(result.u[f] - tr["forecast_u"][f], step))
        if lf is not None:
            frame.update(lf_v=_grid3(lf["v"][f], step), lf_u=_grid3(lf["u"][f], step), lf_b=_grid3(lf["b"][f], step))
        if truth is not None:
            frame.update(truth_v=_grid3(truth["v"][f], step), truth_u=_grid3(truth["u"][f], step),
                         truth_b=_grid3(truth["b"][f], step))
        frames.append(frame)
    X, Y = np.meshgrid(result.x, result.y, indexing="ij")
    dist = _distance(np.c_[X.ravel(), Y.ravel()], obs.sensors(), float(result.x[-1] + result.x[1] - result.x[0])).min(axis=1)
    v = result.info["verdict"]
    judged = _judged(result.times, float(result.info.get("judge_share", CDEF["judge_share"])))
    curves = {"t": [float(t) for t in result.times], "judged_from": int(judged[0]),
              "consistency": [round(float(c), 4) for c in tr.get("consistency", [])],
              "spread_forecast": [round(float(c), 5) for c in tr.get("spread_u_forecast", [])],
              "spread_analysis": [round(float(c), 5) for c in tr.get("spread_u", [])]}
    if truth is not None:
        vel = lambda a, b, k: _rel(np.stack([a["u"][k], a["v"][k]]), np.stack([b["u"][k], b["v"][k]]))  # noqa: E731
        answer = {"u": result.u, "v": result.v}
        curves["error"] = [vel(answer, truth, k) for k in range(result.times.size)]
        if lf is not None:
            curves["error_lf"] = [vel(lf, truth, k) for k in range(result.times.size)]
    out = {"dim": 2, "kind": "rayleigh_benard", "nx": nx, "ny": ny, "step": step,
           "Lx": float(result.x[-1] + result.x[1] - result.x[0]), "Ly": float(result.y[-1]), "y": _list(result.y),
           "frames": frames, "curves": curves, "dist": _grid3(dist.reshape(nx, ny), step),
           "gain_map": gain_map, "sensors": obs.sensors().tolist(), "readings": len(obs), "text": report.text(),
           "report": report.to_dict(), "demo": case is not None, "method": result.method, "verdict": v,
           "seconds_per_frame": result.info["seconds_per_frame"], "runtime": result.runtime,
           "Ra": float(result.info["Ra"]), "Ra_lf": float(result.info.get("Ra_lf", result.info["Ra"])),
           "closure": result.info.get("closure"), "noise": float(np.median(obs.sigma())),
           "plates": [round(float(report.problem.coefficients.get("bottom", 1.0)), 4),
                      round(float(report.problem.coefficients.get("top", 0.0)), 4)],
           "margin": PLATE_MARGIN, "spacing": MIN_SPACING}
    if case is not None:
        score = case.score(result)
        out["true_error"] = float(score["velocity_judged"])
        out["true_b"] = float(score["b_judged"])
        if score.get("scales"):  # v3.9.0
            out["true_scales"] = {k: float(score["scales"][k]) for k in ("lsc", "nu", "ke")}
        if lf is not None:
            lf_res = type(result)("lf", result.x, result.y, result.times, lf["b"], lf["u"], lf["v"])
            out["true_error_lf"] = float(case.score(lf_res)["velocity_judged"])
    return out


def _num(value: Any) -> float | None:
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _thin(axis: np.ndarray) -> np.ndarray:
    """Indices of at most MAX_POINTS evenly spread nodes, ends included."""
    return np.unique(np.linspace(0, len(axis) - 1, min(len(axis), MAX_POINTS)).round().astype(int))


def _list(u) -> list:
    u = np.asarray(u, dtype=float)
    return np.where(np.isfinite(u), u, 0.0).tolist()


def _values(u: np.ndarray, picks: list[np.ndarray]) -> list:
    sub = u[np.ix_(*picks)] if len(picks) > 1 else u[picks[0]]
    return np.where(np.isfinite(sub), sub, 0.0).tolist()


def report_json(report: SolveReport) -> dict:
    """What the page shows about one solve."""
    data: dict[str, Any] = {
        "summary": report.summary(),
        "success": report.success,
        "status": report.status,  # verified | candidate | failed
        "status_text": report.status_text,
        "method": report.method,
        "n": report.n,
        "error": _num(report.error),
        "error_kind": report.error_kind,
        "tol": report.tol,
        "solver_runs": report.solver_runs,
        "work": _num(report.work),
        "runtime": round(report.runtime, 3),
        "costs": report.costs(),
        "cost_text": report.cost_text(),
        "message": report.message,
        "choice": report.choice(),
        "crosscheck": ({**report.crosscheck.to_dict(), "text": report.crosscheck.describe(),
                        "checks": [{**c.to_dict(), "value": _num(c.value), "text": c.describe()}
                                   for c in report.crosscheck.checks]}
                       if report.crosscheck else None),
        "trials": [{**t, "label": OUTCOMES.get(t["outcome"], t["outcome"]), "error": _num(t.get("error")),
                    "work": _num(t.get("work"))} for t in report.trials],
        "learned": [{"success": o.success, "solver": o.solver, "rounds": o.rounds, "message": o.message} for o in report.learned],
        "problem": report.problem.to_dict(),
        "solution": None,
    }
    result = report.result
    if result is not None and report.problem.dim == 0:
        data["solution"] = ode_solution_json(report.problem, result, report.tol)
    elif result is not None:
        picks = [_thin(axis) for axis in result.grid]
        solution = {
            "dim": len(result.grid),
            "axes": [axis[p].tolist() for axis, p in zip(result.grid, picks)],
            "u": _values(np.asarray(result.u), picks),
            "exact": None,
            "t": result.t,
        }
        if report.problem.has_exact():
            solution["exact"] = _values(exact_values(report.problem, result), picks)
        data["solution"] = solution
    return data


def ode_trajectory(problem: ODEProblem, tol: float = 1e-3) -> dict | None:
    """y(t) on [0, t_final] for the plot, from scipy's LSODA (switches between stiff and non-stiff by itself).

    The agent's methods only return the state at the final time; the curve is drawn from this
    reference run, and the agent's answer is shown as the end point.
    """
    from scipy.integrate import solve_ivp

    times = np.linspace(0.0, problem.t_final, ODE_POINTS)
    rtol = min(1e-6, tol * 1e-2)
    scale = max(1.0, float(np.max(np.abs(problem.y0))))
    try:
        with np.errstate(all="ignore"):
            sol = solve_ivp(problem.f, (0.0, problem.t_final), problem.y0, method="LSODA", t_eval=times,
                            jac=problem.jac, rtol=rtol, atol=rtol * scale * 1e-3)
    except Exception:
        return None
    if not sol.success or sol.y.shape[1] != len(times) or not np.all(np.isfinite(sol.y)):
        return None
    return {"t": times.tolist(), "y": sol.y[:ODE_CURVES].tolist()}


def ode_solution_json(problem: ODEProblem, result, tol: float) -> dict:
    solution: dict[str, Any] = {
        "dim": 0, "t": problem.t_final, "u": [float(v) if math.isfinite(v) else None for v in np.asarray(result.u)],
        "names": [f"y{i + 1}" for i in range(problem.size)], "exact": None, "trajectory": ode_trajectory(problem, tol),
        "exact_curves": None,
    }
    if problem.has_exact():
        solution["exact"] = problem.exact_at(problem.t_final).tolist()
        solution["exact_curves"] = _exact_curves(problem)
    return solution


def _exact_curves(problem: ODEProblem) -> dict | None:
    times = np.linspace(0.0, problem.t_final, ODE_POINTS)
    try:
        values = np.array([problem.exact_at(t) for t in times]).T[:ODE_CURVES]
    except (ValueError, TypeError, ArithmeticError):
        return None
    if not np.all(np.isfinite(values)):
        return None
    return {"t": times.tolist(), "y": values.tolist()}


def _lines(value: Any) -> list[str]:
    """A list of expressions from the form: a list, or text with one per line (or separated by ;)."""
    if isinstance(value, (list, tuple)):
        items = [str(v) for v in value]
    else:
        items = str(value or "").replace(";", "\n").replace("；", "\n").splitlines()
    out = []
    for item in items:
        item = item.strip()
        if not item:
            continue
        # "y1' = ...", "dy1/dt = ..." or "y1(0) = 1": keep what follows the =
        if "=" in item:
            item = item.split("=", 1)[1].strip()
        out.append(item)
    return out


def ode_from_form(data: dict) -> ODEProblem:
    rhs = _lines(data.get("rhs"))
    if not rhs:
        raise RequestError("题目有误：请填写方程组，每行一个，例如 y1' = y2")
    initial = data.get("initial")
    initial = _lines(initial.replace(",", ";").replace("，", ";") if isinstance(initial, str) else initial)
    exact = _lines(data.get("exact")) or None
    try:
        return ODEProblem(rhs=rhs, initial=initial, t_final=float(data.get("t_final") or 0.0),
                          coefficients=dict(data.get("coefficients") or {}), exact=exact,
                          equation=str(data.get("equation") or ""), name=str(data.get("name") or ""),
                          description=str(data.get("description") or ""))
    except (TypeError, ValueError, KeyError) as exc:
        raise RequestError(f"题目有误：{exc}") from exc


def problem_from_form(payload: dict) -> PDEProblem | ODEProblem:
    """Build a problem from the page's form (raises RequestError when invalid)."""
    data = dict(payload.get("problem") or {})
    if str(data.get("kind") or "").strip() == "ode":
        return ode_from_form(data)
    for key in ("boundary_value", "initial", "initial_velocity", "exact"):
        if not str(data.get(key) or "").strip():
            data[key] = None
    if not str(data.get("source") or "").strip():
        data["source"] = "0"
    if not data.get("t_final"):
        data["t_final"] = None
    try:
        return PDEProblem.from_dict(data)
    except (TypeError, ValueError, KeyError) as exc:
        raise RequestError(f"题目有误：{exc}") from exc


CHAT_SYSTEM = """你是这个偏微分方程求解程序网页里的数学助手。用户在这里问偏微分方程数值求解以外的数学问题：微积分、线性代数、常微分方程、概率统计、数论、证明、解题思路、概念解释等等。

- 用中文回答，先给结论，再给关键步骤；计算题要写出过程并检查结果。
- 页面不能显示 LaTeX。公式用纯文本和 Unicode 写，比如 x² + y² = r²、∫₀¹ f(x) dx、∂u/∂t、√2、≤、→、∑ₖ aₖ；需要对齐的推导可以放进 ``` 代码块。
- 可以用 **加粗**、列表和小标题，不要用表格和图片。
- 如果用户要你**数值求解**一道具体的偏微分方程或常微分方程（组）（给了方程、区域、初值或边界条件，或者要你按前面对话里的题再解一次、改个参数再解），不要自己算，只回复下面这个格式，交给本程序的求解器：
  第一行：@@SOLVE@@，如果用户提了精度要求，在同一行后面写 tol=数值（比如 @@SOLVE@@ tol=1e-5）
  后面几行：一段完整、独立的中文题目描述，包括方程、系数、区域、初值、边界条件、终止时间、已知的精确解，不要依赖前面的对话
  缺条件时不要编，先问用户。求解结果会由程序自动显示给用户。
- 只是问解析解、概念或推导，正常回答，不要用 @@SOLVE@@。
- 和数学无关的问题，礼貌地说明这里只回答数学问题。"""
SOLVE_MARK = "@@SOLVE@@"
CHAT_TURNS = 20  # messages of history sent to the model
CHAT_CHARS = 8000  # per message
CHAT_TOTAL = 40000



def solve_request(text: str) -> tuple[str, float | None] | None:
    """The problem text and tolerance when the chat model handed a problem to the solver, else None."""
    lines = text.strip().splitlines()
    if not lines or not lines[0].strip().startswith(SOLVE_MARK):
        return None
    head = lines[0].strip()[len(SOLVE_MARK):]
    tol = None
    found = re.search(r"tol\s*[=:：]\s*([0-9.eE+\-]+)", head)
    if found:
        try:
            tol = float(found.group(1))
        except ValueError:
            tol = None
        if tol is not None and not (math.isfinite(tol) and 0 < tol < 1):
            tol = None
    rest = re.sub(r"tol\s*[=:：]\s*[0-9.eE+\-]+", "", head).strip()
    problem = "\n".join(([rest] if rest else []) + lines[1:]).strip()
    return (problem, tol) if problem else None


def chat_solve_text(problem: str, report: SolveReport | dict) -> str:
    """What the conversation keeps about a solve, so later turns can refer to it (a report or its JSON)."""
    if isinstance(report, dict):
        verdict, tol, summary = report["status_text"], report["tol"], report["summary"]
    else:
        verdict, tol, summary = report.status_text, report.tol, report.summary()
    return (f"**交给求解器的题目**：{problem}\n\n**结果（{verdict}，要求 {tol:g}）**：{summary}\n\n"
            "图和求解过程在上面的“求解”面板。")


PREVIEW_POINTS = (129, 65)  # per axis for 1-D and 2-D previews


def preview_json(problem: PDEProblem | ODEProblem) -> dict:
    """The known fields of a problem on a grid, drawn before solving."""
    if problem.dim == 0:  # an ODE: only an exact solution can be drawn before solving
        data: dict[str, Any] = {"dim": 0, "axes": [], "curves": [], "names": [f"y{i + 1}" for i in range(problem.size)]}
        if problem.has_exact():
            curves = _exact_curves(problem)
            if curves:
                data["axes"] = [curves["t"]]
                data["curves"] = [{"field": "exact", "label": f"精确解 y{i + 1}(t)", "t": problem.t_final, "values": v}
                                  for i, v in enumerate(curves["y"])]
        return data
    dim = len(problem.domain)
    data: dict[str, Any] = {"dim": dim, "axes": [], "curves": []}
    if dim > 2:
        return data
    axes = [np.linspace(a, b, PREVIEW_POINTS[dim - 1]) for a, b in problem.domain]
    points = tuple(np.meshgrid(*axes, indexing="ij"))
    t_final = problem.t_final or 0.0
    wanted = [("exact", t_final, f"精确解 t = {t_final:g}" if problem.t_final else "精确解")] if problem.has_exact() else []
    if problem.t_final:
        wanted.append(("initial", 0.0, "初值 t = 0"))
    if not wanted:
        wanted.append(("source", 0.0, "源项 f"))
    for name, t, label in wanted:
        try:
            values = np.asarray(problem.fn(name)(*(points if dim == 2 else (points[0], 0.0)), t), dtype=float)
        except (ValueError, TypeError, ArithmeticError):
            continue
        if not np.all(np.isfinite(values)):
            continue
        data["curves"].append({"field": name, "label": label, "t": t, "values": values.tolist()})
    data["axes"] = [axis.tolist() for axis in axes]
    return data


class AppState:
    """The agent behind the page; solves run one at a time, as jobs (``jobs.py``).

    ``isolate``: run each solve in a child process that a timeout or cancel can kill (the default unless a
    custom ``make_brain`` is given: a brain made here, like the tests' scripted models, cannot move to another
    process, so those solves run in a thread). ``job_timeout``: seconds before a solve is stopped.
    """

    def __init__(self, agent: PDEAgent, provider: str, model: str | None = None,
                 make_brain: Callable[..., Any] | None = None, isolate: bool | None = None,
                 job_timeout: float = JOB_TIMEOUT):
        self.agent = agent
        self.settings = Settings(agent.home)
        self._start = (provider, model)  # from the command line, until settings are saved on the page
        self._make_brain = make_brain
        self.isolate = make_brain is None if isolate is None else bool(isolate)
        self.job_timeout = float(job_timeout)
        self.jobs = JobManager(on_finish=self._after_job)
        self.lock = threading.Lock()
        self._sync_lock = threading.Lock()
        self._da_lock = threading.Lock()  # one assimilation at a time, apart from ``lock``
        self._skills_seen = self._skills_stamp()
        self.cloud_error: str | None = None
        self.hub_stats: dict | None = None

    @property
    def provider(self) -> str:
        return self.settings.provider or self._start[0]

    @property
    def model(self) -> str:
        provider, model = self.provider, self.settings.model(self.provider)
        if model is None and self.settings.provider is None and provider == self._start[0]:
            model = self._start[1]  # nothing saved on the page yet: keep --model
        return model or DEFAULT_MODELS[provider]

    def api_key(self, provider: str | None = None) -> str:
        """The saved key, else the provider's environment variable."""
        provider = provider or self.provider
        return self.settings.key(provider) or os.environ.get(PROVIDERS[provider][1], "")

    def brain(self):
        if self.agent.brain is None:
            make = self._make_brain
            if make is None:
                from .llm import make_brain as make
                self.agent.brain = make(self.provider, self.model, api_key=self.api_key() or None,
                                        log_path=Path(self.agent.home) / "deepseek_requests.jsonl")
            else:
                self.agent.brain = make(self.provider, self.model, api_key=self.api_key() or None)
        return self.agent.brain

    def get_settings(self) -> dict:
        return {
            "provider": self.provider,
            "model": self.model,
            "file": self._short(self.settings.path),
            "providers": [
                {"id": pid, "name": name, "env": env, "models": MODELS[pid], "default_model": DEFAULT_MODELS[pid],
                 "model": self.settings.model(pid) or DEFAULT_MODELS[pid],
                 "saved_key": key_hint(self.settings.key(pid)) if self.settings.key(pid) else None,
                 "env_key": bool(os.environ.get(env))}
                for pid, (name, env) in PROVIDERS.items()
            ],
        }

    def save_settings(self, payload: dict) -> dict:
        provider = payload.get("provider")
        fields = {name: payload.get(name, "") for name in ("model", "api_key")}
        if not all(isinstance(v, str) for v in fields.values()):
            raise RequestError("设置的格式不对")
        with self.lock:
            try:
                self.settings.update(str(provider), fields["model"], fields["api_key"],
                                     clear_key=bool(payload.get("clear_key")))
            except ValueError as exc:
                raise RequestError(str(exc)) from exc
            except OSError as exc:
                raise RequestError(f"保存设置失败：{exc}", HTTPStatus.INTERNAL_SERVER_ERROR) from exc
            self.agent.brain = None  # rebuilt with the new choice on next use
        return self.get_settings()

    @staticmethod
    def _short(path: Path) -> str:
        try:
            return str(Path("~") / Path(path).relative_to(Path.home()))
        except ValueError:
            return str(path)

    def info(self) -> dict:
        name, key = PROVIDERS[self.provider]
        return {
            "version": __version__,
            "home": self._short(Path(self.agent.home)),
            "llm": {"provider": self.provider, "name": name, "key": key, "model": self.model,
                    "ready": bool(self.api_key())},
            "equations": [
                {"kind": eq.kind, "form": eq.form, "time_order": eq.time_order, "defaults": eq.defaults,
                 "description": eq.description, "origin": eq.origin}
                for eq in self.agent.equations
            ],
            "methods": [
                {"name": s.name, "kind": s.kind, "order": s.order, "dims": list(s.dims),
                 "boundaries": list(s.boundaries), "origin": s.origin, "description": s.description}
                for s in self.agent.registry
            ],
            "skill_errors": list(self.agent.skill_errors),
            "examples": [
                {"name": lesson.name, "title": lesson.title, "level": lesson.level, "tol": lesson.tol,
                 "problem": lesson.problem.to_dict()}
                for lesson in basic_curriculum() + pde_stages() + frontier_lessons() + ode_curriculum()
            ],
        }

    def solve(self, payload: dict) -> dict:
        problem = problem_from_form(payload)
        tol = self._tol(payload)
        learn = bool(payload.get("learn"))
        try:
            self.agent.equations.complete(problem)  # a misspelled coefficient is the form's fault, not the solver's
        except ValueError as exc:
            raise RequestError(f"题目有误：{exc}") from exc
        if learn:
            with self.lock:
                self._brain_or_error()
        job = self._start_solve(problem, tol, learn, payload)
        return self._answer(job, payload)

    # jobs ------------------------------------------------------------------------
    def _start_solve(self, problem, tol: float, learn: bool, payload: dict, meta: dict | None = None) -> Job:
        timeout = self._timeout(payload)
        try:
            if not self.isolate:
                return self.jobs.start_inline("solve", lambda progress: self._solve_here(problem, tol, learn, progress),
                                              timeout, meta)
            agent = self.agent
            spec = {"home": str(agent.home), "problem": problem.to_dict(), "tol": tol, "learn": learn,
                    "agent": {"explore": agent.explore, "remember": agent.memory.update,
                              "time_budget": agent.time_budget, "max_runs_per_method": agent.max_runs_per_method,
                              "validation_timeout": agent.validation_timeout}}
            if learn:
                # the job's own process makes the brain; the key goes through the pipe, never an environment
                spec["brain"] = {"provider": self.provider, "model": self.model, "api_key": self.api_key(),
                                 "log_path": str(Path(agent.home) / "deepseek_requests.jsonl")}
            return self.jobs.start_process("solve", spec, timeout, meta)
        except Busy as exc:
            raise RequestError("正在求解另一道题：等它完成，或者先点“取消”", HTTPStatus.CONFLICT) from exc

    # from data to a report (v4.0.0) -------------------------------------------------
    def study(self, payload: dict) -> dict:
        """A description and a CSV text; the job's result is ``{"questions": [...]}`` or ``{"report": html, ...}``."""
        description, table = str(payload.get("description") or "").strip(), str(payload.get("csv") or "")
        if not description:
            raise RequestError("请先用一两句话描述这是什么系统")
        if not table.strip():
            raise RequestError("请选一个 CSV 文件，或者把读数粘贴进来")
        answers = payload.get("answers") or []
        if not isinstance(answers, list) or len(answers) > 30 or not all(
                isinstance(a, dict) and isinstance(a.get("question"), str) and isinstance(a.get("answer"), str) for a in answers):
            raise RequestError("回答的格式不对")
        pairs = [(a["question"], a["answer"].strip() or "不知道") for a in answers]
        try:
            limit = float(payload.get("seconds") or 1800)
        except (TypeError, ValueError) as exc:
            raise RequestError("时间上限必须是数字") from exc
        if not 10 <= limit <= 6 * 3600:
            raise RequestError("时间上限要在 10 秒到 6 小时之间")
        brain = self._brain_or_error()
        try:
            job = self.jobs.start_inline("study", lambda progress: self._study(brain, description, table, pairs, limit,
                                                                               progress), limit + 120)
        except Busy as exc:
            raise RequestError("正在运行另一个任务：等它完成，或者先点“取消”", HTTPStatus.CONFLICT) from exc
        return {"job": job.to_dict()}

    def _study(self, brain, description: str, table: str, answers: list, limit: float, progress) -> dict:
        from .report import field_npz, headline, render
        from .study import run_study

        if not self._da_lock.acquire(blocking=False):
            raise RequestError("正在同化另一道题：等它完成再试", HTTPStatus.CONFLICT)
        before = self.agent.progress, self.agent.brain
        self.agent.progress, self.agent.brain = progress, brain
        try:
            plan = self.agent.study(description, table, answers)
            if not plan.ready:
                return {"plan": plan.to_dict(), "questions": [q.to_dict() for q in plan.questions],
                        "unsupported": plan.unsupported}
            report = run_study(plan, self.agent, limit)
            return {"plan": plan.to_dict(), "questions": [], "unsupported": "", "state": report.state,
                    "headline": headline(report, plan)[0], "report": render(plan, report, answers),
                    "field": base64.b64encode(field_npz(report)).decode()}
        except LLMError as exc:
            raise RequestError(self._llm_message(exc), HTTPStatus.BAD_GATEWAY) from exc
        except (ValueError, FloatingPointError) as exc:
            raise RequestError(f"没有算成：{exc}") from exc
        finally:
            self.agent.progress, self.agent.brain = before
            self._da_lock.release()

    # sparse-data assimilation ------------------------------------------------------
    def assimilate(self, payload: dict) -> dict:
        """The 稀疏同化 tab: a built-in exam (hidden truth) or the user's problem + CSV, handed to the agent.

        Demo: ``added`` lists sensor positions read afterwards from the hidden truth (the "simulate" button).
        The truth only scores the answer after the verdict, and is drawn for comparison."""
        if payload.get("async"):
            return self.assimilate_job(payload)
        return self._assimilate_sync(payload)

    def assimilate_job(self, payload: dict) -> dict:
        """Start an assimilation as an async job with live progress and cancel."""
        timeout = self._timeout(payload) if payload.get("timeout") is not None else max(self.job_timeout * 5, 600.0)
        try:
            job = self.jobs.start_inline("assimilate", lambda progress: self._assimilate_sync(payload, progress), timeout)
        except Busy as exc:
            raise RequestError("正在运行另一个任务：等它完成，或者先点“取消”", HTTPStatus.CONFLICT) from exc
        return {"job": job.to_dict()}

    def _assimilate_sync(self, payload: dict, progress=None) -> dict:
        from . import observation
        from .da_eval import with_sensor

        tol = self._da_tol(payload)
        try:
            budget = int(payload.get("budget", 3))
        except (TypeError, ValueError) as exc:
            raise RequestError("预算必须是整数") from exc
        if not 1 <= budget <= 6:
            raise RequestError("预算是 1 到 6 轮")
        if not self._da_lock.acquire(blocking=False):
            raise RequestError("正在同化另一道题：等它完成再试", HTTPStatus.CONFLICT)
        prev_progress = self.agent.progress
        if progress is not None:
            self.agent.progress = progress
        try:
            case, lf_coefficients, options = None, None, {}
            is_demo = payload.get("source", "demo") == "demo"
            if is_demo:
                demo = payload.get("demo") or {}
                added = payload.get("added") or []
                if not isinstance(added, list):
                    raise RequestError("补测位置要是列表")
                if len(added) > 8:  # before any reading is drawn (v3.1.1: checked only after all of them)
                    raise RequestError("演示最多补测 8 次")
                try:
                    if progress is not None and demo.get("equation") in ("rayleigh_benard", "kolmogorov"):
                        progress({"stage": "setup", "text": "正在准备算例与真值数据（首次生成合成文件约一两分钟）……"})
                    case = _da_demo(demo)
                    if case.problem.kind == "rayleigh_benard":
                        if demo.get("closure") in ("cap", "smagorinsky"):
                            options["closure"] = demo["closure"]
                        if demo.get("sensing") in ("hole", "variance", "gain"):
                            options["sensing"] = demo["sensing"]
                    for k, x in enumerate(added):
                        if case.problem.kind == "rayleigh_benard":  # v3.5.0: read the advised point from the truth
                            px, py = (float(v) for v in x)
                            (x0, x1), (y0, y1) = case.problem.domain
                            if not (x0 <= px < x1 and y0 < py < y1):
                                raise ValueError(f"补测位置要在 [{x0:g}, {x1:g}) × ({y0:g}, {y1:g}) 内")
                            case.obs = case.with_sensor(case.obs, (px, py), seed=k)
                            continue
                        if case.problem.kind == "kolmogorov":
                            from .da_eval import with_sensor_2d

                            px, py = (float(v) for v in x)
                            (x0, x1), (y0, y1) = case.problem.domain
                            if not (x0 <= px < x1 and y0 <= py < y1):
                                raise ValueError(f"补测位置要在 [{x0:g}, {x1:g}) × [{y0:g}, {y1:g}) 内")
                            case.obs = with_sensor_2d(case, case.obs, px, py, added=k)
                            continue
                        if case.problem.kind in PLANE_DEMOS:
                            px, py = (float(v) for v in x)
                            (x0, x1), (y0, y1) = case.problem.domain
                            if not (x0 <= px < x1 and y0 <= py < y1):
                                raise ValueError(f"补测位置要在 [{x0:g}, {x1:g}) × [{y0:g}, {y1:g}) 内")
                            case.obs = case.with_sensor(case.obs, (px, py), seed=k)
                            continue
                        x = float(x)
                        x0, x1 = case.problem.domain[0]
                        if not x0 < x < x1:
                            raise ValueError(f"补测位置要在 ({x0:g}, {x1:g}) 内")
                        case.obs = with_sensor(case, case.obs, x, added=k)
                except (ImportError, TypeError, ValueError) as exc:
                    raise RequestError(f"算例参数不对：{exc}") from exc
                problem, obs, lf_coefficients = case.problem, case.obs, case.lf_coefficients
            else:
                try:
                    spec = payload.get("problem")
                    spec = json.loads(spec) if isinstance(spec, str) else spec
                    if not isinstance(spec, dict):
                        raise ValueError("题目要是 JSON 对象")
                    inner = spec.get("problem", spec)
                    problem = PDEProblem.from_dict(inner)
                    lf_coefficients = (spec.get("lf") or {}).get("coefficients") if "problem" in spec else None
                    options = dict(spec.get("options") or {}) if "problem" in spec else {}
                    text = str(payload.get("csv") or "")
                    if len(text) > 400_000:
                        raise ValueError("读数太多（CSV 最多 400 KB）")
                    obs = observation.from_csv_text(text)  # text, never a file name (v3.1.1)
                except (TypeError, ValueError, KeyError, json.JSONDecodeError) as exc:
                    raise RequestError(f"读不了题目或读数：{exc}") from exc
            want_inversion = (is_demo and (payload.get("demo") or {}).get("equation") == "inversion") or bool(payload.get("inversion"))
            if want_inversion:
                from .inversion import invert_alpha

                try:
                    if progress is not None:
                        progress({"stage": "inversion", "text": "正在扫描 α 剖面似然曲线……"})
                    return inversion_json(invert_alpha(problem, obs), obs, case, problem)
                except (ValueError, FloatingPointError) as exc:
                    raise RequestError(f"反演失败：{exc}") from exc
            if is_demo:
                told = (payload.get("demo") or {}).get("told")
                unknown = list(problem.coefficients) if told == "unknown" and problem.kind in GENERIC_DEMOS else []
                rivals: list[str] = []
            else:
                unknown = _words(payload.get("unknown"), r"[\s,，、;；]+", "未知系数", 3)
                rivals = _words(payload.get("candidates"), r"[\r\n]+", "候选方程", 6)
            comparison = None
            purse = self._da_purse(payload, is_demo)
            try:
                if rivals and problem.dim != 1:
                    raise ValueError("候选方程比较目前只支持一维方程")
                if rivals:
                    from .equation_check import compare_equations

                    self.agent._emit("equation", f"用同一组读数比较 {len(rivals)} 个候选方程……")
                    comparison = compare_equations(self.agent.equations.complete(problem), obs, rivals).to_dict()
                if purse is not None:
                    from .da_budget import assimilate_on_budget, demo_measure

                    def run(readings, given):
                        if is_demo and problem.kind in SKILL_DEMOS:
                            return self._assimilate_exam_skill(replace(case, obs=readings), tol, given, unknown)
                        return self.agent.assimilate(problem, readings, tol, budget, lf_coefficients, given,
                                                     learn=bool(payload.get("learn")) and not is_demo, unknown=unknown or None)

                    done = assimilate_on_budget(problem, obs, tol, purse,
                                                demo_measure(case, len(payload.get("added") or []))
                                                if purse.sensors else None,
                                                lf_coefficients, options, memory=self.agent.da_memory,
                                                emit=self.agent._emit, runner=run)
                    report, obs = done.as_report(problem, tol), done.obs
                elif is_demo and problem.kind in SKILL_DEMOS:
                    report = self._assimilate_exam_skill(case, tol, options, unknown)
                else:
                    report = self.agent.assimilate(problem, obs, tol, budget, lf_coefficients, options,
                                                   learn=bool(payload.get("learn")) and not is_demo,
                                                   unknown=unknown or None)
            except (ValueError, FloatingPointError) as exc:
                raise RequestError(f"同化失败：{exc}") from exc
            if problem.kind == "rayleigh_benard":
                return da_report_json_convection(report, obs, case)
            if problem.kind == "kolmogorov":
                return da_report_json_2d(report, obs, case)
            if problem.dim == 2:
                return da_report_json_plane(report, obs, case)
            out = da_report_json(report, obs, case)
            if comparison is not None:
                out["comparison"] = comparison
            return out
        finally:
            self.agent.progress = prev_progress
            self._da_lock.release()

    def _assimilate_exam_skill(self, case, tol: float | None, options: dict, unknown=()):
        """A demo of an equation the agent has no built-in solver for: the solver is one of the exam's learned skills,
        examined and run like the user's own but kept out of the user's skill library."""
        from .da_agent import assimilate_with_agent
        from .generic_exam import shared_registry

        self.agent._emit("setup", "正在让这个方程的技能考试（第一次约 5 秒）……")
        registry, equations = shared_registry()
        return assimilate_with_agent(case.problem, case.obs, tol, lf_coefficients=case.lf_coefficients, options=options,
                                     memory=self.agent.da_memory, emit=self.agent._emit, registry=registry,
                                     time_order=case.time_order, equations=equations, unknown=unknown or None)

    @staticmethod
    def _da_purse(payload: dict, is_demo: bool):
        """v4.0.0: the budget of seconds and sensors the page asks for, or None (the fixed rounds of before)."""
        from .da_budget import Budget

        try:
            seconds = float(payload["seconds"]) if payload.get("seconds") not in (None, "", 0) else None
            sensors = int(payload.get("sensor_budget") or 0)
        except (TypeError, ValueError) as exc:
            raise RequestError("计算时间和补测个数必须是数字") from exc
        if seconds is None and not sensors:
            return None
        if seconds is not None and not 1 <= seconds <= 3600:
            raise RequestError("计算时间在 1 到 3600 秒之间")
        if not 0 <= sensors <= 8:
            raise RequestError("自动补测 0 到 8 个")
        if sensors and not is_demo:
            raise RequestError("自己的数据读不到新传感器：agent 只能建议位置，不能自动补测")
        return Budget(seconds, sensors)

    @staticmethod
    def _da_tol(payload: dict) -> float | None:
        if payload.get("tol") in (None, ""):
            return None  # the default of the problem's kind (0.1; 0.5 for 2-D)
        try:
            tol = float(payload.get("tol"))
        except (TypeError, ValueError) as exc:
            raise RequestError("精度要求必须是数字") from exc
        if not 0.001 <= tol <= 1.0:
            raise RequestError("精度要求（全时空相对 L2）在 0.001 到 1 之间")
        return tol

    # self-directed exploration ----------------------------------------------------
    def explore_info(self) -> dict:
        from .explore import summary

        with self.lock:
            return summary(self.agent, can_learn=bool(self.api_key()))

    def explore(self, payload: dict) -> dict:
        """Start an exploration session as a job: the agent picks harder problems itself, solves and remembers."""
        try:
            steps = int(payload.get("steps", 3))
        except (TypeError, ValueError) as exc:
            raise RequestError("题数必须是整数") from exc
        if not 1 <= steps <= 20:
            raise RequestError("一次探索做 1 到 20 道题")
        learn = bool(payload.get("learn"))
        if learn:
            with self.lock:
                self._brain_or_error()
        options = {"steps": steps, "learn": learn}
        timeout = self._timeout(payload) if payload.get("timeout") is not None else self.job_timeout * steps
        agent = self.agent
        try:
            if not self.isolate:
                def run(progress):
                    agent.progress = progress
                    try:
                        from .explore import explore_job
                        return explore_job(agent, options)
                    finally:
                        agent.progress = None
                job = self.jobs.start_inline("explore", run, timeout, {"explore": True})
            else:
                spec = {"action": "explore", "home": str(agent.home), "explore": options,
                        "agent": {"explore": agent.explore, "remember": agent.memory.update,
                                  "time_budget": agent.time_budget, "max_runs_per_method": agent.max_runs_per_method,
                                  "validation_timeout": agent.validation_timeout}}
                if learn:
                    spec["brain"] = {"provider": self.provider, "model": self.model, "api_key": self.api_key(),
                                     "log_path": str(Path(agent.home) / "deepseek_requests.jsonl")}
                job = self.jobs.start_process("explore", spec, timeout, {"explore": True})
        except Busy as exc:
            raise RequestError("正在求解另一道题：等它完成，或者先点“取消”", HTTPStatus.CONFLICT) from exc
        if payload.get("async", True):
            return {"job": job.to_dict()}
        job.done_event.wait()
        if job.state != "done":
            raise RequestError(job.error or "探索失败", HTTPStatus.INTERNAL_SERVER_ERROR)
        return job.result

    def _solve_here(self, problem, tol: float, learn: bool, progress) -> dict:
        self.agent.progress = progress
        try:
            report = self.agent.solve(problem, tol, learn=learn)
        finally:
            self.agent.progress = None
        return {"report": report_json(report), "learned": [o.solver for o in report.learned if o.success]}

    def _skills_stamp(self) -> tuple:
        """Names, sizes and times of the installed skill files: changes when a process installs one."""
        root = Path(self.agent.skills.root)
        if not root.exists():
            return ()
        return tuple(sorted((p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in root.iterdir() if p.is_file()))

    def _after_job(self, job: Job) -> None:
        """Pick up what the job's process wrote: its experience, and a skill it learned."""
        agent = self.agent
        if self.isolate:
            with self.lock:
                memory = agent.memory
                agent.memory = ExperienceStore(memory.path, memory.shared_path, update=memory.update)
                # a job cancelled or timed out after installing a skill has no result to say so: look at the files
                # (v3.1.1)
                stamp = self._skills_stamp()
                changed = stamp != self._skills_seen
                self._skills_seen = stamp
                if (job.result and job.result.get("learned")) or changed:
                    registry, equations = builtin_registry(), builtin_equations()
                    agent.skill_errors = agent.skills.load_into(registry, equations,
                                                                timeout=agent.validation_timeout)
                    agent.registry, agent.equations = registry, equations
        if job.result and job.meta.get("chat_problem"):
            job.result["chat_text"] = chat_solve_text(job.meta["chat_problem"], job.result["report"])
        if job.state == "done":
            self.sync_in_background()

    def _answer(self, job: Job, payload: dict) -> dict:
        """The job itself for the page (``async``), else wait for it and answer like before (the report)."""
        if payload.get("async"):
            return {"job": job.to_dict()}
        job.done_event.wait()
        if job.state == "done":
            return job.result["report"]
        exc = job.meta.get("exception")
        if isinstance(exc, RequestError):
            raise exc
        if isinstance(exc, LLMError):
            raise RequestError(self._llm_message(exc), HTTPStatus.BAD_GATEWAY)
        if exc is not None:  # an in-process job: its own exception, as a direct call would raise it
            raise exc
        status = {"timeout": HTTPStatus.GATEWAY_TIMEOUT, "cancelled": HTTPStatus.CONFLICT}.get(
            job.state, HTTPStatus.INTERNAL_SERVER_ERROR)
        raise RequestError(job.error or "求解失败", status)

    def job(self, job_id: str) -> dict:
        job = self.jobs.get(job_id)
        if job is None:
            raise RequestError("没有这个求解任务（可能已经过期）", HTTPStatus.NOT_FOUND)
        return job.to_dict()

    def current_job(self) -> dict:
        job = self.jobs.current()
        return {"job": job.to_dict() if job else None}

    def cancel_job(self, job_id: str) -> dict:
        job = self.jobs.cancel(job_id)
        if job is None:
            raise RequestError("没有这个求解任务（可能已经过期）", HTTPStatus.NOT_FOUND)
        job.done_event.wait(10)
        return job.to_dict()

    def _timeout(self, payload: dict) -> float:
        value = payload.get("timeout")
        if value is None:
            return self.job_timeout
        try:
            value = float(value)
        except (TypeError, ValueError) as exc:
            raise RequestError("时间上限必须是数字（秒）") from exc
        if not (math.isfinite(value) and 1 <= value <= 86400):
            raise RequestError("时间上限必须在 1 到 86400 秒之间")
        return value

    def preview(self, payload: dict) -> dict:
        return preview_json(problem_from_form(payload))

    def chat(self, payload: dict) -> dict:
        """Answer a math question; the page keeps the conversation and sends it each time."""
        history = payload.get("messages")
        if not isinstance(history, list) or not history:
            raise RequestError("请先输入问题")
        messages = []
        for item in history[-CHAT_TURNS:]:
            if not isinstance(item, dict) or item.get("role") not in ("user", "assistant") \
                    or not isinstance(item.get("content"), str) or not item["content"].strip():
                raise RequestError("对话的格式不对")
            if len(item["content"]) > CHAT_CHARS:
                raise RequestError(f"一条消息最多 {CHAT_CHARS} 个字")
            messages.append({"role": item["role"], "content": item["content"].strip()})
        while messages and messages[0]["role"] != "user":
            messages.pop(0)  # the model's turn can't come first
        if not messages or messages[-1]["role"] != "user":
            raise RequestError("最后一条应该是你的问题")
        while sum(len(m["content"]) for m in messages) > CHAT_TOTAL and len(messages) > 1:
            messages = messages[2:] if len(messages) > 2 else messages[1:]
        while messages[0]["role"] != "user":
            messages.pop(0)
        with self.lock:
            brain = self._brain_or_error()
        try:
            text = brain.answer(CHAT_SYSTEM, messages)
        except LLMError as exc:
            raise RequestError(self._llm_message(exc), HTTPStatus.BAD_GATEWAY) from exc
        name, _ = PROVIDERS[self.provider]
        model = f"{name} · {self.model}"
        request = solve_request(text)
        if request is None:
            return {"answer": text, "model": model}
        text, tol = request
        tol = tol if tol is not None else self._tol(payload)
        try:
            parsed = brain.parse_problem(text, self.agent.equations)
        except LLMError as exc:
            return {"answer": f"**交给求解器的题目**：{text}\n\n没能把它变成求解器能用的题目：{exc}。"
                              "可以把条件说得更完整一点再试。", "model": model, "solve": None}
        job = self._start_solve(parsed.problem, tol, True, payload, meta={"chat_problem": text})
        if payload.get("async"):
            return {"answer": f"**交给求解器的题目**：{text}\n\n求解中…", "model": model, "job": job.to_dict()}
        report = self._answer(job, {})
        return {"answer": job.result["chat_text"], "model": model, "solve": report}

    def ask(self, payload: dict) -> dict:
        text = str(payload.get("text") or "").strip()
        if not text:
            raise RequestError("请先描述题目")
        tol = self._tol(payload)
        with self.lock:
            brain = self._brain_or_error()
        try:
            parsed = brain.parse_problem(text, self.agent.equations)  # a model call: no solver runs here
        except LLMError as exc:
            raise RequestError(self._llm_message(exc), HTTPStatus.BAD_GATEWAY) from exc
        job = self._start_solve(parsed.problem, tol, True, payload)
        return self._answer(job, payload)

    def stats(self) -> dict:
        with self.lock:
            return {"rows": [{**r, "mean_work": _num(r["mean_work"])} for r in self.agent.memory.summary()],
                    "episodes": len(self.agent.memory.episodes), "shared": len(self.agent.memory.shared)}

    # shared experience ---------------------------------------------------------
    def get_cloud(self) -> dict:
        cloud = self.settings.cloud
        url = cloud.get("url")
        state = SyncState(self.agent.home).for_hub(url) if url else {}
        return {
            "configured": bool(url),
            "url": url or "",
            "enabled": bool(cloud.get("enabled")),
            "token": key_hint(cloud["token"]) if cloud.get("token") else None,
            "last_sync": state.get("last_sync"),
            "error": self.cloud_error,
            "running": self._sync_lock.locked(),
            "local": len(self.agent.memory.episodes),
            "shared": len(self.agent.memory.shared),
            "hub": self.hub_stats,
        }

    def save_cloud(self, payload: dict) -> dict:
        url, token = payload.get("url", ""), payload.get("token", "")
        if not isinstance(url, str) or not isinstance(token, str):
            raise RequestError("经验中心的设置格式不对")
        try:
            with self.lock:  # the same file as save_settings writes (v3.1.1: no lock here)
                self.settings.update_cloud(url, token, enabled=bool(payload.get("enabled", True)),
                                           clear=bool(payload.get("clear")))
        except ValueError as exc:
            raise RequestError(str(exc)) from exc
        except OSError as exc:
            raise RequestError(f"保存设置失败：{exc}", HTTPStatus.INTERNAL_SERVER_ERROR) from exc
        self.cloud_error, self.hub_stats = None, None
        if self.settings.cloud.get("enabled"):
            return self.sync_cloud({})
        return self.get_cloud()

    def sync_cloud(self, payload: dict | None = None) -> dict:
        """Sync now and report the result (the page's “立即同步”)."""
        if not self.settings.cloud.get("url"):
            raise RequestError("还没有设置经验中心")
        if not self._run_sync(wait=True):
            raise RequestError("正在同步，请稍等", HTTPStatus.CONFLICT)
        if self.cloud_error:
            raise RequestError(self.cloud_error, HTTPStatus.BAD_GATEWAY)
        return self.get_cloud()

    def sync_in_background(self) -> None:
        if self.settings.cloud.get("enabled"):
            threading.Thread(target=self._run_sync, daemon=True).start()

    def _run_sync(self, wait: bool = False) -> bool:
        """One sync at a time; returns False when another one is already running."""
        if not (self._sync_lock.acquire(timeout=90) if wait else self._sync_lock.acquire(blocking=False)):
            return False
        try:
            with self.lock:  # the settings as they are once this sync runs, read under the lock that writes them
                cloud = dict(self.settings.cloud)
            client = HubClient(cloud["url"], cloud["token"])
            # the agent's memory at each use: a job finishing meanwhile replaces the store (_after_job), and
            # episodes downloaded into the old one would be lost (v3.1.1)
            sync(_LiveMemory(self), self.agent.home, client, lock=self.lock)
            try:
                self.hub_stats = {k: v for k, v in client.stats().items() if k in ("episodes", "members", "contributors")}
            except CloudError:
                pass
            self.cloud_error = None
        except (CloudError, ValueError, KeyError) as exc:
            self.cloud_error = str(exc)
        finally:
            self._sync_lock.release()
        return True

    def _brain_or_error(self):
        name, key = PROVIDERS[self.provider]
        if self.agent.brain is None and self._make_brain is None and not self.api_key():
            raise RequestError(f"还没有 {name} 的 API key：点右上角的“设置”填一下（或者设置环境变量 {key}）",
                               HTTPStatus.BAD_GATEWAY)
        try:
            return self.brain()
        except LLMError as exc:
            raise RequestError(self._llm_message(exc), HTTPStatus.BAD_GATEWAY) from exc
        except ModuleNotFoundError as exc:
            extra = "deepseek" if exc.name == "openai" else "llm"
            raise RequestError(f'需要先安装 SDK：pip install -e ".[{extra}]"', HTTPStatus.BAD_GATEWAY) from exc

    def _llm_message(self, exc: Exception) -> str:
        name, _ = PROVIDERS[self.provider]
        return f"调用 {name} 失败：{exc}"

    @staticmethod
    def _tol(payload: dict) -> float:
        try:
            tol = float(payload.get("tol", 1e-3))
        except (TypeError, ValueError) as exc:
            raise RequestError("精度要求必须是数字") from exc
        if not (math.isfinite(tol) and 0 < tol < 1):
            raise RequestError("精度要求必须在 0 和 1 之间")
        return tol


class _LiveMemory:
    """Stands for ``state.agent.memory`` as it is at each access."""

    def __init__(self, state):
        self._state = state

    def __getattr__(self, name):
        return getattr(self._state.agent.memory, name)


def _finite_json(value):
    """A copy with every float that is not finite (NaN, inf) replaced by None."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _finite_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite_json(v) for v in value]
    return value


_JOB = re.compile(r"/api/jobs/([0-9a-f]{12})")
_CANCEL = re.compile(r"/api/jobs/([0-9a-f]{12})/cancel")


def make_handler(state: AppState):
    page = PAGE.read_bytes()

    class Handler(BaseHTTPRequestHandler):
        server_version = f"pde-agent/{__version__}"

        def log_message(self, format, *args):  # keep the terminal quiet
            pass

        def _send(self, status: HTTPStatus, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: HTTPStatus, data: dict) -> None:
            # NaN and inf are not JSON: the page's res.json() would fail on them (v3.1.1). They go out as null
            body = json.dumps(_finite_json(data), ensure_ascii=False, allow_nan=False)
            self._send(status, body.encode("utf-8"), "application/json; charset=utf-8")

        def _local_host(self) -> bool:
            """Only requests addressed to this computer: a web page that points its own
            domain at 127.0.0.1 (DNS rebinding) must not reach the key or the models."""
            port = self.server.server_address[1]
            if self.headers.get("Host", "") in (f"127.0.0.1:{port}", f"localhost:{port}"):
                return True
            self._json(HTTPStatus.FORBIDDEN, {"error": "只接受本机地址的请求"})
            return False

        def do_GET(self):
            if not self._local_host():
                return
            if self.path in ("/", "/index.html"):
                self._send(HTTPStatus.OK, page, "text/html; charset=utf-8")
            elif self.path == "/api/info":
                self._json(HTTPStatus.OK, state.info())
            elif self.path == "/api/stats":
                self._json(HTTPStatus.OK, state.stats())
            elif self.path == "/api/settings":
                self._json(HTTPStatus.OK, state.get_settings())
            elif self.path == "/api/cloud":
                self._json(HTTPStatus.OK, state.get_cloud())
            elif self.path == "/api/explore":
                self._json(HTTPStatus.OK, state.explore_info())
            elif self.path == "/api/jobs/current":
                self._json(HTTPStatus.OK, state.current_job())
            elif _JOB.fullmatch(self.path):
                try:
                    self._json(HTTPStatus.OK, state.job(_JOB.fullmatch(self.path).group(1)))
                except RequestError as exc:
                    self._json(exc.status, {"error": str(exc)})
            else:
                self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def do_POST(self):
            if not self._local_host():
                return
            routes = {"/api/solve": state.solve, "/api/ask": state.ask, "/api/settings": state.save_settings,
                      "/api/preview": state.preview, "/api/chat": state.chat,
                      "/api/cloud": state.save_cloud, "/api/cloud/sync": state.sync_cloud,
                      "/api/explore": state.explore, "/api/assimilate": state.assimilate,
                      "/api/assimilate/start": state.assimilate_job, "/api/study": state.study}
            route = routes.get(self.path)
            cancel = _CANCEL.fullmatch(self.path)
            if cancel:
                route = lambda payload, job_id=cancel.group(1): state.cancel_job(job_id)  # noqa: E731
            if route is None:
                self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
                return
            # a page on another site cannot send JSON here without this header
            if not self.headers.get("Content-Type", "").startswith("application/json"):
                self._json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "需要 JSON 请求"})
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = -1
            if not 0 <= length <= MAX_BODY:  # refused before reading, so a huge body cannot fill memory
                self.close_connection = True
                self._json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": f"请求体必须在 0 到 {MAX_BODY} 字节之间"})
                return
            try:
                payload = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(payload, dict):
                    raise RequestError("请求必须是 JSON 对象")
                self._json(HTTPStatus.OK, route(payload))
            except RequestError as exc:
                self._json(exc.status, {"error": str(exc)})
            except json.JSONDecodeError:
                self._json(HTTPStatus.BAD_REQUEST, {"error": "请求不是合法的 JSON"})
            except Exception as exc:  # report, keep serving
                self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"{type(exc).__name__}: {exc}"})

    return Handler


def make_server(state: AppState, port: int = 8765) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(("127.0.0.1", port), make_handler(state))


def serve(state: AppState, port: int = 8765, open_browser: bool = True) -> None:
    server = make_server(state, port)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"pde-agent {__version__} 网页版已启动：{url}（按 Ctrl+C 退出）")
    state.sync_in_background()  # pick up what others learned since last time
    if open_browser:
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已退出")
    finally:
        server.server_close()
