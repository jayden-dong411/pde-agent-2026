"""The acceptance of v4.0.0: a flow between two walls, from one sentence and a CSV file to a verdict.

The agent is handed exactly two strings, the description and the readings. The full fields are opened by ``_score``
afterwards, and the verdict's thresholds are those of v3.2.0's convection route, not touched for this exam.

- ``rb``: Rayleigh-Benard convection, read as equation text and never recognised as the built-in problem. The dedicated
  algorithm of v3.2.0 to v3.9.0 gets the same readings, and the velocity errors are compared (Ra 1e6). With ``folder`` the
  runs are The Well's (a numerical simulation, not a measurement), on time windows no earlier exam has used; without it
  they come from the package's own solver on a finer grid.
- ``heated`` and ``two_scalars``: a fluid heated from inside, and one carrying heat and salt of which only the temperature
  is read. The agent has no route of its own for them, and they were not looked at while the method was made.

``brain`` fills in the form from the description. Without one (no key, as in CI) the form an attentive reader would write
is used, so that only what follows is examined; the reading itself is ``study_fixtures.run_study_eval``.
"""

from __future__ import annotations

import copy
import math
import os
import time
from pathlib import Path
from typing import Callable

import numpy as np

from .study import FormError, Table, build, plan_study, run_study
from .study_fixtures import CONVECTION, FLOW, _form

RATIO = 1.2  # the median velocity error at Ra 1e6, against the dedicated algorithm's
EXAM_SEED = 20_264_000
SEEN = (20.0, 30.0)  # the window of v3.2.0's exam on The Well's files: not used again
WINDOWS = ((30.0, 40.0), (40.0, 49.75))
READ = [("x", "x", "1", ""), ("y", "y", "1", ""), ("t", "t", "1", "")]

HEATED = ("temp_t + u*temp_x + v*temp_y = kappa*(temp_xx + temp_yy) + Q; u_t + u*u_x + v*u_y = -p_x + nu*(u_xx + u_yy); "
          "v_t + u*v_x + v*v_y = -p_y + nu*(v_xx + v_yy) + temp; u_x + v_y = 0")
SCALARS = ("temp_t + u*temp_x + v*temp_y = kT*(temp_xx + temp_yy); salt_t + u*salt_x + v*salt_y = kS*(salt_xx + salt_yy); "
           "u_t + u*u_x + v*u_y = -p_x + nu*(u_xx + u_yy); v_t + u*v_x + v*v_y = -p_y + nu*(v_xx + v_yy) + temp - r*salt; u_x + v_y = 0")
FLOWS = {
    "heated": {"equation": HEATED, "fields": ("temp",), "read": "temp", "walls": {"temp": ("0", "0")}, "initial": "0;0;0;0",
               "coefficients": {"kappa": 1e-3, "nu": 1e-3, "Q": 0.05}, "size": 1.0,
               "text": "两块水平平板之间的流体被内部的热源均匀加热，无量纲：板间距 1，水平方向周期、长 4。温度 T 的浮力直接是 T（竖直动量方程右边加 T），"
                       "加热率 Q = 0.05，热扩散系数和运动黏度都是 0.001。上下板的温度都固定为 0，板上速度为零，从静止、温度处处为 0 开始。"
                       "只测了温度，误差的标准差是 0.01。数据来自数值模拟。"},
    "two_scalars": {"equation": SCALARS, "fields": ("temp", "salt"), "read": "temp", "walls": {"temp": ("1", "0"), "salt": ("1", "0")},
                    "initial": "1-y;1-y;0;0;0", "coefficients": {"kT": 1e-3, "kS": 5e-4, "nu": 1e-3, "r": 0.3}, "size": 1.0,
                    "text": "两块水平平板之间的盐水，温度 T 和盐度 S 都被流动带着走，也各自扩散。无量纲：板间距 1，水平方向周期、长 4。浮力是 T − 0.3 S，"
                            "热扩散系数 0.001，盐的扩散系数 0.0005，运动黏度 0.001。下板 T = 1、S = 1，上板 T = 0、S = 0，板上速度为零；从静止开始，"
                            "T 和 S 都从下到上线性减小到 0。只测了温度，误差的标准差是 0.01。数据来自数值模拟。"},
}


def rb_text(Ra: float, Pr: float, bottom: float, top: float, noise: float) -> str:
    return (f"上下两块水平平板之间的热对流（Rayleigh–Bénard），Rayleigh 数 {Ra:g}，Prandtl 数 {Pr:g}，无量纲：板间距 1，水平方向周期、长 4，"
            f"速度用自由落体速度。下板浮力固定为 {bottom:g}，上板固定为 {top:g}，板上速度为零；从静止开始，浮力从下到上线性变化，带一点看不见的扰动。"
            f"t 从开始那一刻算起。只测了浮力 b，误差的标准差是 {noise:g}。数据来自数值模拟，不是实测。")


def _csv(obs, name: str) -> str:
    rows = [f"{p[0]:.10g},{p[1]:.10g},{t:.10g},{v:.10g}" for p, t, v in zip(obs.coords, obs.times, obs.values)]
    return "\n".join([f"x,y,t,{name}", *rows])


def reference_form(case: dict, t_final: float) -> dict:
    """What an attentive reader of ``case["text"]`` writes in the form."""
    if case["flow"] == "rb":
        c, name = case["given"], "b"
        coefficients, equation, parts = [("Ra", c["Ra"], "1"), ("Pr", c["Pr"], "1")], CONVECTION, FLOW
        walls = [("b", f"value {c['bottom']:g}", f"value {c['top']:g}")]
        initial = f"{c['bottom']:g} + ({c['top'] - c['bottom']:g})*y; 0; 0; 0"
    else:
        f = FLOWS[case["flow"]]
        coefficients, equation, name = [(k, v, "1") for k, v in f["coefficients"].items()], f["equation"], f["read"]
        parts = [{"name": n, "meaning": "", "unit": "1"} for n in (*f["fields"], "u", "v", "p")]
        walls, initial = [(n, *(f"value {v}" for v in pair)) for n, pair in f["walls"].items()], f["initial"]
    return _form(title=case["name"], equation=equation, components=copy.deepcopy(parts), domain=[(0, 4), (0, 1)], t_final=t_final,
                 coefficients=coefficients, boundary="channel", walls=walls, initial=initial, noise=case["noise"], noise_unit="1",
                 data_origin="simulated", columns=[(c, r, u, name) for c, r, u, _ in READ] + [(name, "value", "1", name)])


# --- the cases ---------------------------------------------------------------------------------------------------------


def synthetic_specs(seed: int = EXAM_SEED, short: bool = False) -> list[dict]:
    """Without The Well: 4 + 2 cases at Ra 1e6, 2 + 1 at Ra 1e8, and two of each flow the agent has no route for."""
    rb = [{"flow": "rb", "Ra": Ra, "run": seed + k, "window": WINDOWS[0], "sensors": n, "layout": layout}
          for Ra, k, n, layout in ((1e6, 1, 128, "uniform"), (1e6, 2, 128, "uniform"), (1e6, 3, 128, "random"),
                                   (1e6, 4, 128, "uniform"), (1e6, 1, 64, "uniform"), (1e6, 2, 64, "uniform"),
                                   (1e8, 5, 128, "uniform"), (1e8, 6, 128, "uniform"), (1e8, 5, 64, "uniform"))]
    new = [{"flow": name, "run": seed + k, "window": WINDOWS[0], "sensors": n, "layout": "uniform"}
           for name in FLOWS for k, n in ((7, 128), (8, 64))]
    return [rb[4], new[0]] if short else rb + new


def well_specs(folder: str, trajectories: int = 5) -> list[dict]:
    """The Well's files at Ra 1e6 and 1e8 (test split preferred): every trajectory with 128 sensors on both new windows, and
    the first three with 64 sensors. The earlier exam used the same few trajectories, on ``SEEN`` only."""
    from .the_well import open_file

    root = Path(folder).expanduser()
    files = sorted(root.rglob("rayleigh_benard_*.hdf5"))
    files = [f for f in files if "test" in f.relative_to(root).parts] or files
    specs = []
    for f in files:
        info = open_file(f)
        for k in range(min(trajectories, info.trajectories)):
            for window, n in ((WINDOWS[0], 128), (WINDOWS[1], 128), *(((WINDOWS[0], 64),) if k < 3 else ())):
                if info.times[-1] >= window[1] - 1e-9:
                    specs.append({"flow": "rb", "Ra": float(info.Ra), "path": str(f), "trajectory": k, "window": window,
                                  "sensors": n, "layout": "uniform", "run": 0})
    if not specs:
        raise ValueError(f"{folder} 下面没有能用的 rayleigh_benard_*.hdf5（要算到 t = {WINDOWS[0][1]:g} 以后）")
    return specs


def _cache() -> Path:
    return Path(os.environ.get("PDE_AGENT_CACHE") or Path.home() / ".pde_agent" / "cache")


def _run_file(spec: dict) -> Path:
    """The hidden run of a synthetic case, computed the first time (a few minutes) and kept."""
    from uuid import uuid4

    path = _cache() / f"flow_exam_{spec['flow']}_{spec.get('Ra', 0):g}_{spec['run']}.{'hdf5' if spec['flow'] == 'rb' else 'npz'}"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"part.{os.getpid()}.{uuid4().hex[:8]}{path.suffix}")
        if spec["flow"] == "rb":
            from .the_well import write_synthetic

            write_synthetic(tmp, Ra=spec["Ra"], frames=161, nx=256, ny=129, seed=spec["run"])
        else:
            _simulate(spec, tmp)
        tmp.replace(path)
    return path


def _problem(flow: str, t_final: float):
    from .problem import PDEProblem

    f = FLOWS[flow]
    return PDEProblem(kind="flow", domain=[(0, 4), (0, 1)], t_final=t_final, boundary="channel", components=(*f["fields"], "u", "v", "p"),
                      equation=f["equation"], coefficients=f["coefficients"], initial=f["initial"], walls=f["walls"])


def _simulate(spec: dict, path: Path) -> None:
    from .flows import FlowModel

    lo, hi = spec["window"]
    model, rng = FlowModel(_problem(spec["flow"], hi), nx=256, ny=129), np.random.default_rng(spec["run"])
    fields, w = model.background()
    size = 0.02 * FLOWS[spec["flow"]]["size"]
    for name in fields:
        for k in range(1, 9):
            for m in range(1, 5):
                a, phase = rng.normal() / m, rng.uniform(0, 2 * math.pi)
                fields[name] = fields[name] + size * a / 4 * np.cos(math.pi * k * model.GX / 2 + phase) * np.sin(math.pi * m * model.GY)
    times = lo + 0.25 * np.arange(1, round((hi - lo) / 0.25) + 1)
    states = model.march(model.from_physical(fields, w), times)
    runs = [model.on_nodes(s) for s in states]
    names = (*FLOWS[spec["flow"]]["fields"], "u", "v")
    np.savez_compressed(path, x=model.x, y=model.y, times=times, **{n: np.stack([r[n] for r in runs]).astype(np.float32) for n in names})


def make_case(spec: dict) -> dict:
    """``text`` and ``csv`` for the agent; what is under ``hidden`` is for ``_score`` alone."""
    lo, hi = spec["window"]
    if spec["flow"] == "rb":
        from .da_exam import convection_case

        path = spec.get("path") or str(_run_file(spec))
        c = convection_case(path, spec.get("trajectory", 0), lo, hi, spec["sensors"], spec["layout"],
                            seed=spec["run"] % 1000 + spec.get("trajectory", 0))
        given, noise = dict(c.problem.coefficients), float(np.median(c.obs.sigma()))
        where = f"traj{spec['trajectory']}-t{lo:g}" if "path" in spec else f"run{spec['run'] % 1000}"
        return {**spec, "name": f"rb-{given['Ra']:.0e}-{where}-{spec['layout']}{spec['sensors']}", "given": given, "noise": noise,
                "text": rb_text(given["Ra"], given["Pr"], given["bottom"], given["top"], noise), "csv": _csv(c.obs, "b"), "hidden": c}
    from .convection_da import operator
    from .da_exam import layout_box
    from .observation import ObservationSet

    f, noise = FLOWS[spec["flow"]], 0.01 * FLOWS[spec["flow"]]["size"]
    with np.load(_run_file(spec)) as data:
        run = {k: data[k] for k in data.files}
    spots = layout_box(spec["layout"], spec["sensors"], spec["run"] % 1000)
    H, rng = operator(run["x"], run["y"], 4.0, spots), np.random.default_rng([spec["run"], spec["sensors"]])
    clean = np.concatenate([H @ frame.astype(float).ravel() for frame in run[f["read"]]])
    obs = ObservationSet(np.tile(spots, (run["times"].size, 1)), clean + rng.normal(0.0, noise, clean.size),
                         np.repeat(run["times"], len(spots)), noise, (f["read"],))
    return {**spec, "name": f"{spec['flow']}-run{spec['run'] % 1000}-{spec['layout']}{spec['sensors']}", "noise": noise, "text": f["text"],
            "csv": _csv(obs, f["read"]), "hidden": run}


def _score(case: dict, result) -> dict:
    """Relative errors on the judged frames (the last quarter), per group: "u+v" and every other field."""
    from .flow_da import score

    if case["flow"] == "rb":
        c = case["given"]
        return score(result, case["hidden"].truth_on(result), {"b": c["bottom"] + (c["top"] - c["bottom"]) * result.y})
    from scipy.interpolate import RegularGridInterpolator

    run, truth = case["hidden"], {}
    X, Y = np.meshgrid(result.x, result.y, indexing="ij")
    keep = [int(np.argmin(np.abs(run["times"] - t))) for t in result.times]
    for n in (*FLOWS[case["flow"]]["fields"], "u", "v"):
        around = np.concatenate([run[n][keep], run[n][keep][:, :1]], axis=1).astype(float)
        inside = RegularGridInterpolator((np.r_[run["x"], 4.0], run["y"]), np.moveaxis(around, 0, -1))
        truth[n] = np.moveaxis(inside((X, Y)), -1, 0)
    still = {n: 1.0 - result.y for n in FLOWS[case["flow"]]["fields"]} if case["flow"] == "two_scalars" else {}
    return score(result, truth, still)


# --- the exam ----------------------------------------------------------------------------------------------------------


def whole(text: str, csv: str, agent, brain=None, form: Callable | None = None, options: dict | None = None):
    """Description and CSV to (plan, report): all the agent gets. ``form(t_final)`` stands in for a missing ``brain``."""
    table = Table.read(csv)
    if brain is not None:
        plan = plan_study(brain, text, table)
    else:
        plan = build(form(max(float(v) for v in table.column("t"))), table, text)
    if not plan.ready:
        raise FormError("没有开始算：" + (plan.unsupported or "；".join(q.question for q in plan.questions)))
    if plan.problem.kind == "rayleigh_benard":
        raise RuntimeError("考的是通用算法，题目却交给了专用算法")
    return plan, run_study(plan, agent, options=options)


def flow_row(job: tuple) -> dict:
    """One case: the whole way, then the score, then the dedicated algorithm on the same readings (Rayleigh-Benard)."""
    import tempfile

    from .agent import PDEAgent

    spec, llm, options, compare, reports = job
    case = make_case(spec)
    out = {k: case.get(k) for k in ("name", "flow", "Ra", "sensors", "layout", "window", "trajectory", "run")}
    out.update(state="failed", error=None, velocity=None, others={}, predicted=None, seconds=None, dedicated=None)
    brain = None
    if llm is not None:
        from .llm import make_brain

        brain = make_brain(**llm)
    with tempfile.TemporaryDirectory() as home:
        agent, started = PDEAgent(home=home), time.perf_counter()
        try:
            plan, report = whole(case["text"], case["csv"], agent, brain, lambda t: reference_form(case, t), options)
        except Exception as exc:  # noqa: BLE001 - one lost case must not lose the exam
            out.update(error=f"{type(exc).__name__}: {exc}", seconds=time.perf_counter() - started)
        else:
            out["seconds"] = time.perf_counter() - started
            info = report.result.info
            errors = _score(case, report.result)
            out.update(state=report.state, tol=report.tol, velocity=errors.pop("u+v"), others=errors, predicted=info["verdict"]["predicted"],
                       each=info.get("each"), grid=[info["nx"], info["ny"]], thicker=info["thicker"], reasons=report.reasons,
                       equation=plan.form["equation"])
            out["false"] = report.state == "verified" and max(out["velocity"], *errors.values()) > report.tol
            if reports:
                from .report import save

                save(Path(reports) / case["name"], plan, report)
        if compare and case["flow"] == "rb" and case["Ra"] <= 1.01e6:
            started, c = time.perf_counter(), case["hidden"]
            try:
                other = agent.assimilate(c.problem, c.obs)
                out["dedicated"] = {"velocity": c.score(other.result)["velocity_judged"], "state": other.state,
                                    "seconds": time.perf_counter() - started}
            except (ValueError, RuntimeError, FloatingPointError) as exc:
                out["dedicated"] = {"velocity": None, "state": "failed", "error": str(exc), "seconds": time.perf_counter() - started}
    return out


def run_flow_exam(folder: str | None = None, llm: dict | None = None, seed: int = EXAM_SEED, workers: int | None = None,
                  progress: Callable | None = None, short: bool = False, options: dict | None = None, reports: str | None = None) -> dict:
    """``llm``: keyword arguments of ``llm.make_brain`` (``None``: the reference forms)."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed

    started = time.perf_counter()
    specs = well_specs(folder) if folder else synthetic_specs(seed, short)
    threads = {name: os.environ.get(name) for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}
    os.environ.update(dict.fromkeys(threads, "1"))
    rows: dict = {}
    try:
        with ProcessPoolExecutor(max_workers=workers or min(os.cpu_count() or 1, 8), mp_context=mp.get_context("spawn")) as pool:
            if not folder:
                hidden = {(s["flow"], s.get("Ra"), s["run"]): s for s in specs}
                list(pool.map(_run_file, hidden.values()))
            futures = {pool.submit(flow_row, (s, llm, options, True, reports)): k for k, s in enumerate(specs)}
            for future in as_completed(futures):
                rows[futures[future]] = row = future.result()
                if progress is not None:
                    progress(row, len(rows), len(specs))
    finally:
        for name, value in threads.items():
            os.environ.pop(name) if value is None else os.environ.update({name: value})
    ordered = [rows[k] for k in range(len(specs))]
    return {"data": "the_well" if folder else "synthetic", "form": "llm" if llm else "reference", "seed": seed, "rows": ordered,
            "summary": flow_summary(ordered), "runtime": time.perf_counter() - started}


def flow_summary(rows: list[dict]) -> dict:
    def middle(values):
        values = [v for v in values if v is not None]
        return float(np.median(values)) if values else None

    out: dict = {"groups": {}}
    for row in rows:
        name = f"Ra {row['Ra']:.0e}" if row["flow"] == "rb" else row["flow"]
        out["groups"].setdefault(name, []).append(row)
    for name, mine in out["groups"].items():
        out["groups"][name] = {
            "cases": len(mine), "velocity": middle(r["velocity"] for r in mine), "failed": sum(r["error"] is not None for r in mine),
            "dedicated": middle((r["dedicated"] or {}).get("velocity") for r in mine), "false": sum(bool(r.get("false")) for r in mine),
            **{s: sum(r["state"] == s for r in mine) for s in ("verified", "candidate", "unverified")},
            "dedicated_verified": sum((r["dedicated"] or {}).get("state") == "verified" for r in mine), "seconds": middle(r["seconds"] for r in mine)}
    both = [(r["velocity"], r["dedicated"]["velocity"]) for r in rows
            if r["dedicated"] and r["dedicated"]["velocity"] is not None and r["velocity"] is not None]
    out["ratio"] = float(np.median([a for a, _ in both]) / np.median([b for _, b in both])) if both else None
    out["compared"] = len(both)
    out["failures"] = []
    if any(r.get("false") for r in rows):
        out["failures"].append(f"有 {sum(bool(r.get('false')) for r in rows)} 道假可信")
    if any(r["error"] for r in rows):
        out["failures"].append(f"有 {sum(r['error'] is not None for r in rows)} 道没算完")
    if out["ratio"] is not None and out["ratio"] > RATIO:
        out["failures"].append(f"速度误差的中位数是专用算法的 {out['ratio']:.2f} 倍（要 ≤ {RATIO:g}）")
    return out


__all__ = ["run_flow_exam", "flow_summary", "flow_row", "whole", "synthetic_specs", "well_specs", "make_case", "RATIO", "EXAM_SEED"]
