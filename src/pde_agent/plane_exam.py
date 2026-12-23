"""Hidden-truth cases for the 2-D route (``plane_da``, v3.13.0).

Five equations on the periodic unit square and one on a square with walls (v4.0.0), none with code of its own anywhere in the
repository. Every case is drawn at
random (``random_specs``): coefficients, the truth's initial spectrum (how fast it falls and how far it reaches), the
error of the background, the sensors' number and layout, the noise. The thresholds of the verdict were set on 1-D cases;
``TUNE_FAMILIES`` were looked at while the method was written, ``HIDDEN_FAMILIES`` only once it was finished.

The truth is the same Fourier scheme on a finer grid with smaller steps; ``tests/test_v3_13_0_plane.py`` compares it with
finite differences and a Runge-Kutta solver of scipy's that shares no code with it.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import RectBivariateSpline

from .observation import ObservationSet, relative_l2
from .plane_da import PlaneResult, equation_of, interpolate, observed
from .planes import PlaneModel, axis_points, interpolation
from .problem import PDEProblem

EQUATIONS = {
    "convection_diffusion_2d": "u_t = D*(u_xx + u_yy) - c*u_x - d*u_y",
    "fisher_kpp_2d": "u_t = D*(u_xx + u_yy) + r*u*(1 - u)",
    "allen_cahn_2d": "u_t = D*(u_xx + u_yy) + r*(u - u^3)",
    "gray_scott": "u_t = A*(u_xx + u_yy) - u*v^2 + F*(1 - u); v_t = B*(v_xx + v_yy) + u*v^2 - (F + k)*v",
    "burgers_2d": "u_t = D*(u_xx + u_yy) - u*u_x - u*u_y",
    "plate_2d": "u_t = D*(u_xx + u_yy) - r*u + q",
}
PLATE = {"x": ("value 1", "value 0.2"), "y": ("flux 0", "flux 0")}  # v4.0.0: held at two values left and right, insulated below and above
NAMES = {"convection_diffusion_2d": "2D 对流扩散", "fisher_kpp_2d": "2D Fisher–KPP", "allen_cahn_2d": "2D Allen–Cahn",
         "gray_scott": "Gray–Scott（两个未知量，只测 v）", "burgers_2d": "2D 黏性 Burgers",
         "plate_2d": "板的散热（左右固定值，上下绝热）"}
FAMILIES = tuple(EQUATIONS)
TUNE_FAMILIES, HIDDEN_FAMILIES = FAMILIES[:4], FAMILIES[4:5]
WRONG = {  # kind -> (family of the truth, the equation the agent is told, what is wrong)
    "no_transport_2d": ("convection_diffusion_2d", "u_t = D*(u_xx + u_yy)", "漏了对流项"),
    "no_crosswind": ("convection_diffusion_2d", "u_t = D*(u_xx + u_yy) - c*u_x", "漏了 y 方向的对流"),
    "no_reaction_2d": ("fisher_kpp_2d", "u_t = D*(u_xx + u_yy)", "漏了反应项"),
    "linear_reaction_2d": ("fisher_kpp_2d", "u_t = D*(u_xx + u_yy) + r*u", "反应项少了饱和"),
    "no_cubic": ("allen_cahn_2d", "u_t = D*(u_xx + u_yy) + r*u", "漏了三次项"),
    "no_feed": ("gray_scott", "u_t = A*(u_xx + u_yy) - u*v^2; v_t = B*(v_xx + v_yy) + u*v^2 - k*v", "漏了进料项"),
    "off_convection_2d": ("convection_diffusion_2d", "", "对流扩散的一个系数差 1.5–2 倍"),
    "off_fisher_2d": ("fisher_kpp_2d", "", "Fisher–KPP 的一个系数差 1.5–2 倍"),
    "off_allen_cahn": ("allen_cahn_2d", "", "Allen–Cahn 的一个系数差 1.5–2 倍"),
    "off_gray_scott": ("gray_scott", "", "Gray–Scott 的一个系数差 1.5–2 倍"),
    "no_steepening": ("burgers_2d", "u_t = D*(u_xx + u_yy)", "漏了非线性对流项"),
    "no_loss": ("plate_2d", "u_t = D*(u_xx + u_yy) + q", "漏了散热项"),
    "off_plate": ("plate_2d", "", "板的一个系数差 1.5–2 倍"),
}
LAYOUTS = ("grid", "random", "clustered", "gap")
TRUTH_SIZE, TRUTH_LEVELS = 64, 33
EXAM_SEED = 20_261_401  # 20_261_301 was spent on v3.13.0
MATTERS = 0.1  # a wrong equation counts if it moves the field by this much (relative L2) from the true initial data
BEATS = 0.9  # share of a family's cases that have to beat low fidelity and interpolation
ENOUGH = 40  # below this many cases a rate says little: the gate is looser


@dataclass
class PlaneCase:
    name: str
    family: str
    problem: PDEProblem
    obs: ObservationSet
    lf_coefficients: dict
    truth: np.ndarray = field(repr=False)  # hidden; [level, component, y, x] on the answer's grid
    times: np.ndarray = field(repr=False, default=None)
    layout: str = "random"
    initial: tuple[str, ...] = field(default=(), repr=False)  # hidden: the true initial data as text

    def with_sensor(self, obs: ObservationSet, at, seed: int = 0) -> ObservationSet:
        """One more sensor, read from the hidden truth at the same times and with the same noise."""
        when = np.unique(np.round(obs.times, 12))
        level = [int(np.argmin(np.abs(self.times - t))) for t in when]
        n = self.truth.shape[-1]
        if self.problem.boundary == "box":
            i = observed(self.problem, obs)
            gx, gy = axis_points(self.problem, 0, n), axis_points(self.problem, 1, n)
            clean = np.array([RectBivariateSpline(gy, gx, self.truth[k, i])(at[1], at[0])[0, 0] for k in level])
            return self._added(obs, at, when, clean, seed)
        px, py = interpolation(n, np.array([at[0]])), interpolation(n, np.array([at[1]]))
        clean = np.einsum("lyx,y,x->l", self.truth[level, observed(self.problem, obs)], py[0], px[0])
        return self._added(obs, at, when, clean, seed)

    @staticmethod
    def _added(obs, at, when, clean, seed) -> ObservationSet:
        noise = float(np.median(obs.sigma()))
        rng = np.random.default_rng([99, seed, *(int(1e6 * v) for v in at)])
        return ObservationSet(np.concatenate([obs.coords, np.tile(np.asarray(at, dtype=float), (when.size, 1))]),
                              np.concatenate([obs.values, clean + noise * rng.normal(size=when.size)]),
                              np.concatenate([obs.times, when]), noise, obs.variables)

    def score(self, result: PlaneResult) -> dict:
        """Relative L2 over space and time: ``space_time`` over all components (rms), ``observed`` of the one that is read."""
        if not np.allclose(result.times, self.times):
            raise ValueError("the answer is on other time levels than the truth")
        parts = [relative_l2(result.u[:, i], self.truth[:, i]) for i in range(self.truth.shape[1])]
        return {"space_time": float(np.sqrt(np.mean(np.square(parts)))), "observed": parts[observed(self.problem, self.obs)],
                "components": parts, "final": relative_l2(result.u[-1], self.truth[-1])}


def _spectrum(rng, reach: int, decay: float, size: float) -> list[tuple]:
    waves = [(i, j) for i in range(-reach, reach + 1) for j in range(0, reach + 1)
             if (j > 0 or i > 0) and i * i + j * j <= reach * reach]
    rms = math.sqrt(sum((i * i + j * j) ** -decay for i, j in waves))
    return [(i, j, *(size / rms * (i * i + j * j) ** (-decay / 2) * rng.normal(size=2))) for i, j in waves]


def _text(waves, mean: float) -> str:
    return f"{mean!r}" + "".join(f" + ({float(a)!r})*sin(2*pi*({i}*x + {j}*y)) + ({float(b)!r})*cos(2*pi*({i}*x + {j}*y))"
                                 for i, j, a, b in waves)


def _bounded(waves, mean: float, low: float, high: float):
    """The waves shrunk until ``mean + waves`` stays in [low, high]: populations are not negative."""
    s = np.arange(48) / 48
    X, Y = np.meshgrid(s, s)
    shape = sum(a * np.sin(2 * math.pi * (i * X + j * Y)) + b * np.cos(2 * math.pi * (i * X + j * Y)) for i, j, a, b in waves)
    shrink = min(1.0, (high - mean) / max(shape.max(), 1e-12), (mean - low) / max(-shape.min(), 1e-12))
    return [(i, j, shrink * a, shrink * b) for i, j, a, b in waves]


def positions(kind: str, count: int, rng) -> np.ndarray:
    if kind == "grid":
        side = math.ceil(math.sqrt(count))
        s = (np.arange(side) + 0.5) / side
        spots = np.stack([g.ravel() for g in np.meshgrid(s, s)], axis=1)
        return spots[np.sort(rng.permutation(len(spots))[:count])]
    spots = rng.uniform(0, 1, (count, 2))
    if kind == "clustered":  # all in one quarter of the box
        return 0.5 * spots + rng.uniform(0, 0.5, 2)
    if kind == "gap":  # a strip of 0.4 without any
        spots[:, 0] = 0.6 * spots[:, 0]
        return np.stack([(spots[:, 0] + rng.uniform()) % 1.0, spots[:, 1]], axis=1)
    if kind != "random":
        raise ValueError(f"layout must be one of {', '.join(LAYOUTS)}")
    return spots


def plane_case(spec: dict) -> PlaneCase:
    family, seed = spec["family"], int(spec["seed"])
    rng = np.random.default_rng([seed, FAMILIES.index(family)])
    c, t_final = dict(spec["coefficients"]), float(spec["t_final"])
    err, reach, decay = float(spec["background_error"]), int(spec["reach"]), float(spec["decay"])
    several = family == "gray_scott"
    means, sizes = {"convection_diffusion_2d": ((0.0,), (0.7,)), "fisher_kpp_2d": ((0.45,), (0.25,)),
                    "allen_cahn_2d": ((0.0,), (0.5,)), "gray_scott": ((0.6, 0.25), (0.15, 0.1)), "burgers_2d": ((0.3,), (0.3,)), "plate_2d": ((0.0,), (0.3,))}[family]
    limits = {"convection_diffusion_2d": (-9, 9), "fisher_kpp_2d": (0.02, 1.3), "allen_cahn_2d": (-1.3, 1.3),
              "gray_scott": (0.01, 1.2), "burgers_2d": (-0.8, 1.2), "plate_2d": (-9, 9)}[family]
    truth, guess = [], []
    if family == "plate_2d":
        waves = [(i, j) for i in range(1, reach + 1) for j in range(0, reach + 1) if i * i + j * j <= reach * reach + 1]
        rms = math.sqrt(sum((i * i + j * j) ** -decay for i, j in waves))
        for out, extra in ((truth, 0.0), (guess, err)):
            seeded = np.random.default_rng([seed, 77])  # the guess is the truth plus an error of its own
            size = [(i, j, 0.6 / rms * (i * i + j * j) ** (-decay / 2)) for i, j in waves]
            first = seeded.normal(size=len(waves))
            amplitudes = first + extra * seeded.normal(size=len(waves))
            out.append("1 - 0.8*x" + "".join(f" + ({float(s * a)!r})*sin({i}*pi*x)*cos({j}*pi*y)" for (i, j, s), a in zip(size, amplitudes)))
    for mean, size in zip(means, sizes) if family != "plate_2d" else ():
        waves = _bounded(_spectrum(rng, reach, decay, size), mean, *limits)
        wrong = [(i, j, a + err * da, b + err * db) for (i, j, a, b), (_, _, da, db)
                 in zip(waves, _spectrum(rng, reach, decay, size))]
        off = mean + err * 0.3 * size * float(rng.normal())
        truth.append(_text(waves, mean))
        guess.append(_text(_bounded(wrong, off, *limits), off))
    common = {"kind": family, "domain": [(0.0, 1.0), (0.0, 1.0)], "t_final": t_final, "coefficients": c,
              "boundary": "box" if family == "plate_2d" else "periodic", "walls": PLATE if family == "plate_2d" else None,
              "equation": EQUATIONS[family], "components": ("u", "v") if several else None}
    name = f"{family}-{spec['kind']}-{spec['sensors']}-{seed}"
    exact = PDEProblem(initial=";".join(truth), **common)
    model = PlaneModel(exact, equation_of(exact), TRUTH_SIZE)
    levels = np.linspace(0.0, t_final, TRUTH_LEVELS)
    u = model.run(model.initial()[None, :, None], model.theta()[None], levels, None, 16)[:, 0, :, 0]
    if not np.all(np.isfinite(u)):
        raise ValueError(f"{name}: the truth blew up")
    spots = positions(spec["kind"], int(spec["sensors"]), rng)
    rows = np.arange(4, TRUTH_LEVELS, 4)
    clean = u[rows] @ model.values(spots, 1 if several else 0).T
    noise = float(spec["noise"]) * max(float(np.std(clean)), 1e-3)
    obs = ObservationSet(np.tile(spots, (rows.size, 1)), (clean + noise * rng.normal(size=clean.shape)).ravel(),
                         np.repeat(levels[rows], len(spots)), noise, ("v",) if several else ("u",))
    first = next(iter(c))
    lf = {**c, first: c[first] * (1 + 0.3 * float(spec["bias"]))}
    return PlaneCase(name, family, PDEProblem(initial=";".join(guess), name=name, **common), obs, lf,
                     np.stack([model.unknowns(state) for state in u]).reshape(TRUTH_LEVELS, model.fields, TRUTH_SIZE, TRUTH_SIZE), levels, spec["kind"], tuple(truth))


def random_specs(count: int, families=FAMILIES, seed: int = 13) -> list[dict]:
    out = []
    for family in families:
        rng = np.random.default_rng([seed, FAMILIES.index(family)])

        def between(low, high):
            return float(np.round(rng.uniform(low, high), 4))

        def about(low, high):
            return float(f"{math.exp(rng.uniform(math.log(low), math.log(high))):.4g}")

        for k in range(count):
            if family == "convection_diffusion_2d":
                sign = rng.choice([-1, 1], 2)
                c, t = {"D": about(1e-3, 1e-2), "c": sign[0] * between(0.3, 1.5), "d": sign[1] * between(0.3, 1.5)}, between(0.3, 1.0)
            elif family == "fisher_kpp_2d":
                c, t = {"D": about(1e-3, 1e-2), "r": between(1.0, 5.0)}, between(0.3, 1.0)
            elif family == "allen_cahn_2d":
                c, t = {"D": about(1e-3, 1e-2), "r": between(1.0, 5.0)}, between(0.3, 1.0)
            elif family == "plate_2d":
                c, t = {"D": about(1e-2, 1e-1), "r": between(0.5, 3.0), "q": between(0.2, 1.0)}, between(0.3, 1.0)
            elif family == "burgers_2d":  # viscous enough for the truth's grid
                c, t = {"D": about(5e-3, 2e-2)}, between(0.2, 0.6)
            else:
                feed = between(0.02, 0.06)
                c = {"A": about(1e-3, 4e-3), "F": feed, "k": between(0.045, 0.065)}
                c["B"], t = round(c["A"] / 2, 7), between(3.0, 8.0)
            out.append({"family": family, "index": k, "seed": 1000 * seed % 1_000_000 + k, "coefficients": c, "t_final": t,
                        "kind": str(rng.choice(LAYOUTS)), "sensors": int(rng.integers(8, 65)),
                        "noise": float(rng.choice([0.005, 0.01, 0.02, 0.05])), "background_error": between(0.3, 0.9),
                        "bias": between(0.2, 1.0), "reach": int(rng.integers(2, 9)), "decay": between(1.2, 3.0)})
    return out


DEMOS = {  # the page's and the command line's examples: (coefficients, final time)
    "convection_diffusion_2d": ({"D": 0.004, "c": 0.8, "d": -0.5}, 0.8),
    "fisher_kpp_2d": ({"D": 0.004, "r": 3.0}, 0.6),
    "allen_cahn_2d": ({"D": 0.004, "r": 3.0}, 0.6),
    "gray_scott": ({"A": 0.002, "B": 0.001, "F": 0.04, "k": 0.06}, 6.0),
}
DEMO_LAYOUTS = {"uniform": "grid", "random": "random", "eccentric": "clustered", "occluded": "gap"}


def demo_plane(equation: str, seed: int = 0, sensors: int = 36, layout: str = "uniform", told: str = "right") -> PlaneCase:
    """``told="off"``: the agent is given a first coefficient 1.5 times too large."""
    c, t_final = DEMOS[equation]
    case = plane_case({"family": equation, "seed": seed, "coefficients": c, "t_final": t_final, "kind": DEMO_LAYOUTS[layout],
                       "sensors": sensors, "noise": 0.02, "background_error": 0.6, "bias": 0.8, "reach": 3, "decay": 2.0})
    if told == "off":
        name = {"gray_scott": "F", "convection_diffusion_2d": "c"}.get(equation, "r")
        case.problem = PDEProblem.from_dict({**case.problem.to_dict(), "coefficients": {**c, name: 1.5 * c[name]}})
    return case


def _run(problem: PDEProblem, levels: np.ndarray, size: int = 32) -> np.ndarray:
    model = PlaneModel(problem, equation_of(problem), size)
    out = model.run(model.initial()[None, :, None], model.theta()[None], levels, None, 16)[:, 0, :, 0]
    return np.stack([model.unknowns(state).ravel() for state in out])


def wrong_plane_case(kind: str, index: int, seed: int) -> tuple[PlaneCase, float] | None:
    """The case with the equation the agent is told replaced, and how much that moves the field; None: too little."""
    family, told, _ = WRONG[kind]
    number = list(WRONG).index(kind)
    spec = random_specs(index + 1, (family,), seed + 101 * (number + 1))[index]
    case = plane_case(spec)
    data = case.problem.to_dict()
    if told:
        data["equation"] = told
    else:
        rng = np.random.default_rng([seed, number, index])
        name = str(rng.choice(sorted(data["coefficients"])))
        data["coefficients"][name] *= float(rng.uniform(1.5, 2.0)) ** int(rng.choice([-1, 1]))
        case.lf_coefficients = {**data["coefficients"], **{k: v for k, v in case.lf_coefficients.items() if k != name}}
    walled = case.problem.boundary == "box"  # whose points are the middles of cells: a coarser grid has other ones
    truth = (case.truth if walled else case.truth[:, :, ::2, ::2]).reshape(TRUTH_LEVELS, -1)
    at_truth = {**data, "initial": ";".join(case.initial)}
    moved = _run(PDEProblem.from_dict(at_truth), case.times, TRUTH_SIZE if walled else 32)
    q = case.truth.shape[1]
    parts = [relative_l2(a, b) for a, b in zip(np.split(moved, q, axis=1), np.split(truth, q, axis=1))] \
        if np.all(np.isfinite(moved)) else [math.inf]
    change = float(np.sqrt(np.mean(np.square(parts))))
    if change < MATTERS:
        return None
    case.problem, case.name = PDEProblem.from_dict(data), f"{kind}-{index}"
    return case, change


def judge_plane(job: tuple) -> dict:
    """One case through the whole agent; ``job`` = (part, family or kind, index, spec, seed, tol)."""
    from .da_agent import assimilate_with_agent

    part, kind, index, spec, seed, tol = job
    row = {"part": part, "kind": kind, "index": index, "error": None}
    started = time.perf_counter()
    try:
        change = None
        if part == "wrong":
            case, change = wrong_plane_case(kind, index, seed)
        else:
            case = plane_case(spec)
        row.update(name=case.name, layout=case.layout, sensors=len(case.obs.sensors()), change=change)
        started = time.perf_counter()
        report = assimilate_with_agent(case.problem, case.obs, tol, lf_coefficients=case.lf_coefficients)
        row["seconds"] = time.perf_counter() - started
        score, ev = case.score(report.result), report.verdict.evidence
        i = observed(case.problem, case.obs)
        row.update(state=report.state, action=report.action, true_error=score["space_time"], true_components=score["components"],
                   observed_error=score["observed"], predicted=ev.predicted, ceiling=ev.ceiling, spread=ev.spread,
                   held=ev.held_ratio, held_error=ev.held_error, misfit=ev.misfit, numerical=ev.numerical,
                   check=report.equation.state, allowed=report.equation.allowed, reasons=report.reasons,
                   named=[s.text() for s in report.equation.suspects[:3]] if report.equation.state == "wrong" else [])
        if part == "right":
            lf, truth = report.result.lf, case.truth
            only = interpolate(case.problem, case.obs, report.result.x, report.result.y, report.result.times)
            row["interp"] = relative_l2(only, truth[:, i])
            row["lf"] = float(np.sqrt(np.mean([relative_l2(lf[:, k], truth[:, k]) ** 2 for k in range(truth.shape[1])]))) \
                if lf is not None else math.inf
            row["lf_observed"] = relative_l2(lf[:, i], truth[:, i]) if lf is not None else math.inf
            # interpolation knows nothing of a component that is not read, so it is compared on the one that is
            row["beats"] = bool(row["true_error"] < row["lf"] and row["observed_error"] < min(row["interp"], row["lf_observed"]))
    except Exception as exc:  # a case that breaks is a finding, not a reason to lose the others
        row.update(error=f"{type(exc).__name__}: {exc}", state="failed", check=None, true_error=math.inf, beats=False)
    row.setdefault("seconds", time.perf_counter() - started)
    return row


def run_plane_exam(cases: int = 40, tol: float = 0.1, seed: int = EXAM_SEED, workers: int | None = None,
                   progress: Callable | None = None, parts: tuple[str, ...] = ("right", "wrong")) -> dict:
    """``cases`` right cases per equation, and 2 / 5 of that many for every way of being wrong."""
    import multiprocessing as mp
    import os
    from concurrent.futures import ProcessPoolExecutor, as_completed

    started, each = time.perf_counter(), max(1, round(0.4 * cases))
    threads = {name: os.environ.get(name) for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")}
    os.environ.update(dict.fromkeys(threads, "1"))  # one core per case: small matrices do not gain from more
    jobs, rows, passed = [], {}, {}
    if "right" in parts:
        jobs += [("right", s["family"], s["index"], s, seed, tol) for s in random_specs(cases, FAMILIES, seed)]
    try:
        with ProcessPoolExecutor(max_workers=workers or min(os.cpu_count() or 1, 8), mp_context=mp.get_context("spawn")) as pool:
            if "wrong" in parts:
                kinds = list(WRONG)
                for kind, (kept, passed[kind]) in zip(kinds, pool.map(_that_matter, kinds, [each] * len(kinds), [seed] * len(kinds))):
                    jobs += [("wrong", kind, k, None, seed, tol) for k in kept]
            futures = {pool.submit(judge_plane, job): k for k, job in enumerate(jobs)}
            for future in as_completed(futures):
                rows[futures[future]] = row = future.result()
                if progress is not None:
                    progress(row, len(rows), len(jobs))
    finally:
        for name, value in threads.items():
            os.environ.pop(name) if value is None else os.environ.update({name: value})
    ordered = [rows[k] for k in range(len(jobs))]
    return {"seed": seed, "tol": tol, "rows": ordered, "summary": plane_summary(ordered, tol, passed),
            "runtime": time.perf_counter() - started}


def _that_matter(kind: str, count: int, seed: int) -> tuple[list[int], int]:
    """The first ``count`` cases of this kind where the mistake moves the field enough, and how many were passed over."""
    kept, index = [], 0
    while len(kept) < count and index < 10 * count + 10:
        if wrong_plane_case(kind, index, seed) is not None:
            kept.append(index)
        index += 1
    return kept, index - len(kept)


def plane_summary(rows: list[dict], tol: float, passed: dict | None = None) -> dict:
    from .verdict_calibration import upper_bound

    out: dict = {"right": {}, "wrong": {}}
    for family in FAMILIES:
        mine = [r for r in rows if r["part"] == "right" and r["kind"] == family]
        if mine:
            sure = [r for r in mine if r["state"] == "verified"]
            good = [r for r in mine if r["true_error"] <= tol]

            def middle(key):
                values = [r[key] for r in mine if r.get(key) is not None]
                return float(np.median(values)) if values else math.nan

            out["right"][family] = {"cases": len(mine), "verified": len(sure), "false": sum(r["true_error"] > tol for r in sure),
                                    "good": len(good), "beats": sum(r["beats"] for r in mine), "failed": sum(r["error"] is not None for r in mine),
                                    "alarms": sum(r["check"] == "wrong" for r in mine), "error": middle("true_error"),
                                    "lf": middle("lf"), "interp": middle("interp"), "observed": middle("observed_error"),
                                    "seconds": middle("seconds"), "slowest": max(r["seconds"] for r in mine)}
    for kind in WRONG:
        mine = [r for r in rows if r["part"] == "wrong" and r["kind"] == kind]
        if mine:
            out["wrong"][kind] = {"cases": len(mine), "pointed_out": sum(r["check"] == "wrong" for r in mine),
                                  "blind": sum(r["check"] == "blind" for r in mine), "missed": sum(r["check"] == "ok" for r in mine),
                                  "verified": sum(r["state"] == "verified" for r in mine),
                                  "false": sum(r["state"] == "verified" and r["true_error"] > tol for r in mine),
                                  "failed": sum(r["error"] is not None for r in mine), "passed_over": (passed or {}).get(kind, 0),
                                  "seconds": float(np.median([r["seconds"] for r in mine]))}

    def total(part, key):
        return sum(v[key] for v in out[part].values())

    verified, false = total("right", "verified"), total("right", "false")
    out["totals"] = {"right": total("right", "cases"), "verified": verified, "false": false, "good": total("right", "good"),
                     "false_upper": upper_bound(false, verified),
                     "beats": total("right", "beats"), "alarms": total("right", "alarms"),
                     "wrong": total("wrong", "cases"), "pointed_out": total("wrong", "pointed_out"),
                     "missed": total("wrong", "missed"), "wrong_verified": total("wrong", "verified"),
                     "failed": total("right", "failed") + total("wrong", "failed")}
    out["failures"] = plane_failures(out)
    return out


def plane_failures(summary: dict) -> list[str]:
    """What keeps the exam from being passed; empty when it is."""
    t, out = summary["totals"], []
    if t["false"]:
        out.append(f"有 {t['false']} 道假可信")
    if t["wrong_verified"]:
        out.append(f"有 {t['wrong_verified']} 道方程写错的题被判可信")
    if t["failed"]:
        out.append(f"有 {t['failed']} 道题没算完")
    if t["right"]:
        winners = [f for f, v in summary["right"].items() if v["beats"] >= (BEATS if v["cases"] >= 10 else 0.5) * v["cases"]]
        if len(winners) < min(2, len(summary["right"])):
            out.append(f"同时赢过低保真和插值的方程只有 {len(winners)} 种（要 ≥ 2）")
        if t["right"] >= ENOUGH and not t["verified"]:
            out.append("没有一道判可信：这个判定没有用处")
    if t["wrong"]:
        need = 0.9 if t["wrong"] >= ENOUGH else 0.7
        if t["pointed_out"] < need * t["wrong"]:
            out.append(f"写错的方程只指出了 {t['pointed_out']}/{t['wrong']}（要 ≥ {need:.0%}）")
    return out
