"""Assimilation for any incompressible flow between two walls that ``flows`` can read (v4.0.0).

``convection_da`` does this for Rayleigh-Benard convection alone: it knows the plates, the way The Well starts its runs and
the highest Ra its grid holds. Here none of that is given. The flow comes as equation text, the readings are of any one
component, and what the special route knows is measured instead:

- **members** start from the problem's initial data with smooth disturbances whose size is drawn between 1e-3 and 0.3 of
  each field's own range, since nobody says how the flow was set in motion;
- **grid**: a forecast from the same state over one reading interval on this grid and on twice the grid (``resolution``).
  They have to agree, else the grid is refined; when the finest grid does not hold the flow either, the model runs with
  thicker diffusion, says so, and the answer is never VERIFIED;
- **verdict**: the rules of ``convection_da`` and their thresholds, unchanged. The predicted error covers whatever is not
  read: the velocity, and every other field without readings, each on its own scale.

The filter is the same kind: a stochastic ensemble Kalman filter with localised covariances and relaxation to the prior
spread, one analysis per reading time.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
from scipy.interpolate import griddata

from .convection_da import (CONSISTENCY_OK, TOL, AssimilationFailed, _distance, _gaspari_cohn, _judged, coverage_gap,
                            operator)
from .flows import FlowModel, FlowState, is_flow, read_flow
from .identifiability import CANDIDATE, UNVERIFIED, VERIFIED
from .observation import ObservationSet, check_inside
from .problem import PDEProblem

DEFAULTS = {
    "ny": 33, "max_ny": 65,
    "members": 24,
    "localization": 0.35,  # of the height
    "inflation": 0.7,
    "folds": 3,
    "judge_share": 0.25,
    "coverage": 0.3,  # of the height
    "seed": 0,
    "time_budget": None,
}
DISTURBANCE = (1e-3, 0.3)  # of a field's range
RESOLVED = 0.1  # change of the velocity over one reading interval when the grid is doubled, relative
THICKER = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)


@dataclass
class FlowResult:
    """``fields[name][frame, x, y]`` at the reading times, for every component but the pressure."""

    method: str
    x: np.ndarray
    y: np.ndarray
    times: np.ndarray
    fields: dict
    observed: str
    std: dict = field(default_factory=dict)
    runtime: float = 0.0
    obs_misfit: float | None = None
    info: dict = field(default_factory=dict)


def check(problem: PDEProblem, obs: ObservationSet) -> tuple[PDEProblem, str]:
    view = problem.for_solver()
    if not is_flow(view):
        raise ValueError("这不是一个带 u、v 动量方程和 u_x + v_y = 0 的二维流动")
    if view.boundary != "channel":
        raise ValueError("通用流动同化需要 x 方向周期、上下是固壁（boundary = \"channel\"）")
    if obs.dim != 2 or obs.times is None:
        raise ValueError("读数要有 x、y、t")
    check_inside(obs, view.domain, view.t_final)
    if np.any(obs.times <= 0):
        raise ValueError("读数时刻要大于 0")
    if np.any(obs.sigma() <= 0):
        raise ValueError("读数要有噪声大小（sigma > 0）")
    known = [c for c in view.components if c != "p"]
    name = obs.variables[0] if obs.variables else known[0]
    if name not in known:
        raise ValueError(f"读数是 {name}，方程里只有 {'、'.join(known)}")
    return view, name


class _Members:
    """The ensemble on one grid, with everything the filter needs of the model."""

    def __init__(self, model: FlowModel, observed: str, opts: dict):
        self.model, self.observed, self.opts = model, observed, opts
        self.names = model.reading.fields
        self.replaced = 0
        self.still = self._still()
        self.state = self._start(int(opts["members"]), int(opts["seed"]))

    def _still(self) -> dict:
        """The motionless profile every field would settle to between its walls (its deviation is what counts)."""
        m = self.model
        first, _ = m.background()
        out = {}
        for name in self.names:
            (k0, v0), (k1, v1) = m.walls[name]
            y = m.y
            if k0 == k1 == "value":
                out[name] = v0 + (v1 - v0) * y / m.Ly
            elif k0 == "value":
                out[name] = v0 + v1 * y
            elif k1 == "value":
                out[name] = v1 + v0 * (y - m.Ly)
            else:
                out[name] = np.full(y.size, float(np.mean(first[name] @ _weights(m))))
        return out

    def _start(self, count: int, seed: int) -> FlowState:
        m, rng = self.model, np.random.default_rng(seed)
        first, w = m.background()
        size = np.exp(rng.uniform(*np.log(DISTURBANCE), count))[:, None, None]
        hump = 4 * m.y * (m.Ly - m.y) / m.Ly**2
        kmax = max(2, int(round(4 * m.Lx / m.Ly)))
        a = np.cos(math.pi * np.outer(np.arange(1, 7), m.y) / m.Ly)  # rows of smooth shapes across the height

        def bumps():
            phase = 2 * math.pi * np.outer(np.arange(m.nx) / m.nx, np.arange(1, kmax + 1))
            shapes = np.concatenate([np.cos(phase), np.sin(phase)], axis=1)
            f = np.einsum("xk,mkj,jy->mxy", shapes, rng.normal(size=(count, 2 * kmax, 6)), a)
            return f / np.sqrt(np.mean(f**2, axis=(1, 2), keepdims=True)) * hump

        fields = {}
        for name in self.names:
            span = max(float(np.ptp(first[name])), float(np.ptp(self.still[name])))
            if span == 0:  # uniform at first (heated from inside, say): the readings tell how large it gets
                span = float(self.opts.get("_range") or 1.0)
            fields[name] = first[name] + size * span * bumps()
        quick = m.speed_scale() / m.Ly
        return m.from_physical(fields, w + size * quick * bumps())

    def advance(self, t: float, deadline=None) -> None:
        start = self.state
        for cfl in (0.35, 0.15):
            try:
                with np.errstate(all="ignore"):
                    self.state = self.model.march(start.copy(), [t], cfl=cfl, deadline=deadline)[-1]
                return
            except FloatingPointError:
                continue
        count, finals = start.w.shape[0], {}
        for k in range(count):
            try:
                with np.errstate(all="ignore"):
                    finals[k] = self.model.march(start.member(k), [t], cfl=0.15, deadline=deadline)[-1]
            except FloatingPointError:
                continue
        if len(finals) < max(2, count // 2):
            raise FloatingPointError("most of the ensemble blew up")
        rng, good = np.random.default_rng(len(finals)), list(finals)
        chosen = [finals[k] if k in finals else finals[good[int(rng.integers(len(good)))]] for k in range(count)]
        self.replaced += count - len(finals)
        self.state = FlowState({n: np.stack([s.c[n] for s in chosen]) for n in self.names},
                               np.stack([s.w for s in chosen]), float(t))

    def update(self, points: np.ndarray, values: np.ndarray, sigma: np.ndarray, rng) -> float:
        """One analysis; returns the rms innovation in units of what the forecast expected."""
        m, now = self.model, self.model.on_nodes(self.state)
        H = operator(m.x, m.y, m.Lx, points)
        parts = [now[n] for n in self.names] + [now["w"]]
        count, nodes = parts[0].shape[0], m.nx * m.ny
        X = np.concatenate([p.reshape(count, -1) for p in parts], axis=1)
        HX = (H @ now[self.observed].reshape(count, -1).T).T
        c = float(self.opts["localization"]) * m.Ly
        near = _gaspari_cohn(_distance(self.nodes(), points, m.Lx) / c)
        among = _gaspari_cohn(_distance(points, points, m.Lx) / c)
        mean = X.mean(axis=0)
        A, HA = X - mean, HX - HX.mean(axis=0)
        cross = (A.T @ HA) / (count - 1)
        for i in range(len(parts)):
            cross[i * nodes:(i + 1) * nodes] *= near
        S = (HA.T @ HA) / (count - 1) * among + np.diag(sigma**2)
        noisy = values + rng.normal(0.0, 1.0, (count, values.size)) * sigma
        Xa = X + (cross @ np.linalg.solve(S, (noisy - HX).T)).T
        before = A.std(axis=0, ddof=1)
        middle = Xa.mean(axis=0)
        after = Xa - middle
        left = after.std(axis=0, ddof=1)
        Xa = middle + after * (1.0 + float(self.opts["inflation"]) * (before - left) / np.maximum(left, 1e-12))
        if not np.all(np.isfinite(Xa)):
            raise FloatingPointError("the analysis produced non-finite values")
        split = [Xa[:, i * nodes:(i + 1) * nodes].reshape(count, m.nx, m.ny) for i in range(len(parts))]
        self.state = m.from_physical(dict(zip(self.names, split)), split[-1], self.state.t)
        miss = values - HX.mean(axis=0)
        return float(np.sqrt(np.mean(miss**2 / (HA.var(axis=0, ddof=1) + sigma**2))))

    def nodes(self) -> np.ndarray:
        m = self.model
        gx, gy = np.meshgrid(m.x, m.y, indexing="ij")
        return np.c_[gx.ravel(), gy.ravel()]


def _weights(m: FlowModel) -> np.ndarray:
    """Quadrature weights of the nodes across the height; they sum to 1."""
    w = np.zeros(m.ny)
    w[:-1] += m.h / 2
    w[1:] += m.h / 2
    return w / m.Ly


def _local(model: FlowModel, points: np.ndarray) -> np.ndarray:
    return np.asarray(points, dtype=float) - np.asarray(model.origin)


def _filter(model: FlowModel, observed: str, obs: ObservationSet, times: np.ndarray, opts: dict, seed: int,
            start: FlowState, say=None) -> dict:
    """The analysis means and spreads of every component at ``times``, and the innovation statistics."""
    ens = _Members.__new__(_Members)
    ens.model, ens.observed, ens.opts, ens.names, ens.replaced = model, observed, opts, model.reading.fields, 0
    ens.state = start.copy()
    rng = np.random.default_rng(seed + 11)
    stamp, sigma, points = np.round(obs.times, 12), obs.sigma(), _local(model, obs.coords)
    names = [*ens.names, "u", "v"]
    out = {"mean": {n: [] for n in names}, "std": {n: [] for n in names}, "consistency": [], "frames": []}
    judged = set(_judged(times, float(opts["judge_share"])).tolist())
    for i, t in enumerate(times):
        if say and (i == 0 or (i + 1) % 5 == 0 or i + 1 == times.size):
            say("filter", f"滤波推进 {i + 1}/{times.size} 帧（{model.nx}×{model.ny}）")
        ens.advance(float(t), opts.get("_deadline"))
        here = stamp == round(float(t), 12)
        out["consistency"].append(ens.update(points[here], obs.values[here], sigma[here], rng) if here.any() else 0.0)
        now = model.on_nodes(ens.state)
        for n in names:
            out["mean"][n].append(now[n].mean(axis=0))
            out["std"][n].append(now[n].std(axis=0, ddof=1))
        if i in judged:
            out["frames"].append(tuple(now[n].astype(np.float32) for n in (observed, "u", "v")))
        if i + 1 == times.size:
            out["last"] = ens.state.member(0)
    for key in ("mean", "std"):
        out[key] = {n: np.stack(v) for n, v in out[key].items()}
    out["replaced"] = ens.replaced
    return out


def groups_of(model: FlowModel, observed: str) -> list[tuple[str, ...]]:
    """What the verdict speaks about: the velocity as one, and every other field that nobody reads."""
    return [("u", "v")] + [(n,) for n in model.reading.fields if n != observed]


def _rms(parts, weight) -> float:
    """Root mean square over x and frames, weighted over the height."""
    return math.sqrt(sum(float(np.mean((p**2) @ weight)) for p in parts))


def _sizes(mean: dict, still: dict, judged, groups, weight) -> dict:
    return {g: max(_rms([mean[n][judged] - still.get(n, 0.0) for n in g], weight), 1e-12) for g in groups}


def carry(state: FlowState, model: FlowModel, finer: FlowModel) -> FlowState:
    """The state on another grid of the same box: Fourier in x, linear in y."""
    def move(F):
        out = np.zeros((*F.shape[:-2], finer.nk, model.ny), dtype=complex)
        keep = min(model.nk, finer.nk) - 1
        out[..., :keep, :] = F[..., :keep, :]
        flat = out.reshape(-1, model.ny)
        moved = np.stack([np.interp(finer.y, model.y, r.real) + 1j * np.interp(finer.y, model.y, r.imag) for r in flat])
        return moved.reshape(*out.shape[:-1], finer.ny) * finer.dealias[:, None]

    return FlowState({k: move(a) for k, a in state.c.items()}, move(state.w), state.t)


def resolution(model: FlowModel, state: FlowState, interval: float, deadline=None) -> float:
    """Change of the velocity after ``interval`` when the grid is doubled, relative to the velocity (inf: no run)."""
    finer = FlowModel(model.view, model.reading, 2 * model.nx, 2 * model.ny - 1, model.values_of, model.thicker)
    try:
        with np.errstate(all="ignore"):
            here = model.march(state, [state.t + interval], deadline=deadline)[-1]
            there = finer.march(carry(state, model, finer), [state.t + interval], deadline=deadline)[-1]
    except FloatingPointError:
        return math.inf
    u, v = model.velocity(here.w)
    fu, fv = finer.velocity(there.w)
    fu, fv = fu[..., ::2, ::2], fv[..., ::2, ::2]  # the nodes are nested
    weight = _weights(model)
    return _rms([u - fu, v - fv], weight) / max(_rms([fu, fv], weight), 1e-12)


def _unit(model: FlowModel) -> SimpleNamespace:
    """The box with height 1, for the rules about sensor spacing."""
    m = model
    return SimpleNamespace(x=m.x / m.Ly, y=m.y / m.Ly, nx=m.nx, ny=m.ny, Lx=m.Lx / m.Ly, Ly=1.0)


def _evidence(model: FlowModel, observed: str, obs: ObservationSet, times, opts: dict, main: dict, start: FlowState,
              still: dict, say) -> dict:
    """What the verdict rests on: the innovations, the sensors' coverage, and refits without a third of the sensors."""
    judged, weight = _judged(times, float(opts["judge_share"])), _weights(model)
    groups = groups_of(model, observed)
    size = _sizes(main["mean"], still, judged, groups, weight)
    spread = {g: _rms([main["std"][n][judged] for n in g], weight) / size[g] for g in groups}
    unit = _unit(model)
    gap, _ = coverage_gap(unit, _local(model, obs.sensors()) / model.Ly)
    out = {"judged_from": float(times[judged[0]]), "judged_to": float(times[-1]), "judged_frames": int(judged.size),
           "frames": int(times.size), "judge_share": float(opts["judge_share"]),
           "consistency": float(np.sqrt(np.mean(np.asarray(main["consistency"])[judged] ** 2))),
           "coverage": gap, "coverage_needed": float(opts["coverage"]), "held_out": None, "predicted": None,
           "spread": {"+".join(g): v for g, v in spread.items()}}
    sensors, folds = obs.sensors(), int(opts["folds"])
    if folds < 2 or sensors.shape[0] < 2 * folds:
        return out
    order = np.random.default_rng(int(opts["seed"]) + 7).permutation(sensors.shape[0])
    index, sigma, stamp = obs.sensor_index(), obs.sigma(), np.round(obs.times, 12)
    points = _local(model, obs.coords)
    flat = np.interp(points[:, 1], model.y, still.get(observed, np.zeros(model.ny)))
    miss = signal = expected = 0.0
    strayed = dict.fromkeys(groups, 0.0)
    for k in range(folds):
        say("verify", f"留出传感器重跑 {k + 1}/{folds}（{model.nx}×{model.ny}）")
        away = np.isin(index, order[k::folds])
        r = _filter(model, observed, obs.subset(np.nonzero(~away)[0]), times, opts,
                    int(opts["seed"]) + 101 * (k + 1), start)
        for g in groups:
            strayed[g] += _rms([r["mean"][n][judged] - main["mean"][n][judged] for n in g], weight) ** 2 / folds
        for j in judged:
            test = np.nonzero(away & (stamp == round(float(times[j]), 12)))[0]
            if test.size:
                H = operator(model.x, model.y, model.Lx, points[test])
                miss += float(np.sum((H @ r["mean"][observed][j].ravel() - obs.values[test]) ** 2 - sigma[test] ** 2))
                signal += float(np.sum((obs.values[test] - flat[test]) ** 2))
                expected += test.size * _rms([r["std"][observed][j][None]], weight) ** 2
    if signal <= 0.0:
        return out
    held = math.sqrt(max(miss, 0.0) / signal)
    inflation = max(1.0, held / max(math.sqrt(expected / signal), 1e-12))
    refit = {g: math.sqrt(v) / size[g] for g, v in strayed.items()}
    each = {"+".join(g): max(spread[g] * inflation, refit[g]) for g in groups}
    out.update(held_out=held, inflation=inflation, refit={"+".join(g): v for g, v in refit.items()}, each=each,
               predicted=max(each.values()))
    return out


def judge(info: dict, tol: float = TOL) -> dict:
    """The three states, by the rules of ``convection_da.convection_verdict``; a flow the grid does not hold is never
    VERIFIED."""
    predicted, held, moved = info.get("predicted"), info.get("held_out"), info["consistency"]
    fits, covered = moved <= CONSISTENCY_OK, info["coverage"] <= info["coverage_needed"]
    held_by_grid = info["thicker"] == 1.0
    reasons = []
    if not fits:
        reasons.append(f"读数和预报对不上（差距是预期的 {moved:.2f} 倍，上限 {CONSISTENCY_OK:g}）：方程或网格跟不上这个流动")
    if not held_by_grid:
        reasons.append(f"最细的网格也算不动给定的黏性和扩散，只能按 {info['thicker']:g} 倍的扩散来算：模型有偏差，不能判可信")
    if not covered:
        reasons.append(f"传感器没有盖住全域：有个点离最近的传感器 {info['coverage']:.2f} 个高度（上限 {info['coverage_needed']:g}）")
    if predicted is None:
        reasons.append("传感器太少，做不了留出检查")
    else:
        if held > tol:
            reasons.append(f"留出的传感器上误差 {held:.3f} > {tol:g}")
        if predicted > tol / 2:
            worst = max(info["each"], key=info["each"].get)
            what = "速度" if worst == "u+v" else worst
            reasons.append(f"{what}的误差估计 {predicted:.3f} > 容差的一半 {tol / 2:g}")
    if fits and covered and held_by_grid and predicted is not None and predicted <= tol / 2 and held <= tol:
        state, action = VERIFIED, "done"
        reasons.append(f"误差估计 {predicted:.3f} ≤ 容差的一半 {tol / 2:g}，留出的传感器误差 {held:.3f}，传感器盖住全域")
    elif fits and predicted is not None and predicted <= tol:
        state, action = CANDIDATE, "request_sensor"
    else:
        state, action = UNVERIFIED, "request_sensor" if fits and held_by_grid else "model_mismatch"
    return {"state": state, "action": action, "tol": tol, "predicted": predicted, "held_out": held, "reasons": reasons,
            "recommend": None if state == VERIFIED else info.get("recommend"),
            "recommend_why": None if state == VERIFIED else info.get("recommend_why")}


def _width(view: PDEProblem, ny: int) -> int:
    """Points along x for ``ny`` nodes across the height: The Well's box (4 x 1) gets 64 x 33."""
    (a, b), (c, d) = view.domain
    nx = 16 * (ny - 1) // 32 * (b - a) / (d - c)
    return int(min(4 * (ny - 1), max(16, 8 * round(nx / 8))))


def _grid(view: PDEProblem, reading, observed: str, first: float, interval: float, opts: dict, say) -> tuple:
    """The coarsest grid that holds the flow, its spun-up members, and what was tried on the way."""
    sizes, ny = [], int(opts["ny"])
    while ny <= max(int(opts["max_ny"]), int(opts["ny"])):
        sizes.append(ny)
        ny = 2 * ny - 1
    tried = []
    plans = [(ny, 1.0) for ny in sizes] + [(sizes[0], f) for f in THICKER[1:]]
    for ny, thicker in plans:
        model = FlowModel(view, reading, _width(view, ny), ny, thicker=thicker)
        say("assimilate", f"{model.nx}×{model.ny} 网格" + (f"，{thicker:g} 倍扩散" if thicker > 1 else "") + "：先看它算不算得动这个流动")
        ens = _Members(model, observed, opts)
        try:
            with np.errstate(all="ignore"):
                ens.state = model.march(ens.state, [first], deadline=opts.get("_deadline"))[-1]
            change = max(resolution(model, ens.state.member(k), interval, opts.get("_deadline")) for k in range(2))
        except FloatingPointError:
            change = math.inf
        tried.append({"nx": model.nx, "ny": ny, "thicker": thicker, "change": change})
        if change <= RESOLVED:
            return model, ens, tried
    raise AssimilationFailed("试过的网格和扩散都算不动这个流动")


def assimilate_flow(problem: PDEProblem, obs: ObservationSet, tol: float | None = None, method: str = "filter",
                    options: dict | None = None) -> FlowResult:
    """Every component of the flow at the reading times, with the verdict in ``info``."""
    started = time.perf_counter()
    opts = {**DEFAULTS, **(options or {})}
    say = opts.pop("_progress", None) or (lambda stage, text: None)
    if opts["time_budget"] is not None:
        opts["_deadline"] = started + float(opts["time_budget"])
    view, observed = check(problem, obs)
    opts["_range"] = float(np.ptp(obs.values))
    reading = read_flow(view.equation, tuple(view.coefficients), view.components)
    times = np.unique(np.round(obs.times, 12))
    interval = float(np.median(np.diff(times))) if times.size > 1 else float(times[0])
    tol = TOL if tol is None else float(tol)
    try:
        if method == "interp":
            return _interpolated(view, reading, observed, obs, times, opts, started)
        model, ens, tried = _grid(view, reading, observed, float(times[0]), interval, opts, say)
        if method == "lf":
            m = model.march(ens.state.member(0), times, deadline=opts.get("_deadline"))
            runs = [model.on_nodes(s) for s in m]
            return FlowResult("lf", model.x + model.origin[0], model.y + model.origin[1], times,
                              {n: np.stack([r[n] for r in runs]) for n in (*reading.fields, "u", "v")}, observed,
                              runtime=time.perf_counter() - started, info={"grids": tried})
        if method != "filter":
            raise ValueError("method must be one of filter, interp, lf")
        start = ens.state.copy()
        start.last = None
        while True:
            try:
                main = _filter(model, observed, obs, times, opts, int(opts["seed"]), start, say)
                break
            except FloatingPointError as exc:  # it held the free runs but not the analyses: more diffusion
                factor = next((f for f in THICKER if f > model.thicker), None)
                if factor is None:
                    raise AssimilationFailed(f"滤波在 {model.nx}×{model.ny} 上发散了：{exc}") from exc
                tried.append({"nx": model.nx, "ny": model.ny, "thicker": model.thicker, "change": math.inf})
                model = FlowModel(view, reading, model.nx, model.ny, thicker=factor)
        info = {"nx": model.nx, "ny": model.ny, "thicker": model.thicker, "grids": tried, "replaced": main["replaced"],
                "resolution": tried[-1]["change"], "observed": observed}
        info.update(_evidence(model, observed, obs, times, opts, main, start, ens.still, say))
        info.update(_next(model, obs, main["frames"], float(opts["localization"])))
    except TimeoutError as exc:
        raise AssimilationFailed(f"超出时间预算（{opts['time_budget']:g} 秒）") from exc
    except FloatingPointError as exc:
        raise AssimilationFailed(f"模型发散了：{exc}") from exc
    result = FlowResult("filter", model.x + model.origin[0], model.y + model.origin[1], times, main["mean"], observed,
                        main["std"], info=info)
    points, stamp, missed = _local(model, obs.coords), np.round(obs.times, 12), []
    for i, t in enumerate(times):
        here = stamp == t
        H = operator(model.x, model.y, model.Lx, points[here])
        missed.append((H @ result.fields[observed][i].ravel() - obs.values[here]) / obs.sigma()[here])
    result.obs_misfit = float(np.sqrt(np.mean(np.concatenate(missed) ** 2)))
    info["verdict"] = judge(info, tol)
    result.runtime = time.perf_counter() - started
    return result


def _next(model: FlowModel, obs: ObservationSet, frames, localization: float) -> dict:
    """Where the next sensor should go: the largest hole, as ``convection_sensing`` found best."""
    from .convection_sensing import ADVISED, choose

    scale = float(max(np.std(frames[0][0]), 1e-12))
    pick = choose(ADVISED, _unit(model), _local(model, obs.sensors()) / model.Ly,
                  [tuple(np.asarray(p, dtype=float) / s for p, s in zip(f, (scale, 1.0, 1.0))) for f in frames],
                  float(np.median(obs.sigma())) / scale, localization)
    if pick.point is None:
        return {"recommend": None, "recommend_why": None}
    return {"recommend": [p * model.Ly + o for p, o in zip(pick.point, model.origin)], "recommend_why": pick.why}


def _interpolated(view, reading, observed, obs, times, opts, started) -> FlowResult:
    """The readings alone, joined by straight lines in every frame, with fixed wall values as known points."""
    ny = int(opts["ny"])
    m = FlowModel(view, reading, _width(view, ny), ny)
    gx, gy = np.meshgrid(m.x / m.Ly, m.y / m.Ly, indexing="ij")
    points, stamp = _local(m, obs.coords) / m.Ly, np.round(obs.times, 12)
    xs, width = np.linspace(-1, 2, 3 * m.nx, endpoint=False) * m.Lx / m.Ly, m.Lx / m.Ly
    walls = m.walls.get(observed, (("value", 0.0), ("value", 0.0)))
    out = []
    for t in times:
        here = stamp == t
        at = np.concatenate([points[here] + [s, 0.0] for s in (-width, 0.0, width)])
        values = np.tile(obs.values[here], 3)
        for (kind, value), y in zip(walls, (0.0, 1.0)):
            if kind == "value":
                at, values = np.concatenate([at, np.c_[xs, np.full(xs.size, y)]]), np.r_[values, np.full(xs.size, value)]
        near = griddata(at, values, (gx, gy), method="nearest")
        inside = griddata(at, values, (gx, gy), method="linear") if at.shape[0] > 3 and np.ptp(at[:, 1]) > 0 else near
        out.append(np.where(np.isfinite(inside), inside, near))
    return FlowResult("interp", m.x + m.origin[0], m.y + m.origin[1], times, {observed: np.stack(out)}, observed,
                      runtime=time.perf_counter() - started)


def score(result: FlowResult, truth: dict, still: dict | None = None, share: float = DEFAULTS["judge_share"]) -> dict:
    """Relative errors on the judged frames, per group (exams only). ``truth[name][frame, x, y]`` on the result's nodes."""
    judged, y = _judged(result.times, share), result.y
    w = np.zeros(y.size)
    w[:-1] += np.diff(y) / 2
    w[1:] += np.diff(y) / 2
    w /= y[-1] - y[0]
    still, out = still or {}, {}
    groups = [("u", "v")] + [(n,) for n in truth if n not in ("u", "v")]
    for g in groups:
        if all(n in result.fields for n in g):
            size = _rms([truth[n][judged] - still.get(n, 0.0) for n in g], w)
            out["+".join(g)] = _rms([result.fields[n][judged] - truth[n][judged] for n in g], w) / max(size, 1e-12)
    return out


__all__ = ["FlowResult", "assimilate_flow", "check", "judge", "score", "resolution", "carry", "DEFAULTS", "TOL"]
