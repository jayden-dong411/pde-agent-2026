"""Sparse assimilation for Rayleigh-Benard convection: readings of the buoyancy alone, the velocity inferred.

The assimilator gets the equation (``rayleigh_benard``: Ra, Pr, the plate buoyancies, the box) and point
readings of the buoyancy b. It never sees the velocity, the pressure or the truth's grid. It has the LF model
(``boussinesq.Channel``, by default 64 x 33) and nothing else. Methods return b, u, v at the frames (the
distinct reading times) on the LF grid:

- ``lf``: one free LF run from a conducting start with its own noise (as The Well starts its runs);
- ``interp``: piecewise-linear interpolation of each frame's b readings (no velocity: it cannot give one);
- ``gappy_pod``: POD of the LF ensemble's snapshots of (b, u, v) together, coefficients fitted to each frame's b
  readings by Bayesian least squares, which carries the velocity along through the LF modes;
- ``mf_enkf``: a stochastic ensemble Kalman filter with the LF model: members start from conducting states with
  different noise, are run to each reading time and corrected there with localised covariances. The members'
  b-u covariances turn buoyancy readings into a velocity correction; the stream function keeps it
  divergence free. Rolling windows are built in: every reading time is a short window.

Why a filter and not 4D-Var here: the readings come every 0.25 time units, convection decorrelates within a
few units, and the LF model's implicit solves would need their own adjoint. The filter gets the cross-variable
covariance from the ensemble for free.

The verdict (``convection_verdict``) speaks about the last ``judge_share`` of the frames (default 25%, stated in
the verdict's ``window`` since v3.7.0; ``judge_shares`` measures other windows from the same refits): the velocity is never
observed, so its error estimate is the larger of (a) the ensemble's velocity spread, scaled up by how far the
ensemble under-states the buoyancy error at held-out sensors, and (b) how far the velocity of refits without a
third of the sensors strays from the answer (they see fewer sensors, so this errs high: 1.1-1.8 times the true
error on the synthetic cases); plus innovation consistency and sensor coverage.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sparse
from scipy.interpolate import griddata

from .boussinesq import Channel, coefficients, wall_nodes
from .identifiability import CANDIDATE, UNVERIFIED, VERIFIED
from .observation import ObservationSet, relative_l2
from .problem import PDEProblem

METHODS = ("lf", "interp", "gappy_pod", "mf_enkf")
DEFAULTS = {
    "nx": 64, "ny": 33,  # the LF grid
    "members": 24,
    "localization": 0.35,  # Gaspari-Cohn half-width (box units)
    "inflation": 0.7,  # RTPS: share of the spread the analysis removed that is given back
    "folds": 3,  # held-out refits for the verdict
    "judge_share": 0.25,  # the verdict speaks about the last quarter of the frames
    "judge_shares": (),  # v3.7.0: other windows to measure the same evidence on (e.g. (0.5, 1.0)); see ``windows``
    "coverage": 0.3,  # every grid point within this distance of a sensor, for VERIFIED
    "pod_modes": 24,
    "seed": 0,
    "time_budget": None,  # seconds for one assimilation (filter + refits); None = no limit (v3.2.1)
    "ra_cap": 3e6,  # the highest Ra a plain 64 x 33 LF model holds (scaled by ((ny - 1) / 32)^3 for other grids)
    # above it: "cap" runs at the capped Ra (v3.2.0, default); "smagorinsky" (v3.4.0) runs the true Ra with an eddy
    # viscosity: stable, but less accurate than "cap" in every synthetic comparison (see CHANGELOG v3.4.0)
    "closure": "cap",
    "smagorinsky": 0.17,  # the Smagorinsky constant C
}
TOL = 0.5  # relative L2 of the velocity over the judged frames (v3.2.0 default, set from measurements)
CONSISTENCY_OK = 3.0  # rms of innovation / sqrt(forecast spread^2 + noise^2) up to which the LF model keeps up
# (a converged 24-member filter is under-dispersive: 1.4-2.3 on well-observed synthetic cases; the held-out
# calibration accounts for that. Far above it the forecasts no longer track the flow.)


@dataclass
class ConvectionResult:
    """``b[f]``, ``u[f]``, ``v[f]`` (each (nx, ny), x first) at ``times[f]`` on the LF nodes ``x``, ``y``."""

    method: str
    x: np.ndarray
    y: np.ndarray
    times: np.ndarray
    b: np.ndarray
    u: np.ndarray | None
    v: np.ndarray | None
    runtime: float = 0.0
    obs_misfit: float | None = None
    info: dict = field(default_factory=dict)
    members: tuple | None = field(default=None, repr=False)  # (b, u, v) of every member at the last frame (mf_enkf)
    member_frames: list = field(default_factory=list, repr=False)  # the same (float32) at every judged frame
    # v3.6.0 (mf_enkf): per frame the forecast means (b, u, v) before the readings, the analysis velocity spread
    # field, and the scalar spreads and innovation consistency; the page replays forecast -> increment -> analysis
    trace: dict = field(default_factory=dict, repr=False)


# --- set-up ---------------------------------------------------------------------------------------------


class AssimilationFailed(ValueError):
    """The LF model blew up (most of the ensemble at once) or the run passed its time budget. A ValueError, so
    callers that report bad input report this too; the exam records the case as UNVERIFIED (v3.2.1)."""


def _opts(options: dict | None = None) -> dict:
    opts = {**DEFAULTS, **(options or {})}
    if opts.get("lf_n"):  # the 1-D spelling of the LF grid (problem.json "lf": {"n": 128}): n x (n/2 + 1)
        opts.update(nx=int(opts["lf_n"]), ny=int(opts["lf_n"]) // 2 + 1)
    return opts


def lf_channel(problem, options: dict | None = None) -> Channel:
    """The LF model: the problem's box, plates and Pr on the coarse grid, at Ra = min(Ra, cap). A 64 x 33 grid
    cannot hold the thermal boundary layers above a few million (its central differences then grow grid-scale
    noise, and an ensemble of such members blows up after analyses), so the coarse model runs with the larger
    diffusivities of the capped Ra: an eddy-diffusivity LF, biased on purpose and stated in ``info``."""
    opts = _opts(options)
    c = coefficients(problem)
    nx, ny = int(opts["nx"]), int(opts["ny"])
    cs = float(opts["smagorinsky"]) if lf_closure(problem, opts) == "smagorinsky" else 0.0
    return Channel(nx, ny, lf_ra(problem, opts), c["Pr"], c["Lx"], c["Ly"], c["bottom"], c["top"], smagorinsky=cs)


def ra_cap(options: dict | None = None) -> float:
    """The highest Ra a plain LF holds on this grid: ra_cap x ((ny - 1) / 32)^3, 3e6 on 64 x 33, 2.4e7 on 128 x 65."""
    opts = _opts(options)
    return float(opts["ra_cap"]) * ((int(opts["ny"]) - 1) / 32.0) ** 3


def lf_closure(problem, options: dict | None = None) -> str | None:
    """None when the grid holds the problem's Ra; else the closure option ("smagorinsky" or "cap")."""
    opts = _opts(options)
    if coefficients(problem)["Ra"] <= ra_cap(opts):
        return None
    closure = str(opts["closure"])
    if closure not in ("smagorinsky", "cap"):
        raise ValueError("closure must be 'smagorinsky' or 'cap'")
    return closure


def lf_ra(problem, options: dict | None = None) -> float:
    """The Ra the LF runs at: the true Ra, except with the "cap" closure above the grid's cap (v3.2.0)."""
    opts = _opts(options)
    Ra = coefficients(problem)["Ra"]
    return min(Ra, ra_cap(opts)) if lf_closure(problem, opts) == "cap" else Ra


def _check(problem: PDEProblem, obs: ObservationSet) -> PDEProblem:
    view = problem.for_solver()
    if view.kind != "rayleigh_benard" or view.dim != 2 or view.boundary != "channel" or not view.time_dependent:
        raise ValueError("convection assimilation takes 'rayleigh_benard' problems: 2-D, boundary 'channel', t_final")
    if obs.dim != 2 or obs.times is None:
        raise ValueError("readings need x, y and t")
    if "b" not in obs.variables and obs.variables != ("u",):
        raise ValueError("convection assimilation reads the buoyancy b")
    (x0, _), (y0, y1) = view.domain
    if abs(x0) > 1e-12 or abs(y0) > 1e-12:
        raise ValueError("convection assimilation requires domain starting at (0, 0)")
    if np.any(obs.coords[:, 1] < y0 - 1e-9) or np.any(obs.coords[:, 1] > y1 + 1e-9):
        raise ValueError(f"sensor heights must lie in [{y0}, {y1}]")
    if np.any(obs.times <= 0) or np.any(obs.times > view.t_final + 1e-9):
        raise ValueError(f"reading times must lie in (0, {view.t_final}]")
    return view


def operator(x: np.ndarray, y: np.ndarray, Lx: float, coords: np.ndarray) -> sparse.csr_matrix:
    """Bilinear interpolation from a grid (x uniform periodic of length Lx, y any ascending nodes), fields
    flattened x-major (``f[i, j]`` at ``i * ny + j``)."""
    coords = np.asarray(coords, dtype=float).reshape(-1, 2)
    nx, ny = x.size, y.size
    fx = np.mod(coords[:, 0], Lx) / (Lx / nx)
    i0 = np.floor(fx).astype(int) % nx
    ax = fx - np.floor(fx)
    yy = np.clip(coords[:, 1], y[0], y[-1])
    j0 = np.clip(np.searchsorted(y, yy, side="right") - 1, 0, ny - 2)
    ay = (yy - y[j0]) / (y[j0 + 1] - y[j0])
    cols, vals = [], []
    for di, dj, wgt in ((0, 0, (1 - ax) * (1 - ay)), (1, 0, ax * (1 - ay)), (0, 1, (1 - ax) * ay), (1, 1, ax * ay)):
        cols.append(((i0 + di) % nx) * ny + j0 + dj)
        vals.append(wgt)
    rows = np.repeat(np.arange(coords.shape[0]), 4)
    return sparse.csr_matrix((np.stack(vals, 1).ravel(), (rows, np.stack(cols, 1).ravel())),
                             shape=(coords.shape[0], nx * ny))


def to_grid(f: np.ndarray, x_src_n: int, y_src: np.ndarray, ch: Channel, walls: tuple[float, float]) -> np.ndarray:
    """A field from another grid (x uniform with ``x_src_n`` points, y nodes ``y_src``) onto the LF grid: Fourier
    truncation in x, linear in y with the plate values ``walls`` added at y = 0 and y = Ly."""
    f = np.asarray(f, dtype=float)
    F = np.fft.rfft(f, axis=-2) / x_src_n
    keep = min(F.shape[-2], ch.nk)
    G = np.zeros(f.shape[:-2] + (ch.nk, f.shape[-1]), dtype=complex)
    G[..., :keep, :] = F[..., :keep, :]
    if x_src_n % 2 == 0 and ch.nx > x_src_n:  # upsampling: source Nyquist bin becomes an interior mode
        G[..., x_src_n // 2, :] *= 0.5
    if ch.nx // 2 < F.shape[-2] - 1:  # downsampling: new Nyquist mode of a real field must be real & doubled
        G[..., ch.nx // 2, :] = 2.0 * G[..., ch.nx // 2, :].real
    g = np.fft.irfft(G * ch.nx, n=ch.nx, axis=-2)
    ys = np.r_[0.0, y_src, ch.Ly] if (y_src[0] > 1e-12 and y_src[-1] < ch.Ly - 1e-12) else np.asarray(y_src)
    if ys.size != y_src.size:
        lo = np.full(g.shape[:-1] + (1,), walls[0])
        hi = np.full(g.shape[:-1] + (1,), walls[1])
        g = np.concatenate([lo, g, hi], axis=-1)
    flat = g.reshape(-1, g.shape[-1])
    out = np.stack([np.interp(ch.y, ys, row) for row in flat])
    return out.reshape(g.shape[:-1] + (ch.y.size,))


def _gaspari_cohn(r: np.ndarray) -> np.ndarray:
    """Gaspari-Cohn correlation of distance r / c (compact support 2c)."""
    r = np.abs(r)
    out = np.zeros_like(r)
    a = r <= 1
    b = (r > 1) & (r < 2)
    ra = r[a]
    out[a] = -0.25 * ra**5 + 0.5 * ra**4 + 0.625 * ra**3 - 5 / 3 * ra**2 + 1
    rb = r[b]
    out[b] = rb**5 / 12 - 0.5 * rb**4 + 0.625 * rb**3 + 5 / 3 * rb**2 - 5 * rb + 4 - 2 / (3 * rb)
    return out


def _distance(p: np.ndarray, q: np.ndarray, Lx: float) -> np.ndarray:
    dx = np.mod(np.abs(p[:, None, 0] - q[None, :, 0]), Lx)
    dx = np.minimum(dx, Lx - dx)
    return np.hypot(dx, p[:, None, 1] - q[None, :, 1])


PLATE_MARGIN = 0.05  # share of the channel height next to each plate where no sensor is recommended
MIN_SPACING = 0.1  # a recommended sensor sits at least this far from every sensor already there


def _installable(ch: Channel, pts: np.ndarray) -> np.ndarray:
    """Points where a new buoyancy sensor is worth installing: not on (or hugging) the plates, where the boundary
    conditions already fix the buoyancy and no-slip fixes the velocity (v3.4.1)."""
    margin = PLATE_MARGIN * ch.Ly
    return (pts[:, 1] >= margin) & (pts[:, 1] <= ch.Ly - margin)


def coverage_gap(ch: Channel, sensors: np.ndarray) -> tuple[float, list[float] | None]:
    """The largest distance from a grid point to its nearest sensor (periodic in x), and where to add a sensor
    to close it. The gap is measured over the whole box as before (the verdict's coverage test is unchanged),
    but a recommendation stays ``PLATE_MARGIN`` away from the plates, where the boundary conditions already
    fix the buoyancy, and ``MIN_SPACING`` from every sensor (None when no such point exists). Before v3.4.1
    the recommended point was often on a plate."""
    X, Y = np.meshgrid(ch.x, ch.y, indexing="ij")
    pts = np.c_[X.ravel(), Y.ravel()]
    s = np.asarray(sensors, dtype=float).reshape(-1, 2)
    ok = _installable(ch, pts)
    if s.shape[0] == 0:
        if not ok.any():
            return math.inf, None
        center = np.hypot(pts[:, 0] - 0.5 * ch.Lx, pts[:, 1] - 0.5 * ch.Ly)
        k = int(np.argmin(np.where(ok, center, np.inf)))
        return math.inf, [float(pts[k, 0]), float(pts[k, 1])]
    d = _distance(pts, s, ch.Lx).min(axis=1)
    gap = float(d.max())
    ok = ok & (d >= MIN_SPACING)
    if not ok.any():
        return gap, None
    k = int(np.argmax(np.where(ok, d, -np.inf)))
    return gap, [float(pts[k, 0]), float(pts[k, 1])]


# --- the ensemble ----------------------------------------------------------------------------------------


class _Ensemble:
    """LF members as one batched ``State``; spun up from conducting starts with different noise."""

    def __init__(self, ch: Channel, members: int, seed: int):
        self.ch = ch
        self.state = ch.perturbed((members,), seed)

    def advance(self, t: float, deadline: float | None = None) -> None:
        """Run every member to t. An analysis can leave a member with a sharp increment that the explicit
        advection step does not survive: then the step is cut (CFL 0.15), and a member that still blows up is
        replaced by a copy of a surviving member (and counted)."""
        start = self.state.copy()
        try:
            self.state = self.ch.run(start, [t], deadline=deadline)[-1]
            return
        except FloatingPointError:
            pass
        try:
            with np.errstate(all="ignore"):
                self.state = self.ch.run(start.copy(), [t], cfl=0.15, dt_max=0.01, deadline=deadline)[-1]
            return
        except FloatingPointError:
            self._replace_blown(start, t, deadline=deadline)

    def _replace_blown(self, start, t, deadline: float | None = None) -> None:
        m = start.b.shape[0]
        good, finals = [], {}
        for k in range(m):
            if deadline is not None and time.perf_counter() > deadline:
                raise TimeoutError("the Boussinesq run passed its time budget")
            one = type(start)(start.b[k], start.w[k], start.t)
            try:
                with np.errstate(all="ignore"):
                    finals[k] = self.ch.run(one, [t], cfl=0.15, dt_max=0.01, deadline=deadline)[-1]
                good.append(k)
            except FloatingPointError:
                continue
        if len(good) < 2:
            raise FloatingPointError("the LF ensemble blew up")
        rng = np.random.default_rng(len(good))
        b_new, w_new = np.empty_like(start.b), np.empty_like(start.w)
        for k in range(m):
            src = finals[k] if k in finals else finals[good[int(rng.integers(len(good)))]]  # a copy of a survivor
            b_new[k], w_new[k] = src.b, src.w
        self.replaced = getattr(self, "replaced", 0) + m - len(good)
        self.state = type(start)(b_new, w_new, float(t))

    def fields(self) -> tuple[np.ndarray, np.ndarray]:
        """Physical b and vorticity, (members, nx, ny)."""
        return self.ch.physical(self.state.b), self.ch.physical(self.state.w)

    def set(self, b: np.ndarray, w: np.ndarray) -> None:
        mask = self.ch.dealias[:, None]
        self.state.b = self.ch.spectral(b) * mask
        self.state.w = self.ch.spectral(w) * mask
        self.state.last = None  # the analysis breaks the multistep history


def _enkf_update(ens: _Ensemble, H: sparse.csr_matrix, y: np.ndarray, sigma: np.ndarray, loc_xy: np.ndarray,
                 loc_yy: np.ndarray, inflation: float, rng) -> dict:
    """One stochastic EnKF analysis of the state (b, w) with localised covariances; b readings only."""
    b, w = ens.fields()
    m = b.shape[0]
    nb = b[0].size
    X = np.concatenate([b.reshape(m, -1), w.reshape(m, -1)], axis=1)  # (members, 2 nb)
    mean = X.mean(axis=0)
    A = X - mean
    HX = (H @ X[:, :nb].T).T  # (members, M)
    HA = HX - HX.mean(axis=0)
    spread_obs = HA.std(axis=0, ddof=1)
    innovation = y - HX.mean(axis=0)
    PHt = (A.T @ HA) / (m - 1) * np.concatenate([loc_xy, loc_xy], axis=0)  # (2 nb, M)
    HPHt = (HA.T @ HA) / (m - 1) * loc_yy
    S = HPHt + np.diag(sigma**2)
    perturbed = y + rng.normal(0.0, 1.0, (m, y.size)) * sigma
    gain_in = np.linalg.solve(S, (perturbed - HX).T)  # (M, members)
    Xa = X + (PHt @ gain_in).T
    # relaxation to prior spread (RTPS): the analysis spread is pulled back towards the forecast spread only where
    # the readings shrank it, so unobserved regions are never inflated (multiplicative inflation everywhere made
    # the spread grow without bound between sparse sensors and blew members up)
    sf = A.std(axis=0, ddof=1)
    ma = Xa.mean(axis=0)
    Aa = Xa - ma
    sa = Aa.std(axis=0, ddof=1)
    Xa = ma + Aa * (1.0 + inflation * (sf - sa) / np.maximum(sa, 1e-12))
    if not np.all(np.isfinite(Xa)):
        raise FloatingPointError("the EnKF update produced non-finite values")
    ens.set(Xa[:, :nb].reshape(b.shape), Xa[:, nb:].reshape(w.shape))
    consistency = float(np.sqrt(np.mean(innovation**2 / (spread_obs**2 + sigma**2))))
    return {"innovation": innovation, "spread_obs": spread_obs, "consistency": consistency}


def _frames(obs: ObservationSet) -> np.ndarray:
    return np.unique(np.round(obs.times, 12))


_SPUN: dict = {}


def _spun_up(ch: Channel, opts: dict, t: float) -> _Ensemble:
    """The LF ensemble run from its conducting starts to the first reading time; kept per process, so the
    held-out refits start from the same members."""
    # the eddy-viscosity constant changes the dynamics, so it is part of the key (v3.4.1: two closures in one
    # process used to share the first one's spun-up members)
    key = (ch.nx, ch.ny, ch.Ra, ch.Pr, ch.Lx, ch.Ly, ch.bottom, ch.top, float(getattr(ch, "cs", 0.0)),
           float(getattr(ch, "prandtl_t", 1.0)), round(float(ch.y[1]), 12),
           int(opts["members"]), int(opts["seed"]), round(t, 9))
    if key not in _SPUN:
        ens = _Ensemble(ch, int(opts["members"]), int(opts["seed"]))
        ens.advance(t, deadline=opts.get("_deadline"))
        if len(_SPUN) > 4:
            _SPUN.clear()
        _SPUN[key] = ens.state.copy()
    ens = _Ensemble.__new__(_Ensemble)
    ens.ch, ens.state = ch, _SPUN[key].copy()
    return ens


def _filter(view, obs: ObservationSet, ch: Channel, opts: dict, seed: int, sigma: np.ndarray,
            keep_members: bool = False, times: np.ndarray | None = None) -> dict:
    """Run the filter over all frames; returns the ensemble means (b, u, v) per frame, the velocity and buoyancy
    spreads, and the innovation statistics."""
    rng = np.random.default_rng(seed + 11)
    times = _frames(obs) if times is None else np.asarray(times, dtype=float)
    rt = np.round(obs.times, 12)
    ens = _spun_up(ch, opts, float(times[0]))
    X, Y = np.meshgrid(ch.x, ch.y, indexing="ij")
    grid_pts = np.c_[X.ravel(), Y.ravel()]
    c = float(opts["localization"])
    out = {"b": [], "u": [], "v": [], "spread_u": [], "spread_b": [], "consistency": [], "members_end": None,
           "members_judged": []}
    trace = {"forecast_b": [], "forecast_u": [], "forecast_v": [], "spread_u_forecast": [], "spread_field": []}
    judged_times = set(times[_judged(times, float(opts["judge_share"]))].tolist()) if keep_members else set()
    deadline = opts.get("_deadline")
    progress = opts.get("_progress")
    total_frames = int(times.size)
    for idx_t, t in enumerate(times):
        if deadline is not None and time.perf_counter() > deadline:
            raise TimeoutError(f"the assimilation ran past its time budget ({opts['time_budget']:g} s)")
        if progress and keep_members and (idx_t == 0 or (idx_t + 1) % 5 == 0 or idx_t + 1 == total_frames):
            progress("filter", f"滤波推进 {idx_t + 1}/{total_frames} 帧（{ch.nx}×{ch.ny}）")
        ens.advance(float(t), deadline=deadline)
        if keep_members:  # v3.6.0: the forecast (before this frame's readings), for the page's replay
            fb, _ = ens.fields()
            fu, fv = ch.velocity(ens.state.w)
            trace["forecast_b"].append(fb.mean(axis=0))
            trace["forecast_u"].append(fu.mean(axis=0))
            trace["forecast_v"].append(fv.mean(axis=0))
            trace["spread_u_forecast"].append(float(np.sqrt(np.mean(np.var(fu, axis=0, ddof=1)
                                                                    + np.var(fv, axis=0, ddof=1)))))
        keep = rt == round(float(t), 12)
        if keep.any():
            coords = obs.coords[keep]
            H = operator(ch.x, ch.y, ch.Lx, coords)
            loc_xy = _gaspari_cohn(_distance(grid_pts, coords, ch.Lx) / c)
            loc_yy = _gaspari_cohn(_distance(coords, coords, ch.Lx) / c)
            stats = _enkf_update(ens, H, obs.values[keep], sigma[keep], loc_xy, loc_yy, float(opts["inflation"]), rng)
            cons = stats["consistency"]
        else:
            cons = 0.0
        b, _ = ens.fields()
        u, v = ch.velocity(ens.state.w)
        out["b"].append(b.mean(axis=0))
        out["u"].append(u.mean(axis=0))
        out["v"].append(v.mean(axis=0))
        out["spread_u"].append(float(np.sqrt(np.mean(np.var(u, axis=0, ddof=1) + np.var(v, axis=0, ddof=1)))))
        out["spread_b"].append(float(np.sqrt(np.mean(np.var(b, axis=0, ddof=1)))))
        out["consistency"].append(cons)
        if keep_members:
            trace["spread_field"].append(np.sqrt(np.var(u, axis=0, ddof=1) + np.var(v, axis=0, ddof=1)))
        if keep_members and t == times[-1]:
            out["members_end"] = (b, u, v)
        if keep_members and t in judged_times:  # v3.5.0: the sensor advice averages over the judged frames
            out["members_judged"].append((b.astype(np.float32), u.astype(np.float32), v.astype(np.float32)))
    for k in ("b", "u", "v"):
        out[k] = np.stack(out[k])
    out["times"] = times
    if keep_members:
        out["trace"] = {k: (np.stack(v) if k != "spread_u_forecast" else v) for k, v in trace.items()}
    return out


def _lf_run(view, ch: Channel, times: np.ndarray, seed: int, deadline: float | None = None) -> dict:
    states = ch.run(ch.perturbed((), seed + 977), times, deadline=deadline)
    b, u, v = [], [], []
    for s in states:
        f = ch.fields(s)
        b.append(f["b"])
        u.append(f["u"])
        v.append(f["v"])
    return {"b": np.stack(b), "u": np.stack(u), "v": np.stack(v)}


def _interp(obs: ObservationSet, ch: Channel, times: np.ndarray, plates: tuple[float, float]) -> np.ndarray:
    X, Y = np.meshgrid(ch.x, ch.y, indexing="ij")
    rt = np.round(obs.times, 12)
    out = []
    for t in times:
        keep = rt == round(float(t), 12)
        pts = obs.coords[keep].copy()
        pts[:, 0] = np.mod(pts[:, 0], ch.Lx)
        vals = obs.values[keep]
        # periodic images in x, and the plates as known values
        tiled = np.concatenate([pts + np.array([s, 0.0]) for s in (-ch.Lx, 0.0, ch.Lx)])
        tv = np.tile(vals, 3)
        xs = np.linspace(-ch.Lx, 2 * ch.Lx, 3 * ch.nx, endpoint=False)
        tiled = np.concatenate([tiled, np.c_[xs, np.zeros_like(xs)], np.c_[xs, np.full_like(xs, ch.Ly)]])
        tv = np.concatenate([tv, np.full(xs.size, plates[0]), np.full(xs.size, plates[1])])
        lin = griddata(tiled, tv, (X, Y), method="linear")
        near = griddata(tiled, tv, (X, Y), method="nearest")
        out.append(np.where(np.isfinite(lin), lin, near))
    return np.stack(out)


def _gappy_pod(obs, ch: Channel, times, opts, sigma) -> dict:
    """POD of the LF ensemble's (b', u, v) snapshots, fitted per frame to its b readings."""
    m = int(opts["members"])
    ens_states = ch.run(ch.perturbed((m,), int(opts["seed"]) + 5003), times, deadline=opts.get("_deadline"))
    snaps = []
    for s in ens_states:
        f = ch.fields(s)
        snaps.append(np.concatenate([f["b"].reshape(m, -1), f["u"].reshape(m, -1), f["v"].reshape(m, -1)], axis=1))
    S = np.concatenate(snaps)  # (frames * members, 3 nb)
    mean = S.mean(axis=0)
    _, sv, vt = np.linalg.svd(S - mean, full_matrices=False)
    r = int(min(int(opts["pod_modes"]), np.sum(sv > 1e-8 * sv[0])))
    basis, var = vt[:r], sv[:r] ** 2 / max(S.shape[0] - 1, 1)
    nb = ch.nx * ch.ny
    rt = np.round(obs.times, 12)
    b, u, v = [], [], []
    for t in times:
        keep = rt == round(float(t), 12)
        H = operator(ch.x, ch.y, ch.Lx, obs.coords[keep])
        A = H @ basis[:, :nb].T
        s2 = sigma[keep] ** 2
        rhs = obs.values[keep] - H @ mean[:nb]
        coef = np.linalg.solve(A.T @ (A / s2[:, None]) + np.diag(1 / var), A.T @ (rhs / s2))
        full = mean + coef @ basis
        b.append(full[:nb].reshape(ch.nx, ch.ny))
        u.append(full[nb:2 * nb].reshape(ch.nx, ch.ny))
        v.append(full[2 * nb:].reshape(ch.nx, ch.ny))
    return {"b": np.stack(b), "u": np.stack(u), "v": np.stack(v)}


# --- the entry point -------------------------------------------------------------------------------------


def assimilate_convection(problem: PDEProblem, obs: ObservationSet, method: str = "mf_enkf",
                          options: dict | None = None, verify: bool = False, tol: float | None = None) -> ConvectionResult:
    """Reconstruct b, u, v at the reading times from buoyancy readings; see the module doc for the methods."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    start = time.perf_counter()
    opts = _opts(options)
    if int(opts["members"]) < 2:
        raise ValueError("members must be >= 2")
    loc = float(opts["localization"])
    if not (math.isfinite(loc) and loc > 0):
        raise ValueError("localization must be positive")
    infl = float(opts["inflation"])
    if not (math.isfinite(infl) and 0.0 <= infl <= 1.0):
        raise ValueError("inflation must be in [0, 1]")
    if opts.get("time_budget") is not None:
        opts["_deadline"] = start + float(opts["time_budget"])
    view = _check(problem, obs)
    ch = lf_channel(view, opts)
    sigma = obs.sigma()
    if np.any(sigma <= 0):
        raise ValueError("readings need a noise level (sigma > 0)")
    times, time_inv = np.unique(np.round(obs.times, 12), return_inverse=True)
    Ra = coefficients(view)["Ra"]
    info = {"nx": ch.nx, "ny": ch.ny, "frames": int(times.size), "Ra": Ra, "Ra_lf": ch.Ra, "Pr": ch.Pr,
            "closure": lf_closure(view, opts), "smagorinsky": ch.cs, "judge_share": float(opts["judge_share"])}
    u = v = None
    members = None
    judged_members: list = []
    trace: dict = {}
    try:
        if method == "lf":
            r = _lf_run(view, ch, times, int(opts["seed"]), deadline=opts.get("_deadline"))
            b, u, v = r["b"], r["u"], r["v"]
        elif method == "interp":
            b = _interp(obs, ch, times, (ch.bottom, ch.top))
        elif method == "gappy_pod":
            r = _gappy_pod(obs, ch, times, opts, sigma)
            b, u, v = r["b"], r["u"], r["v"]
        else:
            r = _filter(view, obs, ch, opts, int(opts["seed"]), sigma, keep_members=True, times=times)
            b, u, v = r["b"], r["u"], r["v"]
            info.update(spread_u=r["spread_u"], spread_b=r["spread_b"], consistency=r["consistency"])
            members = r["members_end"]
            judged_members = r["members_judged"]
            trace = dict(r["trace"], spread_u=r["spread_u"], consistency=r["consistency"])
            if verify:
                info.update(_verdict_evidence(view, obs, ch, opts, r, sigma))
                info["scales"] = _scale_evidence(view, ch, r, judged_members, info.pop("_refits", []), info)
                info.update(_advice(ch, obs, judged_members or ([members] if members is not None else []),
                                    float(np.median(sigma)), float(opts["localization"]),
                                    str(opts.get("sensing") or "")))
    except FloatingPointError as exc:
        raise AssimilationFailed(f"低保真模型在 {ch.nx}×{ch.ny}、Ra {ch.Ra:.0e} 上发散了（{method}）：{exc}") from exc
    except TimeoutError as exc:
        raise AssimilationFailed(f"超出时间预算（{method}）：{exc}") from exc
    result = ConvectionResult(method, ch.x, ch.y, times, b, u, v, 0.0, None, info, members, judged_members, trace)
    H = operator(ch.x, ch.y, ch.Lx, obs.coords)
    pred = np.asarray([H[k] @ b[time_inv[k]].ravel() for k in range(len(obs))]).ravel()
    result.obs_misfit = float(np.sqrt(np.mean(((pred - obs.values) / sigma) ** 2)))
    result.runtime = time.perf_counter() - start
    info["seconds_per_frame"] = result.runtime / max(times.size, 1)
    if verify and method == "mf_enkf":
        info["verdict"] = convection_verdict(result, tol)
    return result


def _judged(times: np.ndarray, share: float) -> np.ndarray:
    count = max(1, int(math.ceil(share * times.size)))
    return np.arange(times.size - count, times.size)


def _verdict_evidence(view, obs, ch, opts, main: dict, sigma) -> dict:
    """Held-out b error, the ensemble's b spread there, the velocity spread, innovation consistency, coverage.

    v3.7.0: the same evidence for every share in ``opts["judge_shares"]`` too (from the same held-out refits, so
    no extra filter runs), under ``windows``; the top-level keys stay those of ``judge_share``."""
    times = main["times"]
    main_share = float(opts["judge_share"])
    shares = [main_share] + [float(s) for s in (opts.get("judge_shares") or ()) if float(s) != main_share]
    for s in shares:
        if not (math.isfinite(s) and 0.0 < s <= 1.0):
            raise ValueError("judge_share must be in (0, 1]")
    judged_of = {s: _judged(times, s) for s in shares}
    sensors = obs.sensors()
    folds = int(opts["folds"])
    gap, far = coverage_gap(ch, sensors)
    hole = gap > float(opts["coverage"]) and far is not None
    common = dict(coverage=gap, coverage_needed=float(opts["coverage"]),
                  recommend=far if hole else None,
                  recommend_why=f"补最大的空洞：那里离最近的传感器 {gap:.2f}" if hole else None)
    per: dict[float, dict] = {}
    for s, judged in judged_of.items():
        scale_u = float(np.sqrt(np.mean(main["u"][judged] ** 2 + main["v"][judged] ** 2)))
        per[s] = {"judged_from": float(times[judged[0]]), "judged_to": float(times[-1]),
                  "judged_frames": int(judged.size), "frames_total": int(times.size), "judge_share": s,
                  "consistency_judged": float(np.sqrt(np.mean(np.asarray(main["consistency"])[judged] ** 2))),
                  "spread_u_rel": float(np.sqrt(np.mean(np.asarray(main["spread_u"])[judged] ** 2))) / max(scale_u, 1e-12),
                  "held_out_b": None, "predicted": None}

    refits: list[dict] = []  # v3.9.0: the held-out refits' means on the main window, for the per-scale estimates

    def finish() -> dict:
        out = {**common, **per[main_share], "_refits": refits}
        if len(shares) > 1:
            out["windows"] = {f"{s:g}": {**common, **per[s]} for s in shares}
        return out

    if folds < 2 or sensors.shape[0] < 2 * folds:
        return finish()
    order = np.random.default_rng(int(opts["seed"]) + 7).permutation(sensors.shape[0])
    index = obs.sensor_index()
    conduction = ch.bottom + (ch.top - ch.bottom) * obs.coords[:, 1] / ch.Ly
    acc = {s: {"num": 0.0, "den": 0.0, "spread2": 0.0, "count": 0, "vel_num": 0.0,
               "vel_den": float(np.sum(main["u"][judged] ** 2 + main["v"][judged] ** 2))}
           for s, judged in judged_of.items()}
    obs_t = np.round(obs.times, 12)
    progress = opts.get("_progress")
    for k in range(folds):
        if progress:
            progress("verify", f"留出重跑 {k + 1}/{folds} 折（{ch.nx}×{ch.ny}）")
        out_mask = np.isin(index, order[k::folds])
        train = obs.subset(np.nonzero(~out_mask)[0])
        r = _filter(view, train, ch, opts, int(opts["seed"]) + 101 * (k + 1), sigma[~out_mask], times=times)
        jm = judged_of[main_share]
        refits.append({"b": r["b"][jm], "u": r["u"][jm], "v": r["v"][jm]})
        for s, judged in judged_of.items():
            a = acc[s]
            a["vel_num"] += float(np.sum((r["u"][judged] - main["u"][judged]) ** 2
                                         + (r["v"][judged] - main["v"][judged]) ** 2))
            test = np.nonzero(out_mask & np.isin(obs_t, np.round(times[judged], 12)))[0]
            if test.size == 0:
                continue
            f_index = np.searchsorted(times, obs_t[test] - 1e-9)
            H = operator(ch.x, ch.y, ch.Lx, obs.coords[test])
            pred = np.asarray([H[j] @ r["b"][f_index[j]].ravel() for j in range(test.size)]).ravel()
            a["num"] += float(np.sum((pred - obs.values[test]) ** 2 - sigma[test] ** 2))
            a["den"] += float(np.sum((obs.values[test] - conduction[test]) ** 2))
            a["spread2"] += float(np.sum(np.asarray(r["spread_b"])[f_index] ** 2))
            a["count"] += test.size
    for s, a in acc.items():
        if a["count"] == 0:
            continue
        held = math.sqrt(max(a["num"], 0.0) / max(a["den"], 1e-300))
        spread_b_rel = math.sqrt(a["spread2"] / max(a["den"], 1e-300))
        calibration = max(1.0, held / max(spread_b_rel, 1e-12))
        refit_u = math.sqrt(a["vel_num"] / folds / max(a["vel_den"], 1e-300))
        per[s].update(held_out_b=held, spread_b_rel=spread_b_rel, calibration=calibration, refit_u=refit_u,
                      predicted=max(per[s]["spread_u_rel"] * calibration, refit_u))
    return finish()


def _scale_evidence(view, ch: Channel, main: dict, members: list, refits: list, info: dict) -> dict:
    """v3.9.0: estimate and error estimate of the large-scale circulation, Nu and kinetic energy on the judged
    frames (``convection_scales``)."""
    from . import convection_scales as cs

    judged = _judged(main["times"], float(info.get("judge_share", DEFAULTS["judge_share"])))
    mean = {k: main[k][judged] for k in ("b", "u", "v")}
    return cs.evidence(mean, members, refits, ch.y, coefficients(view), info.get("calibration"))


def _disagreement(ch: Channel, members, obs: ObservationSet) -> list[float] | None:
    """Where the members' velocity disagrees most at the last frame, away from the sensors already there and off
    the plates (None when nowhere qualifies)."""
    _, u, v = members
    var = np.var(u, axis=0) + np.var(v, axis=0)
    X, Y = np.meshgrid(ch.x, ch.y, indexing="ij")
    pts = np.c_[X.ravel(), Y.ravel()]
    ok = (_distance(pts, obs.sensors(), ch.Lx).min(axis=1) >= MIN_SPACING) & _installable(ch, pts)
    if not ok.any():
        return None
    flat = np.where(ok, var.ravel(), -np.inf)
    k = int(np.argmax(flat))
    return [float(pts[k, 0]), float(pts[k, 1])]


def _advice(ch: Channel, obs: ObservationSet, frames: list, sigma: float, localization: float,
            strategy: str = "") -> dict:
    """Where the next buoyancy sensor should go (v3.5.0, ``convection_sensing``): by ``strategy`` (default
    ``convection_sensing.ADVISED``), with its expected share of velocity variance removed."""
    from .convection_sensing import ADVISED, choose

    if not frames:
        return {}
    pick = choose(strategy or ADVISED, ch, obs.sensors(), frames, sigma, localization)
    if pick.point is None:
        return {"recommend": None, "recommend_why": None}
    why = pick.why
    return {"recommend": pick.point, "recommend_why": why, "recommend_gain": pick.gain,
            "recommend_strategy": pick.strategy}


def convection_verdict(result: ConvectionResult, tol: float | None = None) -> dict:
    """Three states. VERIFIED: innovations consistent (rms <= CONSISTENCY_OK), sensors cover the box, held-out b error <= tol and
    the calibrated velocity spread <= tol / 2. CANDIDATE: consistent and the calibrated spread <= tol.
    UNVERIFIED otherwise; ``model_mismatch`` when the innovations are inconsistent."""
    tol = TOL if tol is None else float(tol)
    info = result.info
    predicted, held = info.get("predicted"), info.get("held_out_b")
    consistency = info.get("consistency_judged")
    gap, needed = info.get("coverage"), info.get("coverage_needed")
    reasons = []
    fits = consistency is not None and consistency <= CONSISTENCY_OK
    covered = gap is not None and needed is not None and gap <= needed
    if not fits:
        if consistency is None:
            reasons.append("缺少新息一致性统计，无法核对低保真模型是否跟得上")
        else:
            reasons.append(f"读数和集合预报对不上（新息 {consistency:.2f} 倍预报离散度 > {CONSISTENCY_OK:g}）：低保真模型跟不上这个流动")
    if not covered:
        if gap is None or needed is None:
            reasons.append("缺少传感器空间覆盖度统计")
        else:
            reasons.append(f"传感器没覆盖全域：有个点离最近的传感器 {gap:.2f}（> {needed:.2f}）")
    if info.get("Ra_lf") is not None and info["Ra_lf"] < info.get("Ra", info["Ra_lf"]):
        reasons.append(f"粗网格 LF 分辨不了 Ra = {info['Ra']:.0e} 的边界层，只能按 Ra = {info['Ra_lf']:.0e} 运行"
                       "（相当于加了涡扩散）：模型本身有偏差，判定只看留出读数和集合的证据")
    if info.get("closure") == "smagorinsky":
        reasons.append(f"粗网格分辨不了 Ra = {info['Ra']:.0e} 的边界层和细羽流，按真实 Ra 运行并加 Smagorinsky 涡粘"
                       f"（C = {info['smagorinsky']:g}）代替看不到的小尺度：模型本身有偏差，判定只看留出读数和集合的证据")
    if predicted is None:
        reasons.append("传感器太少，做不了留出检查")
    else:
        if held is not None and held > tol:
            reasons.append(f"留出传感器上的浮力误差 {held:.3f} > tol {tol:.3f}")
        if predicted > tol / 2:
            reasons.append(f"校准后的速度误差估计 {predicted:.3f} > tol/2 = {tol / 2:.3f}（速度没测，靠集合离散度 × 浮力校准因子）")
    # v3.7.0: unlike Kolmogorov, a box with holes may still be CANDIDATE: this estimate carries the ensemble
    # spread, which grows in the holes, and on the calibration set it stayed as conservative without coverage
    # (true / predicted at most 1.03 on the 17 uncovered cases) as with it
    if fits and covered and predicted is not None and predicted <= tol / 2 and held is not None and held <= tol:
        state, action = VERIFIED, "done"
    elif fits and predicted is not None and predicted <= tol:
        state, action = CANDIDATE, "request_sensor"
    else:
        state, action = UNVERIFIED, "request_sensor" if fits else "model_mismatch"
    return {"state": state, "action": action, "tol": tol, "predicted": predicted, "held_out_b": held,
            "consistency": consistency, "coverage": gap, "coverage_needed": needed, "reasons": reasons,
            "recommend": info.get("recommend") if state != VERIFIED else None, "recommend_why": info.get("recommend_why"),
            "recommend_gain": info.get("recommend_gain"), "recommend_strategy": info.get("recommend_strategy"),
            "judged_from": info.get("judged_from"), "window": convection_window(info),
            "scales": _scales_verdict(info, tol)}


def _scales_verdict(info: dict, tol: float) -> dict | None:
    from .convection_scales import scale_verdicts

    return scale_verdicts(info, velocity_tol=tol) if info.get("scales") else None


def convection_window(info: dict) -> dict:
    """The time window the verdict speaks about (v3.7.0): the last ``judge_share`` of the reading frames."""
    from .verdict_calibration import verdict_window

    share = info.get("judge_share")
    if share is None:
        share = DEFAULTS["judge_share"]
    return verdict_window("convection", t0=info.get("judged_from"), t1=info.get("judged_to"),
                          frames=info.get("judged_frames"), total=info.get("frames_total"), share=float(share))


def verdicts_by_window(result: ConvectionResult, tol: float | None = None) -> dict[str, dict]:
    """The verdict on each window measured (``judge_shares``, v3.7.0), keyed by the share ("0.25", "0.5", "1")."""
    windows = result.info.get("windows")
    if not windows:
        share = result.info.get("judge_share", DEFAULTS["judge_share"])
        return {f"{float(share):g}": convection_verdict(result, tol)}
    out = {}
    for key, evidence in windows.items():
        view = ConvectionResult(result.method, result.x, result.y, result.times, result.b, result.u, result.v,
                                result.runtime, result.obs_misfit, {**result.info, **evidence})
        out[key] = convection_verdict(view, tol)
    return out


# --- scoring against a truth (exams only) ---------------------------------------------------------------


def score(result: ConvectionResult, truth: dict, judged_share: float = DEFAULTS["judge_share"]) -> dict:
    """Relative L2 errors against truth frames already on the LF grid (``truth[name][f]`` at ``result.times``):
    buoyancy deviation from conduction and velocity, over all frames and over the judged (last) frames."""
    ch_y = result.y
    plates = (truth["b"][0][:, 0].mean(), truth["b"][0][:, -1].mean())
    cond = plates[0] + (plates[1] - plates[0]) * ch_y / ch_y[-1]
    judged = _judged(result.times, judged_share)
    out = {"b": relative_l2(result.b - cond, truth["b"] - cond),
           "b_judged": relative_l2(result.b[judged] - cond, truth["b"][judged] - cond)}
    if result.u is not None:
        vel = np.stack([result.u, result.v])
        ref = np.stack([truth["u"], truth["v"]])
        out["velocity"] = relative_l2(vel, ref)
        out["velocity_judged"] = relative_l2(vel[:, judged], ref[:, judged])
        if result.info.get("Ra") and result.info.get("Pr"):  # v3.9.0: the per-scale quantities
            from .convection_scales import score as scale_score

            flow = {"kappa": (float(result.info["Ra"]) * float(result.info["Pr"])) ** -0.5,
                    "bottom": float(plates[0]), "top": float(plates[1])}
            out["scales"] = scale_score(result, truth, judged, flow)
    return out


__all__ = ["METHODS", "DEFAULTS", "TOL", "AssimilationFailed", "ConvectionResult", "assimilate_convection", "convection_verdict", "lf_channel",
           "convection_window", "verdicts_by_window",
           "operator", "to_grid", "coverage_gap", "score", "wall_nodes", "coefficients"]
