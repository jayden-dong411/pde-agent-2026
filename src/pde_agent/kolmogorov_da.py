"""Sparse assimilation for 2-D Kolmogorov flow: 4D-Var on a medium grid, an ensemble for its error, baselines.

The assimilator gets the equation (``kolmogorov``, periodic, with the true Re), a background guess of the
initial vorticity (``problem.initial``, a formula: the large scales with errors) and point readings of the
vorticity. It never runs the truth's solver or grid. Methods (every one returns the field at the *frames*:
the window starts and the reading times):

- ``lf``: the LF model (an independent coarse run, by default 32 x 32 with the LF Re) from the background;
- ``interp``: piecewise-linear interpolation of each time's readings (periodic images, nearest outside);
- ``gappy_pod``: least squares in the POD basis of an ensemble of LF runs started from background samples;
- ``mfvar``: strong-constraint 4D-Var with the medium model (``n`` x ``n``, IF-RK3, exact adjoint), L-BFGS in
  whitened variables. Windows roll: each window's analysis, run to the window's end, is the next background.

The verdict (``kolmogorov_verdict``) is about the last window. Its error estimate is empirical: the window is
refitted ``folds`` times from scratch, each time without a share of the sensors, and the left-out readings are
compared with the refit (the noise and the expected unresolved eddies are taken off). The refits see fewer
sensors than the analysis, so the estimate errs high. It only covers where sensors are, so the sensors must
also cover the square (no point farther than ``coverage`` from a sensor). An ensemble of perturbed 4D-Vars was
tried first: on this CPU budget its members do not converge, and their spread came out at a third of the
true error, so it was dropped.

The prior on the initial vorticity is spectral: on the background's known scales (``|k| <= known_k``) a share
``background_error`` of the background's shell amplitude, above them a power-law tail ``k^-slope`` continued
from the background's top shell (2-D turbulence has no energy there that the background could show). The
unresolved part of that tail (beyond the grid's 2/3 band) is the readings' representation error: point
readings see small eddies no ``n`` x ``n`` model has, so it is added to the reading noise.

Errors are scored on what the medium grid resolves: the truth is cut to the grid's 2/3 band first.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sparse
from scipy import fft as sfft
from scipy.interpolate import griddata
from scipy.optimize import minimize

from .identifiability import CANDIDATE, MISFIT_OK, UNVERIFIED, VERIFIED
from .kolmogorov import L, Grid, coefficients, resample
from .observation import ObservationSet, relative_l2
from .problem import PDEProblem

METHODS = ("lf", "interp", "gappy_pod", "mfvar")
DEFAULTS = {
    "n": 64,  # the 4D-Var grid
    "lf_n": 32,  # the LF grid
    "window": 1.0,  # time units per 4D-Var window
    "maxiter": 150,  # L-BFGS iterations per window
    "folds": 3,  # held-out refits of the last window (cold starts, a third of the sensors left out each)
    "coverage": L / 8,  # every point within this distance of a sensor, for VERIFIED
    "known_k": 4,  # the background's known scales
    "background_error": 0.5,  # prior std on them, as a share of the background's shell amplitude
    "slope": 2.0,  # prior tail: shell amplitude ~ k^-slope
    "dt_max": 0.02,
    "cfl": 0.7,  # SSP-RK3 holds on the imaginary axis up to sqrt(3); 0.7 x 2.06 (k_max dx) stays below
    "pod_members": 16,
    "pod_modes": 40,
    "seed": 0,
}


@dataclass
class SensorAdvice:
    """Where the next sensor should go, and why (the largest gap, or where held-out refits disagree most)."""

    x: float
    y: float
    why: str
    predicted_before: float | None = None
    predicted_after: float | None = None

    def text(self) -> str:
        return f"建议补测：在 (x, y) = ({self.x:.4g}, {self.y:.4g}) 加一个传感器（{self.why}）"


@dataclass
class Assimilation2D:
    """A reconstruction: ``w[f]`` (shape (n, n), ``w[y, x]``) at ``times[f]``, on nodes ``x`` along both axes."""

    method: str
    x: np.ndarray
    times: np.ndarray
    w: np.ndarray
    lf: np.ndarray | None = None
    runtime: float = 0.0
    obs_misfit: float | None = None  # rms of (H w - y) / sigma_eff over the readings
    info: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return self.x.size

    def at(self, x, y, t) -> np.ndarray:
        """The field at points (x, y, t): bilinear (periodic) in space, linear in time between frames."""
        x, y, t = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (x, y, t)))
        coords = np.c_[x.reshape(-1), y.reshape(-1)]
        space = operator(self.n, coords)
        tt = np.clip(t.reshape(-1), self.times[0], self.times[-1])
        values = np.asarray(space @ self.w.reshape(self.w.shape[0], -1).T)  # (points, frames)
        rows = np.arange(tt.size)
        if self.times.size == 1:
            return values[:, 0].reshape(x.shape)
        j = np.clip(np.searchsorted(self.times, tt, side="right") - 1, 0, self.times.size - 2)
        a, b = self.times[j], self.times[j + 1]
        s = np.where(b > a, (tt - a) / np.where(b > a, b - a, 1.0), 0.0)
        out = (1 - s) * values[rows, j] + s * values[rows, j + 1]
        return out.reshape(x.shape)


# --- the observation operator -----------------------------------------------------------------------------


def operator(n: int, coords: np.ndarray) -> sparse.csr_matrix:
    """Periodic bilinear interpolation from an n x n grid (nodes at i L / n, ``w[y, x]`` flattened)."""
    coords = np.mod(np.asarray(coords, dtype=float).reshape(-1, 2), L)
    h = L / n
    fx, fy = coords[:, 0] / h, coords[:, 1] / h
    i0, j0 = np.floor(fx).astype(int), np.floor(fy).astype(int)
    ax, ay = fx - i0, fy - j0
    cols, vals = [], []
    for dj, di, weight in ((0, 0, (1 - ax) * (1 - ay)), (0, 1, ax * (1 - ay)), (1, 0, (1 - ax) * ay), (1, 1, ax * ay)):
        cols.append(((j0 + dj) % n) * n + (i0 + di) % n)
        vals.append(weight)
    rows = np.repeat(np.arange(coords.shape[0]), 4)
    return sparse.csr_matrix((np.stack(vals, 1).ravel(), (rows, np.stack(cols, 1).ravel())),
                             shape=(coords.shape[0], n * n))


# --- set-up ---------------------------------------------------------------------------------------------


def _check(problem: PDEProblem, obs: ObservationSet) -> PDEProblem:
    view = problem.for_solver()  # an assimilator never sees the exact solution
    if view.kind != "kolmogorov" or view.dim != 2 or view.boundary != "periodic" or not view.time_dependent:
        raise ValueError("2-D assimilation takes Kolmogorov flow problems: kind 'kolmogorov', 2-D, periodic, with t_final")
    for a, b in view.domain:
        if abs(a) > 1e-9 or abs(b - L) > 1e-6:
            raise ValueError("the Kolmogorov domain is [0, 2 pi]^2")
    if obs.dim != 2 or obs.times is None:
        raise ValueError("readings need x, y and t")
    if np.any(obs.times < -1e-12) or np.any(obs.times > view.t_final + 1e-9):
        raise ValueError(f"reading times must lie in [0, {view.t_final}]")
    if not view.has_field("initial"):
        raise ValueError("the assimilator needs a background guess of the initial vorticity (problem.initial)")
    return view


def background(view: PDEProblem, n: int) -> np.ndarray:
    """The background initial vorticity on the n x n grid (its formula sampled; zero mean, as the flow keeps)."""
    nodes = np.arange(n) * L / n
    xx, yy = np.meshgrid(nodes, nodes)
    w = np.asarray(view.fn("initial")(xx, yy, 0.0), dtype=float)
    return w - w.mean()


def frames(obs: ObservationSet, t0: float, t1: float, first: bool) -> np.ndarray:
    """A window's frames: its start, then every distinct reading time in (t0, t1] (and t0's own if first)."""
    t = np.unique(np.round(obs.times, 12))
    inside = t[(t > t0 + 1e-12) & (t <= t1 + 1e-12)]
    return np.r_[t0, inside]


def windows(t_final: float, window: float) -> list[tuple[float, float]]:
    count = max(1, int(round(t_final / window)))
    edges = np.linspace(0.0, t_final, count + 1)
    return list(zip(edges[:-1], edges[1:]))


def prior_amplitude(g: Grid, w_b: np.ndarray, opts: dict) -> np.ndarray:
    """Prior std of each rfft2 coefficient (normalised by n^2) of the initial vorticity, from the background."""
    n = g.n
    k = np.sqrt(g.k2)
    shell = np.rint(k).astype(int)
    coef = np.abs(sfft.rfft2(w_b)) / n**2
    known = int(opts["known_k"])
    rms = np.zeros(known + 1)
    for s in range(1, known + 1):
        m = shell == s
        rms[s] = math.sqrt(float(np.mean(coef[m] ** 2))) if np.any(m) else 0.0
    top = max(rms[known], 0.25 * rms.max(), 1e-12)
    tail = top * (np.maximum(k, 1.0) / known) ** (-float(opts["slope"]))
    low = float(opts["background_error"]) * rms[np.clip(shell, 0, known)]
    amp = np.where(shell <= known, np.maximum(low, 0.2 * tail), tail)
    amp[0, 0] = 0.0
    return amp * g.dealias


def representation_std(g: Grid, amp: np.ndarray, opts: dict) -> float:
    """Pointwise std of the prior tail beyond the grid's 2/3 band: eddies the model cannot carry."""
    known = int(opts["known_k"])
    k = np.sqrt(g.k2)
    band = (k > known + 0.5) & g.dealias
    top = float(np.max(amp[band] * (k[band] / known) ** float(opts["slope"]))) if np.any(band) else 0.0
    big = Grid(4 * g.n, g.nu)
    kb = np.sqrt(big.k2)
    # outside the model's square 2/3 band (|kx|, |ky| < n/3), not outside the circle |k| < n/3: the corner
    # modes of the square are carried (and fitted) by the model, so they are no representation error (v3.1.1)
    cut = g.n / 3.0
    kx, ky = np.meshgrid(np.fft.rfftfreq(big.n, 1.0 / big.n), np.fft.fftfreq(big.n, 1.0 / big.n))  # Nyquist kept
    beyond = (np.abs(kx) >= cut) | (np.abs(ky) >= cut)
    tail = top * (kb[beyond] / known) ** (-float(opts["slope"]))
    return math.sqrt(float(np.sum(big.half_weight[beyond] * tail**2)))


def band(g: Grid, w: np.ndarray) -> np.ndarray:
    """A field cut to what the n x n grid resolves (its 2/3 band)."""
    return sfft.irfft2(sfft.rfft2(resample(w, g.n)) * g.dealias, s=(g.n, g.n))


def score(truth: np.ndarray, w: np.ndarray, n: int) -> float:
    """Relative L2 error of frames ``w`` (n x n) against truth frames, both cut to the n-grid's 2/3 band."""
    g = Grid(n, 1.0)
    return relative_l2(np.stack([band(g, f) for f in w]), np.stack([band(g, f) for f in truth]))


# --- one 4D-Var window ----------------------------------------------------------------------------------


class _Window:
    """4D-Var over one window: control z (white), initial field w_b + C^1/2 z, readings at the frames."""

    def __init__(self, g: Grid, w_b: np.ndarray, amp: np.ndarray, times: np.ndarray, obs: ObservationSet | None,
                 sigma: float, opts: dict, z_start: np.ndarray | None = None):
        self.g, self.n, self.times = g, g.n, times
        self.Wb = sfft.rfft2(w_b) * g.dealias
        self.S = amp * g.n  # rfft2 of white noise has variance n^2 per coefficient: this gives amp * n^2
        self.sigma = float(sigma)
        start = self.Wb if z_start is None else self.initial(z_start)
        u, v = g.velocity(start)  # the step is set from where the solve starts
        speed = max(float(np.max(np.abs(u)) + np.max(np.abs(v))), 1.0)
        dt = min(float(opts["dt_max"]), float(opts["cfl"]) * (L / g.n) / speed)
        self.steps = [max(1, math.ceil((b - a) / dt - 1e-9)) for a, b in zip(times[:-1], times[1:])]
        self.dts = [(b - a) / s for a, b, s in zip(times[:-1], times[1:], self.steps)]
        self.rows: dict[int, tuple[sparse.csr_matrix, np.ndarray]] = {}
        if obs is not None:
            index = np.searchsorted(times, obs.times - 1e-9)
            for f in np.unique(index):
                keep = index == f
                self.rows[int(f)] = (operator(self.n, obs.coords[keep]), obs.values[keep])
        self.count = sum(v[1].size for v in self.rows.values())

    def initial(self, z: np.ndarray) -> np.ndarray:
        return self.Wb + sfft.rfft2(z.reshape(self.n, self.n)) * self.S

    def forward(self, z: np.ndarray, keep: bool = False):
        """Fields at the frames (physical), and with ``keep`` what the adjoint needs."""
        W = self.initial(z)
        s = (self.n, self.n)
        out, kept = [sfft.irfft2(W, s=s)], []
        for steps, dt in zip(self.steps, self.dts):
            for _ in range(steps):
                if keep:
                    W, k = self.g.da_step(W, dt, keep=True)
                    kept.append(k)
                else:
                    W = self.g.da_step(W, dt)
            if not np.all(np.isfinite(W)):
                raise FloatingPointError("the 4D-Var model blew up")
            out.append(sfft.irfft2(W, s=s))
        return (out, kept) if keep else out

    def cost(self, z: np.ndarray, shift: np.ndarray | None = None, values: dict | None = None):
        """J = |z - shift|^2 / 2 + sum ((H w - y) / sigma)^2 / 2, and its gradient (adjoint)."""
        dz = z if shift is None else z - shift
        try:
            with np.errstate(over="ignore", invalid="ignore"):  # a trial step may blow up; that is handled here
                fields, kept = self.forward(z, keep=True)
        except FloatingPointError:
            return 1e30, dz  # the line search backs off
        if max(float(np.max(np.abs(f))) for f in fields) > 1e6:
            return 1e30, dz
        J = 0.5 * float(dz @ dz)
        lam = np.zeros_like(self.Wb)
        step = len(kept)
        for f in range(len(fields) - 1, -1, -1):
            if f in self.rows:
                H, y = self.rows[f]
                if values is not None:
                    y = values[f]
                d = (H @ fields[f].ravel() - y) / self.sigma
                J += 0.5 * float(d @ d)
                lam = lam + sfft.rfft2((H.T @ (d / self.sigma)).reshape(self.n, self.n))
            if f > 0:
                for _ in range(self.steps[f - 1]):
                    step -= 1
                    lam = self.g.da_vjp(kept[step], lam, self.dts[f - 1])
        grad = sfft.irfft2(lam * self.S, s=(self.n, self.n)).ravel()
        if not (math.isfinite(J) and np.all(np.isfinite(grad))):
            return 1e30, dz  # an adjoint that overflowed: the line search backs off as for a blown-up forward run
        return J, dz + grad

    def solve(self, z0: np.ndarray, maxiter: int, shift=None, values=None) -> tuple[np.ndarray, int]:
        """L-BFGS from ``z0``. A trial step that blows the model up makes the line search give up as if it had
        converged; the solve is then restarted from where it stopped (fresh memory, small first step), up to
        three times, while the gradient is still far from zero."""
        z, used = np.asarray(z0, dtype=float), 0
        for _ in range(4):
            r = minimize(self.cost, z, args=(shift, values), jac=True, method="L-BFGS-B",
                         options={"maxiter": int(maxiter) - used, "maxcor": 20})
            z, used = r.x, used + max(int(r.nit), 1)
            grad = float(np.linalg.norm(r.jac))
            # nit == 0: the very first step failed; a restart from the same point fails the same way (v3.1.1)
            if used >= int(maxiter) or r.nit == 0 or r.nit > 5 or grad <= 1e-6 * max(1.0, float(r.fun)):
                break
        return z, used

    def misfit(self, fields: list[np.ndarray]) -> float | None:
        if not self.count:
            return None
        total = 0.0
        for f, (H, y) in self.rows.items():
            total += float(np.sum(((H @ fields[f].ravel() - y) / self.sigma) ** 2))
        return math.sqrt(total / self.count)


def _window_obs(obs: ObservationSet, t0: float, t1: float, first: bool) -> ObservationSet | None:
    keep = (obs.times > t0 + 1e-12) & (obs.times <= t1 + 1e-12)
    if first:
        keep |= np.abs(obs.times - t0) <= 1e-12
    return obs.subset(np.nonzero(keep)[0]) if np.any(keep) else None


# --- the methods ------------------------------------------------------------------------------------------


def _lf_coefficients(view: PDEProblem, lf_coefficients: dict | None) -> dict:
    """The LF model's parameters: the problem's, with ``lf_coefficients`` (``Re`` or ``nu``, ...) on top."""
    c = coefficients(view)
    if not lf_coefficients:
        return c
    merged = {"drag": c["drag"], "n": c["n"], "amplitude": c["amplitude"], **lf_coefficients}
    if "nu" not in merged and "Re" not in merged:
        merged["nu"] = c["nu"]
    return coefficients(merged)


def low_fidelity(view: PDEProblem, times: np.ndarray, n: int, lf_coefficients: dict | None, w0: np.ndarray) -> np.ndarray:
    """The LF run from ``w0`` on its own n x n grid (an independent coarse solve), at ``times``."""
    c = _lf_coefficients(view, lf_coefficients)
    lf = Grid(n, c["nu"], c["drag"], c["n"], c["amplitude"])
    return lf.run(resample(w0, n), times)


def _interp(obs: ObservationSet, times: np.ndarray, n: int) -> np.ndarray:
    nodes = np.arange(n) * L / n
    xx, yy = np.meshgrid(nodes, nodes)
    distinct = np.unique(np.round(obs.times, 12))
    out = []
    for t in times:
        tr = distinct[np.argmin(np.abs(distinct - t))]  # frames without readings take the nearest reading time
        keep = np.abs(obs.times - tr) <= 1e-12
        pts, vals = np.mod(obs.coords[keep], L), obs.values[keep]
        shifts = [(a, b) for a in (-L, 0.0, L) for b in (-L, 0.0, L)]
        tiled = np.concatenate([pts + np.array(s) for s in shifts])
        tv = np.tile(vals, len(shifts))
        lin = griddata(tiled, tv, (xx, yy), method="linear") if len(pts) >= 3 else np.full(xx.shape, np.nan)
        near = griddata(tiled, tv, (xx, yy), method="nearest")
        out.append(np.where(np.isfinite(lin), lin, near))
    return np.stack(out)


def _gappy_pod(view, obs, times, n, lf_coefficients, w_b, amp, opts) -> np.ndarray:
    """An LF ensemble from background draws gives a POD basis (all frames pooled); each frame's coefficients are
    fitted to its readings by Bayesian least squares (the modes' ensemble variances as the prior)."""
    rng = np.random.default_rng(int(opts["seed"]) + 101)
    snaps = []
    for _ in range(int(opts["pod_members"])):
        z = rng.normal(size=(n, n))
        w0 = w_b + sfft.irfft2(sfft.rfft2(z) * amp * n, s=(n, n))
        run = low_fidelity(view, times, int(opts["lf_n"]), lf_coefficients, w0)
        snaps.append(np.stack([resample(f, n) for f in run]))
    snaps = np.stack(snaps)  # (members, frames, n, n)
    mean = snaps.mean(axis=0)
    dev = (snaps - mean).transpose(1, 0, 2, 3).reshape(-1, n * n)
    _, s, vt = np.linalg.svd(dev, full_matrices=False)
    distinct = np.unique(np.round(obs.times, 12))
    out = []
    for f, t in enumerate(times):
        tr = distinct[np.argmin(np.abs(distinct - t))]
        keep = np.abs(obs.times - tr) <= 1e-12
        H = operator(n, obs.coords[keep])
        r = int(min(int(opts["pod_modes"]), np.sum(s > 1e-8 * s[0])))
        basis, var = vt[:r], s[:r] ** 2 / max(dev.shape[0] - 1, 1)  # POD modes and their ensemble variances
        A = H @ basis.T
        sigma2 = float(np.median(obs.sigma()[keep])) ** 2
        rhs = obs.values[keep] - H @ mean[f].ravel()
        coef = np.linalg.solve(A.T @ A / sigma2 + np.diag(1.0 / var), A.T @ rhs / sigma2)  # Bayesian least squares
        out.append(mean[f] + (coef @ basis).reshape(n, n))
    return np.stack(out)


def assimilate_kolmogorov(problem: PDEProblem, obs: ObservationSet, method: str = "mfvar",
                          lf_coefficients: dict | None = None, options: dict | None = None,
                          verify: bool = False, tol: float | None = None) -> Assimilation2D:
    """Reconstruct the vorticity at the frames from sparse readings; see the module doc for the methods.

    With ``verify`` (mfvar only) the last window also gets held-out sensor refits and the result's ``info``
    holds what ``kolmogorov_verdict`` needs."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    start = time.perf_counter()
    opts = {**DEFAULTS, **(options or {})}
    view = _check(problem, obs)
    n = int(opts["n"])
    c = coefficients(view)
    g = Grid(n, c["nu"], c["drag"], c["n"], c["amplitude"])
    w_b = background(view, n)
    amp0 = prior_amplitude(g, w_b, opts)
    sigma_rep = representation_std(g, amp0, opts)
    sigma = np.sqrt(obs.sigma() ** 2 + sigma_rep**2)
    obs_eff = ObservationSet(obs.coords, obs.values, obs.times, sigma, obs.variables, dict(obs.meta))
    spans = windows(view.t_final, float(opts["window"]))
    times = np.unique(np.concatenate([frames(obs, a, b, i == 0) for i, (a, b) in enumerate(spans)] + [[view.t_final]]))
    lf = np.stack([resample(f, n) for f in low_fidelity(view, times, int(opts["lf_n"]), lf_coefficients, w_b)])
    info = {"n": n, "lf_n": int(opts["lf_n"]), "sigma_rep": sigma_rep, "sigma_eff": float(np.median(sigma)),
            "windows": len(spans), "frames": int(times.size)}
    if method == "lf":
        w = lf
    elif method == "interp":
        w = _interp(obs, times, n)
    elif method == "gappy_pod":
        w = _gappy_pod(view, obs_eff, times, n, lf_coefficients, w_b, amp0, opts)
    else:
        w, more = _mfvar(g, view, obs_eff, spans, w_b, amp0, opts, verify)
        info.update(more)
    result = Assimilation2D(method, np.arange(n) * L / n, times, w, lf, 0.0, None, info)
    result.obs_misfit = _misfit(result, obs_eff)
    result.runtime = time.perf_counter() - start
    info["seconds_per_frame"] = result.runtime / max(times.size - 1, 1)
    if verify and method == "mfvar":
        info["verdict"] = kolmogorov_verdict(result, tol)
    return result


def _misfit(result: Assimilation2D, obs: ObservationSet) -> float:
    pred = result.at(obs.coords[:, 0], obs.coords[:, 1], obs.times)
    return float(np.sqrt(np.mean(((pred - obs.values) / obs.sigma()) ** 2)))


def _mfvar(g: Grid, view, obs, spans, w_b, amp0, opts, verify):
    n = g.n
    background_w, amp = w_b, amp0
    sigma = float(np.median(obs.sigma()))
    all_frames, per_window, last = [], [], None
    for i, (t0, t1) in enumerate(spans):
        wobs = _window_obs(obs, t0, t1, i == 0)
        times = np.unique(np.r_[frames(obs, t0, t1, i == 0), t1]) if wobs is not None else np.array([t0, t1])
        win = _Window(g, background_w, amp, times, wobs, sigma, opts)
        z = np.zeros(n * n)
        iters = 0
        if win.count:
            z, iters = win.solve(z, opts["maxiter"])
        fields = win.forward(z)
        per_window.append({"t0": float(t0), "t1": float(t1), "iterations": iters, "readings": win.count,
                           "misfit": win.misfit(fields)})
        all_frames.extend(fields if i == 0 else fields[1:])
        last = (win, fields, wobs)
        if i + 1 < len(spans):  # the analysis at the window's end is the next background, with a prior of the
            background_w = fields[-1]  # same form: its large scales known to a share, a tail above
            amp = prior_amplitude(g, background_w, opts)
    win, fields, wobs = last
    info = {"per_window": per_window, "last_window": {"t0": float(win.times[0]), "t1": float(win.times[-1]),
                                                      "frames": int(win.times.size)}}
    # the verdict speaks about the last window: coverage by the sensors that read in it, not by every sensor
    # that ever read (one that went quiet before the last window checks nothing there; v3.1.1)
    current = wobs.sensors() if wobs is not None else np.zeros((0, 2))
    gap, far = coverage_gap(g, current)
    info.update(coverage=gap, coverage_needed=float(opts["coverage"]), recommend=None, recommend_why=None)
    if gap > float(opts["coverage"]):
        info.update(recommend=far, recommend_why=f"补最大的空洞：那里离最近的传感器 {gap:.2f}")
    if verify and wobs is not None:
        held, fold_ends = _held_out(win, fields, wobs, opts)
        info["predicted"] = held
        if info["recommend"] is None and len(fold_ends) >= 2:
            info.update(recommend=_disagreement(g, fold_ends, wobs), recommend_why="留出传感器的几次重拟合在这里分歧最大")
    return np.stack(all_frames), info


def coverage_gap(g: Grid, sensors: np.ndarray) -> tuple[float, list[float]]:
    """The largest distance from a grid point to its nearest sensor (periodic), and that point."""
    nodes = np.arange(g.n) * L / g.n
    xx, yy = np.meshgrid(nodes, nodes)
    if len(sensors) == 0:  # no sensor at all: the whole square is a hole
        return math.inf, [float(L / 2), float(L / 2)]
    best = np.full(xx.shape, np.inf)
    for p in np.mod(sensors, L):
        dx = np.abs((xx - p[0] + L / 2) % L - L / 2)
        dy = np.abs((yy - p[1] + L / 2) % L - L / 2)
        best = np.minimum(best, np.hypot(dx, dy))
    j, i = np.unravel_index(int(np.argmax(best)), best.shape)
    return float(best[j, i]), [float(nodes[i]), float(nodes[j])]


def _disagreement(g: Grid, ends: list[np.ndarray], obs: ObservationSet) -> list[float]:
    """Where the held-out refits disagree most at the window's end, away from the sensors already there."""
    var = np.var(np.stack(ends), axis=0)
    var = sfft.irfft2(sfft.rfft2(var) * np.exp(-g.k2 / 16.0), s=(g.n, g.n))  # a few cells of smoothing
    nodes = np.arange(g.n) * L / g.n
    xx, yy = np.meshgrid(nodes, nodes)
    for p in obs.sensors():
        dx = np.abs((xx - p[0] + L / 2) % L - L / 2)
        dy = np.abs((yy - p[1] + L / 2) % L - L / 2)
        var[np.hypot(dx, dy) < 2 * L / g.n] = -np.inf
    j, i = np.unravel_index(int(np.argmax(var)), var.shape)
    return [float(nodes[i]), float(nodes[j])]


def _held_out(win: _Window, fields: list[np.ndarray], wobs: ObservationSet, opts: dict):
    """Refit the window ``folds`` times from the background, each without a share of the sensors; returns the
    estimated relative error of the resolved field at the left-out readings (their noise and the expected
    unresolved eddies taken off) and the refits' fields at the window's end."""
    folds = int(opts["folds"])
    sensors = wobs.sensors()
    if folds < 2 or sensors.shape[0] < 2 * folds:
        return None, []
    order = np.random.default_rng(int(opts["seed"]) + 7).permutation(sensors.shape[0])
    index = wobs.sensor_index()
    w_b = sfft.irfft2(win.Wb, s=(win.n, win.n))
    amp = win.S / win.n
    total, count, ends = 0.0, 0, []
    for k in range(folds):
        out = np.isin(index, order[k::folds])
        train, test = wobs.subset(np.nonzero(~out)[0]), wobs.subset(np.nonzero(out)[0])
        fold = _Window(win.g, w_b, amp, win.times, train, win.sigma, opts)
        zk, _ = fold.solve(np.zeros(win.n * win.n), opts["maxiter"])
        refit = fold.forward(zk)
        ends.append(refit[-1])
        f_index = np.searchsorted(win.times, test.times - 1e-9)
        for f in np.unique(f_index):
            keep = f_index == f
            pred = operator(win.n, test.coords[keep]) @ refit[f].ravel()
            total += float(np.sum((pred - test.values[keep]) ** 2))
            count += int(keep.sum())
    noise = win.sigma**2  # reading noise plus the expected unresolved eddies (sigma_eff^2)
    error = math.sqrt(max(total / count - noise, 0.0))
    scale = float(np.sqrt(np.mean(np.stack(fields[1:]) ** 2))) if len(fields) > 1 else float(np.sqrt(np.mean(fields[0] ** 2)))
    return error / max(scale, 1e-300), ends


# --- the verdict ------------------------------------------------------------------------------------------

TOL = 0.5  # 2-D default: relative L2 of the resolved-band vorticity over the last window's reading frames


def kolmogorov_verdict(result: Assimilation2D, tol: float | None = None) -> dict:
    """Three states, as in 1-D. VERIFIED: the last window's readings fitted (misfit <= 2), the sensors cover the
    square, and the held-out estimate of the last window's error <= tol / 2 (the estimate came out between 0.7
    and 1.4 times the true error in the measurements, hence the margin). CANDIDATE: fitted, the sensors cover the
    square (v3.7.0: the held-out estimate only sees where the sensors are; uncovered, it came out 1.7-3.6 times
    too low on the calibration set) and the estimate <= tol. UNVERIFIED otherwise. Actions: model_mismatch (misfit), request_sensor (with a
    place: the largest gap, or where the held-out refits disagree most)."""
    tol = TOL if tol is None else float(tol)
    info = result.info
    predicted = info.get("predicted")
    windows_ = info.get("per_window") or [{}]
    misfit = windows_[-1].get("misfit") if windows_[-1] else result.obs_misfit
    gap, needed = info.get("coverage"), info.get("coverage_needed")
    if predicted is not None and not math.isfinite(float(predicted)):
        predicted = None
    reasons = []
    silent = misfit is None or not math.isfinite(float(misfit))  # no reading in the last window: nothing to judge
    fits = not silent and misfit <= MISFIT_OK
    covered = gap is not None and needed is not None and math.isfinite(gap) and gap <= needed
    if silent:
        reasons.append("最后一个窗口没有读数：这段时间的场没有数据约束，判定不了")
    elif not fits:
        reasons.append(f"读数没拟合上（末窗拟合 {misfit:.2f}σ > {MISFIT_OK:g}σ）：模型和数据对不上")
    if not covered and gap is not None and needed is not None and math.isfinite(gap):
        reasons.append(f"传感器没覆盖全域：有个点离最近的传感器 {gap:.2f}（> {needed:.2f}），留出检查只代表有传感器的地方")
    elif not covered and not silent:
        reasons.append("传感器没覆盖全域")
    if predicted is None:
        reasons.append("最后一个窗口的传感器太少，做不了留出检查")
    elif predicted > tol / 2:
        reasons.append(f"留出传感器估计的误差 {predicted:.3f} > tol/2 = {tol / 2:.3f}")
    ok = predicted is not None and predicted <= tol / 2
    if fits and not covered and predicted is not None and predicted <= tol:
        reasons.append("没覆盖全域时不给候选：留出估计只看得到有传感器的地方（v3.7.0 校准：没覆盖的候选 9 道里 7 道真值超容差，"
                       "估计偏低 1.7–3.6 倍）")
    if fits and covered and ok:
        state, action = VERIFIED, "done"
    elif fits and covered and predicted is not None and predicted <= tol:
        state, action = CANDIDATE, "request_sensor"
    else:
        # a silent last window needs readings, not another model: ask for sensors (v3.1.1)
        state, action = UNVERIFIED, "request_sensor" if fits or silent else "model_mismatch"
    last = info.get("last_window") or {}
    from .verdict_calibration import verdict_window

    window = verdict_window("kolmogorov", t0=last.get("t0"), t1=last.get("t1"), frames=last.get("frames"))
    return {"state": state, "action": action, "tol": tol, "predicted": predicted, "misfit": misfit,
            "coverage": gap, "coverage_needed": needed, "reasons": reasons, "recommend": info.get("recommend"),
            "recommend_why": info.get("recommend_why"), "window": window}


def velocity_score(truth: np.ndarray, w: np.ndarray, n: int) -> float:
    """Relative L2 error of the velocity (from the stream function) over frames, both cut to the n-grid's band."""
    g = Grid(n, 1.0)

    def speed(frames):
        out = []
        for f in frames:
            u, v = g.velocity(sfft.rfft2(band(g, f)))
            out.append(np.stack([u, v]))
        return np.stack(out)

    return relative_l2(speed(w), speed(truth))
