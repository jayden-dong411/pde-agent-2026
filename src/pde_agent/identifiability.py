"""Can this reconstruction be trusted? A three-state verdict from evidence that needs no hidden truth.

The MF-VarDA fit of the heat equation is linear and Gaussian, so it has a posterior. With the equation and the
boundary held (they are, to 1e-4 and 1e-6 of the scale), the only freedom left is the correction ``d`` to the
initial data at the interior nodes, and the whole space-time field moves with it through the Crank-Nicolson
propagator ``G``: ``u = u_mean + G d``. In those m coordinates (m = interior nodes, 63 on the default grid):

- prior precision ``Q0`` (the same H1 weights as the fit, plus the faint pull through ``G``),
- data ``F = H G`` with reading noise ``R``,
- posterior covariance ``C = (F' R^-1 F + Q0)^-1``.

Four pieces of evidence (``Evidence``):

1. spectrum: the singular values of the prior-whitened data matrix ``R^-1/2 F L^-T`` (``Q0 = L L'``); the
   directions with a singular value above 1 are the ones the readings decide rather than the prior (``r*``),
   against ``r_need``, the prior field directions it takes to reach the tolerance;
2. leave one sensor out: predict each sensor's readings from the others (``assimilate.leave_one_out``);
3. the fit itself: reading misfit over the noise (about 1 when the model and the data agree), the equation's
   residual and the boundary;
4. posterior variance: ``diag(G C G')``, the expected squared error at every point if the model is right;
   its sum over the field, relative to the field, is the predicted relative L2 error.

The prior's scale is not taken on trust: ``prior_scale`` finds the scales the readings allow (empirical
Bayes on the innovations), and the verdict's posterior uses the largest of them (``PRIOR_SLACK``).

Verdict (``judge``): VERIFIED when the predicted error is well inside the tolerance (``SAFETY``), the left-out
sensors are predicted within it, the readings are fitted at the noise level and the data decide enough
directions; UNVERIFIED when the predicted error is far outside the tolerance or the model contradicts the data;
CANDIDATE between. Everything here is computed from the problem, the readings and the fit: never the truth.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.linalg.lapack import dgttrf, dgttrs

from .assimilate import DEFAULTS, AssimilationResult, assimilate, leave_one_out, prior_weights, sigma_readings
from .observation import ObservationSet, operator

VERIFIED, CANDIDATE, UNVERIFIED = "verified", "candidate", "unverified"
STATE_NAMES = {VERIFIED: "VERIFIED（可信）", CANDIDATE: "CANDIDATE（候选）", UNVERIFIED: "UNVERIFIED（拒答）"}
TOL = 0.1  # default tolerance: relative L2 error over the whole space-time field (t = 0 included)
SAFETY = 0.5  # VERIFIED needs the predicted error within SAFETY x tol
FAR = 2.0  # UNVERIFIED when the predicted error is beyond FAR x tol
MISFIT_OK = 2.0  # reading misfit / noise (rms) up to which model and data agree
MISFIT_BAD = 4.0  # beyond this they contradict each other
RESIDUAL_OK = 1e-3  # the equation's residual per step, relative to the scale


@dataclass
class Posterior:
    """The linear-Gaussian posterior of an MF-VarDA fit, in the coordinates of the initial correction."""

    x: np.ndarray
    times: np.ndarray
    G: np.ndarray  # (levels * nodes, m): field response to the interior initial correction
    Q0: np.ndarray  # (m, m) prior precision
    F: np.ndarray  # (readings, m)
    sigma: np.ndarray  # reading std used in the fit
    C: np.ndarray  # (m, m) posterior covariance
    scale: float
    options: dict

    def window_error(self, mean: np.ndarray, start: float, C: np.ndarray | None = None) -> float:
        """Predicted relative L2 error over the time levels from ``start`` on (the window the readings cover)."""
        keep = self.times >= start - 1e-12
        var = self.field_variance(C)[keep]
        size = float(np.linalg.norm(mean[keep]))
        total = math.sqrt(max(float(np.sum(var)), 0.0))
        return total / size if size > 1e-300 else total

    def field_variance(self, C: np.ndarray | None = None) -> np.ndarray:
        """Posterior variance of every point of the space-time field, as an array (levels, nodes)."""
        GC = self.G @ (self.C if C is None else C)
        return np.einsum("ij,ij->i", GC, self.G).reshape(self.times.size, self.x.size)

    def predicted_error(self, mean: np.ndarray, C: np.ndarray | None = None) -> float:
        """Expected relative L2 error over the field: sqrt(sum of variances) / ||mean||."""
        total = float(np.sum(self.field_variance(C)))
        size = float(np.linalg.norm(mean))
        return math.sqrt(max(total, 0.0)) / size if size > 1e-300 else math.sqrt(max(total, 0.0))

    def readings_matrix(self, positions: np.ndarray, times: np.ndarray) -> np.ndarray:
        """``F`` rows of new sensors at ``positions``, each read at every one of ``times`` (sensor-major)."""
        xs = np.repeat(np.asarray(positions, dtype=float), np.asarray(times).size)
        ts = np.tile(np.asarray(times, dtype=float), np.asarray(positions).size)
        H = operator(self.x, ObservationSet(xs[:, None], np.zeros(xs.size), ts), self.times)
        return np.asarray(H @ self.G)

    def updated(self, F_new: np.ndarray, sigma_new: float) -> np.ndarray:
        """Posterior covariance after readings ``F_new`` with noise ``sigma_new`` (Kalman update)."""
        S = F_new @ self.C @ F_new.T + sigma_new**2 * np.eye(F_new.shape[0])
        K = self.C @ F_new.T
        return self.C - K @ np.linalg.solve(S, K.T)


def propagator(x: np.ndarray, times: np.ndarray, alpha: float) -> np.ndarray:
    """``G``: the Crank-Nicolson response of the field to a unit correction at each interior node at t = 0
    (zero boundary values, no source), stacked over all time levels."""
    nx, m = x.size, x.size - 2
    h, dt = x[1] - x[0], times[1] - times[0]
    c = alpha * dt / (2 * h * h)
    lower, diag, upper = np.full(m - 1, -c), np.full(m, 1 + 2 * c), np.full(m - 1, -c)
    *factors, info = dgttrf(lower, diag, upper)
    if info != 0:
        raise ValueError("singular Crank-Nicolson step")
    G = np.zeros((times.size, nx, m))
    state = np.eye(m)
    G[0, 1:-1] = state
    for n in range(1, times.size):
        rhs = (1 - 2 * c) * state
        rhs[1:] += c * state[:-1]
        rhs[:-1] += c * state[1:]
        state, info = dgttrs(*factors, rhs)
        G[n, 1:-1] = state
    return G.reshape(times.size * nx, m)


def posterior(problem, obs: ObservationSet, result: AssimilationResult, options: dict | None = None) -> Posterior:
    opts = {**DEFAULTS, **(options or {})}
    view = problem.for_solver()
    x, times = result.x, result.times
    scale = float(result.info.get("scale") or 1.0)
    G = propagator(x, times, view.coefficients.get("alpha", 1.0))
    w0, smooth, faint, D1 = prior_weights(x, times.size, scale, opts)
    D = D1.toarray()[:, 1:-1]
    Q0 = w0**2 * np.eye(x.size - 2) + smooth**2 * (D.T @ D) + faint**2 * (G.T @ G)
    H = operator(x, obs, times)
    F = np.asarray(H @ G)
    sigma = sigma_readings(obs, scale, opts)
    P = F.T @ (F / sigma[:, None] ** 2) + Q0
    C = cho_solve(cho_factor(P), np.eye(P.shape[0]))
    return Posterior(x, times, G, Q0, F, sigma, 0.5 * (C + C.T), scale, opts)


@dataclass
class Evidence:
    tol: float
    predicted: float  # predicted relative L2 error (posterior)
    loso: float | None  # leave-one-sensor-out error relative to the readings' rms
    misfit: float  # rms of reading residual / noise
    residual: float  # the equation's residual per step / scale
    boundary: float  # largest boundary misfit / scale
    r_star: int  # directions the readings decide
    r_need: int  # prior directions needed for the tolerance
    spectrum: list[float] = field(default_factory=list)
    worst_x: float | None = None  # where the posterior std (averaged over time) is largest
    prior: tuple[float, float] = (1.0, 1.0)  # prior scale: the readings' best estimate and the largest they allow
    variance: np.ndarray | None = field(default=None, repr=False)  # posterior std map (levels, nodes)


@dataclass
class Verdict:
    state: str
    evidence: Evidence
    reasons: list[str]

    @property
    def verified(self) -> bool:
        return self.state == VERIFIED

    def text(self) -> str:
        e = self.evidence
        lines = [f"判定：{STATE_NAMES[self.state]}（精度要求：全时空相对 L2 ≤ {e.tol:g}）"]
        lines += [f"  · {r}" for r in self.reasons]
        lines.append(f"  预测误差 {e.predicted:.3g}；留一传感器 {_fmt(e.loso)}；读数拟合 {e.misfit:.3g}σ；"
                     f"方程残差 {e.residual:.2g}；数据定得住的方向 r* = {e.r_star}，需要 {e.r_need}")
        return "\n".join(lines)


def _fmt(value) -> str:
    return "-" if value is None or not math.isfinite(value) else f"{value:.3g}"


def evidence(problem, obs: ObservationSet, result: AssimilationResult, tol: float = TOL, options: dict | None = None,
             loso: bool = True, post: Posterior | None = None) -> Evidence:
    post = post or posterior(problem, obs, result, options)
    predicted = post.predicted_error(result.u)
    # the spectrum: data directions in prior-whitened coordinates
    L = np.linalg.cholesky(post.Q0)
    S = solve_triangular(L, (post.F / post.sigma[:, None]).T, lower=True).T  # R^-1/2 F L^-T
    sv = np.linalg.svd(S, compute_uv=False)
    r_star = int(np.sum(sv >= 1.0))
    # prior field directions: singular values of G L^-T (the field's prior std along each direction)
    prior_sv = np.linalg.svd(solve_triangular(L, post.G.T, lower=True).T, compute_uv=False)
    budget = (tol * float(np.linalg.norm(result.u))) ** 2
    tail = np.cumsum((prior_sv**2)[::-1])[::-1]  # prior variance left after keeping the first k directions
    r_need = int(np.searchsorted(-tail, -budget, side="left")) if tail.size else 0
    view = problem.for_solver()
    g = view.fn("boundary_value")
    a, b = view.domain[0]
    ends = np.array([np.asarray(g(np.array([a, b]), 0.0, t), dtype=float) * np.ones(2) for t in result.times])
    boundary = float(np.max(np.abs(result.u[:, [0, -1]] - ends))) / post.scale
    std = np.sqrt(np.maximum(post.field_variance(), 0.0))
    worst = float(result.x[int(np.argmax(std[1:].mean(axis=0)))])
    loso_rel = None
    if loso:
        lf_coefficients = result.info.get("lf_coefficients")
        # the left-out fits run on the grids the result ran on (v3.1.1: without ``options`` they took the defaults)
        ran = {k: result.info[k] for k in ("n", "nt", "lf_n") if k in result.info}
        loso_rel = leave_one_out(problem, obs, result.method, lf_coefficients=lf_coefficients,
                                 options={**(options or {}), **ran})["relative"]
    return Evidence(tol, predicted, loso_rel, float(result.obs_misfit), float(result.pde_residual), boundary,
                    r_star, r_need, spectrum=[float(v) for v in sv[:12]], worst_x=worst, variance=std)


def _finite(value) -> bool:
    return value is not None and math.isfinite(float(value))


def judge(ev: Evidence) -> Verdict:
    reasons: list[str] = []
    tol = ev.tol
    # a number that is not finite is no evidence: every comparison with NaN is False, so it would slip past each
    # rule below (v3.1.1). Without the numbers the fit stands on, the answer is refused; without a left-out
    # sensor check (one sensor: nothing to leave out) it cannot be more than a candidate
    broken = [name for name, value in (("预测误差", ev.predicted), ("读数拟合", ev.misfit), ("方程残差", ev.residual),
                                       ("边界偏差", ev.boundary)) if not _finite(value)]
    if broken:
        reasons.append(f"{'、'.join(broken)}算不出有限的数：判定不了")
        return Verdict(UNVERIFIED, ev, reasons)
    if ev.loso is not None and not _finite(ev.loso):
        ev.loso = None
        reasons.append("只有一个传感器，做不了留出检查")
        loso_missing = True
    else:
        loso_missing = False
    contradiction = ev.misfit > MISFIT_BAD or ev.residual > RESIDUAL_OK or ev.boundary > 1e-3
    if ev.misfit > MISFIT_BAD:
        reasons.append(f"读数拟合只到 {ev.misfit:.3g} 倍噪声：模型（方程、系数、边界）和数据对不上")
    if ev.residual > RESIDUAL_OK or ev.boundary > 1e-3:
        reasons.append("重构场不满足方程或边界")
    if ev.predicted > FAR * tol:
        reasons.append(f"后验预测误差 {ev.predicted:.3g}，远超精度要求 {tol:g}：传感器定不住这个场")
    if contradiction or ev.predicted > FAR * tol:
        return Verdict(UNVERIFIED, ev, reasons)
    ok = True
    if ev.predicted > SAFETY * tol:
        ok = False
        reasons.append(f"后验预测误差 {ev.predicted:.3g}，没有留出余量（要 ≤ {SAFETY * tol:.3g}）")
    if ev.loso is not None and ev.loso > tol:
        ok = False
        reasons.append(f"留出一个传感器时，预测它的读数误差为 {ev.loso:.3g}，超过 {tol:g}")
    if ev.misfit > MISFIT_OK:
        ok = False
        reasons.append(f"读数拟合 {ev.misfit:.3g} 倍噪声，偏大")
    if ev.r_star < ev.r_need:
        ok = False
        reasons.append(f"数据定得住的方向只有 {ev.r_star} 个，达到精度要 {ev.r_need} 个")
    if loso_missing:
        ok = False
    if ok:
        reasons.append("预测误差有余量、留出传感器预测得准、读数拟合到噪声水平、数据定得住足够多的方向")
        return Verdict(VERIFIED, ev, reasons)
    return Verdict(CANDIDATE, ev, reasons)


def assess(problem, obs: ObservationSet, tol: float = TOL, lf_coefficients: dict | None = None,
           options: dict | None = None, loso: bool = True) -> tuple[AssimilationResult, Verdict, Posterior]:
    """Assimilate with MF-VarDA and judge the result.

    The reconstruction is the plain MF-VarDA fit. The verdict's posterior takes its prior scale from the
    readings (``prior_scale``): the largest scale they cannot rule out, so a guess the readings barely
    constrain is not trusted. Returns the reconstruction, the verdict and that posterior.
    """
    opts = {**DEFAULTS, **(options or {})}
    result = assimilate(problem, obs, "mfvar", lf_coefficients=lf_coefficients, options=opts)
    best, high = prior_scale(problem, obs, result, opts, upper=PRIOR_SLACK)
    result.info["prior_scale"] = (best, high)
    judge_opts = {**opts, "sigma_b": opts["sigma_b"] * high}
    post = posterior(problem, obs, result, judge_opts)
    ev = evidence(problem, obs, result, tol, opts, loso=loso, post=post)
    ev.prior = (best, high)
    return result, judge(ev), post


def background_field(problem, result: AssimilationResult) -> np.ndarray:
    """The prior mean: the LF initial data run forward on the fine grid with the same Crank-Nicolson steps
    (boundary data and source included), i.e. the fit without any readings."""
    view = problem.for_solver()
    x, times = result.x, result.times
    alpha = view.coefficients.get("alpha", 1.0)
    nx, m = x.size, x.size - 2
    h, dt = x[1] - x[0], times[1] - times[0]
    c = alpha * dt / (2 * h * h)
    *factors, info = dgttrf(np.full(m - 1, -c), np.full(m, 1 + 2 * c), np.full(m - 1, -c))
    g, f = view.fn("boundary_value"), view.fn("source")
    a, b = view.domain[0]

    def ends(t):
        return np.asarray(g(np.array([a, b]), 0.0, t), dtype=float) * np.ones(2)

    def source(t):
        return np.asarray(f(x[1:-1], 0.0, t), dtype=float) * np.ones(m)

    out = np.empty((times.size, nx))
    u = np.array(result.lf[0], dtype=float)
    u[[0, -1]] = ends(times[0])
    out[0] = u
    for n in range(1, times.size):
        new_ends = ends(times[n])
        rhs = u[1:-1] + c * (u[:-2] - 2 * u[1:-1] + u[2:]) + 0.5 * dt * (source(times[n - 1]) + source(times[n]))
        rhs[0] += c * new_ends[0]
        rhs[-1] += c * new_ends[1]
        inner, info = dgttrs(*factors, rhs)
        u = np.concatenate([[new_ends[0]], inner, [new_ends[1]]])
        out[n] = u
    return out


PRIOR_RANGE = (0.05, 4.0)  # the prior scale the readings may choose, relative to sigma_b
PRIOR_SLACK = 4.0  # the verdict uses the largest prior scale within this much -2 log likelihood of the best


def prior_scale(problem, obs: ObservationSet, result: AssimilationResult, options: dict | None = None,
                post: Posterior | None = None, upper: float | None = None) -> float | tuple[float, float]:
    """Empirical Bayes: the factor s on the prior std that makes the readings most likely.

    Under the model the innovations ``y - H u_b`` are Gaussian with covariance ``s^2 F Q0^-1 F' + R``; s is
    the maximiser of that likelihood over ``PRIOR_RANGE`` (a log grid). The readings set how large the
    correction to the LF initial data is, instead of a fixed guess.
    """
    post = post or posterior(problem, obs, result, options)
    u_b = background_field(problem, result)
    H = operator(result.x, obs, result.times)
    d = obs.values - H @ u_b.reshape(-1)
    B = post.F @ np.linalg.solve(post.Q0, post.F.T)
    R = np.diag(post.sigma**2)
    grid, nlls = np.exp(np.linspace(math.log(PRIOR_RANGE[0]), math.log(PRIOR_RANGE[1]), 61)), []
    for s in grid:
        try:
            cf = cho_factor(s * s * B + R)
        except np.linalg.LinAlgError:
            nlls.append(math.inf)
            continue
        nlls.append(float(d @ cho_solve(cf, d)) + 2.0 * float(np.sum(np.log(np.diag(cf[0])))))
    nlls = np.array(nlls)
    if not np.any(np.isfinite(nlls)):
        return 1.0 if upper is None else (1.0, PRIOR_RANGE[1])
    best = int(np.argmin(nlls))
    if upper is None:
        return float(grid[best])
    # the largest s still within ``upper`` of the best -2 log likelihood: what the readings cannot rule out
    inside = np.nonzero(nlls <= nlls[best] + upper)[0]
    return float(grid[best]), float(grid[inside.max()])
