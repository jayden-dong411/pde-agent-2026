"""Find an unknown coefficient from sparse readings, with an honest interval (1-D heat diffusivity alpha).

The assimilator gets the equation with a guess of alpha (``problem.coefficients["alpha"]``), the boundary data,
a background guess of the initial data and the readings. Neither alpha nor the initial data are known.

For a fixed alpha the model is linear and Gaussian (as in ``identifiability``): the field is
``u = u_b(alpha) + G(alpha) d``, with ``u_b`` the background initial data run forward by Crank-Nicolson
(boundary data and source included), ``G`` the propagator and ``d`` the unknown correction to the interior
initial data, prior ``N(0, s^2 Q0^-1)`` (the H1 prior of MF-VarDA). The readings are then Gaussian with mean
``H u_b(alpha)`` and covariance ``S = s^2 F Q0^-1 F' + R`` (``F = H G``), so the initial data integrate out
exactly and the likelihood of alpha is a closed form. The prior scale ``s`` is profiled out (maximised over a
log grid for every alpha), which gives the profile likelihood of alpha:

    -2 log L(alpha) = min_s [ d' S^-1 d + log det S ]        (d = y - H u_b(alpha))

- the estimate is its minimiser (a log grid over ``RANGE`` x the guess, refined by a parabola);
- the 95% likelihood interval is ``{alpha: -2 log L(alpha) - min <= 3.84}`` (Wilks); if it reaches the end of
  the searched range, alpha is not pinned down by these readings;
- the Fisher interval comes from the curvature of the same curve at the minimum (in log alpha):
  ``exp(log alpha_hat +- 1.96 / sqrt(I))``;
- "near steady sampling": when the readings, at the estimate, differ from the quasi-steady field (the steady
  state for the boundary data and source at each reading time) by less than ``STEADY_SIGNAL`` noise std, the
  readings hardly see the transient that carries alpha, and the answer says so.

The state is ``identified`` (closed interval, max/min of the interval within ``WIDE``), ``weak`` (closed but
wide, or near steady) or ``unidentifiable`` (the interval is open: the readings cannot bound alpha).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import solve_triangular
from scipy.linalg.lapack import dgttrf, dgttrs
from scipy.optimize import brentq, minimize_scalar

from .assimilate import DEFAULTS, _scale, grid, prior_weights, sigma_readings
from .identifiability import PRIOR_RANGE, propagator
from .observation import ObservationSet, check_inside, operator
from .problem import PDEProblem

CHI2_95 = 3.841458820694124  # chi-square(1) 95% quantile: the likelihood-ratio threshold
Z_95 = 1.959963984540054
RANGE = 10.0  # alpha is searched over [guess / RANGE, guess * RANGE]
POINTS = 121  # log grid over that range
WIDE = 2.0  # a closed interval with hi / lo above this is called weak
STEADY_SIGNAL = 3.0  # transient signal (rms over the readings, in noise std) below which sampling is near steady
NT = 128  # time steps of the fine grid used here (the CN time error must stay below the noise)

IDENTIFIED, WEAK, UNIDENTIFIABLE = "identified", "weak", "unidentifiable"
STATE_NAMES = {IDENTIFIED: "可辨识", WEAK: "弱可辨识", UNIDENTIFIABLE: "不可辨识"}


@dataclass
class Inversion:
    """The answer for alpha: estimate, intervals, the likelihood curve and the reconstruction at the estimate."""

    alpha: float
    interval: tuple[float, float]  # 95% likelihood-ratio interval (an end at the search range when open)
    fisher: tuple[float, float]  # 95% interval from the curvature at the minimum
    closed: tuple[bool, bool]  # whether each end of the likelihood interval was found inside the range
    state: str
    reasons: list[str]
    signal: float  # rms over the readings of (fit - quasi-steady field) / noise
    misfit: float  # rms of (H u - y) / sigma at the estimate
    prior_scale: float
    guess: float
    near_steady: bool  # the readings hardly see the transient
    inflate: float  # the sandwich factor the intervals were widened by (1: none)
    grid: np.ndarray = field(repr=False)  # alpha values searched
    curve: np.ndarray = field(repr=False)  # -2 log L at each (minus its minimum)
    x: np.ndarray | None = field(default=None, repr=False)
    times: np.ndarray | None = field(default=None, repr=False)
    u: np.ndarray | None = field(default=None, repr=False)  # posterior mean field at the estimate

    def covers(self, alpha: float, which: str = "likelihood") -> bool:
        lo, hi = self.interval if which == "likelihood" else self.fisher
        return lo <= alpha <= hi

    def text(self) -> str:
        lo, hi = self.interval
        flo, fhi = self.fisher
        ends = ("" if self.closed[0] else "≤") + f"{lo:.4g}", ("" if self.closed[1] else "≥") + f"{hi:.4g}"
        lines = [f"α ≈ {self.alpha:.4g}（猜测值 {self.guess:.4g}）：{STATE_NAMES[self.state]}",
                 f"  95% 似然区间 [{ends[0]}, {ends[1]}]；Fisher 区间 [{flo:.4g}, {fhi:.4g}]",
                 f"  瞬态信号 {self.signal:.3g}σ；读数拟合 {self.misfit:.3g}σ"]
        lines += [f"  · {r}" for r in self.reasons]
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {"alpha": self.alpha, "interval": list(self.interval), "fisher": list(self.fisher),
                "closed": list(self.closed), "state": self.state, "reasons": self.reasons, "signal": self.signal,
                "misfit": self.misfit, "prior_scale": self.prior_scale, "guess": self.guess,
                "near_steady": self.near_steady, "inflate": self.inflate}


def cn_forward(view: PDEProblem, x: np.ndarray, times: np.ndarray, alpha: float, u0: np.ndarray) -> np.ndarray:
    """The heat equation run from ``u0`` by Crank-Nicolson on the grid (boundary data and source included)."""
    nx, m = x.size, x.size - 2
    h = x[1] - x[0]
    g, f = view.fn("boundary_value"), view.fn("source")
    a, b = view.domain[0]

    def ends(t):
        return np.asarray(g(np.array([a, b]), 0.0, t), dtype=float) * np.ones(2)

    def source(t):
        return np.asarray(f(x[1:-1], 0.0, t), dtype=float) * np.ones(m)

    out = np.empty((times.size, nx))
    u = np.array(u0, dtype=float)
    u[[0, -1]] = ends(times[0])
    out[0] = u
    factors, last = None, None
    for n in range(1, times.size):
        dt = times[n] - times[n - 1]
        c = alpha * dt / (2 * h * h)
        if last is None or not math.isclose(c, last):
            *factors, _info = dgttrf(np.full(m - 1, -c), np.full(m, 1 + 2 * c), np.full(m - 1, -c))
            last = c
        new_ends = ends(times[n])
        rhs = u[1:-1] + c * (u[:-2] - 2 * u[1:-1] + u[2:]) + 0.5 * dt * (source(times[n - 1]) + source(times[n]))
        rhs[0] += c * new_ends[0]
        rhs[-1] += c * new_ends[1]
        inner, _info = dgttrs(*factors, rhs)
        u = np.concatenate([[new_ends[0]], inner, [new_ends[1]]])
        out[n] = u
    return out


def quasi_steady(view: PDEProblem, x: np.ndarray, times: np.ndarray, alpha: float) -> np.ndarray:
    """At each time level, the steady state for that time's boundary data and source: alpha u_xx + f = 0."""
    m, h = x.size - 2, x[1] - x[0]
    g, f = view.fn("boundary_value"), view.fn("source")
    a, b = view.domain[0]
    *factors, _info = dgttrf(np.full(m - 1, 1.0), np.full(m, -2.0), np.full(m - 1, 1.0))
    out = np.empty((times.size, x.size))
    for n, t in enumerate(times):
        e = np.asarray(g(np.array([a, b]), 0.0, t), dtype=float) * np.ones(2)
        rhs = -h * h * np.asarray(f(x[1:-1], 0.0, t), dtype=float) * np.ones(m) / alpha
        rhs[0] -= e[0]
        rhs[-1] -= e[1]
        inner, _info = dgttrs(*factors, rhs)
        out[n] = np.concatenate([[e[0]], inner, [e[1]]])
    return out


def _check(problem: PDEProblem, obs: ObservationSet) -> PDEProblem:
    view = problem.for_solver()  # never the exact solution
    if view.kind != "heat" or view.dim != 1 or view.boundary != "dirichlet" or not view.time_dependent:
        raise ValueError("alpha inversion so far takes 1-D heat problems with Dirichlet boundaries")
    if not view.coefficients.get("alpha", 1.0) > 0:  # the guess: the search runs in log alpha around it (v3.1.1)
        raise ValueError("the guessed diffusivity alpha must be positive")
    if obs.dim != 1 or obs.times is None:
        raise ValueError("readings need x and t")
    check_inside(obs, view.domain, view.t_final)
    if not view.has_field("initial"):
        raise ValueError("needs a background guess of the initial data (problem.initial)")
    return view


class _Model:
    """Everything that does not depend on alpha, and the profile likelihood at one alpha."""

    def __init__(self, view: PDEProblem, obs: ObservationSet, opts: dict):
        self.view, self.obs, self.opts = view, obs, opts
        self.x, self.times = grid(view, opts["n"], opts["nt"])
        self.u0 = _initial_on(view, self.x)
        self.H = operator(self.x, obs, self.times)
        self.scale = _scale(self.u0, obs.values)
        self.sigma = sigma_readings(obs, self.scale, opts)
        w0, smooth, _faint, D1 = prior_weights(self.x, self.times.size, self.scale, opts)
        D = D1.toarray()[:, 1:-1]
        self.Q0 = w0**2 * np.eye(self.x.size - 2) + smooth**2 * (D.T @ D)
        self.Q0_inv = np.linalg.inv(self.Q0)
        self.L = np.linalg.cholesky(self.Q0)
        self.scales = np.exp(np.linspace(math.log(PRIOR_RANGE[0]), math.log(PRIOR_RANGE[1]), 41))
        self.logdet_R = 2.0 * float(np.sum(np.log(self.sigma)))

    def parts(self, alpha: float):
        """The model at alpha: background field, propagator, F = H G, innovations d, and the prior-whitened data
        matrix's thin SVD (``R^-1/2 F L^-T = U diag(sv) W'`` with ``Q0 = L L'``): ``K = U diag(sv^2) U'``."""
        u_b = cn_forward(self.view, self.x, self.times, alpha, self.u0)
        G = propagator(self.x, self.times, alpha)
        F = np.asarray(self.H @ G)
        d = self.obs.values - self.H @ u_b.reshape(-1)
        A = solve_triangular(self.L, (F / self.sigma[:, None]).T, lower=True).T
        U, sv, _ = np.linalg.svd(A, full_matrices=False)
        dw = d / self.sigma
        proj = U.T @ dw
        rest = max(float(dw @ dw - proj @ proj), 0.0)  # the part of the innovations no direction reaches
        return u_b, G, F, d, sv**2, U, proj, rest

    def nll(self, alpha: float) -> tuple[float, float]:
        """-2 log L profiled over the prior scale, and the maximising scale."""
        *_, lam, _U, proj, rest = self.parts(alpha)

        def value(log_s):
            s2 = np.exp(2.0 * np.atleast_1d(log_s))[:, None]
            return np.sum(proj**2 / (s2 * lam + 1.0) + np.log(s2 * lam + 1.0), axis=1) + rest + self.logdet_R

        logs = np.log(self.scales)
        vals = value(logs)
        k = int(np.argmin(vals))
        if 0 < k < logs.size - 1:  # the scale is continuous: refine between the neighbours
            best = minimize_scalar(lambda v: float(value(v)[0]), bounds=(logs[k - 1], logs[k + 1]),
                                   method="bounded", options={"xatol": 1e-6})
            if best.fun < vals[k]:
                return float(best.fun), float(math.exp(best.x))
        return float(vals[k]), float(self.scales[k])

    def score_variance(self, alpha: float, s: float, h: float = 1e-3) -> float:
        """Variance over the reading noise alone of the score d(log L)/d(log alpha) at (alpha, s), the initial
        correction held at its estimate: ``a' R a + tr(M R M R) / 2`` with ``M = S^-1 S' S^-1``,
        ``a = S^-1 mu' + M m`` and ``m`` the fitted signal of the correction."""
        def moments(a):
            _u_b, _G, F, d, *_ = self.parts(a)
            S = s * s * (F @ self.Q0_inv @ F.T) + np.diag(self.sigma**2)
            return self.obs.values - d, S, F

        mu, S, F = moments(alpha)
        mu_p, S_p, _ = moments(alpha * math.exp(h))
        mu_m, S_m, _ = moments(alpha * math.exp(-h))
        dmu, dS = (mu_p - mu_m) / (2 * h), (S_p - S_m) / (2 * h)
        Sinv = np.linalg.inv(S)
        r = self.obs.values - mu
        m = s * s * (F @ (self.Q0_inv @ (F.T @ (Sinv @ r))))  # the correction's fitted signal
        M = Sinv @ dS @ Sinv
        a = Sinv @ dmu + M @ m
        R = self.sigma**2
        MR = M * R[None, :]
        return float(a @ (R * a) + 0.5 * np.sum(MR * MR.T))

    def fit(self, alpha: float, s: float):
        """Posterior mean field at (alpha, s) and its reading misfit."""
        u_b, G, F, d, lam, U, proj, _rest = self.parts(alpha)
        dw = d / self.sigma
        Sinv_d = (dw - U @ (s * s * lam / (s * s * lam + 1.0) * proj)) / self.sigma  # S^-1 d
        corr = s * s * (self.Q0_inv @ (F.T @ Sinv_d))
        u = u_b + (G @ corr).reshape(u_b.shape)
        misfit = float(np.sqrt(np.mean(((self.H @ u.reshape(-1)) - self.obs.values) ** 2 / self.sigma**2)))
        return u, misfit


def _initial_on(view: PDEProblem, x: np.ndarray) -> np.ndarray:
    return np.asarray(view.fn("initial")(x, 0.0, 0.0), dtype=float) * np.ones_like(x)


def _crossing(theta: np.ndarray, curve: np.ndarray, k: int, step: int, excess, level: float) -> tuple[float, bool]:
    """Walk from the minimum k in direction ``step`` to the first grid cell where the curve passes ``level``, then
    find the crossing in that cell by root finding on ``excess`` (the curve minus the level, in log alpha)."""
    j = k
    while 0 <= j + step < theta.size:
        if curve[j + step] > level:
            a, b = sorted((theta[j], theta[j + step]))
            try:
                return float(brentq(excess, a, b, xtol=1e-6)), True
            except ValueError:  # no sign change after all (the cell's inner end moved): linear estimate
                c0, c1 = curve[j], curve[j + step]
                w = (level - c0) / (c1 - c0) if c1 != c0 else 0.0
                return float(theta[j] + w * (theta[j + step] - theta[j])), True
        j += step
    return float(theta[j]), False


def fisher_interval(t_hat: float, sd: float) -> tuple[float, float]:
    """exp(t_hat -+ Z_95 sd): the Fisher 95% interval for alpha from log alpha's estimate and std. exp overflows
    past ~709: a log-interval that wide is no interval at all, (0, inf) (v3.1.1: OverflowError)."""
    if math.isfinite(sd) and abs(t_hat) + Z_95 * sd < 700.0:
        return math.exp(t_hat - Z_95 * sd), math.exp(t_hat + Z_95 * sd)
    return 0.0, math.inf


def invert_alpha(problem: PDEProblem, obs: ObservationSet, options: dict | None = None,
                 search: tuple[float, float] | None = None, points: int = POINTS) -> Inversion:
    """Estimate alpha from the readings with 95% likelihood and Fisher intervals (see the module notes).

    ``search`` overrides the searched range (default: the problem's alpha / RANGE to x RANGE).
    """
    view = _check(problem, obs)
    opts = {**DEFAULTS, "nt": NT, **(options or {})}
    guess = float(view.coefficients.get("alpha", 1.0))
    lo, hi = search or (guess / RANGE, guess * RANGE)
    lo, hi = float(lo), float(hi)
    if not (math.isfinite(lo) and math.isfinite(hi) and 0 < lo < hi):
        raise ValueError(f"the search range needs 0 < lo < hi, got ({lo}, {hi})")
    model = _Model(view, obs, opts)
    theta = np.linspace(math.log(lo), math.log(hi), int(points))
    values = np.array([model.nll(math.exp(t))[0] for t in theta])
    k = int(np.argmin(values))
    # refine: a finer grid over the neighbouring cells, then the minimiser of the curve between them
    if 0 < k < theta.size - 1:
        fine = np.linspace(theta[k - 1], theta[k + 1], 9)[1:-1]
        fv = np.array([model.nll(math.exp(t))[0] for t in fine])
        theta, uniq = np.unique(np.concatenate([theta, fine]), return_index=True)
        values = np.concatenate([values, fv])[uniq]
        k = int(np.argmin(values))
    t_hat = float(theta[k])
    if 0 < k < theta.size - 1:
        opt = minimize_scalar(lambda t: model.nll(math.exp(t))[0], bounds=(theta[k - 1], theta[k + 1]),
                              method="bounded", options={"xatol": 1e-5})
        if opt.fun <= values[k]:
            t_hat = float(opt.x)
    best, s_hat = model.nll(math.exp(t_hat))
    if best <= float(values.min()) and not np.any(np.isclose(theta, t_hat, rtol=0.0, atol=1e-12)):
        # the minimiser itself joins the curve: the crossings are searched from a point where the curve is 0,
        # never from a grid point that is already above the level (a sharp likelihood narrower than half a grid
        # cell used to give an inverted interval, lo > hi; v3.1.1)
        at = int(np.searchsorted(theta, t_hat))
        theta, values = np.insert(theta, at, t_hat), np.insert(values, at, best)
    best = min(best, float(values.min()))
    curve = values - best
    k = int(np.argmin(np.abs(theta - t_hat)))

    # the curvature at the minimum: a parabola fitted (least squares) to the curve near the minimum, or a
    # symmetric difference when too few points lie there
    inside = curve <= CHI2_95
    if np.count_nonzero(inside) >= 5:
        coef = np.polyfit(theta[inside] - t_hat, curve[inside], 2)
        curvature = 2.0 * coef[0]
    else:
        h = 0.02
        vp, vm = model.nll(math.exp(t_hat + h))[0], model.nll(math.exp(t_hat - h))[0]
        curvature = (vp - 2 * best + vm) / (h * h)
    # robust (sandwich) correction: the likelihood treats the initial correction as random, but it is one fixed
    # field; the spread of the score over the reading noise alone (B) can exceed the curvature (A), and the
    # intervals widen by B / A (never narrow)
    info_a = curvature / 2.0
    info_b = model.score_variance(math.exp(t_hat), s_hat)
    inflate = max(1.0, info_b / info_a) if info_a > 1e-12 and math.isfinite(info_b) else 1.0
    level = CHI2_95 * inflate

    def excess(t):
        return model.nll(math.exp(t))[0] - best - level

    t_lo, closed_lo = _crossing(theta, curve, k, -1, excess, level)
    t_hi, closed_hi = _crossing(theta, curve, k, +1, excess, level)
    sd = math.sqrt(inflate / info_a) if info_a > 1e-12 else math.inf
    fisher = fisher_interval(t_hat, sd)
    alpha_hat = math.exp(t_hat)
    u, misfit = model.fit(alpha_hat, s_hat)
    steady = quasi_steady(view, model.x, model.times, alpha_hat)
    signal = float(np.sqrt(np.mean(((model.H @ (u - steady).reshape(-1)) / model.sigma) ** 2)))
    interval = (math.exp(t_lo), math.exp(t_hi))
    reasons: list[str] = []
    if signal < STEADY_SIGNAL:
        reasons.append(f"近稳态采样，α 不可辨识：读数和准稳态场只差 {signal:.2g} 倍噪声，看不到携带 α 的瞬态")
    if not (closed_lo and closed_hi):
        side = "两" if not (closed_lo or closed_hi) else ("上" if not closed_hi else "下")
        reasons.append(f"似然区间的{side}端一直开到搜索范围边界（{lo:.3g} 到 {hi:.3g}）：读数界定不了 α")
        state = UNIDENTIFIABLE
    elif signal < STEADY_SIGNAL or interval[1] / interval[0] > WIDE:
        if interval[1] / interval[0] > WIDE:
            reasons.append(f"区间上下端相差 {interval[1] / interval[0]:.2g} 倍，偏宽")
        state = WEAK
    else:
        state = IDENTIFIED
        reasons.append(f"似然区间两端都闭合，宽度 ±{50 * (interval[1] / interval[0] - 1):.2g}%")
    return Inversion(alpha_hat, interval, fisher, (closed_lo, closed_hi), state, reasons, signal, misfit, s_hat,
                     guess, signal < STEADY_SIGNAL, inflate, np.exp(theta), curve, model.x, model.times, u)
