"""Where should the next sensor go? Candidates scored on the posterior of the current fit.

A new sensor reads the field at the same times as the others, so it adds a block ``F_c`` of rows (one per
reading time) to the data. Strategies (``STRATEGIES``):

- ``window`` (default): the smallest predicted relative L2 error after the update over the time levels the
  readings cover (before the first reading the field is a backward extrapolation no sensor can fix);
- ``aopt``: the same over the whole field (t = 0 included);
- ``dopt``: greedy D-optimal, the largest ``log det(I + F_c C F_c' / sigma^2)`` (information gain);
- ``sigma_min``: the largest smallest singular value of the prior-whitened data matrix on the ``r_need``
  leading prior field directions (the worst-determined direction gets better);
- ``qdeim``: Q-DEIM, column-pivoted QR (``scipy.linalg.qr``) of the leading posterior field directions at the
  candidates: the first pivot;
- ``maxvar``: the largest posterior variance at the candidate (averaged over the reading times).

Every recommendation comes with what it predicts: the posterior error before and after, and the smallest
whitened singular value before and after, computed before anyone measures.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.linalg import qr, solve_triangular

from .identifiability import Posterior

STRATEGIES = ("aopt", "window", "dopt", "sigma_min", "qdeim", "maxvar")
STRATEGY_NAMES = {"aopt": "全场预测误差最小", "window": "观测时段内预测误差最小", "dopt": "D 最优（信息增益最大）", "sigma_min": "最小奇异值最大",
                  "qdeim": "Q-DEIM 列主元", "maxvar": "后验方差最大"}
CANDIDATES = 99


@dataclass
class Recommendation:
    x: float
    strategy: str
    predicted_before: float
    predicted_after: float
    sigma_min_before: float
    sigma_min_after: float
    scores: np.ndarray  # one per candidate (larger is better)
    candidates: np.ndarray

    def text(self) -> str:
        return (f"建议下一个传感器放在 x = {self.x:.3g}（{STRATEGY_NAMES[self.strategy]}）："
                f"预测误差 {self.predicted_before:.3g} → {self.predicted_after:.3g}，"
                f"最弱方向的奇异值 {self.sigma_min_before:.3g} → {self.sigma_min_after:.3g}")


def candidates(post: Posterior, existing: np.ndarray, count: int = CANDIDATES) -> np.ndarray:
    """Interior positions on an even grid, without those within half a fine-grid step of a sensor."""
    a, b = post.x[0], post.x[-1]
    xs = a + (b - a) * np.arange(1, count + 1) / (count + 1)
    h = post.x[1] - post.x[0]
    if existing.size:
        far = np.min(np.abs(xs[:, None] - np.asarray(existing)[None, :]), axis=1) > 0.5 * h
        xs = xs[far]
    return xs


def _whitened(post: Posterior):
    L = np.linalg.cholesky(post.Q0)
    S = solve_triangular(L, (post.F / post.sigma[:, None]).T, lower=True).T  # R^-1/2 F L^-T
    return L, S


def _directions(post: Posterior, L: np.ndarray, r: int) -> np.ndarray:
    """The r leading prior field directions, in whitened coordinates (right singular vectors of G L^-T)."""
    _, _, vt = np.linalg.svd(solve_triangular(L, post.G.T, lower=True).T, full_matrices=False)
    return vt[:max(1, r)].T


def _sigma_min(S: np.ndarray, V: np.ndarray) -> float:
    """The smallest singular value of the data along the directions V: 0 when fewer readings than directions
    (some direction is then invisible; v3.1.1: svd returned the smallest of the few nonzero ones instead)."""
    M = S @ V if S.size else np.zeros((0, V.shape[1]))
    if M.shape[0] < M.shape[1]:
        return 0.0
    return float(np.linalg.svd(M, compute_uv=False)[-1])


DEFAULT_STRATEGY = "window"


def recommend(post: Posterior, mean: np.ndarray, obs, strategy: str = DEFAULT_STRATEGY, r_need: int | None = None,
              count: int = CANDIDATES, report: Posterior | None = None) -> Recommendation:
    """The best candidate position for one more sensor, read at the times the others are read.

    ``post`` scores the candidates (the fit's own posterior); ``report``, when given, is the posterior whose
    predicted errors before and after are reported (the verdict's, so the numbers match it).
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {', '.join(STRATEGIES)}")
    existing = np.unique(np.round(obs.coords[:, 0], 12))
    times = np.unique(np.round(obs.times, 12))
    xs = candidates(post, existing, count)
    if xs.size == 0:  # v3.1.1: argmax of nothing
        raise ValueError("每个候选位置旁边都已经有传感器了：没有可以再补测的位置")
    sigma = float(np.median(post.sigma))
    blocks = [post.readings_matrix([xc], times) for xc in xs]
    L, S = _whitened(post)
    r = r_need if r_need is not None else S.shape[0] // max(times.size, 1) + 1
    V = _directions(post, L, min(max(1, r), post.Q0.shape[0]))
    if strategy == "aopt":
        scores = np.array([-post.predicted_error(mean, post.updated(Fc, sigma)) for Fc in blocks])
    elif strategy == "window":
        start = float(times.min())
        scores = np.array([-post.window_error(mean, start, post.updated(Fc, sigma)) for Fc in blocks])
    elif strategy == "dopt":
        scores = np.array([float(np.linalg.slogdet(np.eye(Fc.shape[0]) + Fc @ post.C @ Fc.T / sigma**2)[1])
                           for Fc in blocks])
    elif strategy == "maxvar":
        scores = np.array([float(np.trace(Fc @ post.C @ Fc.T)) / Fc.shape[0] for Fc in blocks])
    elif strategy == "sigma_min":
        scores = np.array([_sigma_min(np.vstack([S, solve_triangular(L, (Fc / sigma).T, lower=True).T]), V)
                           for Fc in blocks])
    else:  # qdeim: pivoted QR of the leading posterior directions at the candidates (time-averaged readings)
        mid = np.array([Fc.mean(axis=0) for Fc in blocks])  # (candidates, m)
        w, vecs = np.linalg.eigh(post.C)
        top = vecs[:, ::-1][:, :V.shape[1]] * np.sqrt(np.maximum(w[::-1][:V.shape[1]], 0.0))
        _, _, piv = qr((mid @ top).T, pivoting=True, mode="economic")
        scores = np.zeros(xs.size)
        scores[piv] = -np.arange(piv.size, dtype=float)  # first pivot best
    best = int(np.argmax(scores))
    shown = report or post
    Fb = shown.readings_matrix([xs[best]], times)
    sig = float(np.median(shown.sigma))
    L2, S2 = _whitened(shown)
    V2 = _directions(shown, L2, V.shape[1])
    S_after = np.vstack([S2, solve_triangular(L2, (Fb / sig).T, lower=True).T])
    return Recommendation(float(xs[best]), strategy, shown.predicted_error(mean),
                          shown.predicted_error(mean, shown.updated(Fb, sig)),
                          _sigma_min(S2, V2), _sigma_min(S_after, V2), scores, xs)


def random_positions(post: Posterior, obs, k: int, seed: int = 0) -> np.ndarray:
    """``k`` random candidate positions (the baseline a recommendation must beat)."""
    xs = candidates(post, np.unique(np.round(obs.coords[:, 0], 12)))
    return np.random.default_rng(seed).choice(xs, size=min(k, xs.size), replace=False)


def finite(v: float) -> bool:
    return v is not None and math.isfinite(v)
