"""Where should the next buoyancy sensor go in Rayleigh-Benard convection? (v3.5.0)

Only the buoyancy b is read; the velocity U = (u, v) is what the filter must infer. A new sensor at ``s`` reads
``b_s`` with noise ``sigma_s``. With the LF ensemble's anomalies, one more scalar reading reduces the velocity's
(localized, area-weighted) total variance by

    G(s) = Cov(U, b_s)^T W Cov(U, b_s) / (Var(b_s) + sigma_s^2)

(the Kalman variance reduction for one observation). ``W`` weights every grid point by its cell area, the
covariance is tapered with the filter's own Gaspari-Cohn localization, and the anomalies come from the filter's
members at the last frame (the verdict speaks about the last frames). ``G`` is reported as a share of the total
velocity variance.

Strategies compared by ``pde-agent eval --da --convection --sensing``:

* ``none``: no new sensor;
* ``random``: a random admissible point;
* ``hole``: the point farthest from every sensor (v3.2.0's advice);
* ``variance``: where the members' velocity disagrees most (v3.2.0's fallback);
* ``gain``: the largest ``G``.

The default advice (``ADVISED``) is the strategy that won the exam, not the one with the nicest theory.

Every strategy draws from the same admissible points: on the LF grid, at least ``PLATE_MARGIN`` of the height
from either plate (the boundary conditions fix b there and no-slip fixes U) and ``MIN_SPACING`` from every
sensor already there.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .convection_da import MIN_SPACING, _distance, _gaspari_cohn, _installable, coverage_gap

STRATEGIES = ("none", "random", "hole", "variance", "gain")
# the advice the agent gives, chosen by the closed-loop exam (``eval --da --convection --sensing``, 12 thin
# layouts at Ra 1e6, 4 sensors added, mean velocity error on the judged frames over two filter seeds):
# none 0.561, random 0.552, gain 0.500, variance 0.470, hole 0.459 (best on 7 of 12). G(s) ranks points by the
# 24-member covariance at the judged frames and did not predict which sensors help: the hole picks, which sit
# at the edge of the thermal boundary layers, had a lower G but helped more. So the agent advises the hole and
# reports G beside it; ``options["sensing"]`` picks another strategy.
ADVISED = "hole"


@dataclass
class SensorChoice:
    strategy: str
    x: float | None
    y: float | None
    gain: float | None = None  # expected share of the velocity variance removed (``gain`` and for comparison)
    why: str = ""

    @property
    def point(self) -> list[float] | None:
        return None if self.x is None else [self.x, self.y]

    def to_dict(self) -> dict:
        return {"strategy": self.strategy, "x": self.x, "y": self.y, "gain": self.gain, "why": self.why}


def cell_weights(ch) -> np.ndarray:
    """Area of every grid point's cell, (nx, ny): uniform in x, half-way to the neighbours in y."""
    y = np.asarray(ch.y, dtype=float)
    edges = np.r_[y[0], 0.5 * (y[1:] + y[:-1]), y[-1]]
    dy = np.diff(edges)
    return np.tile(dy * (ch.Lx / ch.nx), (ch.nx, 1))


def admissible(ch, sensors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Grid points where a new sensor may go, and their flat indices."""
    X, Y = np.meshgrid(ch.x, ch.y, indexing="ij")
    pts = np.c_[X.ravel(), Y.ravel()]
    ok = _installable(ch, pts)
    if len(sensors):
        ok &= _distance(pts, np.asarray(sensors, dtype=float), ch.Lx).min(axis=1) >= MIN_SPACING
    index = np.nonzero(ok)[0]
    return pts[index], index


def _anomalies(ch, frames) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Per frame, the members' anomalies of b, u, v, each (m, nx * ny) in float64."""
    out = []
    for b, u, v in frames:
        m = b.shape[0]
        if m < 2:
            raise ValueError("need at least two members")
        flat = [np.asarray(f, dtype=float).reshape(m, -1) for f in (b, u, v)]
        out.append(tuple(f - f.mean(axis=0) for f in flat))
    return out


def _gain(ch, anomalies, sigma: float, localization: float, points: np.ndarray, index: np.ndarray) -> np.ndarray:
    """Average over the frames of G(s) / total velocity variance, for the candidates ``index``."""
    X, Y = np.meshgrid(ch.x, ch.y, indexing="ij")
    grid = np.c_[X.ravel(), Y.ravel()]
    w = cell_weights(ch).ravel()
    total = np.zeros(index.size)
    for Ab, Au, Av in anomalies:
        m = Ab.shape[0]
        var_u = float(np.sum(w * (Au**2 + Av**2).sum(axis=0)) / (m - 1))
        if var_u <= 0:
            continue
        for start in range(0, index.size, 512):  # (nx * ny, chunk) blocks: bounded memory on 128 x 65
            sl = slice(start, start + 512)
            bs = Ab[:, index[sl]]
            var = (bs**2).sum(axis=0) / (m - 1)
            loc = _gaspari_cohn(_distance(grid, points[sl], ch.Lx) / localization)
            cu = (Au.T @ bs) / (m - 1) * loc
            cv = (Av.T @ bs) / (m - 1) * loc
            denom = var + sigma**2
            numer = (w[:, None] * (cu**2 + cv**2)).sum(axis=0)
            total[sl] += np.divide(numer, denom, out=np.zeros_like(denom, dtype=float), where=denom > 0) / var_u
    return total / max(len(anomalies), 1)


def _assimilate_one(ch, anomalies, k: int, point: np.ndarray, sigma: float, localization: float) -> list:
    """The anomalies after one more (virtual) reading of b at grid point ``k``: a serial square-root update
    (EnSRF), localized like the filter, so the next pick sees what this one already explains."""
    X, Y = np.meshgrid(ch.x, ch.y, indexing="ij")
    grid = np.c_[X.ravel(), Y.ravel()]
    loc = _gaspari_cohn(_distance(grid, point[None, :], ch.Lx)[:, 0] / localization)
    out = []
    for Ab, Au, Av in anomalies:
        m = Ab.shape[0]
        bs = Ab[:, k].copy()
        var = float(bs @ bs) / (m - 1)
        denom = var + sigma**2
        if var <= 0.0 or denom <= 0.0:
            out.append((Ab, Au, Av))
            continue
        alpha = 1.0 / (1.0 + np.sqrt(sigma**2 / denom))
        new = []
        for A in (Ab, Au, Av):
            K = (A.T @ bs) / (m - 1) / denom * loc
            new.append(A - alpha * np.outer(bs, K))
        out.append(tuple(new))
    return out


def expected_gain(ch, frames, sigma: float, localization: float, points: np.ndarray | None = None,
                  index: np.ndarray | None = None) -> np.ndarray:
    """``G(s)`` / total velocity variance, averaged over ``frames`` (a list of (b, u, v) member arrays, or one
    such tuple), for every grid point or for ``index`` into the flat grid (with their ``points``)."""
    if isinstance(frames, tuple):
        frames = [frames]
    X, Y = np.meshgrid(ch.x, ch.y, indexing="ij")
    grid = np.c_[X.ravel(), Y.ravel()]
    if index is None:
        if points is not None:
            raise ValueError("points requires index into the flat grid")
        points = grid
        index = np.arange(grid.shape[0])
    else:
        index = np.asarray(index, dtype=int)
        if points is None:
            points = grid[index]
    return _gain(ch, _anomalies(ch, frames), sigma, localization, points, index)


def plan(strategy: str, ch, sensors: np.ndarray, frames=None, count: int = 1, sigma: float = 0.01,
         localization: float = 0.35, rng: np.random.Generator | None = None) -> list[SensorChoice]:
    """``count`` new sensors by ``strategy``, one after the other: every pick counts the sensors already chosen
    (the spacing rule; ``hole`` the coverage; ``gain`` and ``variance`` the ensemble after a virtual update)."""
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {STRATEGIES}")
    if strategy == "none":
        return []
    if isinstance(frames, tuple):
        frames = [frames]
    if strategy in ("gain", "variance") and not frames:
        raise ValueError(f"the {strategy} strategy needs the members")
    anomalies = _anomalies(ch, frames) if frames else None
    have = np.asarray(sensors, dtype=float).reshape(-1, 2)
    rng = rng or np.random.default_rng()
    picks: list[SensorChoice] = []
    for _ in range(int(count)):
        points, index = admissible(ch, have)
        if index.size == 0:
            break
        gains = _gain(ch, anomalies, sigma, localization, points, index) if anomalies is not None else None
        if strategy == "random":
            j = int(rng.integers(index.size))
            why = "随机选一个可装的位置"
        elif strategy == "hole":
            gap, far = coverage_gap(ch, have)
            if far is None:
                break
            j = int(np.argmin(np.hypot(points[:, 0] - far[0], points[:, 1] - far[1])))
            why = f"补最大的空洞：那里离最近的传感器 {gap:.2f}"
        elif strategy == "variance":
            var = np.zeros(index.size)
            for _, Au, Av in anomalies:
                var += (Au[:, index] ** 2 + Av[:, index] ** 2).sum(axis=0)
            j = int(np.argmax(var))
            why = "速度集合分歧最大的地方"
        else:
            j = int(np.argmax(gains))
            why = f"预计能消掉速度不确定度的 {gains[j]:.1%}（集合协方差估计）"
        point = points[j]
        picks.append(SensorChoice(strategy, float(point[0]), float(point[1]),
                                  None if gains is None else float(gains[j]), why))
        have = np.vstack([have, point])
        if anomalies is not None:
            anomalies = _assimilate_one(ch, anomalies, int(index[j]), point, sigma, localization)
    return picks


def choose(strategy: str, ch, sensors: np.ndarray, frames=None, sigma: float = 0.01, localization: float = 0.35,
           rng: np.random.Generator | None = None) -> SensorChoice:
    """The next sensor by ``strategy``; a ``SensorChoice`` with no position when there is nowhere to put it."""
    if strategy == "none":
        return SensorChoice("none", None, None, why="不补测")
    picks = plan(strategy, ch, sensors, frames, 1, sigma, localization, rng)
    return picks[0] if picks else SensorChoice(strategy, None, None, why="没有可装的位置")
