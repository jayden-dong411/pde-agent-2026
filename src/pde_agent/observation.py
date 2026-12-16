"""Sparse observations: sensor readings, the observation operator H, sensor splits and file import.

An ``ObservationSet`` holds M readings ``y_k`` of the field at points ``(x_k, t_k)``
(``t`` is None for a steady field or a single time). ``y = H u + noise``, where
``u`` is the field on a grid and ``H`` a sparse M x N matrix of interpolation
weights: linear in x, and linear in t between the grid's time levels.

Readings come from files (``from_csv``, ``from_json``) or, for exams, from a
hidden reference field sampled at a sensor layout (``sample``); see ``da_exam``.
Splits go by sensor position, never by reading, so a left-out sensor tests how
the reconstruction does where nobody measured.
"""

from __future__ import annotations

import csv
import io
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator

import numpy as np
import scipy.sparse as sparse

LAYOUTS = ("uniform", "random", "eccentric", "occluded")


@dataclass
class ObservationSet:
    """Sensor readings ``values[k]`` at ``coords[k]`` (shape (M, dim)) and ``times[k]`` (or None)."""

    coords: np.ndarray
    values: np.ndarray
    times: np.ndarray | None = None
    noise_std: float | np.ndarray = 0.0
    variables: tuple[str, ...] = ("u",)
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        coords = np.asarray(self.coords, dtype=float)
        if coords.ndim == 1:
            coords = coords[:, None]
        if coords.ndim != 2 or coords.shape[0] == 0:
            raise ValueError("coords must have shape (M, dim) with M >= 1")
        values = np.asarray(self.values, dtype=float).reshape(-1)
        if values.size != coords.shape[0]:
            raise ValueError(f"{coords.shape[0]} sensor coordinates but {values.size} values")
        if not (np.all(np.isfinite(coords)) and np.all(np.isfinite(values))):
            raise ValueError("observation coordinates and values must be finite")
        times = None
        if self.times is not None:
            times = np.asarray(self.times, dtype=float).reshape(-1)
            if times.size != values.size or not np.all(np.isfinite(times)):
                raise ValueError("times must be finite, one per value")
        noise = np.asarray(self.noise_std, dtype=float)
        if noise.ndim not in (0, 1) or (noise.ndim == 1 and noise.size != values.size) or np.any(noise < 0) \
                or not np.all(np.isfinite(noise)):
            raise ValueError("noise_std must be a non-negative number or one per value")
        self.coords, self.values, self.times = coords, values, times
        self.noise_std = float(noise) if noise.ndim == 0 else noise
        self.variables = tuple(self.variables)

    def __len__(self) -> int:
        return self.values.size

    @property
    def dim(self) -> int:
        return self.coords.shape[1]

    def sigma(self) -> np.ndarray:
        """Noise standard deviation per reading."""
        return np.broadcast_to(np.asarray(self.noise_std, dtype=float), self.values.shape).copy()

    def sensors(self) -> np.ndarray:
        """The distinct sensor positions, shape (S, dim), sorted."""
        return np.unique(np.round(self.coords, 12), axis=0)

    def sensor_index(self) -> np.ndarray:
        """For each reading, the index of its sensor in ``sensors()``."""
        positions = self.sensors()
        _, index = np.unique(np.round(self.coords, 12), axis=0, return_inverse=True)
        assert positions.shape[0] == index.max() + 1
        return index.reshape(-1)

    def subset(self, keep: np.ndarray) -> ObservationSet:
        keep = np.asarray(keep)
        noise = self.noise_std if np.ndim(self.noise_std) == 0 else np.asarray(self.noise_std)[keep]
        return ObservationSet(self.coords[keep], self.values[keep], None if self.times is None else self.times[keep],
                              noise, self.variables, dict(self.meta))

    def to_dict(self) -> dict:
        out = {"x": self.coords[:, 0].tolist(), "values": self.values.tolist(),
               "noise_std": self.noise_std if np.ndim(self.noise_std) == 0 else np.asarray(self.noise_std).tolist()}
        if self.dim > 1:
            out["y"] = self.coords[:, 1].tolist()
        if self.times is not None:
            out["t"] = self.times.tolist()
        return out

    def to_csv(self) -> str:
        buf = io.StringIO()
        writer = csv.writer(buf)
        sigma = self.sigma()
        names = ["x", "y", "z"][:self.dim] + (["t"] if self.times is not None else []) + ["value", "sigma"]
        writer.writerow(names)
        for k in range(len(self)):
            row = list(self.coords[k]) + ([self.times[k]] if self.times is not None else []) + [self.values[k], sigma[k]]
            writer.writerow([repr(float(v)) for v in row])
        return buf.getvalue()


# --- import ------------------------------------------------------------------------------------------------


_ALIASES = {"x": "x", "y": "y", "z": "z", "t": "t", "time": "t", "value": "value", "values": "value", "u": "value",
            "sigma": "sigma", "std": "sigma", "noise_std": "sigma"}


def from_records(rows: list[dict], noise_std: float | None = None) -> ObservationSet:
    """Readings from dicts with keys x (and y, t), value (or u), and an optional sigma."""
    if not rows:
        raise ValueError("no observations")
    clean = []
    for row in rows:
        named = {}
        for key, value in row.items():
            name = _ALIASES.get(str(key).strip().lower())
            if name is not None and value not in (None, ""):
                named[name] = float(value)
        if "x" not in named or "value" not in named:
            raise ValueError(f"each observation needs x and value, got {sorted(row)}")
        clean.append(named)
    # a column that only some rows fill is an error, never silently dropped (v3.1.1: a partial y or sigma
    # column used to turn 2-D readings into 1-D ones, or throw away every given sigma)
    for name, what in (("t", "a time t"), ("y", "a coordinate y"), ("z", "a coordinate z"), ("sigma", "a sigma")):
        if any(name in r for r in clean) and not all(name in r for r in clean):
            raise ValueError(f"either every observation has {what} or none has")
    has_y = "y" in clean[0]
    has_z = "z" in clean[0]
    if has_z and not has_y:
        raise ValueError("a coordinate z needs y as well")
    has_t = "t" in clean[0]
    coords = np.array([[r["x"]] + ([r["y"]] if has_y else []) + ([r["z"]] if has_z else []) for r in clean])
    sigma: float | np.ndarray
    if "sigma" in clean[0]:
        sigma = np.array([r["sigma"] for r in clean])
    else:
        sigma = 0.0 if noise_std is None else float(noise_std)
    return ObservationSet(coords, [r["value"] for r in clean], np.array([r["t"] for r in clean]) if has_t else None,
                          sigma)


def from_csv(path_or_text: str | Path, noise_std: float | None = None) -> ObservationSet:
    """A CSV with a header row: ``x[,y][,t],value[,sigma]``, from a file or as text.

    Text from outside (the web page) goes to ``from_csv_text``: here a one-line string naming a file is read
    as that file."""
    if _is_path(path_or_text):
        return from_csv_text(Path(path_or_text).read_text(encoding="utf-8"), noise_std)
    return from_csv_text(str(path_or_text), noise_std)


def from_csv_text(text: str, noise_std: float | None = None) -> ObservationSet:
    """CSV readings given as text, never a file name: what a request body holds (v3.1.1: the web page's CSV box
    went through ``from_csv``, so a one-line path in it was read from the disk)."""
    reader = csv.DictReader(io.StringIO(str(text)))
    try:
        rows = list(reader)
    except csv.Error as exc:
        raise ValueError(f"cannot read CSV: {exc}") from exc
    try:
        return from_records(rows, noise_std)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"bad observation CSV: {exc}") from exc


def from_json(path_or_data, noise_std: float | None = None) -> ObservationSet:
    """JSON as columns ``{"x": [...], "t": [...], "values": [...], "noise_std": s}`` or a list of records."""
    data = path_or_data
    if isinstance(data, (str, Path)):
        data = json.loads(Path(data).read_text(encoding="utf-8") if _is_path(data) else data)
    if isinstance(data, dict) and "observations" in data:
        data = data["observations"]
    if isinstance(data, list):
        return from_records(data, noise_std)
    if not isinstance(data, dict) or "x" not in data:
        raise ValueError("observation JSON needs columns x, values (and t) or a list of records")
    values = data.get("values", data.get("value", data.get("u")))
    x = np.asarray(data["x"], dtype=float)
    # a null column counts as absent (v3.1.1)
    coords = np.stack([x, np.asarray(data["y"], dtype=float)], axis=1) if data.get("y") is not None else x[:, None]
    sigma = next((data[k] for k in ("noise_std", "sigma") if data.get(k) is not None),
                 noise_std if noise_std is not None else 0.0)
    return ObservationSet(coords, values, data.get("t"), sigma)


def load(path: str | Path, noise_std: float | None = None) -> ObservationSet:
    path = Path(path)
    if path.suffix.lower() == ".json":
        return from_json(path, noise_std)
    return from_csv(path, noise_std)


def _is_path(value) -> bool:
    if isinstance(value, Path):
        return True
    return "\n" not in str(value) and len(str(value)) < 4096 and Path(str(value)).is_file()


# --- the observation operator ------------------------------------------------------------------------------


def _linear_weights(nodes: np.ndarray, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Left node index and weight of the right node for linear interpolation (points clipped to the nodes)."""
    points = np.clip(points, nodes[0], nodes[-1])
    left = np.clip(np.searchsorted(nodes, points, side="right") - 1, 0, nodes.size - 2)
    w = (points - nodes[left]) / (nodes[left + 1] - nodes[left])
    return left, w


def operator(x: np.ndarray, obs: ObservationSet, times: np.ndarray | None = None) -> sparse.csr_matrix:
    """``H``: the readings as linear combinations of a field on nodes ``x`` (1-D).

    With ``times`` the field is a space-time array ``u[n, i]`` (time level n, node i) flattened row by row,
    and readings interpolate linearly in t as well. Readings outside the grid are clipped to its edge,
    so sensors must lie in the domain (``check_inside``).
    """
    x = np.asarray(x, dtype=float)
    if obs.dim != 1:
        raise ValueError("only 1-D observation operators so far")
    if x.size < 2:
        raise ValueError("the grid needs at least two nodes")
    m = len(obs)
    left, w = _linear_weights(x, obs.coords[:, 0])
    rows = np.repeat(np.arange(m), 2)
    if times is None:
        cols = np.stack([left, left + 1], axis=1).reshape(-1)
        vals = np.stack([1 - w, w], axis=1).reshape(-1)
        return sparse.csr_matrix((vals, (rows, cols)), shape=(m, x.size))
    times = np.asarray(times, dtype=float)
    if obs.times is None:
        raise ValueError("a space-time field needs observation times")
    if times.size < 2:
        raise ValueError("need at least two time levels")
    level, s = _linear_weights(times, obs.times)
    nx = x.size
    cols, vals = [], []
    for dn, ws in ((0, 1 - s), (1, s)):
        for di, wx in ((0, 1 - w), (1, w)):
            cols.append((level + dn) * nx + left + di)
            vals.append(ws * wx)
    rows = np.tile(np.arange(m), 4)
    return sparse.csr_matrix((np.concatenate(vals), (rows, np.concatenate(cols))), shape=(m, times.size * nx))


def check_inside(obs: ObservationSet, domain: list[tuple[float, float]], t_final: float | None = None) -> None:
    for d, (a, b) in enumerate(domain[:obs.dim]):
        span = b - a
        if np.any(obs.coords[:, d] < a - 1e-9 * span) or np.any(obs.coords[:, d] > b + 1e-9 * span):
            raise ValueError(f"sensor outside the domain [{a}, {b}]")
    if obs.times is not None and t_final is not None:
        if np.any(obs.times < -1e-9 * t_final) or np.any(obs.times > t_final * (1 + 1e-9)):
            raise ValueError(f"observation time outside [0, {t_final}]")


# --- splits by sensor --------------------------------------------------------------------------------------


def split_loso(obs: ObservationSet) -> Iterator[tuple[ObservationSet, ObservationSet]]:
    """Leave one sensor out: (training readings, readings of the left-out sensor), one pair per sensor.

    With a single sensor there is no split (nothing would be left to train on): no pairs."""
    index = obs.sensor_index()
    if index.max() + 1 < 2:
        return
    for s in range(index.max() + 1):
        yield obs.subset(index != s), obs.subset(index == s)


def k_fold_sensors(obs: ObservationSet, k: int = 5, seed: int = 0) -> Iterator[tuple[ObservationSet, ObservationSet]]:
    """K folds over sensors (all readings of a sensor go to the same fold)."""
    index = obs.sensor_index()
    count = index.max() + 1
    if count < 2:  # one sensor: no fold could train on anything
        return
    k = max(2, min(int(k), count))
    order = np.random.default_rng(seed).permutation(count)
    folds = np.array_split(order, k)
    for fold in folds:
        held = np.isin(index, fold)
        yield obs.subset(~held), obs.subset(held)


# --- sampling a reference field ----------------------------------------------------------------------------


def layout(kind: str, m: int, domain: tuple[float, float] = (0.0, 1.0), seed: int = 0,
           gap: tuple[float, float] = (0.35, 0.75), corner: float = 0.3) -> np.ndarray:
    """Sensor positions inside (a, b), never on the boundary (boundary data are known).

    ``uniform``: equally spaced; ``random``: uniform at random; ``eccentric``: all in the first ``corner``
    of the interval; ``occluded``: equally spaced over the interval without the ``gap`` (as fractions).
    """
    a, b = domain
    span = b - a
    if m < 1:
        raise ValueError("need at least one sensor")
    if kind == "uniform":
        s = (np.arange(m) + 1) / (m + 1)
    elif kind == "random":
        s = np.sort(np.random.default_rng(seed).uniform(0.03, 0.97, m))
    elif kind == "eccentric":
        s = corner * (np.arange(m) + 1) / (m + 1)
    elif kind == "occluded":
        lo, hi = gap
        free = lo + (1 - hi)
        u = (np.arange(m) + 1) / (m + 1) * free
        s = np.where(u < lo, u, u + (hi - lo))
    else:
        raise ValueError(f"layout must be one of {LAYOUTS}")
    return a + span * s


def sample(field_fn: Callable[[np.ndarray, np.ndarray], np.ndarray], positions: np.ndarray,
           times: np.ndarray | None, noise_std: float, seed: int = 0) -> ObservationSet:
    """Readings of ``field_fn(x, t)`` at every sensor and time, plus Gaussian noise of std ``noise_std``."""
    positions = np.asarray(positions, dtype=float)
    if times is None:
        xs, ts = positions, None
        clean = np.asarray(field_fn(xs, np.zeros_like(xs)), dtype=float)
    else:
        grid_t, grid_x = np.meshgrid(np.asarray(times, dtype=float), positions, indexing="ij")
        xs, ts = grid_x.reshape(-1), grid_t.reshape(-1)
        clean = np.asarray(field_fn(xs, ts), dtype=float)
    noise = np.random.default_rng(seed + 7919).normal(0.0, noise_std, clean.shape) if noise_std > 0 else 0.0
    return ObservationSet(xs[:, None], clean + noise, ts, float(noise_std))


def relative_l2(u: np.ndarray, reference: np.ndarray) -> float:
    """``||u - ref|| / ||ref||`` over all points (absolute if the reference is ~0)."""
    diff = float(np.linalg.norm(np.asarray(u, dtype=float) - np.asarray(reference, dtype=float)))
    scale = float(np.linalg.norm(np.asarray(reference, dtype=float)))
    return diff / scale if scale > 1e-300 else diff


def finite(value: float) -> float | None:
    return value if value is not None and math.isfinite(value) else None
