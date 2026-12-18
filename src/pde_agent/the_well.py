"""Read The Well's ``rayleigh_benard`` HDF5 files (optional dependency ``h5py``), and write small files in the same
layout from the own solver (for tests and for the cloud CI, which cannot download the 12 GB of data).

Layout (as in The Well): ``t0_fields/buoyancy`` and ``t0_fields/pressure`` of shape (trajectories, times, nx, ny),
``t1_fields/velocity`` (trajectories, times, nx, ny, 2), ``dimensions/time``, ``dimensions/x``, ``dimensions/y``,
``scalars/Rayleigh``, ``scalars/Prandtl``. The box is 0 <= x < 4 (periodic), 0 <= y <= 1.

The y coordinate: the files list y as uniform, but the data sit on Chebyshev nodes (Dedalus' grid). With the listed
uniform y, the velocity's divergence on real frames is about 36% of its scale; on Chebyshev-Gauss nodes about 0.3%.
``y_nodes`` picks the node set by that test, from the data, unless the caller fixes it.

The plate buoyancies are part of the experiment's set-up; they are read off the t = 0 frame, which is the conducting
profile plus 1e-3 noise (a straight-line fit of its horizontal mean, extrapolated to the plates).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .boussinesq import Channel, chebyshev_gauss

LX, LY = 4.0, 1.0
NODE_KINDS = ("chebyshev", "lobatto", "uniform")


def _h5py():
    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("reading The Well needs h5py: pip install h5py (or pip install -e '.[well]')") from exc
    return h5py


def nodes(kind: str, ny: int, Ly: float = LY) -> np.ndarray:
    if kind == "chebyshev":
        return chebyshev_gauss(ny, Ly)
    if kind == "lobatto":
        return Ly * 0.5 * (1 - np.cos(math.pi * np.arange(ny) / (ny - 1)))
    if kind == "uniform":
        return np.linspace(0.0, Ly, ny)
    raise ValueError(f"y nodes must be one of {NODE_KINDS}")


def divergence(u: np.ndarray, v: np.ndarray, y: np.ndarray, Lx: float = LX) -> float:
    """rms of du/dx + dv/dy relative to rms |grad u| (x spectral, y second-order on the given nodes)."""
    nx = u.shape[0]
    k = 2 * math.pi / Lx * np.fft.rfftfreq(nx, 1.0 / nx)
    ux = np.fft.irfft(1j * k[:, None] * np.fft.rfft(u, axis=0), n=nx, axis=0)
    vy = np.gradient(v, y, axis=1)
    uy = np.gradient(u, y, axis=1)
    div = ux + vy
    scale = np.sqrt(np.mean(ux**2) + np.mean(vy**2) + np.mean(uy**2))
    return float(np.sqrt(np.mean(div[:, 2:-2] ** 2)) / max(scale, 1e-300))


@dataclass
class WellFile:
    path: Path
    Ra: float
    Pr: float
    trajectories: int
    times: np.ndarray
    nx: int
    ny: int

    def __str__(self) -> str:
        dt_str = f"Δt={self.times[1] - self.times[0]:g}" if self.times.size >= 2 else "单帧"
        return (f"{self.path.name}: Ra={self.Ra:g}, Pr={self.Pr:g}, {self.trajectories} 条轨迹，"
                f"{self.times.size} 帧（{dt_str}），网格 {self.nx}×{self.ny}")


def _scalar(f, name: str, fallback: float | None) -> float | None:
    for key in (f"scalars/{name}", name):
        if key in f:
            return float(np.asarray(f[key][()]).reshape(-1)[0])
    if name in f.attrs:
        return float(np.asarray(f.attrs[name]).reshape(-1)[0])
    return fallback


def open_file(path: str | Path) -> WellFile:
    """The file's parameters (Ra and Pr from ``scalars``, else from the file name) and sizes."""
    h5py = _h5py()
    path = Path(path).expanduser()
    m = re.search(r"Rayleigh_([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)_Prandtl_([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)",
                  path.stem)
    with h5py.File(path, "r") as f:
        shape = f["t0_fields/buoyancy"].shape
        times = np.asarray(f["dimensions/time"][()], dtype=float) if "dimensions/time" in f else 0.25 * np.arange(shape[1])
        Ra = _scalar(f, "Rayleigh", None)
        if Ra is None and m:
            Ra = float(m.group(1))
        Pr = _scalar(f, "Prandtl", None)
        if Pr is None and m:
            Pr = float(m.group(2))
    if Ra is None or Pr is None:
        raise ValueError(f"{path.name}: no Rayleigh/Prandtl in scalars or in the file name")
    return WellFile(path, Ra, Pr, int(shape[0]), times, int(shape[2]), int(shape[3]))


def read(path: str | Path, trajectory: int, frames: slice | list | np.ndarray, velocity: bool = True) -> dict:
    """b (and u, v) of one trajectory at the given time indices: arrays (frames, nx, ny), float64."""
    h5py = _h5py()
    with h5py.File(Path(path).expanduser(), "r") as f:
        index = np.atleast_1d(np.arange(f["t0_fields/buoyancy"].shape[1])[frames])
        uniq, inv = np.unique(index, return_inverse=True)
        out = {"index": index, "b": np.asarray(f["t0_fields/buoyancy"][trajectory, uniq], dtype=float)[inv]}
        if velocity:
            vel = np.asarray(f["t1_fields/velocity"][trajectory, uniq], dtype=float)[inv]
            out["u"], out["v"] = vel[..., 0], vel[..., 1]
    return out


def y_nodes(path: str | Path, trajectory: int = 0, frame: int | None = None, kind: str | None = None) -> tuple[np.ndarray, str, dict]:
    """The y nodes of the data: ``kind`` if given, else the node set on which a late frame's velocity is closest to
    divergence free. Returns (nodes, kind, divergence by kind)."""
    info = open_file(path)
    if kind is not None:
        return nodes(kind, info.ny), kind, {}
    frame = info.times.size - 1 if frame is None else frame
    data = read(path, trajectory, [frame])
    scores = {k: divergence(data["u"][0], data["v"][0], nodes(k, info.ny)) for k in NODE_KINDS}
    best = min(scores, key=scores.get)
    return nodes(best, info.ny), best, scores


def plates(b0: np.ndarray, y: np.ndarray, Ly: float = LY) -> tuple[float, float]:
    """Plate buoyancies from the conducting t = 0 frame: a straight-line fit of its horizontal mean."""
    profile = np.asarray(b0, dtype=float).mean(axis=0)
    slope, intercept = np.polyfit(y, profile, 1)
    return float(intercept), float(intercept + slope * Ly)


# --- small files in the same layout, from the own solver ------------------------------------------------------


def write_synthetic(path: str | Path, Ra: float = 1e6, Pr: float = 1.0, trajectories: int = 1, frames: int = 161,
                    dt: float = 0.25, nx: int = 128, ny: int = 65, out_ny: int = 64, seed: int = 40,
                    delta_b: float = 1.0) -> Path:
    """Run the own Boussinesq solver on a finer grid (``nx`` x ``ny``) from The Well's initial condition and store
    b, u, v (and p = 0: not computed) on Chebyshev-Gauss nodes in y, in The Well's layout. ``delta_b`` is the
    bottom plate's buoyancy. This stands in for The Well where the data cannot be downloaded; it shares the
    solver family with the LF model (only finer), so it is an easier exam than the real files."""
    h5py = _h5py()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ch = Channel(nx, ny, Ra, Pr, LX, LY, bottom=delta_b * LY, top=0.0)
    y_out = chebyshev_gauss(out_ny, LY)
    times = dt * np.arange(frames)
    b = np.zeros((trajectories, frames, nx, out_ny), dtype=np.float32)
    vel = np.zeros((trajectories, frames, nx, out_ny, 2), dtype=np.float32)
    for k in range(trajectories):
        states = ch.run(ch.perturbed((), seed + k), times)
        for i, s in enumerate(states):
            f = ch.fields(s)
            for name, target in (("b", b[k, i]), ("u", vel[k, i, ..., 0]), ("v", vel[k, i, ..., 1])):
                target[...] = np.stack([np.interp(y_out, ch.y, row) for row in f[name]])
    with h5py.File(path, "w") as f:
        f.attrs["dataset_name"] = "rayleigh_benard (synthetic, pde-agent own solver)"
        f.create_dataset("t0_fields/buoyancy", data=b)
        f.create_dataset("t0_fields/pressure", data=np.zeros_like(b))
        f.create_dataset("t1_fields/velocity", data=vel)
        f.create_dataset("dimensions/time", data=times)
        f.create_dataset("dimensions/x", data=np.arange(nx) * LX / nx)
        f.create_dataset("dimensions/y", data=np.linspace(0.0, LY, out_ny))  # listed uniform, as The Well does
        f.create_dataset("scalars/Rayleigh", data=Ra)
        f.create_dataset("scalars/Prandtl", data=Pr)
    return path
