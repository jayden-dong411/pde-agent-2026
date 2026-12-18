"""2-D Rayleigh-Benard convection (Boussinesq), the low-fidelity model of v3.2.0. numpy only, no Dedalus.

    b_t + u . grad b = kappa lap b
    w_t + u . grad w = nu lap w + b_x            (w = v_x - u_y, the vorticity)
    lap psi = -w,   u = psi_y,   v = -psi_x      (divergence free by construction)

on 0 <= x < Lx (periodic) and 0 <= y <= Ly between two no-slip plates held at b = ``bottom`` and b = ``top``;
``kappa = (Ra Pr)^-1/2`` and ``nu = (Ra / Pr)^-1/2`` as in The Well's ``rayleigh_benard``.

Discretisation: Fourier in x (2/3 dealiasing), second-order finite differences in y on nodes clustered towards
the plates (both plates are nodes). Time: Crank-Nicolson for diffusion and Adams-Bashforth 2 for advection and
buoyancy; tridiagonal solves per Fourier mode. The wall vorticity follows Thom's formula
``w_wall = -2 psi_1 / h^2`` taken implicitly (an influence-matrix 2 x 2 solve per mode): the lagged version is
unstable once the diffusion number near the clustered plates exceeds about one.

Every array may carry leading batch axes (an ensemble): physical fields are ``(..., nx, ny)``, x-spectral ones
``(..., nx // 2 + 1, ny)``, normalised so that mode 0 is the horizontal mean.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
from scipy import fft as sfft

DEFAULT = {"Ra": 1e6, "Pr": 1.0, "Lx": 4.0, "Ly": 1.0, "bottom": 1.0, "top": 0.0}


def coefficients(problem_or_dict) -> dict:
    """The flow's parameters from a problem's coefficients (``Ra``, ``Pr``, plate buoyancies ``bottom``/``top``)
    and domain. Returns kappa and nu too."""
    c = dict(getattr(problem_or_dict, "coefficients", problem_or_dict) or {})
    domain = getattr(problem_or_dict, "domain", None)
    Lx = float(domain[0][1] - domain[0][0]) if domain else float(c.get("Lx", DEFAULT["Lx"]))
    Ly = float(domain[1][1] - domain[1][0]) if domain else float(c.get("Ly", DEFAULT["Ly"]))
    Ra, Pr = float(c.get("Ra", DEFAULT["Ra"])), float(c.get("Pr", DEFAULT["Pr"]))
    if not (math.isfinite(Ra) and Ra > 0 and math.isfinite(Pr) and Pr > 0 and math.isfinite(Lx) and Lx > 0
            and math.isfinite(Ly) and Ly > 0):
        raise ValueError("Ra, Pr, Lx and Ly must be finite and positive")
    return {"Ra": Ra, "Pr": Pr, "Lx": Lx, "Ly": Ly, "kappa": (Ra * Pr) ** -0.5, "nu": (Ra / Pr) ** -0.5,
            "bottom": float(c.get("bottom", DEFAULT["bottom"] * Ly)), "top": float(c.get("top", DEFAULT["top"]))}


def wall_nodes(ny: int, Ly: float = 1.0, cluster: float = 0.6) -> np.ndarray:
    """ny nodes from 0 to Ly, a blend of uniform and Chebyshev-Lobatto spacing (``cluster`` = share of the latter)."""
    s = np.linspace(0.0, 1.0, ny)
    return Ly * ((1 - cluster) * s + cluster * 0.5 * (1 - np.cos(math.pi * s)))


def chebyshev_gauss(ny: int, Ly: float = 1.0) -> np.ndarray:
    """Chebyshev-Gauss nodes on (0, Ly), ascending (Dedalus' Chebyshev grid: no node on the plates)."""
    j = np.arange(ny)
    return Ly * 0.5 * (1 - np.cos(math.pi * (j + 0.5) / ny))


@dataclass
class State:
    """Buoyancy and vorticity, x-spectral (``(..., nk, ny)``), plus the last advection terms (for AB2)."""

    b: np.ndarray
    w: np.ndarray
    t: float = 0.0
    last: tuple | None = field(default=None, repr=False)

    def copy(self) -> State:
        last = None if self.last is None else (self.last[0].copy(), self.last[1].copy(), float(self.last[2]))
        return State(self.b.copy(), self.w.copy(), float(self.t), last)


class Channel:
    """The grid, the operators and the time stepper."""

    def __init__(self, nx: int, ny: int, Ra: float = DEFAULT["Ra"], Pr: float = DEFAULT["Pr"], Lx: float = 4.0,
                 Ly: float = 1.0, bottom: float | None = None, top: float = 0.0, cluster: float = 0.6,
                 smagorinsky: float = 0.0, prandtl_t: float = 1.0):
        if nx < 8 or nx % 2 or ny < 8:
            raise ValueError("need an even nx >= 8 and ny >= 8")
        self.nx, self.ny, self.Lx, self.Ly = int(nx), int(ny), float(Lx), float(Ly)
        self.Ra, self.Pr = float(Ra), float(Pr)
        if not (math.isfinite(self.Ra) and self.Ra > 0 and math.isfinite(self.Pr) and self.Pr > 0
                and math.isfinite(self.Lx) and self.Lx > 0 and math.isfinite(self.Ly) and self.Ly > 0
                and math.isfinite(cluster) and 0.0 <= cluster <= 1.0):
            raise ValueError("Ra, Pr, Lx, Ly must be positive and 0 <= cluster <= 1")
        self.kappa, self.nu = (self.Ra * self.Pr) ** -0.5, (self.Ra / self.Pr) ** -0.5
        self.bottom = float(self.Ly if bottom is None else bottom)
        self.top = float(top)
        self.x = np.arange(nx) * self.Lx / nx
        self.y = wall_nodes(ny, self.Ly, cluster)
        self.nk = nx // 2 + 1
        self.k = 2 * math.pi / self.Lx * np.arange(self.nk)
        self.dealias = np.arange(self.nk) * 3 < self.nx
        h = np.diff(self.y)
        hm, hp = h[:-1], h[1:]  # spacing below and above every interior node
        self.d2 = np.stack([2 / (hm * (hm + hp)), -2 / (hm * hp), 2 / (hp * (hm + hp))])  # (3, ny - 2)
        self.d1 = np.stack([-hp / (hm * (hm + hp)), (hp - hm) / (hm * hp), hm / (hp * (hm + hp))])
        self.h_wall = (h[0], h[-1])
        self._factors: dict = {}
        # v3.4.0: Smagorinsky eddy viscosity nu_t = (C delta)^2 |S| (eddy diffusivity nu_t / prandtl_t), explicit,
        # for a coarse grid at a Ra whose boundary layers and plumes it cannot hold. 0 = off (a plain DNS model).
        self.cs, self.prandtl_t = float(smagorinsky), float(prandtl_t)
        if self.cs < 0 or self.prandtl_t <= 0:
            raise ValueError("smagorinsky must be >= 0 and prandtl_t > 0")
        self.h = h
        self.vol = np.zeros(ny)
        self.vol[1:-1] = 0.5 * (hm + hp)
        rows = self.vol.copy()
        rows[0], rows[-1] = h[0], h[-1]
        self.delta = np.sqrt(self.Lx / self.nx * rows)  # filter width of every row: sqrt(dx dy)

    @classmethod
    def for_problem(cls, nx: int, ny: int, problem_or_dict) -> Channel:
        c = coefficients(problem_or_dict)
        return cls(nx, ny, c["Ra"], c["Pr"], c["Lx"], c["Ly"], c["bottom"], c["top"])

    # --- transforms and derivatives ------------------------------------------------------------------------

    def spectral(self, f: np.ndarray) -> np.ndarray:
        return sfft.rfft(f, axis=-2) / self.nx

    def physical(self, F: np.ndarray) -> np.ndarray:
        return sfft.irfft(F * self.nx, n=self.nx, axis=-2)

    def dy(self, f: np.ndarray) -> np.ndarray:
        """d/dy at the interior nodes (zero rows at the plates)."""
        out = np.zeros_like(f)
        out[..., 1:-1] = self.d1[0] * f[..., :-2] + self.d1[1] * f[..., 1:-1] + self.d1[2] * f[..., 2:]
        return out

    def dy_wall(self, f: np.ndarray) -> np.ndarray:
        """d/dy everywhere, one-sided second order at the plates (for the velocity u = psi_y)."""
        out = self.dy(f)
        y = self.y
        for j, (a, b, c) in ((0, (0, 1, 2)), (-1, (-1, -2, -3))):
            y0, y1, y2 = y[a], y[b], y[c]
            w1 = (y2 - y0) / ((y1 - y0) * (y2 - y1))
            w2 = -(y1 - y0) / ((y2 - y0) * (y2 - y1))
            w0 = -(w1 + w2)
            out[..., j] = w0 * f[..., a] + w1 * f[..., b] + w2 * f[..., c]
        return out

    def dx(self, F: np.ndarray) -> np.ndarray:
        """d/dx of an x-spectral field, returned physical."""
        return self.physical(1j * self.k[:, None] * F)

    # --- tridiagonal solves per Fourier mode -------------------------------------------------------------

    def _factor(self, key, diag_shift: np.ndarray, scale: float):
        """Thomas factors of ``diag_shift[k] - scale * D2`` on the interior nodes, one system per mode k."""
        if key in self._factors:
            return self._factors[key]
        n = self.ny - 2
        lower = -scale * self.d2[0][None, :].repeat(self.nk, 0)
        upper = -scale * self.d2[2][None, :].repeat(self.nk, 0)
        diag = diag_shift[:, None] - scale * self.d2[1][None, :]
        cp = np.zeros((self.nk, n))
        den = np.zeros((self.nk, n))
        den[:, 0] = diag[:, 0]
        cp[:, 0] = upper[:, 0] / den[:, 0]
        for j in range(1, n):
            den[:, j] = diag[:, j] - lower[:, j] * cp[:, j - 1]
            cp[:, j] = upper[:, j] / den[:, j]
        out = (lower, upper, cp, den)
        if len(self._factors) > 64:
            self._factors.clear()
        self._factors[key] = out
        return out

    def _solve(self, factors, rhs: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        """Solve on the interior with wall values ``lo``/``hi`` (shape (..., nk)); returns all ny rows."""
        lower, upper, cp, den = factors
        n = self.ny - 2
        r = rhs[..., 1:-1].copy()
        r[..., 0] -= lower[:, 0] * lo
        r[..., -1] -= upper[:, -1] * hi
        d = np.empty_like(r)
        d[..., 0] = r[..., 0] / den[:, 0]
        for j in range(1, n):
            d[..., j] = (r[..., j] - lower[:, j] * d[..., j - 1]) / den[:, j]
        out = np.empty(rhs.shape, dtype=np.result_type(rhs, float))
        out[..., 0], out[..., -1] = lo, hi
        x = d[..., -1]
        out[..., -2] = x
        for j in range(n - 2, -1, -1):
            x = d[..., j] - cp[:, j] * x
            out[..., j + 1] = x
        return out

    def _lap(self, F: np.ndarray) -> np.ndarray:
        """lap of an x-spectral field at the interior nodes (zero at the plates)."""
        out = np.zeros_like(F)
        out[..., 1:-1] = (self.d2[0] * F[..., :-2] + self.d2[1] * F[..., 1:-1] + self.d2[2] * F[..., 2:]
                          - self.k[:, None] ** 2 * F[..., 1:-1])
        return out

    def streamfunction(self, W: np.ndarray) -> np.ndarray:
        """psi with lap psi = -w, psi = 0 on the plates."""
        f = self._factor(("psi",), self.k**2, 1.0)  # (k^2 - D2) psi = w
        zero = np.zeros(W.shape[:-1], dtype=W.dtype)
        return self._solve(f, W, zero, zero)

    def velocity(self, W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(u, v) in physical space from the x-spectral vorticity."""
        P = self.streamfunction(W)
        u = self.dy_wall(self.physical(P))
        v = -self.dx(P)
        u[..., 0] = u[..., -1] = 0.0
        return u, v

    # --- the model ---------------------------------------------------------------------------------------

    def conduction(self, batch: tuple = ()) -> State:
        """The motionless conducting state (linear buoyancy between the plates)."""
        prof = self.bottom + (self.top - self.bottom) * self.y / self.Ly
        b = np.broadcast_to(prof, batch + (self.nx, self.ny)).copy()
        return State(self.spectral(b), np.zeros(batch + (self.nk, self.ny), dtype=complex))

    def from_fields(self, b: np.ndarray, w: np.ndarray, t: float = 0.0) -> State:
        return State(self.spectral(np.asarray(b, dtype=float)) * self.dealias[:, None],
                     self.spectral(np.asarray(w, dtype=float)) * self.dealias[:, None], t)

    def eddy_viscosity(self, P: np.ndarray, u: np.ndarray | None = None, v: np.ndarray | None = None) -> np.ndarray:
        """nu_t = (C delta)^2 |S| in physical space, |S| = sqrt(2 S_ij S_ij) from the stream function."""
        if u is None or v is None:
            u, v = self.dy_wall(self.physical(P)), -self.dx(P)
            u[..., 0] = u[..., -1] = 0.0
        ux = self.dx(self.spectral(u))
        S = np.sqrt(4 * ux**2 + (self.dy_wall(u) + self.dx(self.spectral(v))) ** 2)  # v_y = -u_x
        return (self.cs * self.delta) ** 2 * S

    def _eddy(self, nut: np.ndarray, f: np.ndarray, F: np.ndarray) -> np.ndarray:
        """div(nut grad f): spectral in x, conservative fluxes between the y nodes (zero rows at the plates)."""
        tx = self.dx(self.spectral(nut * self.dx(F)))
        flux = 0.5 * (nut[..., 1:] + nut[..., :-1]) * (f[..., 1:] - f[..., :-1]) / self.h
        ty = np.zeros_like(f)
        ty[..., 1:-1] = (flux[..., 1:] - flux[..., :-1]) / self.vol[1:-1]
        return tx + ty

    def _advection(self, B, W, P):
        u = self.dy_wall(self.physical(P))
        u[..., 0] = u[..., -1] = 0.0
        v = -self.dx(P)
        b, w = self.physical(B), self.physical(W)
        nb = -(u * self.dx(B) + v * self.dy(b))
        nw = -(u * self.dx(W) + v * self.dy(w)) + self.dx(B)
        self.nut_max = 0.0
        if self.cs > 0:
            nut = self.eddy_viscosity(P, u, v)
            self.nut_max = float(np.max(nut))
            nb = nb + self._eddy(nut / self.prandtl_t, b, B)
            nw = nw + self._eddy(nut, w, W)
        mask = self.dealias[:, None]
        NB, NW = self.spectral(nb) * mask, self.spectral(nw) * mask
        NB[..., 0] = NB[..., -1] = 0
        NW[..., 0] = NW[..., -1] = 0
        return NB, NW, float(max(np.max(np.abs(u)), 1e-9)), float(max(np.max(np.abs(v)), 1e-9))

    def cfl_dt(self, state: State, cfl: float = 0.4) -> float:
        P = self.streamfunction(state.w)
        _, _, umax, vmax = self._advection(state.b, state.w, P)
        dx = self.Lx / self.nx
        dy = float(np.min(np.diff(self.y)))
        dt = cfl / (umax / dx + vmax / dy)
        if self.cs > 0:
            if not (self.nut_max >= 0.0):
                return float("nan")
            if self.nut_max > 0:  # the explicit eddy terms: diffusion number <= 0.2
                dt = min(dt, 0.2 * min(dx, dy) ** 2 / (self.nut_max * max(1.0, 1.0 / self.prandtl_t)))
        return dt

    def _wall_basis(self, dt: float):
        """Influence solutions for the implicit Thom condition: the vorticity with wall values (1, 0) and (0, 1)
        and no source, their stream functions, and the 2 x 2 system per mode that makes the wall vorticity
        consistent with the new stream function (``w_wall = -2 psi_1 / h^2`` taken at the new time level)."""
        key = ("basis", round(dt, 14))
        if key in self._factors:
            return self._factors[key]
        factors = self._factor(("w", round(dt, 14)), 1.0 + dt / 2 * self.nu * self.k**2, dt / 2 * self.nu)
        zero = np.zeros(self.nk, dtype=complex)
        one = np.ones(self.nk, dtype=complex)
        rhs = np.zeros((self.nk, self.ny), dtype=complex)
        wa = self._solve(factors, rhs, one, zero)
        wb = self._solve(factors, rhs, zero, one)
        pa, pb = self.streamfunction(wa), self.streamfunction(wb)
        h0, h1 = self.h_wall
        # unknowns (w0, w1):  w0 + 2/h0^2 (w0 pa1 + w1 pb1) = -2/h0^2 psi_p1,  same at the top with row ny - 2
        m = np.empty((self.nk, 2, 2), dtype=complex)
        m[:, 0, 0] = 1 + 2 / h0**2 * pa[:, 1]
        m[:, 0, 1] = 2 / h0**2 * pb[:, 1]
        m[:, 1, 0] = 2 / h1**2 * pa[:, -2]
        m[:, 1, 1] = 1 + 2 / h1**2 * pb[:, -2]
        out = (factors, wa, wb, np.linalg.inv(m))
        self._factors[key] = out
        return out

    def step(self, s: State, dt: float) -> State:
        """One CN-AB2 step (variable-step AB2; AB1 on the first step or when the step jumps > 2x). The wall
        vorticity is solved together with the new stream function (implicit Thom condition), which keeps the
        scheme stable at diffusion numbers far above one near the plates."""
        P = self.streamfunction(s.w)
        NB, NW, _, _ = self._advection(s.b, s.w, P)
        if s.last is not None and s.last[2] > 0.0 and dt / s.last[2] <= 2.0:  # variable-step AB2
            r = dt / s.last[2]
            AB, AW = (1 + r / 2) * NB - r / 2 * s.last[0], (1 + r / 2) * NW - r / 2 * s.last[1]
        else:
            AB, AW = NB, NW
        mask = self.dealias[:, None]
        rhs = s.b + dt / 2 * self.kappa * self._lap(s.b) + dt * AB
        fb = self._factor(("b", round(dt, 14)), 1.0 + dt / 2 * self.kappa * self.k**2, dt / 2 * self.kappa)
        lo = np.zeros(s.b.shape[:-1], dtype=complex)
        hi = lo.copy()
        lo[..., 0], hi[..., 0] = self.bottom, self.top
        b_new = self._solve(fb, rhs, lo, hi) * mask
        fw, wa, wb, inv = self._wall_basis(dt)
        rhs = s.w + dt / 2 * self.nu * self._lap(s.w) + dt * AW
        zero = np.zeros(s.w.shape[:-1], dtype=complex)
        wp = self._solve(fw, rhs, zero, zero)
        pp = self.streamfunction(wp)
        h0, h1 = self.h_wall
        r0, r1 = -2 / h0**2 * pp[..., 1], -2 / h1**2 * pp[..., -2]
        w0 = inv[:, 0, 0] * r0 + inv[:, 0, 1] * r1
        w1 = inv[:, 1, 0] * r0 + inv[:, 1, 1] * r1
        w_new = (wp + w0[..., None] * wa + w1[..., None] * wb) * mask
        return State(b_new, w_new, s.t + dt, (NB, NW, dt))

    def run(self, state: State, times, cfl: float = 0.35, dt_max: float = 0.02, check: int = 8,
            min_ratio: float = 2.0**-8, deadline: float | None = None) -> list[State]:
        """Advance to every one of ``times`` (ascending, >= state.t). The step is re-set from the CFL number
        every ``check`` steps, from a ladder of values (dt_max / 2^(m/4)) so that the tridiagonal factors are
        reused; the last step of an interval lands on its time.

        A run whose CFL step falls below ``min_ratio * dt_max`` is blowing up (its velocity grows without bound
        while still finite) and raises FloatingPointError at once (v3.2.1): before, the step shrank towards zero
        and a batched ensemble with one such member never finished."""
        times_arr = np.atleast_1d(np.asarray(times, dtype=float))
        if times_arr.size:
            if not np.all(np.isfinite(times_arr)):
                raise ValueError("times must be finite")
            if times_arr[0] < state.t - 1e-12 or np.any(np.diff(times_arr) < -1e-12):
                raise ValueError("times must be non-decreasing and >= state.t")
        out, s = [], state.copy()
        count = 0
        dt = None
        for target in times_arr:
            while target - s.t > 1e-12:
                if deadline is not None and count % check == 0 and time.perf_counter() > deadline:
                    raise TimeoutError("the Boussinesq run passed its time budget")
                if dt is None or count % check == 0:
                    cfl_step = self.cfl_dt(s, cfl)
                    if not (cfl_step >= min_ratio * dt_max):  # also catches NaN
                        raise FloatingPointError("the Boussinesq run is blowing up (its time step collapsed)")
                    limit = min(dt_max, cfl_step)
                    m = max(0, math.ceil(4 * math.log2(dt_max / limit) - 1e-9))
                    dt = dt_max / 2 ** (m / 4)
                step = min(dt, target - s.t)
                if target - s.t - step < 0.05 * dt:
                    step = target - s.t
                s = self.step(s, step)
                count += 1
                if count % check == 0 and not (np.all(np.isfinite(s.b)) and np.all(np.isfinite(s.w))):
                    raise FloatingPointError("the Boussinesq run blew up")
            if not (np.all(np.isfinite(s.b)) and np.all(np.isfinite(s.w))):
                raise FloatingPointError("the Boussinesq run blew up")
            s.t = float(target)
            out.append(s.copy())
        return out

    def perturbed(self, batch: tuple, seed: int, size: float = 1e-3) -> State:
        """The conducting state plus damped noise y (Ly - y) eps, as The Well starts its runs."""
        rng = np.random.default_rng(seed)
        s = self.conduction(batch)
        noise = rng.normal(0.0, size, batch + (self.nx, self.ny)) * (self.y * (self.Ly - self.y))
        s.b = s.b + self.spectral(noise) * self.dealias[:, None]
        return s

    def fields(self, s: State) -> dict:
        """Physical b, u, v and the vorticity of a state."""
        u, v = self.velocity(s.w)
        return {"b": self.physical(s.b), "u": u, "v": v, "w": self.physical(s.w)}
