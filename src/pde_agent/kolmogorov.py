"""2-D Kolmogorov flow in vorticity form, pseudo-spectral (numpy FFT), and its adjoint for assimilation.

    omega_t + u . grad omega = nu lap omega - drag omega + f,     f = -n cos(n y)

on the periodic square [0, 2 pi]^2; u = (psi_y, -psi_x) with lap psi = -omega, so the velocity is divergence
free by construction. ``nu = 1 / Re``. One scalar (the vorticity) carries the whole state, so the problem fits
the single-field ``PDEProblem`` (kind ``kolmogorov``, periodic boundary).

Two time steppers:

- ``Grid.run`` (truth and LF runs): integrating-factor RK4 with the 2/3 dealiasing rule, CFL-limited steps;
- ``Grid.da_step`` / ``Grid.da_vjp`` (the assimilation model): integrating-factor SSP-RK3 with a fixed step,
  and its exact discrete adjoint (vector-Jacobian product), checked against finite differences in the tests.

Everything works on real fields ``w[y, x]`` (shape (n, n), x along the last axis); the spectral transforms are
``rfft2``. Grids of different sizes are related only by spectral truncation or zero padding (``resample``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import fft as sfft

L = 2 * math.pi
DEFAULT = {"Re": 1000.0, "drag": 0.1, "n": 4, "amplitude": 1.0}


def coefficients(problem_or_dict) -> dict:
    """The flow's parameters from a problem's coefficients (``nu`` or ``Re``, ``drag``, forcing wavenumber ``kf``
    (or ``n``), ``amplitude``). The result names the forcing wavenumber ``n``."""
    c = dict(getattr(problem_or_dict, "coefficients", problem_or_dict) or {})
    nu = float(c["nu"]) if "nu" in c else 1.0 / float(c.get("Re", DEFAULT["Re"]))
    forcing = c.get("kf", c.get("n", DEFAULT["n"]))
    return {"nu": nu, "drag": float(c.get("drag", DEFAULT["drag"])), "n": int(forcing),
            "amplitude": float(c.get("amplitude", DEFAULT["amplitude"]))}


@dataclass
class Grid:
    """An n x n periodic grid with the flow's parameters; spectral operators are built once."""

    n: int
    nu: float
    drag: float = DEFAULT["drag"]
    forcing_n: int = DEFAULT["n"]
    amplitude: float = DEFAULT["amplitude"]
    x: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        n = int(self.n)
        self.x = np.arange(n) * L / n
        kx = np.fft.rfftfreq(n, d=1.0 / n)
        ky = np.fft.fftfreq(n, d=1.0 / n)
        self.kx, self.ky = np.meshgrid(kx, ky)  # shapes (n, n//2+1)
        self.k2 = self.kx**2 + self.ky**2
        # the 2/3 rule, on the true wavenumbers: before the Nyquist ones are zeroed below, or the Nyquist row
        # and column (|k| = n/2) would pass as |0| < n/3 and alias back into the resolved band (v3.1.1)
        cut = n / 3.0
        self.dealias = (np.abs(self.kx) < cut) & (np.abs(self.ky) < cut)
        if n % 2 == 0:  # derivatives drop the Nyquist mode, so that they stay exactly skew-adjoint
            self.kx = np.where(np.abs(self.kx) == n // 2, 0.0, self.kx)
            self.ky = np.where(np.abs(self.ky) == n // 2, 0.0, self.ky)
        self.inv_k2 = np.where(self.k2 > 0, 1.0 / np.where(self.k2 > 0, self.k2, 1.0), 0.0)
        self.linear = -self.nu * self.k2 - self.drag
        yy = self.x[:, None] * np.ones((1, n))
        self.force = -self.amplitude * self.forcing_n * np.cos(self.forcing_n * yy)
        self.force_hat = sfft.rfft2(self.force)
        # rfft2 weights: the inner product of real fields as a sum over the half spectrum
        w = np.full(self.kx.shape, 2.0)
        w[:, 0] = 1.0
        if n % 2 == 0:
            w[:, -1] = 1.0
        self.half_weight = w

    @classmethod
    def for_problem(cls, n: int, problem_or_dict) -> Grid:
        c = coefficients(problem_or_dict)
        return cls(int(n), c["nu"], c["drag"], c["n"], c["amplitude"])

    # --- the equation ---------------------------------------------------------------------------------

    def velocity(self, w_hat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        psi = w_hat * self.inv_k2
        u = sfft.irfft2(1j * self.ky * psi, s=(self.n, self.n))
        v = sfft.irfft2(-1j * self.kx * psi, s=(self.n, self.n))
        return u, v

    def advection_hat(self, w_hat: np.ndarray) -> np.ndarray:
        """``-(u . grad omega)`` in spectral space, dealiased, plus the forcing."""
        return self._advect(self._fields(w_hat))

    def cfl_step(self, w: np.ndarray, cfl: float = 0.5) -> float:
        u, v = self.velocity(sfft.rfft2(w))
        speed = max(float(np.max(np.abs(u)) + np.max(np.abs(v))), 1e-6)
        return cfl * (L / self.n) / speed

    def run(self, w0: np.ndarray, times, cfl: float = 0.5, dt_max: float = 0.02) -> np.ndarray:
        """Integrating-factor RK4 from ``w0`` (at times[0]); returns the field at every one of ``times``."""
        times = np.asarray(times, dtype=float)
        w_hat = sfft.rfft2(np.asarray(w0, dtype=float)) * self.dealias
        out = [sfft.irfft2(w_hat, s=(self.n, self.n))]
        t = float(times[0])
        for target in times[1:]:
            while t < target - 1e-12:
                dt = min(self.cfl_step(sfft.irfft2(w_hat, s=(self.n, self.n)), cfl), dt_max, target - t)
                e_half, e_full = np.exp(self.linear * dt / 2), np.exp(self.linear * dt)
                k1 = self.advection_hat(w_hat)
                k2 = self.advection_hat(e_half * (w_hat + dt / 2 * k1))
                k3 = self.advection_hat(e_half * w_hat + dt / 2 * k2)
                k4 = self.advection_hat(e_full * w_hat + dt * e_half * k3)
                w_hat = e_full * w_hat + dt / 6 * (e_full * k1 + 2 * e_half * (k2 + k3) + k4)
                t += dt
                if not np.all(np.isfinite(w_hat)):
                    raise FloatingPointError("the Kolmogorov run blew up")
            out.append(sfft.irfft2(w_hat, s=(self.n, self.n)))
        return np.stack(out)

    # --- the assimilation model: IF-RK3 with a fixed step, and its adjoint --------------------------------
    # The model is a map of real fields; it is carried as their rfft2 (``W = rfft2(w)``) to skip round trips.
    # Its adjoint is taken for the plain dot product of real fields and carried the same way (``Lam =
    # rfft2(lam)``): spectral multipliers that are real and even in k (exp(L dt), the dealiasing mask,
    # (-lap)^-1) are then self-adjoint and derivatives skew, so the transpose of every step is written directly.

    def _fields(self, w_hat: np.ndarray) -> tuple:
        """(u, v, w_x, w_y) in physical space: what the advection and its transpose need at a state."""
        s = (self.n, self.n)
        psi = w_hat * self.inv_k2
        return (sfft.irfft2(1j * self.ky * psi, s=s), sfft.irfft2(-1j * self.kx * psi, s=s),
                sfft.irfft2(1j * self.kx * w_hat, s=s), sfft.irfft2(1j * self.ky * w_hat, s=s))

    def _advect(self, f: tuple) -> np.ndarray:
        u, v, wx, wy = f
        return -sfft.rfft2(u * wx + v * wy) * self.dealias + self.force_hat

    def _advect_vjp(self, f: tuple, lam_hat: np.ndarray) -> np.ndarray:
        """A'(w)^T lam with Lam = P lam:  div(u Lam) + (-lap)^-1 [(Lam w_x)_y - (Lam w_y)_x].

        div(u Lam) is taken as written (not as u . grad Lam): the discrete product rule does not hold, and only
        this form is the exact transpose of the pseudo-spectral advection."""
        u, v, wx, wy = f
        lam = sfft.irfft2(lam_hat * self.dealias, s=(self.n, self.n))
        flux = 1j * self.kx * sfft.rfft2(u * lam) + 1j * self.ky * sfft.rfft2(v * lam)
        q = 1j * self.ky * sfft.rfft2(lam * wx) - 1j * self.kx * sfft.rfft2(lam * wy)
        return flux + q * self.inv_k2

    def da_step(self, w_hat: np.ndarray, dt: float, keep: bool = False):
        """One integrating-factor SSP-RK3 (Shu-Osher) step of the assimilation model on ``W = rfft2(w)``. With
        ``keep``, also returns what the adjoint step needs. (RK3, not Heun: RK2 is unstable for the highest
        resolved modes at the CFL numbers that keep the windows affordable.)"""
        e, eh = np.exp(self.linear * dt), np.exp(self.linear * dt / 2)
        f0 = self._fields(w_hat)
        w1 = e * (w_hat + dt * self._advect(f0))
        f1 = self._fields(w1)
        w2 = 0.75 * eh * w_hat + 0.25 / eh * (w1 + dt * self._advect(f1))
        f2 = self._fields(w2)
        new = self.dealias * (e * w_hat / 3 + 2 / 3 * eh * (w2 + dt * self._advect(f2)))
        return (new, (f0, f1, f2)) if keep else new

    def da_vjp(self, kept, lam_hat: np.ndarray, dt: float) -> np.ndarray:
        """lam^T d(da_step(w))/dw, carried as rfft2: ``kept`` is what ``da_step(..., keep=True)`` returned."""
        f0, f1, f2 = kept
        e, eh = np.exp(self.linear * dt), np.exp(self.linear * dt / 2)
        mu = lam_hat * self.dealias
        grad = e * mu / 3
        lam2 = 2 / 3 * eh * mu
        g2 = lam2 + dt * self._advect_vjp(f2, lam2)
        grad = grad + 0.75 * eh * g2
        lam1 = 0.25 / eh * g2
        g1 = lam1 + dt * self._advect_vjp(f1, lam1)
        lam0 = e * g1
        return grad + lam0 + dt * self._advect_vjp(f0, lam0)

    def advection(self, w: np.ndarray) -> np.ndarray:
        """A(w) = -P[u . grad w] + f, in physical space."""
        return sfft.irfft2(self._advect(self._fields(sfft.rfft2(w))), s=(self.n, self.n))

    def advection_vjp(self, w: np.ndarray, lam: np.ndarray) -> np.ndarray:
        """A'(w)^T lam in physical space."""
        return sfft.irfft2(self._advect_vjp(self._fields(sfft.rfft2(w)), sfft.rfft2(lam)), s=(self.n, self.n))

    # --- transforms between grids and to physical space ----------------------------------------------------

    def to_physical(self, w_hat: np.ndarray) -> np.ndarray:
        return sfft.irfft2(w_hat, s=(self.n, self.n))

    def to_spectral(self, w: np.ndarray) -> np.ndarray:
        return sfft.rfft2(w)


def resample(w: np.ndarray, n: int) -> np.ndarray:
    """A periodic field on another n x n grid by spectral truncation or zero padding (no new information)."""
    w = np.asarray(w, dtype=float)
    m = w.shape[-1]
    if m == n:
        return w.copy()
    src = sfft.rfft2(w)
    dst = np.zeros(w.shape[:-2] + (n, n // 2 + 1), dtype=complex)
    k = min(m, n) // 2  # keep |ky| < k, kx < k
    dst[..., :k, :k] = src[..., :k, :k]
    dst[..., -k + 1:, :k] = src[..., -k + 1:, :k] if k > 1 else dst[..., -k + 1:, :k]
    return sfft.irfft2(dst * (n * n) / (m * m), s=(n, n))


def random_field(n: int, seed: int, peak: float = 4.0, size: float = 1.0) -> np.ndarray:
    """A random smooth vorticity field with its energy around wavenumber ``peak`` (a spin-up start)."""
    rng = np.random.default_rng(seed)
    g = Grid(n, 1e-3)
    k = np.sqrt(g.k2)
    amp = k * np.exp(-((k / peak) ** 2))
    phase = rng.normal(size=g.k2.shape) + 1j * rng.normal(size=g.k2.shape)
    w = sfft.irfft2(amp * phase * g.dealias, s=(n, n))
    return size * w / max(float(np.std(w)), 1e-12)
