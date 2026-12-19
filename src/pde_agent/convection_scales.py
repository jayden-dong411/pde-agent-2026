"""Per-scale verdicts for Rayleigh-Benard reconstructions (v3.9.0).

The v3.2.0 verdict speaks about the whole velocity field over the judged frames (relative L2, tol 0.5). At high
Ra the coarse LF cannot draw the thin plumes, so that verdict refuses every case, although a reconstruction can
still get the quantities a person asks of a convection run right: where the rolls are and how strong, how much
heat goes through, how energetic the flow is. Here each of those gets its own estimate, error estimate and
three-state verdict:

- ``lsc``: the large-scale circulation, the velocity low-passed to the horizontal Fourier modes |k| <= ``LSC_K``
  (wavelengths >= Lx / 2: the roll pattern), relative L2 over the judged frames;
- ``nu``: the Nusselt number over the judged frames, ``1 + <v b> H / (kappa (b_bottom - b_top))`` (volume mean,
  kappa of the true Ra), relative error;
- ``ke``: the kinetic energy ``<u^2 + v^2> / 2`` (volume mean over the judged frames), relative error.

The error estimate of each follows the velocity verdict: ``max(ensemble spread of the quantity x the buoyancy
calibration factor, held-out refit difference)``, both relative to the estimate. Neither sees a bias every
member shares (the LF model's), which is why the verdict also asks whether the LF model runs the true Ra (see
``scale_verdicts``).
"""

from __future__ import annotations

import math

import numpy as np

from .identifiability import CANDIDATE, UNVERIFIED, VERIFIED

LSC_K = 2  # horizontal modes kept for the large-scale circulation (Lx 4: wavelengths >= 2, one roll pair per Ly)
SCALES = ("lsc", "nu", "ke")
TOLS = {"lsc": 0.5, "nu": 0.2, "ke": 0.3}  # chosen before measuring: lsc as the whole field; Nu 20 %; KE 30 % (~15 % in |u|)
NAMES = {"lsc": "大尺度环流", "nu": "Nu（传热）", "ke": "动能", "velocity": "整个速度场"}


def _weights(y: np.ndarray) -> np.ndarray:
    """Trapezoid weights of the (clustered) y nodes, summing to 1."""
    y = np.asarray(y, dtype=float)
    w = np.zeros_like(y)
    h = np.diff(y)
    w[:-1] += h / 2
    w[1:] += h / 2
    return w / w.sum()


def low_pass(f: np.ndarray, k: int = LSC_K) -> np.ndarray:
    """Keep the horizontal Fourier modes |k| <= ``k`` of ``f`` (x is the second-last axis but one: (..., nx, ny))."""
    F = np.fft.rfft(f, axis=-2)
    F[..., k + 1:, :] = 0
    return np.fft.irfft(F, n=f.shape[-2], axis=-2)


def volume_mean(f: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Mean over x (uniform) and y (trapezoid) of fields shaped (..., nx, ny)."""
    return np.tensordot(f.mean(axis=-2), _weights(y), axes=([-1], [0]))


def nusselt(b: np.ndarray, v: np.ndarray, y: np.ndarray, kappa: float, bottom: float, top: float) -> np.ndarray:
    """Nu per frame: 1 + <v b> H / (kappa (bottom - top)) (H = y[-1] - y[0])."""
    H = float(y[-1] - y[0])
    return 1.0 + volume_mean(v * b, y) * H / (kappa * (bottom - top))


def kinetic_energy(u: np.ndarray, v: np.ndarray, y: np.ndarray) -> np.ndarray:
    return 0.5 * volume_mean(u ** 2 + v ** 2, y)


def values(b: np.ndarray, u: np.ndarray, v: np.ndarray, y: np.ndarray, flow: dict) -> dict:
    """The quantities of one set of judged frames ((frames, nx, ny) each): the low-passed velocity, the mean Nu
    and the mean kinetic energy."""
    return {"lsc": np.stack([low_pass(u), low_pass(v)]),
            "nu": float(np.mean(nusselt(b, v, y, flow["kappa"], flow["bottom"], flow["top"]))),
            "ke": float(np.mean(kinetic_energy(u, v, y)))}


def _rel(a, ref) -> float:
    a, ref = np.asarray(a, dtype=float), np.asarray(ref, dtype=float)
    return float(np.sqrt(np.sum((a - ref) ** 2)) / max(np.sqrt(np.sum(ref ** 2)), 1e-300))


def evidence(main: dict, members: list, refits: list[dict], y: np.ndarray, flow: dict,
             calibration: float | None) -> dict:
    """The estimate and error estimate of every quantity. ``main`` is the ensemble mean's (b, u, v) on the
    judged frames, ``members`` the per-frame (b, u, v) of every member on the same frames, ``refits`` the
    held-out refits' means on them; ``calibration`` the buoyancy calibration factor of the velocity verdict."""
    est = values(main["b"], main["u"], main["v"], y, flow)  # of the ensemble mean: what the refits compare
    estimate = {"nu": est["nu"], "ke": est["ke"]}
    out = {}
    cal = 1.0 if calibration is None else max(1.0, float(calibration))
    spread = {k: None for k in SCALES}
    if members:
        b = np.stack([m[0] for m in members], axis=1).astype(float)  # (members, frames, nx, ny)
        u = np.stack([m[1] for m in members], axis=1).astype(float)
        v = np.stack([m[2] for m in members], axis=1).astype(float)
        lu, lv = low_pass(u), low_pass(v)
        var = np.var(lu, axis=0, ddof=1) + np.var(lv, axis=0, ddof=1)
        # est["lsc"] stacks (u, v): 2 x its mean square is the mean of u^2 + v^2, as var sums both
        spread["lsc"] = float(np.sqrt(np.mean(var)) / max(np.sqrt(2.0 * np.mean(est["lsc"] ** 2)), 1e-300))
        # per member, the mean over the judged frames, then the spread across members
        nu_m = np.mean(nusselt(b, v, y, flow["kappa"], flow["bottom"], flow["top"]), axis=1)
        ke_m = np.mean(kinetic_energy(u, v, y), axis=1)
        # the reported Nu and KE are the members' mean: the mean field's own are biased low (averaging members
        # cancels part of the velocity, and of its correlation with b), measured KE x0.2-0.75 on synthetic runs
        estimate = {"nu": float(np.mean(nu_m)), "ke": float(np.mean(ke_m))}
        spread["nu"] = float(np.std(nu_m, ddof=1) / max(abs(estimate["nu"]), 1e-300))
        spread["ke"] = float(np.std(ke_m, ddof=1) / max(abs(estimate["ke"]), 1e-300))
    refit = {k: None for k in SCALES}
    if refits:
        vals = [values(r["b"], r["u"], r["v"], y, flow) for r in refits]
        n = len(vals)
        refit["lsc"] = math.sqrt(sum(np.sum((q["lsc"] - est["lsc"]) ** 2) for q in vals) / n
                                 / max(float(np.sum(est["lsc"] ** 2)), 1e-300))
        for k in ("nu", "ke"):
            refit[k] = math.sqrt(sum((q[k] - est[k]) ** 2 for q in vals) / n) / max(abs(est[k]), 1e-300)
    for k in SCALES:
        parts = [p for p in (None if spread[k] is None else spread[k] * cal, refit[k]) if p is not None]
        out[k] = {"estimate": estimate.get(k), "spread_rel": spread[k], "refit_rel": refit[k],
                  "predicted": max(parts) if parts else None}
    return out


def scale_verdicts(info: dict, tols: dict | None = None, velocity_tol: float | None = None) -> dict:
    """Three states per quantity, the velocity verdict's rules with the quantity's own estimate and tolerance:
    VERIFIED when the innovations are consistent, the sensors cover the box, the held-out buoyancy error is
    within the velocity tolerance and the estimate <= tol / 2; CANDIDATE when consistent and estimate <= tol.
    The estimate cannot see a bias shared by every member: a quantity in ``BIAS_RULE`` (set from the v3.9.0
    calibration) is refused while the LF model does not resolve the true Ra (``model_biased``)."""
    from .convection_da import CONSISTENCY_OK
    from .convection_da import TOL as VTOL

    tols = {**TOLS, **(tols or {})}
    vtol = VTOL if velocity_tol is None else float(velocity_tol)
    scales = info.get("scales") or {}
    consistency, held = info.get("consistency_judged"), info.get("held_out_b")
    gap, needed = info.get("coverage"), info.get("coverage_needed")
    fits = consistency is not None and consistency <= CONSISTENCY_OK
    covered = gap is not None and needed is not None and gap <= needed
    biased = model_biased(info)
    out = {}
    for k in SCALES:
        e = scales.get(k) or {}
        pred, tol = e.get("predicted"), float(tols[k])
        reasons = []
        if not fits:
            reasons.append("读数和集合预报对不上：低保真模型跟不上这个流动")
        if not covered:
            reasons.append("传感器没覆盖全域")
        if pred is None:
            reasons.append("传感器太少，做不了留出检查")
        elif pred > tol / 2:
            reasons.append(f"误差估计 {pred:.3f} > tol/2 = {tol / 2:.3f}")
        if held is not None and held > vtol:
            reasons.append(f"留出传感器上的浮力误差 {held:.3f} > {vtol:.3f}")
        ok = fits and covered and pred is not None and pred <= tol / 2 and held is not None and held <= vtol
        refused = biased and k in BIAS_RULE
        if refused:
            reasons.append(BIAS_RULE[k])
        if ok and k in NO_VERIFIED:
            reasons.append(NO_VERIFIED[k])
            ok = False
        if ok and not refused:
            state = VERIFIED
        elif fits and pred is not None and pred <= tol and not refused:
            state = CANDIDATE
        else:
            state = UNVERIFIED
        out[k] = {"state": state, "tol": tol, "predicted": pred, "estimate": e.get("estimate"), "reasons": reasons,
                  "name": NAMES[k]}
    return out


def model_biased(info: dict) -> bool:
    """The LF model does not resolve the true Ra on its grid: it runs a capped Ra (eddy diffusivity) or the true
    Ra with a Smagorinsky eddy viscosity. Every member then shares the model's bias."""
    capped = info.get("Ra_lf") is not None and info.get("Ra") is not None and info["Ra_lf"] < info["Ra"]
    return bool(capped or info.get("closure") == "smagorinsky")


# quantities refused (UNVERIFIED) while the LF model is biased. v3.9.0 calibration (75 synthetic cases, 42 with a
# biased LF): Nu estimate / truth 0.9-1.5 at Ra 1e7 but 0.7-3.2 at Ra 1e8 (1 false VERIFIED, 9 of 15 CANDIDATE
# past tol), KE 1 false VERIFIED and 18 of 20 CANDIDATE past tol, the large-scale circulation never within tol
_BIASED = "低保真模型分辨不了真实 Ra（降了 Ra 或加了涡粘）：所有成员共有的模型偏差，误差估计看不出来"
BIAS_RULE: dict[str, str] = {
    "lsc": _BIASED + "；校准里这种情况大尺度环流没有一题在容差内",
    "nu": _BIASED + "；校准里 Ra 1e8 的 Nu 被高估最多 3 倍",
    "ke": _BIASED + "；校准里动能被低估 30–80%",
}
# quantities never VERIFIED: the analysis damps the velocity amplitude, so the ensemble's kinetic energy is low
# (estimate / truth 0.23-1.05, median 0.75, even with an unbiased LF) and its error estimate misses that
# (truth / estimate up to 2.9, 1 of 5 VERIFIED past tol)
NO_VERIFIED: dict[str, str] = {
    "ke": "集合分析会压低速度幅度，动能估计系统偏低（校准里低 0–77%），误差估计看不出这一点：动能最多判候选",
}


def score(result, truth: dict, judged: np.ndarray, flow: dict) -> dict:
    """Errors of every quantity against a truth already on the LF grid (``truth[name][f]`` at ``result.times``)."""
    est = values(result.b[judged], result.u[judged], result.v[judged], result.y, flow)
    ref = values(np.asarray(truth["b"])[judged], np.asarray(truth["u"])[judged], np.asarray(truth["v"])[judged],
                 result.y, flow)
    for k in ("nu", "ke"):  # the reported estimate (the members' mean) when the reconstruction has one
        reported = ((getattr(result, "info", None) or {}).get("scales") or {}).get(k, {}).get("estimate")
        if reported is not None:
            est[k] = float(reported)
    return {"lsc": _rel(est["lsc"], ref["lsc"]), "nu": abs(est["nu"] - ref["nu"]) / abs(ref["nu"]),
            "ke": abs(est["ke"] - ref["ke"]) / abs(ref["ke"]), "nu_true": ref["nu"], "ke_true": ref["ke"],
            "nu_estimate": est["nu"], "ke_estimate": est["ke"]}


__all__ = ["LSC_K", "SCALES", "TOLS", "NAMES", "low_pass", "volume_mean", "nusselt", "kinetic_energy", "values",
           "evidence", "scale_verdicts", "score", "BIAS_RULE", "NO_VERIFIED", "model_biased"]
