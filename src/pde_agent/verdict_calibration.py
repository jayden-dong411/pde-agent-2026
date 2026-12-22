"""How far can the three-state verdict be trusted? Calibration of VERIFIED / CANDIDATE / UNVERIFIED (v3.7.0).

The exams before v3.7.0 (``eval --da``, ``--kolmogorov``, ``--convection``) count false VERIFIED answers on a
handful of fixed cases. "0 false VERIFIED out of 9" says little: with 9 answers the true rate could still be
about 28% (one-sided 95%). This module measures the verdict on calibration sets: many cases drawn at random
(layouts, sensor counts, noise, readings, seeds) apart from the exams, each scored against its hidden truth
only after the verdict is fixed. From the rows (``state``, true ``error``, the verdict's own ``predicted`` error,
``tol``) it reports:

- **false-verified rate**: false VERIFIED / VERIFIED (and its one-sided 95% Clopper-Pearson upper bound, the
  number to quote when the count is 0), and false VERIFIED / all cases;
- **verified recall**: of the cases whose true error is within the tolerance, the share judged VERIFIED (how
  much a cautious verdict gives away);
- **estimate coverage**: the share of cases whose true error is at most the predicted error, and at most
  predicted / ``safety`` (VERIFIED asks predicted <= ``safety`` x tol, so this is the margin it relies on); the
  quantiles of true / predicted;
- **reliability table**: cases binned by predicted / tol, with the share that really missed the tolerance;
- **risk-coverage curve**: answer the most confident cases first (VERIFIED, then CANDIDATE, then UNVERIFIED;
  inside a state by predicted / tol); after the first k cases, coverage = k / n and risk = the share of those k
  that miss the tolerance. AURC is the mean risk along the curve (lower is better), next to the best possible
  ordering (by the true error) and to the base rate. The curve passes through the two operating points:
  "answer only VERIFIED" and "answer VERIFIED + CANDIDATE".

The tolerance and the error are each family's own (heat: space-time relative L2; Kolmogorov: the last window's
vorticity; convection: the judged frames' velocity). Nothing here changes a verdict: it measures them.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np

from .identifiability import CANDIDATE, UNVERIFIED, VERIFIED

STATE_RANK = {VERIFIED: 0, CANDIDATE: 1, UNVERIFIED: 2}
SAFETY = 0.5  # every family's VERIFIED asks predicted <= SAFETY x tol
BINS = (0.0, 0.25, 0.5, 1.0, 2.0, math.inf)  # predicted / tol
CURVE_POINTS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)  # coverages printed from the curve
CONFIDENCE = 0.95


def upper_bound(failures: int, trials: int, confidence: float = CONFIDENCE) -> float | None:
    """One-sided Clopper-Pearson upper bound on a rate seen as ``failures`` / ``trials`` (None when no trials).
    0 out of n gives 1 - (1 - confidence)^(1/n), about 3/n at 95%."""
    if trials <= 0:
        return None
    if failures >= trials:
        return 1.0
    from scipy.stats import beta

    return float(beta.ppf(confidence, failures + 1, trials - failures))


def _ratio(row: dict) -> float:
    """predicted / tol, the verdict's own confidence (inf when it has no estimate)."""
    p = row.get("predicted")
    if p is None or not math.isfinite(float(p)):
        return math.inf
    return float(p) / float(row["tol"])


def _bad(row: dict) -> bool:
    """The answer misses its tolerance (an answer with no error, e.g. a failed run, counts as missed)."""
    e = row.get("error")
    return e is None or not math.isfinite(float(e)) or float(e) > float(row["tol"])


def confidence_order(rows: list[dict]) -> list[int]:
    """Indices from the most to the least confident answer: state first, then predicted / tol."""
    return sorted(range(len(rows)), key=lambda k: (STATE_RANK.get(rows[k]["state"], 3), _ratio(rows[k]), k))


def risk_coverage(rows: list[dict], order: list[int] | None = None) -> dict:
    """The risk-coverage curve along ``order`` (default ``confidence_order``): after each answer, the share
    answered and the share of answered cases that miss the tolerance."""
    order = confidence_order(rows) if order is None else order
    bad = np.array([_bad(rows[k]) for k in order], dtype=float)
    n = len(order)
    if n == 0:
        return {"coverage": [], "risk": [], "aurc": None}
    cum = np.cumsum(bad)
    k = np.arange(1, n + 1)
    risk = cum / k
    return {"coverage": (k / n).tolist(), "risk": risk.tolist(), "aurc": float(np.mean(risk))}


def _at(curve: dict, share: float) -> float | None:
    """Risk at the first point of the curve whose coverage reaches ``share``."""
    for c, r in zip(curve["coverage"], curve["risk"]):
        if c >= share - 1e-12:
            return r
    return None


def reliability(rows: list[dict], bins: Iterable[float] = BINS) -> list[dict]:
    """Cases binned by predicted / tol: count, median true error / tol, share that missed the tolerance."""
    edges = list(bins)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        part = [r for r in rows if lo <= _ratio(r) < hi]
        errors = [float(r["error"]) / float(r["tol"]) for r in part
                  if r.get("error") is not None and math.isfinite(float(r["error"]))]
        out.append({"from": lo, "to": hi, "cases": len(part),
                    "median_error_over_tol": float(np.median(errors)) if errors else None,
                    "missed": sum(_bad(r) for r in part),
                    "missed_share": (sum(_bad(r) for r in part) / len(part)) if part else None})
    none = [r for r in rows if _ratio(r) == math.inf]
    if none:
        out.append({"from": None, "to": None, "cases": len(none), "median_error_over_tol": None,
                    "missed": sum(_bad(r) for r in none), "missed_share": sum(_bad(r) for r in none) / len(none),
                    "no_estimate": True})
    return out


def safe_threshold(rows: list[dict]) -> float | None:
    """The largest predicted / tol below which no case missed its tolerance (the predicted error alone, no other
    gate): how much margin the estimate needs on these cases. None when even the most confident case missed."""
    ranked = sorted((r for r in rows if _ratio(r) < math.inf), key=_ratio)
    best = None
    for r in ranked:
        if _bad(r):
            return best
        best = _ratio(r)
    return best


def calibrate(rows: list[dict], safety: float = SAFETY) -> dict:
    """Every calibration number of one set of rows (see the module doc). Each row: ``state``, ``error`` (the
    hidden truth's, in the verdict's own metric), ``predicted`` (may be None), ``tol``."""
    n = len(rows)
    states = {s: sum(r["state"] == s for r in rows) for s in (VERIFIED, CANDIDATE, UNVERIFIED)}
    verified = [r for r in rows if r["state"] == VERIFIED]
    false_v = sum(_bad(r) for r in verified)
    good = [r for r in rows if not _bad(r)]
    with_est = [r for r in rows if _ratio(r) < math.inf and r.get("error") is not None
                and math.isfinite(float(r["error"]))]
    ratios = np.array([float(r["error"]) / float(r["predicted"]) for r in with_est if float(r["predicted"]) > 0])
    curve = risk_coverage(rows)
    oracle = risk_coverage(rows, sorted(range(n), key=lambda k: (float(rows[k]["error"])
                                                                 if rows[k].get("error") is not None else math.inf)))
    candidates = [r for r in rows if r["state"] == CANDIDATE]
    refused = [r for r in rows if r["state"] == UNVERIFIED]
    answered2 = len(verified) + len(candidates)
    return {
        "cases": n,
        "states": states,
        "good": len(good),  # true error within the tolerance
        "base_risk": (n - len(good)) / n if n else None,  # share that miss the tolerance, answering everything
        "verified": len(verified),
        "false_verified": false_v,
        "false_verified_rate": false_v / len(verified) if verified else None,
        "false_verified_upper": upper_bound(false_v, len(verified)),
        "false_verified_share": false_v / n if n else None,
        "verified_recall": sum(r["state"] == VERIFIED for r in good) / len(good) if good else None,
        "candidate_good": sum(not _bad(r) for r in candidates),
        "candidates": len(candidates),
        "refused_good": sum(not _bad(r) for r in refused),  # refusals whose answer would have been fine
        "refused": len(refused),
        "estimates": int(ratios.size),
        "estimate_coverage": float(np.mean(ratios <= 1.0)) if ratios.size else None,
        "estimate_coverage_safety": float(np.mean(ratios <= 1.0 / safety)) if ratios.size else None,
        "safety": safety,
        "ratio_quantiles": ({"median": float(np.median(ratios)), "q90": float(np.quantile(ratios, 0.9)),
                             "max": float(np.max(ratios))} if ratios.size else None),
        "safe_threshold": safe_threshold(rows),
        "reliability": reliability(rows),
        "curve": curve,
        "curve_points": [{"coverage": c, "risk": _at(curve, c)} for c in CURVE_POINTS],
        "aurc": curve["aurc"],
        "aurc_oracle": oracle["aurc"],
        "operating_points": {
            "verified": {"coverage": len(verified) / n if n else None,
                         "risk": false_v / len(verified) if verified else None},
            "verified_or_candidate": {"coverage": answered2 / n if n else None,
                                      "risk": (sum(_bad(r) for r in verified + candidates) / answered2)
                                      if answered2 else None},
        },
    }


def verdict_window(family: str, t_final: float | None = None, t0: float | None = None, t1: float | None = None,
                   frames: int | None = None, total: int | None = None, share: float | None = None) -> dict:
    """The time window a verdict speaks about, said out loud (v3.7.0). Every family's VERIFIED is a claim about
    this window only, not about the whole run:

    - heat (``identifiability``) and any other 1-D equation (``generic_verdict``): the whole space-time field, t = 0 included;
    - Kolmogorov (``kolmogorov_da``): the last 4D-Var window, its reading frames;
    - convection (``convection_da``): the last ``judge_share`` of the reading frames (default the last 25%).
    """
    if family in ("heat", "generic"):
        text = f"整个时空场 t ∈ [0, {t_final:g}]（含初值）" if t_final is not None else "整个时空场（含初值）"
        return {"family": family, "from": 0.0, "to": t_final, "frames": None, "share": 1.0, "text": text}
    if family == "kolmogorov":
        text = (f"最后一个 4D-Var 窗口 t ∈ [{t0:g}, {t1:g}]（这之前的窗口不在判定里）" if t0 is not None and t1 is not None
                else "最后一个 4D-Var 窗口")
        return {"family": family, "from": t0, "to": t1, "frames": frames, "share": None, "text": text}
    if family == "convection":
        pct = f"{100 * share:.0f}%" if share is not None else "?"
        span = f" t ∈ [{t0:g}, {t1:g}]" if t0 is not None and t1 is not None else ""
        count = f"，{frames}/{total} 帧" if frames is not None and total is not None else ""
        whole = share is not None and share >= 1.0
        text = (f"全部读数帧{span}{count}" if whole else
                f"最后 {pct} 的读数帧{span}{count}（更早的帧滤波还在收敛，不在判定里）")
        return {"family": family, "from": t0, "to": t1, "frames": frames, "share": share, "text": text}
    raise ValueError(f"unknown family {family!r}")


def split(rows: list[dict], key: str = "split") -> dict[str, list[dict]]:
    """Rows grouped by their ``split`` (e.g. tune / test)."""
    out: dict[str, list[dict]] = {}
    for r in rows:
        out.setdefault(str(r.get(key, "all")), []).append(r)
    return out


__all__ = ["calibrate", "risk_coverage", "reliability", "safe_threshold", "upper_bound", "confidence_order",
           "split", "verdict_window", "SAFETY", "STATE_RANK"]
