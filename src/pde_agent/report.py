"""The report of a study (v4.0.0): one self-contained HTML page that opens without a network, for people who were not there.

It leads with the verdict in words, then shows the field, how sure it is, what was assumed, and what would help. Everything the
page shows comes from the ``StudyPlan`` and the ``DAReport``; no text here is written by a language model except the study's
title and the assumptions it stated, and those are marked as such.
"""

from __future__ import annotations

import base64
import io
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import __version__
from .identifiability import CANDIDATE, STATE_NAMES, VERIFIED

TEMPLATE = Path(__file__).parent / "templates" / "report.html"
FRAMES = 24  # times shown at most
SIDE = 128  # points a side shown at most


def _packed(values: np.ndarray, lo: float, hi: float) -> str:
    """Values as 16-bit steps between lo and hi, base64."""
    span = hi - lo or 1.0
    q = np.clip(np.round((np.nan_to_num(values, nan=lo) - lo) / span * 65535), 0, 65535).astype("<u2")
    return base64.b64encode(q.tobytes()).decode()


def _pick(count: int, most: int) -> np.ndarray:
    return np.unique(np.round(np.linspace(0, count - 1, min(count, most))).astype(int))


def _even(nodes: np.ndarray, values: np.ndarray, count: int, axis: int) -> tuple[np.ndarray, np.ndarray]:
    """On ``count`` equally spaced points along ``axis`` (straight lines between the nodes)."""
    at = np.linspace(nodes[0], nodes[-1], count)
    return at, np.apply_along_axis(lambda f: np.interp(at, nodes, f), axis, values)


def fields_of(report) -> list[dict]:
    """The answer as ``{name, x, y or None, t, values[t, (y,) x], std or None}`` whatever route it came from."""
    r = report.result
    if hasattr(r, "fields"):  # a flow: [frame, x, y] on nodes clustered at the walls
        out = []
        for name, f in r.fields.items():
            std = r.std.get(name)
            y, values = _even(r.y, f, min(SIDE, 2 * r.y.size - 1), 2)
            shown = None if std is None else _even(r.y, std, y.size, 2)[1].swapaxes(1, 2)
            out.append({"name": name, "x": r.x, "y": y, "t": r.times, "values": values.swapaxes(1, 2), "std": shown})
        return out
    if hasattr(r, "components"):  # 2-D, periodic: [level, component, y, x]
        return [{"name": name, "x": r.x, "y": r.y, "t": r.times, "values": r.u[:, i],
                 "std": None if r.std is None else r.std[:, i]} for i, name in enumerate(r.components)]
    if getattr(r, "u", None) is None or np.ndim(r.u) != 2:
        raise ValueError("这种结果还不能写进报告")
    std = report.std()
    if std is not None and np.shape(std) != np.shape(r.u):
        std = None
    return [{"name": "u", "x": r.x, "y": None, "t": r.times, "values": r.u, "std": std}]


def _shown(f: dict, plan) -> dict:
    meaning = {c["name"]: c for c in plan.form.get("components", [])}.get(f["name"], {})
    times = _pick(f["t"].size, 200 if f["y"] is None else FRAMES)
    x = _pick(f["x"].size, 200)
    y = None if f["y"] is None else _pick(f["y"].size, SIDE)
    cut = (lambda a: a[np.ix_(times, x)]) if y is None else (lambda a: a[np.ix_(times, y, x)])
    values = cut(f["values"])
    lo, hi = float(np.nanmin(values)), float(np.nanmax(values))
    if abs(lo) < 1e-6 * (hi - lo):
        lo = 0.0  # round-off below zero
    signed = lo < 0 < hi and min(-lo, hi) > 0.15 * max(-lo, hi)
    if signed:
        hi = max(-lo, hi)
        lo = -hi
    out = {"name": f["name"], "meaning": meaning.get("meaning", ""), "unit": _unit(meaning.get("unit", "")),
           "x": f["x"][x].tolist(), "y": None if y is None else f["y"][y].tolist(), "t": f["t"][times].tolist(),
           "lo": lo, "hi": hi, "signed": signed, "data": _packed(values, lo, hi), "std": None}
    if f["std"] is not None:
        std = cut(np.asarray(f["std"], dtype=float))
        out.update(std=_packed(std, 0.0, float(np.nanmax(std))), std_hi=float(np.nanmax(std)))
    return out


def _unit(text: str) -> str:
    return "" if text in ("", "1") else text


def headline(report, plan) -> tuple[str, str]:
    """What the verdict means, in one sentence and one more."""
    predicted = _predicted(report)
    size = "" if predicted is None else f"相对误差估计约 {predicted:.2g}（容差 {report.tol:g}）"
    if report.state == VERIFIED:
        return "可信", f"重构出来的场通过了全部检查，{size}。"
    if report.state == CANDIDATE:
        return "候选，还不能当结论", f"大体形状可以参考，但证据不够说它可信。{size}。" if size else "大体形状可以参考，但证据不够说它可信。"
    if report.action == "model_mismatch":
        return "不可信：方程和读数对不上", "先核对方程、系数、边界和单位，再补传感器也没有用。"
    return "不可信：信息不够", (f"{size}。" if size else "") + "图只供参考，不要用它下结论。"


def _predicted(report) -> float | None:
    if report.verdict is not None:
        value = report.verdict.evidence.predicted
    else:
        value = next((r.predicted for r in reversed(report.rounds) if r.state == report.state and r.predicted is not None), None)
    return float(value) if value is not None and math.isfinite(value) else None


ORIGINS = {"measured": "传感器实测数据", "simulated": "数值模拟的数据，不是实测。判定只说明重构和这次模拟相符，不说明和真实系统相符",
           "unknown": "描述里没有说明数据是实测还是模拟"}


def payload(plan, report, answers=()) -> dict:
    title, meaning = headline(report, plan)
    x_unit, t_unit = _unit(plan.units.get("x", "")), _unit(plan.units.get("t", ""))
    obs, advice = plan.obs, None
    rec = report.recommendation
    if rec is not None and report.state != VERIFIED:
        advice = {"x": float(rec.x), "y": None if getattr(rec, "y", None) is None else float(rec.y),
                  "why": getattr(rec, "why", "") or "", "before": rec.predicted_before, "after": rec.predicted_after}
    eq = report.equation
    problem = plan.problem
    order = _pick(len(obs), 20_000)
    out = {
        "title": plan.title or "同化研究", "state": report.state, "state_name": STATE_NAMES.get(report.state, report.state),
        "headline": title, "meaning": meaning, "description": plan.description,
        "answers": [{"question": q, "answer": a} for q, a in answers],
        "equation": plan.form.get("equation", ""), "coefficients": [
            {"name": k, "value": v, "unknown": k in plan.unknown,
             "stated": next((f"{c['value']:g} {_unit(c['unit'])}".strip() for c in plan.form["coefficients"]
                             if c["name"] == k and not math.isclose(c["value"], v, rel_tol=1e-9)), "")}
            for k, v in problem.coefficients.items()],
        "estimates": [] if report.estimate is None else [c.text() for c in report.estimate.coefficients],
        "domain": problem.domain, "t_final": problem.t_final, "boundary": _boundary(plan), "initial": _initial(plan),
        "assumptions": plan.assumptions, "conversions": plan.conversions,
        "origin": ORIGINS[plan.form.get("data_origin", "unknown")],
        "x_unit": x_unit, "t_unit": t_unit, "observed": obs.variables[0], "readings": len(obs),
        "sensors": np.unique(np.round(obs.coords, 12), axis=0).tolist(), "noise": float(np.median(obs.sigma())),
        "points": np.c_[obs.coords[order], obs.times[order], obs.values[order]].tolist() if obs.dim == 1 else [],
        "advice": advice, "reasons": _evidence(report) + list(report.reasons), "window": (report.window or {}).get("text", ""),
        "check": None if eq is None else eq.text() if hasattr(eq, "text") else None,
        "tol": report.tol, "predicted": _predicted(report), "misfit": report.result.obs_misfit,
        "runtime": report.runtime, "version": __version__,
        "made": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "fields": [_shown(f, plan) for f in fields_of(report)],
    }
    return _clean(out)


def _clean(value):
    """JSON has no NaN."""
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def _boundary(plan) -> str:
    p = plan.problem
    if p.boundary == "periodic":
        return "周期"
    if p.boundary == "channel":
        said = {"value": "固定为 {}", "flux": "沿 y 的导数固定为 {}"}
        parts = []
        for name, pair in (p.walls or {}).items():
            words = [said["flux" if c.startswith("flux") else "value"].format(c.split(" ", 1)[-1]) for c in pair]
            parts.append(f"{name} 在下壁{words[0]}、上壁{words[1]}")
        return "x 方向周期，上下是固壁；" + ("速度在壁上为 0；" if p.kind == "flow" else "") + "；".join(parts)
    if p.boundary == "box":
        said = {"value": "固定为 {}", "flux": "沿坐标轴方向的导数固定为 {}"}
        names, parts = {"x": ("左边", "右边"), "y": ("下边", "上边")}, []
        for axis, sides in names.items():
            for where, c in zip(sides, p.walls.get(axis, ())):
                value = c.split(" ", 1)[-1]
                insulated = c.startswith("flux") and value in ("0", "0.0")
                parts.append(where + ("绝热（没有通量）" if insulated else said["flux" if c.startswith("flux") else "value"].format(value)))
            if axis not in p.walls:
                parts.append(f"{axis} 方向周期")
        return "，".join(parts)
    a, b = p.domain[0]
    from .problem import T

    if T in p.expr("boundary_value").free_symbols:
        g = p.boundary_value
    else:
        left, right = (float(p.fn("boundary_value")(e, 0.0, 0.0)) for e in (a, b))
        g = f"{left:g}" if left == right else f"{left:g}（左）和 {right:g}（右）"
    return {"dirichlet": f"两端固定为 {g}", "neumann": f"两端的外法向导数为 {g}",
            "robin": f"两端 u_n + k·u = {g}，k = {p.robin}"}[p.boundary]


def _evidence(report) -> list[str]:
    """The dedicated heat verdict keeps its numbers apart from its reasons."""
    ev = None if report.verdict is None else report.verdict.evidence
    if ev is None or hasattr(ev, "held") or ev.loso is None:
        return []
    return [f"轮流不用一个传感器、预测它的读数，相对误差 {ev.loso:.2g}；读数拟合到噪声的 {ev.misfit:.2g} 倍"]


def _initial(plan) -> str:
    return plan.form.get("initial", "").strip() or "取自最早的读数"


def render(plan, report, answers=()) -> str:
    data = json.dumps(payload(plan, report, answers), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    data = data.replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    return TEMPLATE.read_text(encoding="utf-8").replace("/*DATA*/null", data, 1)


def field_npz(report) -> bytes:
    """The whole answer for further work: arrays ``x``, ``y``, ``t``, one per unknown ([t, (y,) x]) and its ``_std``."""
    arrays: dict[str, np.ndarray] = {}
    for f in fields_of(report):
        arrays.update(x=f["x"], t=f["t"], **({} if f["y"] is None else {"y": f["y"]}))
        arrays[f["name"]] = f["values"]
        if f["std"] is not None:
            arrays[f"{f['name']}_std"] = f["std"]
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    return buffer.getvalue()


def save(folder: str | Path, plan, report, answers=()) -> list[Path]:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    out = [folder / "report.html", folder / "field.npz", folder / "study.json"]
    out[0].write_text(render(plan, report, answers), encoding="utf-8")
    out[1].write_bytes(field_npz(report))
    out[2].write_text(json.dumps(_clean({"plan": plan.to_dict(), "report": report.to_dict()}), ensure_ascii=False, indent=2),
                      encoding="utf-8")
    return out


__all__ = ["render", "save", "payload", "field_npz", "fields_of", "headline"]
