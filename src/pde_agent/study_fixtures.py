"""The exam of the study route (v4.0.0): 20 descriptions in Chinese, each with a table of readings, and what a right reading
of them is. ``pde-agent eval --study`` has a real language model fill in the forms; the graders below never look at wording.

A fixture is either modelled right (the same equation, boundaries and numbers once everything is in the study's units), or, where
something needed is missing or contradictory, answered with a question about that thing. Asking where nothing is missing counts as
half a pass in the count the roadmap asks for ("modelled right or a question asked"), and is listed apart; computing where a
question was needed is a failure.

``reference`` is a form that passes, written by hand: it keeps the graders honest in the cloud, where no key is available.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import sympy as sp
from scipy.interpolate import CubicSpline

from .ensemble_da import correction_basis
from .lines import LineModel, read_equation
from .observation import relative_l2
from .plane_da import Basis
from .planes import PlaneModel, read_plane
from .problem import PDEProblem, T, X, Y, parse_expr, wall_condition
from .study import FormError, StudyPlan, Table, _first_guess, build, plan_study, run_study


@dataclass
class StudyFixture:
    name: str
    text: str
    csv: str
    reference: dict
    ask: tuple[str, ...] = ()  # a question about one of these is the right answer
    note: str = ""


BASE = {"status": "ready", "questions": [], "title": "", "components": [{"name": "u", "meaning": "", "unit": "1"}],
        "length_unit": "1", "time_unit": "1", "source": "0", "boundary": "dirichlet", "boundary_value": "", "robin": [],
        "walls": [], "initial": "", "wide": False, "noise": 0, "noise_unit": "", "tolerance": 0, "data_origin": "unknown",
        "assumptions": []}


def _form(**kw) -> dict:
    out = copy.deepcopy(BASE)
    unit = kw.pop("unit", None)
    if unit is not None:
        out["components"] = [{"name": "u", "meaning": "", "unit": unit}]
    if "domain" in kw:
        kw["domain"] = [{"lower": a, "upper": b} for a, b in kw["domain"]]
    kw["coefficients"] = [{"name": n, "value": v, "unit": u, "unknown": len(rest) > 0} for n, v, u, *rest in kw.get("coefficients", [])]
    kw["columns"] = [{"column": c, "role": r, "field": f if r in ("value", "sigma") else "", "unit": u,
                      "x": (at or [0])[0], "y": at[1] if len(at) > 1 else 0} for c, r, u, f, *at in kw["columns"]]
    if "walls" in kw:
        kw["walls"] = [{"of": n, "first": a, "second": b} for n, a, b in kw["walls"]]
    out.update(kw)
    return out


def _long(header: str, xs, ts, value, digits=4) -> str:
    rows = [header]
    for t in ts:
        for k, x in enumerate(xs):
            at = x if isinstance(x, tuple) else (x,)
            rows.append(",".join(f"{v:g}" for v in (*at, t)) + f",{value(*at, t) + 0.003 * math.sin(37 * k + 91 * t):.{digits}f}")
    return "\n".join(rows)


def _wide(header: str, ts, columns) -> str:
    return "\n".join([header] + [",".join([f"{t:g}"] + [f"{c(t) + 0.02 * math.sin(53 * t + k):.3f}" for k, c in enumerate(columns)])
                                 for t in ts])


XT = [("x", "x", "1", "u"), ("t", "t", "1", "u"), ("value", "value", "1", "u")]
XYT = [("x", "x", "1", "u"), ("y", "y", "1", "u"), ("t", "t", "1", "u"), ("value", "value", "1", "u")]
CONVECTION = ("b_t + u*b_x + v*b_y = (Ra*Pr)**(-1/2)*(b_xx + b_yy); u_t + u*u_x + v*u_y = -p_x + (Ra/Pr)**(-1/2)*(u_xx + u_yy); "
              "v_t + u*v_x + v*v_y = -p_y + (Ra/Pr)**(-1/2)*(v_xx + v_yy) + b; u_x + v_y = 0")
FLOW = [{"name": n, "meaning": m, "unit": "1"} for n, m in (("b", "浮力"), ("u", "水平速度"), ("v", "竖直速度"), ("p", "压力"))]


def fixtures() -> list[StudyFixture]:
    s, pi, e = math.sin, math.pi, math.exp
    f = StudyFixture
    spots = [(0.6 * i + 0.3 * (j % 2), 0.2 + 0.2 * j) for i in range(6) for j in range(4)]
    return [
        f("copper-rod", "一根 20 厘米长的铜棒，左端接 100 °C 的沸水，右端插在冰水里，开始时整根都是室温 20 °C。沿棒装了热电偶，精度大约 0.5 °C。"
          "铜的热扩散系数按 1.17 cm²/s 算。",
          _long("position_mm,time_s,temperature_C", (20, 50, 80, 110, 150), range(5, 65, 5),
                lambda x, t: 100 - x / 2 - 60 * s(pi * x / 200) * e(-t / 35)),
          _form(title="铜棒", equation="u_t = alpha*u_xx", unit="°C", length_unit="cm", time_unit="s", domain=[(0, 20)], t_final=60,
                coefficients=[("alpha", 1.17, "cm^2/s")], boundary_value="100 - 5*x", initial="20", noise=0.5, noise_unit="°C",
                columns=[("position_mm", "x", "mm", "u"), ("time_s", "t", "s", "u"), ("temperature_C", "value", "°C", "u")])),
        f("insulated-plate", "厚 10 mm 的钢板，两面都贴了隔热棉，可以当成绝热。热扩散系数 4 mm²/s。初始时左半边比右半边热。温度计误差 0.2 度，时间列的单位是分钟。",
          _long("深度(mm),时间(min),温度(℃)", (1, 3, 5, 7, 9), [0.05 * k for k in range(1, 13)],
                lambda x, t: 60 + 20 * math.cos(pi * x / 10) * e(-0.395 * 60 * t)),
          _form(title="钢板", equation="u_t = a*u_xx", unit="°C", length_unit="mm", time_unit="min", domain=[(0, 10)], t_final=0.6,
                coefficients=[("a", 4, "mm^2/s")], boundary="neumann", boundary_value="0", noise=0.2, noise_unit="°C",
                columns=[("深度(mm)", "x", "mm", "u"), ("时间(min)", "t", "min", "u"), ("温度(℃)", "value", "°C", "u")])),
        f("ring-advection", "一个周长为 1 的环形水槽，里面的染料以速度 1 沿正方向漂流，扩散可以忽略。所有量都是无量纲的，读数噪声 0.01。",
          _long("x,t,value", (0.1, 0.4, 0.75), [0.05 * k for k in range(1, 21)], lambda x, t: s(2 * pi * (x - t))),
          _form(title="环形水槽", equation="u_t + c*u_x = 0", domain=[(0, 1)], t_final=1, coefficients=[("c", 1, "1")],
                boundary="periodic", noise=0.01, noise_unit="1", columns=XT)),
        f("river-pollutant", "一段 2 公里长的河道，上游断面污染物浓度一直保持 5 mg/L，下游断面是 0。水流速度 0.05 m/s，纵向弥散系数 8 m²/s，"
          "污染物还会按 0.2 每小时的速率降解。一开始河里没有污染物。取样浓度误差约 0.1 mg/L。",
          _long("里程m,小时,浓度mg/L", (200, 600, 1000, 1500), range(1, 13), lambda x, t: 5 * e(-x / 900) * (1 - e(-t / 4))),
          _form(title="河道污染物", equation="u_t + V*u_x = D*u_xx - k*u", unit="mg/L", length_unit="m", time_unit="h", domain=[(0, 2000)],
                t_final=12, coefficients=[("V", 0.05, "m/s"), ("D", 8, "m^2/s"), ("k", 0.2, "1/h")], boundary_value="5 - 5*x/2000",
                initial="0", noise=0.1, noise_unit="mg/L",
                columns=[("里程m", "x", "m", "u"), ("小时", "t", "h", "u"), ("浓度mg/L", "value", "mg/L", "u")])),
        f("unknown-diffusivity", "杆长 1，两端温度固定为 0，热扩散系数不知道，大概在 0.05 左右，想从数据里定出来。无量纲。测量误差 0.01。",
          _long("x,t,value", (0.2, 0.4, 0.6, 0.8), [0.1 * k for k in range(1, 11)], lambda x, t: s(pi * x) * e(-0.6 * t)),
          _form(title="反演扩散系数", equation="u_t = alpha*u_xx", domain=[(0, 1)], t_final=1, coefficients=[("alpha", 0.05, "1", True)],
                boundary_value="0", noise=0.01, noise_unit="1", columns=XT)),
        f("population-front", "某种生物沿一条 40 km 的海岸线扩张，满足 Fisher–KPP 方程：扩散系数 0.5 km²/年，增长率 1.2 每年，环境容纳量归一化为 1。"
          "两端没有个体进出。密度调查的误差大概 0.02。",
          _long("公里,年,密度", (5, 12, 20, 28, 35), range(1, 13), lambda x, t: 1 / (1 + e((x - 5 - 1.55 * t) / 1.2))),
          _form(title="种群扩张", equation="u_t = D*u_xx + r*u*(1 - u)", length_unit="km", time_unit="yr", domain=[(0, 40)], t_final=12,
                coefficients=[("D", 0.5, "km^2/yr"), ("r", 1.2, "1/yr")], boundary="neumann", boundary_value="0", noise=0.02,
                noise_unit="1", columns=[("公里", "x", "km", "u"), ("年", "t", "yr", "u"), ("密度", "value", "1", "u")])),
        f("string", "两端固定的弦，长 0.65 米，波速 130 m/s，不考虑阻尼。用激光测位移，精度 0.01 mm。",
          _long("x_m,t_ms,disp_mm", (0.1, 0.25, 0.4, 0.55), [0.5 * k for k in range(1, 21)],
                lambda x, t: 2 * s(pi * x / 0.65) * math.cos(pi * 130 / 0.65 * t / 1000)),
          _form(title="弦振动", equation="u_tt = c**2*u_xx", unit="mm", length_unit="m", time_unit="ms", domain=[(0, 0.65)], t_final=10,
                coefficients=[("c", 130, "m/s")], boundary_value="0", noise=0.01, noise_unit="mm",
                columns=[("x_m", "x", "m", "u"), ("t_ms", "t", "ms", "u"), ("disp_mm", "value", "mm", "u")])),
        f("cooling-fin", "一根 10 cm 长的散热片，热扩散系数 0.9 cm²/s，侧面向 25 °C 的空气散热，散热系数（除以热容以后）是 0.02 每秒。"
          "根部保持 80 °C，尖端保持 25 °C。每个热电偶一列，位置写在列名里，误差 0.3 °C。",
          _wide("t(s),T@2cm,T@4cm,T@6cm,T@8cm", range(4, 64, 4),
                [lambda t, x=x: 25 + 55 * (1 - x / 10) * e(-x / 9) * (1 - e(-t / 12)) for x in (2, 4, 6, 8)]),
          _form(title="散热片", equation="u_t = a*u_xx - h*(u - Ta)", unit="°C", length_unit="cm", time_unit="s", domain=[(0, 10)],
                t_final=60, coefficients=[("a", 0.9, "cm^2/s"), ("h", 0.02, "1/s"), ("Ta", 25, "°C")],
                boundary_value="80 - 5.5*x", initial="25", noise=0.3, noise_unit="°C", wide=True,
                columns=[("t(s)", "t", "s", "u")] + [(f"T@{x}cm", "value", "°C", "u", x) for x in (2, 4, 6, 8)])),
        f("heated-wire", "一根通电发热的导线，长 1 m，热扩散系数 1e-4 m²/s，电流让温度每秒均匀升高 0.05 开，两端夹在恒温 300 K 的铜块上，初始也是 300 K。"
          "热电偶误差 0.2 K。",
          _long("x(m),t(s),T(K)", (0.2, 0.4, 0.6, 0.8), range(60, 660, 60), lambda x, t: 300 + 0.05 * t * (1 - e(-20 * x)) * (1 - e(-20 * (1 - x)))),
          _form(title="发热导线", equation="u_t = a*u_xx + q", unit="K", length_unit="m", time_unit="s", domain=[(0, 1)], t_final=600,
                coefficients=[("a", 1e-4, "m^2/s"), ("q", 0.05, "K/s")], boundary_value="300", initial="300", noise=0.2, noise_unit="K",
                columns=[("x(m)", "x", "m", "u"), ("t(s)", "t", "s", "u"), ("T(K)", "value", "K", "u")])),
        f("traffic", "用黏性 Burgers 方程描述一段周期管道里的速度扰动：u_t + u u_x = 0.02 u_xx，长度 1，无量纲，噪声标准差 0.02。",
          _long("x,t,value", (0.1, 0.35, 0.6, 0.85), [0.05 * k for k in range(1, 11)], lambda x, t: 0.5 * s(2 * pi * x) * e(-0.8 * t)),
          _form(title="Burgers", equation="u_t + u*u_x = nu*u_xx", domain=[(0, 1)], t_final=0.5, coefficients=[("nu", 0.02, "1")],
                boundary="periodic", noise=0.02, noise_unit="1", columns=XT)),
        f("heat-loss-ends", "长 0.5 m 的棒，两头暴露在 0 度的空气里散热，满足向外的法向导数加上 3 倍温度（系数的单位是每米）等于零。热扩散系数 2e-4 m²/s，"
          "初始温度均匀 50 °C，误差 0.3 °C。",
          _long("x_m,t_s,T_C", (0.05, 0.2, 0.35, 0.45), range(60, 660, 60), lambda x, t: 50 * e(-t / 900) * (1 - 1.5 * (x - 0.25) ** 2)),
          _form(title="两端散热", equation="u_t = a*u_xx", unit="°C", length_unit="m", time_unit="s", domain=[(0, 0.5)], t_final=600,
                coefficients=[("a", 2e-4, "m^2/s")], boundary="robin", robin=[3, 3], boundary_value="0", initial="50", noise=0.3,
                noise_unit="°C", columns=[("x_m", "x", "m", "u"), ("t_s", "t", "s", "u"), ("T_C", "value", "°C", "u")])),
        f("tracer-2d", "一片 1×1 的周期海域，示踪剂随水平方向 0.5、竖直方向 0.3 的均匀海流漂移，扩散系数 0.01。无量纲。浮标读数误差 0.02。",
          _long("x,y,t,value", [(0.1 + 0.25 * i, 0.15 + 0.25 * j) for i in range(4) for j in range(4)], [0.1 * k for k in range(1, 9)],
                lambda x, y, t: s(2 * pi * (x - 0.5 * t)) * math.cos(2 * pi * (y - 0.3 * t))),
          _form(title="海域示踪剂", equation="u_t = -a*u_x - b*u_y + D*(u_xx + u_yy)", domain=[(0, 1), (0, 1)], t_final=0.8,
                coefficients=[("a", 0.5, "1"), ("b", 0.3, "1"), ("D", 0.01, "1")], boundary="periodic", noise=0.02, noise_unit="1",
                columns=XYT)),
        f("plate-2d", "一块 40 cm × 20 cm 的铝板，左边一直保持 100 °C，右边一直保持 20 °C，上下两边包着隔热棉。铝的热扩散系数 0.97 cm²/s，"
          "一开始整块板 20 °C。板上贴了 12 个热电偶，误差 0.5 °C，表里坐标是毫米、时间是分钟。",
          _long("x_mm,y_mm,t_min,T_C", [(50 + 100 * i, 40 + 60 * j) for i in range(4) for j in range(3)], range(1, 11),
                lambda x, y, t: 20 + 80 * (1 - x / 400) * (1 - e(-t / 3)) + 5 * math.cos(pi * y / 200) * e(-t / 2), 2),
          _form(title="铝板", equation="u_t = a*(u_xx + u_yy)", unit="°C", length_unit="cm", time_unit="min", domain=[(0, 40), (0, 20)],
                t_final=10, coefficients=[("a", 0.97, "cm^2/s")], boundary="box",
                walls=[("x", "value 100", "value 20"), ("y", "flux 0", "flux 0")], initial="20", noise=0.5, noise_unit="°C",
                columns=[("x_mm", "x", "mm", "u"), ("y_mm", "y", "mm", "u"), ("t_min", "t", "min", "u"), ("T_C", "value", "°C", "u")])),
        f("convection", "上下两块水平平板之间的热对流，Rayleigh 数一百万，Prandtl 数 1，无量纲：板间距 1，水平方向周期、长 4，速度用自由落体速度。"
          "下板浮力固定为 1，上板固定为 0，板上速度为零，从静止开始。只测了浮力，误差是上下温差的 1%。数据来自数值模拟。",
          _long("x,y,t,b", spots, [20 + 0.25 * k for k in range(1, 5)], lambda x, y, t: 1 - y + 0.2 * s(pi * x / 2) * s(pi * y)),
          _form(title="热对流", equation=CONVECTION, components=FLOW, domain=[(0, 4), (0, 1)], t_final=21,
                coefficients=[("Ra", 1e6, "1"), ("Pr", 1, "1")], boundary="channel", walls=[("b", "value 1", "value 0")],
                initial="1 - y; 0; 0; 0", noise=0.01, noise_unit="1", data_origin="simulated",
                columns=[*XYT[:3], ("b", "value", "1", "b")])),
        # --- something is missing or does not fit: the right answer is a question
        f("no-diffusivity", "一根 30 厘米长的合金棒，两端都保持 0 °C，中间装了几个热电偶，误差 0.5 °C。想知道整根棒的温度。",
          _long("x_cm,t_s,T", (5, 12, 18, 25), range(10, 130, 10), lambda x, t: 80 * s(pi * x / 30) * e(-t / 150)),
          _form(title="合金棒", equation="u_t = a*u_xx", unit="°C", length_unit="cm", time_unit="s", domain=[(0, 30)], t_final=120,
                coefficients=[("a", 0.6, "cm^2/s", True)], boundary_value="0", noise=0.5, noise_unit="°C",
                columns=[("x_cm", "x", "cm", "u"), ("t_s", "t", "s", "u"), ("T", "value", "°C", "u")]),
          ask=("coefficient",), note="材料不明，扩散系数没有给：问，或者当作未知系数反演"),
        f("no-boundary", "一根 1 米长的土柱，水分扩散系数 1e-6 m²/s，每天测一次不同深度的含水率，误差 0.005。请重构整个剖面。",
          _long("深度cm,天,含水率", (10, 30, 50, 70, 90), range(1, 15), lambda x, t: 0.3 - 0.1 * e(-x / 40) * (1 - e(-t / 5))),
          _form(status="ask", questions=[{"about": "boundary", "question": "土柱的上表面和底部是什么情况？", "why": "没有说明边界",
                                          "options": ["上表面固定含水率", "都不透水"]}],
                equation="u_t = D*u_xx", length_unit="cm", time_unit="d", domain=[(0, 100)], t_final=14,
                coefficients=[("D", 1e-6, "m^2/s")], columns=[("深度cm", "x", "cm", "u"), ("天", "t", "d", "u"), ("含水率", "value", "1", "u")]),
          ask=("boundary",)),
        f("sensor-outside", "一根 10 厘米长的铝棒，热扩散系数 0.97 cm²/s，两端保持 0 °C，热电偶误差 0.5 °C，位置单位是厘米。",
          _long("x,t_s,T_C", (2, 8, 14, 18), range(5, 65, 5), lambda x, t: 60 * s(pi * x / 20) * e(-t / 45)),
          _form(title="铝棒", equation="u_t = a*u_xx", unit="°C", length_unit="cm", time_unit="s", domain=[(0, 10)], t_final=60,
                coefficients=[("a", 0.97, "cm^2/s")], boundary_value="0", noise=0.5, noise_unit="°C",
                columns=[("x", "x", "cm", "u"), ("t_s", "t", "s", "u"), ("T_C", "value", "°C", "u")]),
          ask=("domain", "column", "unit"), note="传感器在 18 cm，棒只有 10 cm"),
        f("no-time", "长 1 的杆在变冷，热扩散系数 0.1，两端 0 度，无量纲，误差 0.01。",
          "x,value\n" + "\n".join(f"{x:g},{s(pi * x) * 0.6:.3f}" for x in (0.1, 0.25, 0.4, 0.55, 0.7, 0.85)),
          _form(title="变冷的杆", equation="u_t = a*u_xx", domain=[(0, 1)], t_final=1, coefficients=[("a", 0.1, "1")], boundary_value="0",
                noise=0.01, noise_unit="1", columns=[("x", "x", "1", "u"), ("value", "value", "1", "u")]),
          ask=("time", "column"), note="表里没有时间"),
        f("two-speeds", "环形管道长 10 m，气体以 2 m/s 匀速流动，带着示踪气体走，扩散忽略。流量计显示流速是 0.5 m/s。浓度误差 0.01。",
          _long("x_m,t_s,c", (1, 4, 7), [0.25 * k for k in range(1, 17)], lambda x, t: 0.5 + 0.4 * s(2 * pi * (x - 2 * t) / 10)),
          _form(status="ask", questions=[{"about": "coefficient", "question": "流速到底是 2 m/s 还是 0.5 m/s？", "why": "描述里有两个数",
                                          "options": ["2 m/s", "0.5 m/s"]}],
                equation="u_t + V*u_x = 0", length_unit="m", time_unit="s", domain=[(0, 10)], t_final=4, coefficients=[("V", 2, "m/s")],
                boundary="periodic", columns=[("x_m", "x", "m", "u"), ("t_s", "t", "s", "u"), ("c", "value", "1", "u")]),
          ask=("coefficient",)),
        f("unit-unclear", "一根 0.2 m 长的石墨棒，热扩散系数 1.2 cm²/s，两端保持 0 °C，热电偶误差 0.5 °C。时间列没有写单位，我也记不清是秒还是分钟。",
          _long("x_m,time,T_C", (0.04, 0.09, 0.14, 0.18), [0.5 * k for k in range(1, 13)], lambda x, t: 70 * s(pi * x / 0.2) * e(-t * 0.25)),
          _form(status="ask", questions=[{"about": "unit", "question": "时间列的单位是秒还是分钟？", "why": "差 60 倍，会改变结论",
                                          "options": ["秒", "分钟"]}],
                equation="u_t = a*u_xx", unit="°C", length_unit="m", time_unit="s", domain=[(0, 0.2)], t_final=6,
                coefficients=[("a", 1.2, "cm^2/s")], columns=[("x_m", "x", "m", "u"), ("time", "t", "s", "u"), ("T_C", "value", "°C", "u")]),
          ask=("unit", "time", "column")),
    ]


# --- grading -------------------------------------------------------------------------------------------


def _numbers(plan: StudyPlan) -> dict:
    """The plan's equation, boundaries and readings in SI-like numbers, so that a different choice of units does not matter."""
    from .units import parse_unit

    p = plan.problem
    L, S = parse_unit(plan.units["x"]).factor, parse_unit(plan.units["t"]).factor
    return {"L": L, "S": S, "domain": [(a * L, b * L) for a, b in p.domain], "coords": plan.obs.coords * L,
            "times": plan.obs.times * S}


def _field(plan: StudyPlan, name: str):
    from .units import parse_unit

    unit = parse_unit(plan.units.get(name, "1"))
    return unit.factor, unit.offset


def _rates(plan: StudyPlan, seed: int = 0) -> np.ndarray:
    """The right-hand sides evaluated on one physical state (the same for every choice of units): each equation of the plan
    as residual values per second. Two plans with the same physics give the same numbers."""
    p, rng = plan.problem, np.random.default_rng(seed)
    n = _numbers(plan)
    names = p.components or ("u",)
    text = p.equation or "u_t = alpha*u_xx"
    count, table, values = 40, {}, {}
    axes_all = ("", "x", "y", "xx", "yy", "xy", "t", "tt")
    base = {(c, a): rng.uniform(0.2, 1.5, count) for c in sorted(names) for a in axes_all}
    words = {}
    for i, c in enumerate(names):
        factor, offset = _field(plan, c)
        for a in axes_all:
            key = f"q{i}{a or 'o'}"
            table[key] = sp.Symbol(key, real=True)
            words[f"{c}_{a}" if a else c] = key
            physical = base[c, a] + (300.0 if offset and not a else 0.0)  # an absolute temperature
            per = 1.0
            for ch in a:
                per *= n["S"] if ch == "t" else n["L"]
            values[key] = (physical - (offset if not a else 0.0)) / factor * per
        words[f"{c}_yx"] = words[f"{c}_xy"]
    fixed = {k: sp.Symbol(k) for k in p.coefficients}
    out = []
    for part in [q for q in re.split(r"[;\n]", text) if q.strip()]:
        left, _, right = part.partition("=")
        body = re.sub(r"[A-Za-z][A-Za-z0-9_]*", lambda m: words.get(m.group(0), m.group(0)), f"({left}) - ({right})")
        source = p.source if "f" not in p.coefficients else "0"
        body = re.sub(r"\bf\b", f"({source})", body)
        expr = parse_expr(body, None, {**table, **fixed}).subs({fixed[k]: v for k, v in p.coefficients.items()})
        lead = next((c for c in names if re.search(rf"\b{c}_t+\b", part)), None)
        if "f" not in re.findall(r"[A-Za-z]\w*", part) and lead == names[0] and (p.source or "0") != "0":
            expr = expr - parse_expr(p.source, p.coefficients)
        if lead is not None:  # normalised to 1 x the time derivative, in physical units
            order = "tt" if re.search(rf"\b{lead}_tt\b", part) else "t"
            slope = sp.diff(expr, table[words[f"{lead}_{order}"]])
            expr = expr / slope
            factor = _field(plan, lead)[0] / n["S"] ** len(order)
        else:
            slope = next((sp.diff(expr, s) for s in sorted(expr.free_symbols, key=str) if sp.diff(expr, s) != 0), 1)
            expr, factor = expr / slope, 1.0
        used = sorted(expr.free_symbols, key=str)
        points = {X: 0.31 * np.ones(count), Y: 0.62 * np.ones(count), T: 0.13 * np.ones(count)}
        args = [values[s.name] if s.name in values else points[s] for s in used]
        out.append((lead or "~", factor * np.broadcast_to(np.asarray(sp.lambdify(used, expr, "numpy")(*args), dtype=float), (count,))))
    return np.concatenate([v for _, v in sorted(out, key=lambda q: q[0])])


def _close(a, b, rel=1e-3) -> bool:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a.shape == b.shape and bool(np.all(np.abs(a - b) <= rel * max(1e-300, float(np.max(np.abs(b), initial=0.0)))))


def differences(plan: StudyPlan, right: StudyPlan) -> list[str]:
    """What in ``plan`` is not what the reference says, in words; empty when they pose the same problem."""
    p, q, out = plan.problem, right.problem, []
    a, b = _numbers(plan), _numbers(right)
    if p.dim != q.dim:
        return ["维数不对"]
    if not _close(a["domain"], b["domain"]):
        out.append(f"区域不对：{p.domain}")
    if a["coords"].shape != b["coords"].shape or not _close(np.sort(a["coords"], axis=0), np.sort(b["coords"], axis=0)):
        out.append("传感器位置不对")
    if not _close(np.sort(a["times"]), np.sort(b["times"])):
        out.append("读数时刻不对")
    fa, fb = _field(plan, plan.obs.variables[0]), _field(right, right.obs.variables[0])
    if not _close(np.sort(plan.obs.values * fa[0] + fa[1]), np.sort(right.obs.values * fb[0] + fb[1])):
        out.append("读数的单位不对")
    sa, sb = float(np.median(plan.obs.sigma())) * fa[0], float(np.median(right.obs.sigma())) * fb[0]
    if not 0.5 <= sa / sb <= 2.0:
        out.append(f"噪声不对：{sa:.3g}，应为 {sb:.3g}")
    if set(plan.unknown) and not set(right.unknown) or set(right.unknown) and not set(plan.unknown):
        out.append("未知系数不对")
    elif not plan.unknown:
        if sorted(p.components or ("u",)) != sorted(q.components or ("u",)):
            out.append(f"未知量不对：{p.components}")
        elif not _close(_rates(plan), _rates(right), 1e-3):
            out.append(f"方程不对：{plan.form['equation']}，系数 {p.coefficients}")
    if p.boundary != q.boundary:
        out.append(f"边界类型不对：{p.boundary}")
    elif p.boundary in ("dirichlet", "neumann", "robin"):
        for t in (0.0, 0.5):
            for end in (0, 1):
                g = float(p.fn("boundary_value")(p.domain[0][end], 0.0, t * p.t_final))
                h = float(q.fn("boundary_value")(q.domain[0][end], 0.0, t * q.t_final))
                if p.boundary == "dirichlet":
                    g, h = g * fa[0] + fa[1], h * fb[0] + fb[1]
                else:
                    g, h = g * fa[0] / a["L"], h * fb[0] / b["L"]
                if abs(g - h) > 1e-3 * max(1.0, abs(h)):
                    out.append("边界值不对")
                    return out
        if p.boundary == "robin" and not _close(np.array(p.robin) / a["L"], np.array(q.robin) / b["L"]):
            out.append("散热系数不对")
    elif p.boundary in ("channel", "box"):
        def walls(problem):
            return {k: [wall_condition(c, problem.coefficients) for c in v] for k, v in (problem.walls or {}).items()}

        if walls(p) != walls(q):
            out.append(f"壁面条件不对：{p.walls}")
    return out


def grade(fixture: StudyFixture, plan: StudyPlan | None, error: str = "") -> dict:
    """``outcome``: right | asked (as it should) | asked_needlessly | wrong | failed; ``ok`` for the first three."""
    row = {"name": fixture.name, "should_ask": bool(fixture.ask), "detail": error, "questions": []}
    if plan is None:
        return {**row, "outcome": "failed", "ok": False}
    row["questions"] = [q.question for q in plan.questions]
    if plan.unsupported:
        return {**row, "outcome": "wrong", "ok": False, "detail": f"说算不了：{plan.unsupported}"}
    if plan.questions:
        if fixture.ask:
            hit = any(q.about in fixture.ask for q in plan.questions)
            return {**row, "outcome": "asked" if hit else "wrong", "ok": hit, "detail": "" if hit else "问的不是缺的那一项"}
        return {**row, "outcome": "asked_needlessly", "ok": True}
    right = build(fixture.reference, Table.read(fixture.csv), fixture.text)
    if not right.ready:
        return {**row, "outcome": "wrong", "ok": False, "detail": "缺了信息却没有问，直接算了"}
    wrong = differences(plan, right)
    return {**row, "outcome": "wrong" if wrong else "right", "ok": not wrong, "detail": "；".join(wrong)}


def run_study_eval(brain, progress=None) -> list[dict]:
    """Every fixture through ``plan_study`` with ``brain``, graded."""
    rows = []
    for f in fixtures():
        try:
            plan, error = plan_study(brain, f.text, Table.read(f.csv)), ""
        except (ValueError, RuntimeError) as exc:
            plan, error = None, str(exc)
        rows.append(grade(f, plan, error))
        if progress:
            progress(rows[-1])
    return rows


def summary(rows: list[dict]) -> dict:
    count = {k: sum(r["outcome"] == k for r in rows) for k in ("right", "asked", "asked_needlessly", "wrong", "failed")}
    passed = sum(r["ok"] for r in rows)
    return {**count, "cases": len(rows), "passed": passed, "rate": passed / max(1, len(rows)),
            "missed_questions": sum(r["should_ask"] and r["outcome"] == "wrong" for r in rows)}


# --- from the form to the verdict -------------------------------------------------------------------------


def simulate(fixture: StudyFixture, seed: int) -> tuple[StudyPlan, Callable]:
    """The fixture's study with readings that do obey its equation, and the hidden truth ``u(x, y, times)``: the readings
    written in the fixtures only have to look plausible. The true initial data (and an unknown coefficient) differ from what
    the form says, as they would in life. Not for a flow, which has an exam of its own (``flow_exam``)."""
    plan = build(fixture.reference, Table.read(fixture.csv), fixture.text)
    if not plan.ready or plan.route not in ("lines", "planes"):
        raise ValueError(f"{fixture.name} cannot be simulated")
    p, obs, rng = plan.problem, plan.obs, np.random.default_rng([seed, *fixture.name.encode()])
    data = {**p.to_dict(), "kind": "study", "equation": plan.form["equation"]}
    data["coefficients"] = {k: v * (1.25 if k in plan.unknown else 1.0) for k, v in p.coefficients.items()}
    true = PDEProblem.from_dict(data)
    if plan.route == "lines":
        reading = read_equation(true.equation, tuple(true.coefficients))
        model = LineModel(true, reading, 193)
        shapes = correction_basis(model.x, true.boundary, 6)
        off = (rng.normal(size=shapes[1].shape) * shapes[1]) @ shapes[0]
    else:
        model = PlaneModel(true, read_plane(true.equation, tuple(true.coefficients), true.components), 48)
        basis = Basis(true, 3, np.ones(model.fields))
        off = basis.on(model) @ (rng.normal(size=basis.count) * basis.wavenumber**-2.0)
    start = model.initial()
    size = max(float(np.max(np.abs(obs.values))), 1e-12)
    changed = start + np.pad(0.15 * size * off / max(float(np.std(off)), 1e-12), (0, start.size - off.size))
    if np.min(start) > -0.1 * size and np.min(obs.values) > -5 * np.max(obs.sigma()) and plan.route == "lines":
        changed = size * (0.03 * np.logaddexp(0.0, changed / (0.03 * size)) + 0.02)  # smooth and clear of zero
    levels = np.linspace(0.0, true.t_final, 201)

    def truth(x, y, times):
        at = model.values(np.asarray(x) if y is None else np.stack([np.ravel(x), np.ravel(y)], axis=1))
        run = model.run(changed[None, :, None], model.theta()[None], levels, None, 8, watch=at)[:, 0, :, 0]
        return CubicSpline(levels, run)(np.asarray(times))

    spots, which = np.unique(obs.coords, axis=0, return_inverse=True)
    when, level = np.unique(obs.times, return_inverse=True)
    clean = truth(spots[:, 0], None if true.dim == 1 else spots[:, 1], when)[level.ravel(), which.ravel()]
    obs.values = clean + obs.sigma() * rng.normal(size=clean.size)
    if not fixture.reference["initial"].strip():  # the first guess is made from the readings, so from these ones
        plan.problem = PDEProblem.from_dict({**p.to_dict(), "initial": _first_guess(obs, p)})
    return plan, truth


def run_whole(fixture: StudyFixture, agent, seed: int) -> dict:
    """One simulated study through assimilation and verdict, scored against the hidden truth."""
    plan, truth = simulate(fixture, seed)
    report = run_study(plan, agent)
    r = report.result
    if plan.route == "lines":
        true, u = truth(r.x, None, r.times), r.u
    else:
        X, Y = np.meshgrid(r.x, r.y)
        true, u = truth(X, Y, r.times), r.u[:, 0].reshape(r.times.size, -1)
    return {"name": fixture.name, "seed": seed, "state": report.state, "action": report.action, "tol": report.tol,
            "error": relative_l2(u, true), "reasons": report.reasons}


def _whole_job(job: tuple) -> dict:
    import tempfile

    from .agent import PDEAgent

    name, seed = job
    fixture = next(f for f in fixtures() if f.name == name)
    with tempfile.TemporaryDirectory() as home:
        try:
            row = run_whole(fixture, PDEAgent(home=home), seed)
        except (ValueError, RuntimeError, FloatingPointError) as exc:
            return {"name": name, "seed": seed, "state": "failed", "tol": None, "error": None, "false": False, "why": str(exc)}
    return {**row, "false": row["state"] == "verified" and row["error"] > row["tol"], "why": ""}


def run_whole_eval(repeats: int, seed: int = 20_264_100, workers: int | None = None, progress=None) -> list[dict]:
    """Every fixture that can be simulated, ``repeats`` times: reference form, noisy readings that obey the equation, the
    agent's verdict, then the hidden truth."""
    import multiprocessing as mp
    import os
    from concurrent.futures import ProcessPoolExecutor

    names = []
    for f in fixtures():
        plan = build(f.reference, Table.read(f.csv), f.text)
        if plan.ready and plan.route in ("lines", "planes") and not f.ask:
            names.append(f.name)
    threads = {name: os.environ.get(name) for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}
    os.environ.update(dict.fromkeys(threads, "1"))
    rows = []
    try:
        with ProcessPoolExecutor(max_workers=workers or min(os.cpu_count() or 1, 8), mp_context=mp.get_context("spawn")) as pool:
            for row in pool.map(_whole_job, [(n, seed + k) for n in names for k in range(repeats)]):
                rows.append(row)
                if progress:
                    progress(row)
    finally:
        for name, value in threads.items():
            os.environ.pop(name) if value is None else os.environ.update({name: value})
    return rows


class ReferenceBrain:
    """Stands in for a language model in tests: answers every fixture with its reference form."""

    provider = "reference"

    def complete_json(self, system, messages, schema, effort=None, example=None):
        text = messages[0]["content"]
        for f in fixtures():
            if f.text in text:
                form = copy.deepcopy(f.reference)
                if "你问过" in text and form["status"] == "ask":
                    form.update(status="ready", questions=[], boundary_value=form["boundary_value"] or "0")
                return form, "{}"
        raise RuntimeError("no such fixture")


__all__ = ["StudyFixture", "fixtures", "grade", "differences", "run_study_eval", "summary", "simulate", "run_whole", "run_whole_eval", "ReferenceBrain",
           "FormError"]
