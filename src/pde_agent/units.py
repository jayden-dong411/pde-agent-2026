"""Units of measurement for the study route (v4.0.0): conversion of the columns of a file and a check that every term of
an equation has the same dimensions.

The language model only says which unit a number is in; the factors come from here. Base units: m, s, K, kg, mol, A, cd.
A unit this table does not know (``ppm``, ``count``) is a dimension of its own, so it can stand in an equation but is
never converted into something else.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from fractions import Fraction

import sympy as sp

BASE = ("m", "s", "K", "kg", "mol", "A", "cd")


@dataclass(frozen=True)
class Unit:
    """``value_in_base = factor * value + offset`` with ``dims`` a sorted tuple of (base unit, power)."""

    factor: float = 1.0
    dims: tuple[tuple[str, Fraction], ...] = ()
    offset: float = 0.0

    def __mul__(self, other: Unit) -> Unit:
        powers = dict(self.dims)
        for name, p in other.dims:
            powers[name] = powers.get(name, Fraction(0)) + p
        return Unit(self.factor * other.factor, _clean(powers))

    def __pow__(self, p) -> Unit:
        p = Fraction(p).limit_denominator(24)
        return Unit(self.factor ** float(p), _clean({k: v * p for k, v in self.dims}))

    @property
    def plain(self) -> bool:
        return not self.dims

    def text(self) -> str:
        return "·".join(k if p == 1 else f"{k}^{p}" for k, p in self.dims) or "1"


def _clean(powers: dict) -> tuple:
    return tuple(sorted((k, p) for k, p in powers.items() if p != 0))


def _one(name: str, factor: float = 1.0) -> Unit:
    return Unit(factor, ((name, Fraction(1)),))


_M, _S, _K, _KG = _one("m"), _one("s"), _one("K"), _one("kg")
_N = _KG * _M * _S**-2
_J = _N * _M
_W = _J * _S**-1


def _scaled(unit: Unit, factor: float) -> Unit:
    return Unit(unit.factor * factor, unit.dims)


# units that take the prefixes below, then those that do not
_PREFIXABLE = {"m": _M, "s": _S, "g": _scaled(_KG, 1e-3), "K": _K, "mol": _one("mol"), "A": _one("A"), "N": _N,
               "J": _J, "W": _W, "Pa": _N * _M**-2, "Hz": _S**-1, "L": _scaled(_M**3, 1e-3), "l": _scaled(_M**3, 1e-3),
               "M": _scaled(_one("mol") * _M**-3, 1e3), "V": _W * _one("A") ** -1, "eV": _scaled(_J, 1.602176634e-19)}
_PLAIN = {"min": _scaled(_S, 60.0), "h": _scaled(_S, 3600.0), "hr": _scaled(_S, 3600.0), "hour": _scaled(_S, 3600.0),
          "d": _scaled(_S, 86400.0), "day": _scaled(_S, 86400.0), "yr": _scaled(_S, 365.25 * 86400.0),
          "year": _scaled(_S, 365.25 * 86400.0), "week": _scaled(_S, 7 * 86400.0),
          "°C": Unit(1.0, _K.dims, 273.15), "degC": Unit(1.0, _K.dims, 273.15), "℃": Unit(1.0, _K.dims, 273.15),
          "°F": Unit(5 / 9, _K.dims, 459.67 * 5 / 9), "degF": Unit(5 / 9, _K.dims, 459.67 * 5 / 9),
          "in": _scaled(_M, 0.0254), "ft": _scaled(_M, 0.3048), "mile": _scaled(_M, 1609.344), "t": _scaled(_KG, 1e3),
          "bar": _scaled(_N * _M**-2, 1e5), "atm": _scaled(_N * _M**-2, 101325.0), "cal": _scaled(_J, 4.184),
          "%": Unit(0.01), "rad": Unit(), "deg": Unit(math.pi / 180), "1": Unit()}
_PREFIX = {"n": 1e-9, "u": 1e-6, "µ": 1e-6, "μ": 1e-6, "m": 1e-3, "c": 1e-2, "d": 1e-1, "h": 1e2, "k": 1e3, "M": 1e6,
           "G": 1e9}
_CHINESE = {"毫米": "mm", "厘米": "cm", "分米": "dm", "千米": "km", "公里": "km", "微米": "um", "米": "m", "毫秒": "ms",
            "分钟": "min", "小时": "h", "秒": "s", "天": "d", "日": "d", "年": "yr", "摄氏度": "°C", "华氏度": "°F",
            "开尔文": "K", "开": "K", "千克": "kg", "公斤": "kg", "毫克": "mg", "克": "g", "毫升": "mL", "升": "L",
            "摩尔": "mol", "无量纲": "1", "度": "°C"}
_TOKEN = re.compile(r"\s*(?:(\*\*|[*/·^()])|([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)|([^\W\d_]+|[°℃%][A-Za-z]*))")
_SUPER = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")


def _named(word: str) -> Unit:
    if word in _PLAIN:
        return _PLAIN[word]
    if word in _PREFIXABLE:
        return _PREFIXABLE[word]
    if len(word) > 1 and word[0] in _PREFIX and word[1:] in _PREFIXABLE:
        return _scaled(_PREFIXABLE[word[1:]], _PREFIX[word[0]])
    if word == "kg":
        return _KG
    return _one(word)  # an unknown unit: a dimension of its own


def parse_unit(text: str | None) -> Unit:
    """``"mm^2/s"``, ``"W/(m*K)"``, ``"m²/s"``, ``"1/min"``, ``"°C"``; ``""`` and ``"1"`` are no unit. ValueError if unreadable."""
    raw = (text or "").strip()
    if raw in ("", "1", "-", "none", "无", "无量纲"):
        return Unit()
    raw = re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+", lambda m: "^" + m.group(0).translate(_SUPER), raw)
    for word in sorted(_CHINESE, key=len, reverse=True):
        raw = raw.replace(word, f" {_CHINESE[word]} ")
    raw = re.sub(r"平方\s*([^\W\d_]+)", r"\1^2", raw)
    raw = re.sub(r"立方\s*([^\W\d_]+)", r"\1^3", raw)
    raw = raw.replace("每", "/").replace("**", "^")
    tokens, at = [], 0
    raw = raw.strip()
    while at < len(raw):
        m = _TOKEN.match(raw, at)
        if not m or m.end() == at:
            raise ValueError(f"看不懂的单位：{text!r}")
        tokens.append(m.group(1) or m.group(2) or m.group(3))
        at = m.end()
    if len(tokens) == 1 and tokens[0] in _PLAIN:
        return _PLAIN[tokens[0]]
    at = 0

    def atom() -> Unit:
        nonlocal at
        if at >= len(tokens):
            raise ValueError(f"看不懂的单位：{text!r}")
        token = tokens[at]
        at += 1
        if token == "(":
            inner = product()
            if at >= len(tokens) or tokens[at] != ")":
                raise ValueError(f"单位里括号不配对：{text!r}")
            at += 1
            unit = inner
        elif re.fullmatch(r"[+-]?\d.*", token):
            unit = Unit(float(token))
        elif token in "*/·^)":
            raise ValueError(f"看不懂的单位：{text!r}")
        else:
            unit = _named(token)
            unit = Unit(unit.factor, unit.dims)  # an offset means nothing inside a product
        if at < len(tokens) and tokens[at] == "^":
            at += 1
            if at < len(tokens) and re.fullmatch(r"[+-]?\d+(\.\d+)?", tokens[at]):
                unit = unit ** Fraction(tokens[at])
                at += 1
            else:
                raise ValueError(f"单位的幂次要是数字：{text!r}")
        elif at < len(tokens) and re.fullmatch(r"-?\d", tokens[at]) and token not in "()" and not token[0].isdigit():
            unit = unit ** int(tokens[at])  # "m2/s"
            at += 1
        return unit

    def product() -> Unit:
        nonlocal at
        unit = atom()
        while at < len(tokens) and tokens[at] != ")":
            if tokens[at] in "*·":
                at += 1
                unit = unit * atom()
            elif tokens[at] == "/":
                at += 1
                unit = unit * atom() ** -1
            else:
                unit = unit * atom()
        return unit

    out = product()
    if at != len(tokens):
        raise ValueError(f"看不懂的单位：{text!r}")
    return out


def convert(value, source: str, target: str, difference: bool = False):
    """``value`` (a number or an array) from one unit to another; ``difference``: a width such as a noise level, so the zero
    points of °C and K do not matter."""
    a, b = parse_unit(source), parse_unit(target)
    if a.dims != b.dims:
        raise ValueError(f"单位 {source or '1'} 和 {target or '1'} 不是同一种量")
    if difference:
        return value * (a.factor / b.factor)
    return (value * a.factor + a.offset - b.offset) / b.factor


def dimensions(expr: sp.Expr, known: dict[sp.Symbol, Unit]) -> tuple | None:
    """The dimensions of an expression; None for a bare 0, which fits anywhere. ValueError when its terms do not match."""
    if expr == 0:
        return None
    if expr.is_number:
        return ()
    if expr.is_Symbol:
        return known[expr].dims
    if expr.is_Add:
        found = [(d, term) for term in expr.args if (d := dimensions(term, known)) is not None]
        for d, term in found[1:]:
            if d != found[0][0]:
                raise ValueError(f"{found[0][1]} 的单位是 {Unit(1, found[0][0]).text()}，{term} 的单位是 {Unit(1, d).text()}，不能相加")
        return found[0][0] if found else None
    if expr.is_Mul:
        unit = Unit()
        for factor in expr.args:
            unit = unit * Unit(1.0, dimensions(factor, known) or ())
        return unit.dims
    if expr.is_Pow:
        base, power = expr.args
        inside = dimensions(base, known) or ()
        if not power.is_number:
            if dimensions(power, known) or inside:
                raise ValueError(f"{expr} 的底数和指数都不能带单位")
            return ()
        return (Unit(1.0, inside) ** Fraction(str(sp.nsimplify(power)))).dims if inside else ()
    if isinstance(expr, (sp.Abs, sp.Min, sp.Max)):
        return dimensions(sp.Add(*expr.args, evaluate=False) if len(expr.args) > 1 else expr.args[0], known)
    for arg in expr.args:  # sin, exp, tanh, ...
        if dimensions(arg, known):
            raise ValueError(f"{expr.func.__name__}() 里面的 {arg} 带着单位")
    return ()


__all__ = ["Unit", "parse_unit", "convert", "dimensions"]
