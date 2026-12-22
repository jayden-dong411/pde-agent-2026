"""Exams for the generic assimilation (``ensemble_da``) and its verdict: six 1-D equations with a hidden truth.

Every case is drawn at random (``random_specs``): the coefficients, the truth's initial modes (3 to 16, so some truths
hold structure finer than the 12 modes the smoother corrects), the error of the background, the layout, the number of
sensors, the readings and the noise. The assimilator gets the right equation and coefficients, the boundary data, the
background and the noisy readings; the truth only scores.

============================  =====================  ==================================================  ======
family                        solver                 truth                                               group
============================  =====================  ==================================================  ======
``heat``                      built in               exact sine series                                   tune
``advection``                 built in               exact Fourier series                                tune
``convection_diffusion``      learned skill          exact Fourier series                                tune
``fisher_kpp`` (nonlinear)    learned skill          fine reference run (scipy BDF, 1024 intervals)      tune
``burgers`` (nonlinear)       learned skill          exact, Cole-Hopf                                    hidden
``wave`` (2nd order in time)  built in               exact sine series                                   hidden
============================  =====================  ==================================================  ======

The verdict's thresholds were chosen on the ``tune`` families only; ``hidden`` families are the test that they carry
over to an equation nobody tuned for.

The three learned skills live in ``exam_skills/``. A language model wrote them (Claude, while this version was built,
not the agent through an API key), and ``exam_registry`` puts them through the same exam, installation and limited
child process as any skill the agent learns by itself.
"""

from __future__ import annotations

import math
import shutil
import tempfile
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Callable

import numpy as np

from .equations import EquationBook, builtin_equations
from .observation import LAYOUTS, ObservationSet, layout, relative_l2, sample
from .problem import PDEProblem
from .skills import SkillCandidate, SkillLibrary, SkillTask, validate_candidate
from .solvers import builtin_registry
from .solvers.base import SolverRegistry

TUNE_FAMILIES = ("heat", "advection", "convection_diffusion", "fisher_kpp")
HIDDEN_FAMILIES = ("burgers", "wave")
FAMILIES = TUNE_FAMILIES + HIDDEN_FAMILIES
FAMILY_NAMES = {"heat": "热方程", "advection": "对流方程", "convection_diffusion": "对流扩散（技能）",
                "fisher_kpp": "Fisher–KPP（技能）", "burgers": "黏性 Burgers（技能）", "wave": "波动方程"}
SKILLS = {  # family -> (equation text, coefficients of the exam, boundary)
    "convection_diffusion": ("u_t + c*u_x = D*u_xx + f", {"c": 1.0, "D": 0.01}, "periodic"),
    "fisher_kpp": ("u_t = D*u_xx + r*u*(1 - u) + f", {"D": 0.01, "r": 5.0}, "dirichlet"),
    "burgers": ("u_t + u*u_x = nu*u_xx + f", {"nu": 0.05}, "dirichlet"),
}
SKILL_DIR = Path(__file__).parent / "exam_skills"
TIME_ORDER = {"wave": 2}


# --- the registry with the learned skills ----------------------------------------------------------------


def install_exam_skills(root: Path | str, families=tuple(SKILLS)) -> SkillLibrary:
    """Examine the skills of ``families`` like any new one and install them into the library at ``root``."""
    library = SkillLibrary(root)
    have = {m.get("kind") for m in library.manifests()}
    for family in families:
        if family in have:
            continue
        text, coefficients, boundary = SKILLS[family]
        problem = PDEProblem(kind=family, domain=[(0.0, 1.0)], t_final=0.5, coefficients=coefficients,
                             boundary=boundary, boundary_value="0", initial="sin(2*pi*x)", equation=text)
        task = SkillTask.from_problem(problem, builtin_equations(), builtin_registry(), "generic assimilation exam")
        candidate = SkillCandidate((SKILL_DIR / f"{family}.py").read_text(encoding="utf-8"), [], f"{family} exam skill")
        report = validate_candidate(candidate, task)
        if not report.ok:
            raise RuntimeError(f"the exam skill for {family} failed its exam: {report.message}")
        library.install(candidate, report, task, origin="exam")
    return library


def exam_registry(root: Path | str, families=tuple(SKILLS)) -> tuple[SolverRegistry, EquationBook]:
    """The built-in solvers and equations plus the exam's learned skills, installed under ``root`` if needed."""
    registry, equations = builtin_registry(), builtin_equations()
    errors = install_exam_skills(root, families).load_into(registry, equations)
    if errors:
        raise RuntimeError("；".join(errors))
    return registry, equations


@lru_cache(maxsize=1)
def shared_registry() -> tuple[SolverRegistry, EquationBook]:
    """``exam_registry`` in a temporary folder that lives as long as this process."""
    import atexit

    root = tempfile.mkdtemp(prefix="pde-exam-skills-")
    atexit.register(shutil.rmtree, root, ignore_errors=True)
    return exam_registry(root)


# --- the cases -------------------------------------------------------------------------------------------


@dataclass
class GenericCase:
    name: str
    family: str
    problem: PDEProblem  # what the assimilator sees: no exact solution, a background initial guess
    obs: ObservationSet
    lf_coefficients: dict
    truth: Callable[[np.ndarray, np.ndarray], np.ndarray] = field(repr=False)  # hidden; (x, t) broadcast together
    layout: str = "uniform"
    time_order: int = 1

    def truth_on(self, x: np.ndarray, times: np.ndarray) -> np.ndarray:
        tt, xx = np.meshgrid(times, x, indexing="ij")
        return self.truth(xx, tt)

    def score(self, result) -> dict:
        truth = self.truth_on(result.x, result.times)
        return {"space_time": relative_l2(result.u, truth), "final": relative_l2(result.u[-1], truth[-1])}


def _modes_on(x, t, amplitudes, shape):
    x, t = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(t, dtype=float))
    out = np.zeros(x.shape)
    for k, a in enumerate(amplitudes, start=1):
        out = out + a * shape(k, x, t)
    return out


def _sine_text(amplitudes) -> str:
    return " + ".join(f"({float(a)!r})*sin({k}*pi*x)" for k, a in enumerate(amplitudes, start=1))


def _fourier_text(sines, cosines) -> str:
    return " + ".join(f"({float(a)!r})*sin({2 * k}*pi*x) + ({float(b)!r})*cos({2 * k}*pi*x)"
                      for k, (a, b) in enumerate(zip(sines, cosines), start=1))


def _nonnegative(base: np.ndarray, extra: np.ndarray) -> np.ndarray:
    """``extra`` halved until the sine series ``base + extra`` stays above 0 on (0, 1)."""
    x = np.linspace(0.0, 1.0, 257)
    shapes = np.sin(math.pi * np.outer(np.arange(1, base.size + 1), x))
    while np.min((base + extra) @ shapes) < -1e-12:
        extra = 0.5 * extra
        if np.max(np.abs(extra)) < 1e-9:
            return np.zeros_like(extra)
    return extra


def fisher_reference(u0: Callable, D: float, r: float, t_final: float, n: int = 1024, levels: int = 257) -> Callable:
    """Fisher-KPP by the method of lines on ``n`` intervals (zero boundary data) with scipy's BDF: a method and a code
    the agent does not have. Returns the field as a function of (x, t)."""
    from scipy.integrate import solve_ivp
    from scipy.interpolate import RectBivariateSpline

    x = np.linspace(0.0, 1.0, n + 1)
    lam = D * n**2

    def rhs(t, v):
        full = np.concatenate([[0.0], v, [0.0]])
        return lam * (full[2:] - 2 * v + full[:-2]) + r * v * (1 - v)

    def jac(t, v):
        import scipy.sparse as sparse

        off = np.full(n - 2, lam)
        return sparse.diags([off, -2 * lam + r * (1 - 2 * v), off], [-1, 0, 1], format="csc")

    # levels crowd toward t = 0, where the finest modes die off
    times = t_final * np.linspace(0.0, 1.0, levels) ** 2
    out = solve_ivp(rhs, (0.0, t_final), u0(x)[1:-1], method="BDF", t_eval=times, jac=jac, rtol=1e-7, atol=1e-9)
    if not out.success:
        raise RuntimeError(f"the Fisher-KPP reference run failed: {out.message}")
    field_ = np.zeros((levels, n + 1))
    field_[:, 1:-1] = out.y.T
    spline = RectBivariateSpline(np.sqrt(times / t_final), x, field_, kx=3, ky=3)

    def truth(px, pt):
        px, pt = np.broadcast_arrays(np.asarray(px, dtype=float), np.asarray(pt, dtype=float))
        return spline.ev(np.sqrt(np.clip(pt / t_final, 0.0, 1.0)), px)

    return truth


def _cole_hopf_scale(amps: np.ndarray, nu: float) -> float:
    """1, or the first of 1/2, 1/4, ... at which the Cole-Hopf truth of ``amps`` can be computed to full precision."""
    from .da_exam import cole_hopf_coefficients

    scale = 1.0
    while True:
        try:
            cole_hopf_coefficients(scale * amps, nu)
            return scale
        except ValueError:
            scale /= 2


def generic_case(spec: dict) -> GenericCase:
    """The case a spec of ``random_specs`` describes (see there for the keys)."""
    family, seed = spec["family"], int(spec["seed"])
    if family not in FAMILIES:
        raise ValueError(f"family must be one of {', '.join(FAMILIES)}")
    rng = np.random.default_rng([seed, FAMILIES.index(family)])
    k = np.arange(1, int(spec["modes"]) + 1)
    err, bias, c = float(spec["background_error"]), float(spec["bias"]), dict(spec["coefficients"])
    t_final = float(spec["t_final"])
    name = f"{family}-{spec['kind']}-{spec['sensors']}-{seed}"
    common = {"domain": [(0.0, 1.0)], "t_final": t_final, "coefficients": c, "name": name}
    if family in ("advection", "convection_diffusion"):
        k = k[: max(1, k.size // 2)]  # each wavenumber has a sine and a cosine
        a, b = rng.normal(0.0, 1.0 / k), rng.normal(0.0, 1.0 / k)
        text = _fourier_text(a + rng.normal(0.0, err / k), b + rng.normal(0.0, err / k))
        speed, D = c["c"], c.get("D", 0.0)

        def truth(x, t):
            def wave(fn):
                return lambda j, x, t: (np.exp(-D * (2 * math.pi * j) ** 2 * t) * fn(2 * math.pi * j * (x - speed * t)))
            return _modes_on(x, t, a, wave(np.sin)) + _modes_on(x, t, b, wave(np.cos))

        problem = PDEProblem(kind=family, boundary="periodic", initial=text,
                             equation=SKILLS[family][0] if family in SKILLS else "", **common)
        lf = {**c, "c": speed * (1 + 0.1 * bias)}
    else:
        size = 1.5 if family == "burgers" else 1.0
        amps = rng.normal(0.0, size / k)
        if family == "fisher_kpp":  # a population: a bump plus ripples, kept near [0, 1.5]
            amps = 0.3 * amps
            amps[0] = rng.uniform(0.4, 1.0)
            err = 0.5 * err
        wrong = rng.normal(0.0, err * size / k)
        if family == "burgers":  # too steep for its viscosity, the exact solution loses digits: take milder data
            scale = _cole_hopf_scale(amps, c["nu"])
            amps, wrong = scale * amps, scale * wrong
        if family == "fisher_kpp":  # below 0 the equation blows up in finite time: shrink the ripples until it cannot
            amps[1:] = _nonnegative(amps * (k == 1), amps * (k > 1))[1:]
            wrong = _nonnegative(amps, wrong)
        guess = amps + wrong
        text = _sine_text(guess)
        problem = PDEProblem(kind=family, boundary_value="0", initial=text,
                             equation=SKILLS[family][0] if family in SKILLS else "", **common)
        if family == "heat":
            alpha = c["alpha"]
            truth = lambda x, t: _modes_on(x, t, amps, lambda j, x, t: (  # noqa: E731
                np.exp(-alpha * (j * math.pi) ** 2 * t) * np.sin(j * math.pi * x)))
            lf = {"alpha": alpha * (1 + bias)}
        elif family == "wave":
            speed = c["c"]
            truth = lambda x, t: _modes_on(x, t, amps, lambda j, x, t: (  # noqa: E731
                np.cos(speed * j * math.pi * t) * np.sin(j * math.pi * x)))
            lf = {"c": speed * (1 + 0.1 * bias)}
        elif family == "burgers":
            from .da_exam import BurgersCase

            truth = BurgersCase(name, problem, None, {}, amps, c["nu"]).truth
            lf = {"nu": c["nu"] * (1 + bias)}
        else:
            truth = fisher_reference(lambda x: _modes_on(x, 0.0, amps, lambda j, x, t: np.sin(j * math.pi * x)),
                                     c["D"], c["r"], t_final)
            lf = {**c, "r": c["r"] * (1 + 0.5 * bias)}
    case = GenericCase(name, family, problem, None, lf, truth, spec["kind"], TIME_ORDER.get(family, 1))
    readings = int(spec["readings"])
    times = t_final * (np.arange(readings) + 1) / readings
    grid = np.linspace(0.0, 1.0, 257)
    top = float(np.max(np.abs(case.truth_on(grid, np.array([0.0, t_final])))))
    case.obs = sample(case.truth, layout(spec["kind"], int(spec["sensors"]), seed=seed), times,
                      float(spec["noise"]) * top, seed=seed)
    return case


def demo_case(family: str, seed: int = 0, sensors: int = 6, kind: str = "uniform") -> GenericCase:
    """A case for the web page and the command line: middle-of-the-road settings, only the truth is drawn."""
    coefficients, t_final = {
        "heat": ({"alpha": 0.05}, 0.5), "advection": ({"c": 1.0}, 1.0),
        "convection_diffusion": ({"c": 1.0, "D": 0.01}, 0.8), "fisher_kpp": ({"D": 0.01, "r": 4.0}, 0.8),
        "burgers": ({"nu": 0.05}, 0.8), "wave": ({"c": 1.0}, 1.0)}[family]
    return generic_case({"family": family, "seed": seed, "coefficients": coefficients, "t_final": t_final, "kind": kind,
                         "sensors": sensors, "noise": 0.01, "readings": 20, "background_error": 0.3, "bias": 0.5,
                         "modes": 6})


def misinformed(case: GenericCase, factor: float = 1.5) -> GenericCase:
    """The same readings, but the problem's first coefficient is ``factor`` times too large (v3.12.0)."""
    from dataclasses import replace

    told = dict(case.problem.coefficients)
    name = next(iter(told))
    told[name] *= factor
    return replace(case, problem=PDEProblem.from_dict({**case.problem.to_dict(), "coefficients": told}))


def random_specs(count: int, families=FAMILIES, seed: int = 20_261_222) -> list[dict]:
    """``count`` cases per family, at random: 2 to 10 sensors in any layout, noise 0.5% to 5%, 10 to 40 readings per
    sensor, background error 0.15 to 0.6 (over the mode number), 3 to 16 initial modes, random coefficients.

    The draw of one family does not depend on which others are asked for."""
    specs = []
    for family in families:
        rng = np.random.default_rng([seed, FAMILIES.index(family)])

        def between(low, high):
            return float(np.round(rng.uniform(low, high), 4))

        for index in range(int(count)):
            coefficients, t_final = {
                "heat": lambda: ({"alpha": between(0.01, 0.1)}, between(0.2, 0.6)),
                "advection": lambda: ({"c": between(0.5, 1.5)}, between(0.5, 1.5)),
                "convection_diffusion": lambda: ({"c": between(0.5, 1.5), "D": between(0.002, 0.02)}, between(0.4, 1.0)),
                "fisher_kpp": lambda: ({"D": between(0.002, 0.02), "r": between(1.0, 8.0)}, between(0.4, 1.0)),
                "burgers": lambda: ({"nu": between(0.03, 0.1)}, between(0.4, 1.0)),
                "wave": lambda: ({"c": between(0.5, 1.5)}, between(0.5, 1.5)),
            }[family]()
            specs.append({
                "family": family, "index": index, "seed": 5000 + index, "coefficients": coefficients,
                "t_final": t_final, "kind": str(rng.choice(LAYOUTS)), "sensors": int(rng.integers(2, 11)),
                "noise": float(rng.choice([0.005, 0.01, 0.02, 0.05])), "readings": int(rng.choice([10, 20, 40])),
                "background_error": between(0.15, 0.6), "bias": between(0.2, 1.0), "modes": int(rng.integers(3, 17))})
    return specs
