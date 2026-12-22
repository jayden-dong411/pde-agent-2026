"""v3.12.0: the general 1-D solver, unknown coefficients, free ends, and the check of the equation itself."""

import json
import math

import numpy as np
import pytest

from pde_agent.agent import PDEAgent
from pde_agent.da_agent import assimilate_with_agent
from pde_agent.equation_check import BLIND, OK, WRONG, check_equation, coefficient_names, compare_equations
from pde_agent.equation_exam import (
    COVERAGE_FAMILIES,
    WRONG_KINDS,
    coverage_case,
    judge_wrong,
    robin_shapes,
    specs,
    true_case,
    wrong_case,
    wrong_specs,
)
from pde_agent.generic_exam import demo_case, misinformed
from pde_agent.lines import LineModel, converged, read_equation
from pde_agent.observation import ObservationSet
from pde_agent.parameters import find_coefficients
from pde_agent.problem import PDEProblem


def _problem(**kw):
    base = {"kind": "heat", "domain": [(0.0, 1.0)], "t_final": 0.5, "coefficients": {"alpha": 0.1}}
    return PDEProblem(**{**base, **kw})


# --- the solver ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("text, order, names", [
    ("u_t = D*u_xx + r*u*(1 - u) + f", 1, ("D", "r")),
    ("u_t + u*u_x = nu*u_xx + f", 1, ("nu",)),
    ("u_tt = c**2*u_xx", 2, ("c",)),
    ("u_t = 0.1*u_xx", 1, ()),
])
def test_an_equation_is_read_from_its_text(text, order, names):
    reading = read_equation(text, ("D", "r", "nu", "c"))
    assert reading.order == order and reading.names == names


@pytest.mark.parametrize("text", ["u_xx = f", "u_t = u_xxx", "u*u_t = u_xx"])
def test_an_equation_it_cannot_take_is_refused(text):
    with pytest.raises(ValueError):
        read_equation(text, ())


@pytest.mark.parametrize("family", ["neumann", "robin", "damped_wave", "heated", "heat", "convection_diffusion", "wave"])
def test_the_solver_agrees_with_exact_series(family):
    case = true_case(family, specs(family, 1, 3)[0])
    from pde_agent.equation_exam import _gap

    assert _gap(case.problem, case.truth) < 1e-5


@pytest.mark.parametrize("boundary, robin", [("neumann", None), ("robin", (1.0, 2.0))])
def test_boundary_data_that_move_in_time(boundary, robin):
    exact = "exp(-t)*sin(x) + x*t"
    p = _problem(boundary=boundary, robin=robin, exact=exact, source="-0.9*exp(-t)*sin(x) + x")
    model, _, change = converged(p, read_equation("u_t = alpha*u_xx + f", ("alpha",)), np.linspace(0, 0.5, 33), 1e-7)
    u = model.run(model.initial()[None, :, None], model.theta()[None], np.linspace(0, 0.5, 65))[-1, 0, :, 0]
    assert np.max(np.abs(u - (math.exp(-0.5) * np.sin(model.x) + 0.5 * model.x))) < 1e-6


def test_every_group_has_its_own_coefficients():
    p = _problem(initial="sin(pi*x)")
    model = LineModel(p, read_equation("u_t = alpha*u_xx", ("alpha",)), 24)
    out = model.run(model.initial()[None, :, None], np.array([[0.05], [0.2]]), np.linspace(0, 0.5, 5))
    for g, alpha in enumerate((0.05, 0.2)):
        assert np.allclose(out[-1, g, :, 0], math.exp(-alpha * math.pi**2 * 0.5) * np.sin(math.pi * model.x), atol=1e-9)


def test_robin_shapes_satisfy_their_conditions():
    for m, q in robin_shapes((0.7, 3.0), 6):
        assert -(q * m) + 0.7 == pytest.approx(0, abs=1e-9)
        slope = -m * math.sin(m) + q * m * math.cos(m)
        assert slope + 3.0 * (math.cos(m) + q * math.sin(m)) == pytest.approx(0, abs=1e-8)


# --- solving with free ends ----------------------------------------------------------------------------


def test_the_agent_solves_neumann_and_robin_problems(tmp_path):
    agent = PDEAgent(home=tmp_path)
    ok = agent.solve(_problem(boundary="neumann", initial="cos(pi*x) + x", boundary_value="2*x - 1"))
    assert ok.success and ok.method == "general.collocation"
    checks = {c.name: c.passed for c in ok.crosscheck.checks}
    assert checks["boundary"] and checks["residual"]
    robin = agent.solve(_problem(boundary="robin", robin=(1.0, 2.0), exact="exp(-t)*sin(x) + x",
                                 source="-0.9*exp(-t)*sin(x)"))
    assert robin.success and robin.error < 1e-6


def test_an_answer_that_breaks_the_flux_condition_is_caught():
    from pde_agent.contract import boundary_check
    from pde_agent.solvers.base import SolveResult

    x = np.linspace(0, 1, 65)
    p = _problem(boundary="neumann", initial="cos(pi*x)")
    good = SolveResult(u=np.cos(math.pi * x), grid=(x,), n=64, t=0.5)
    bad = SolveResult(u=np.sin(math.pi * x), grid=(x,), n=64, t=0.5)
    assert boundary_check(None, p, good, 1e-3).passed
    assert not boundary_check(None, p, bad, 1e-3).passed


@pytest.mark.parametrize("kw", [{"boundary": "robin"}, {"boundary": "robin", "robin": (-1, 1)}, {"robin": (1, 1)},
                                {"boundary": "neumann", "domain": [(0, 1), (0, 1)]}])
def test_bad_boundary_statements_are_refused(kw):
    with pytest.raises(ValueError):
        _problem(initial="x", **kw)


def test_a_robin_problem_survives_json():
    p = _problem(initial="x", boundary="robin", robin=[1, 2])
    again = PDEProblem.from_dict(json.loads(json.dumps(p.to_dict())))
    assert again.robin == (1.0, 2.0) and again.boundary == "robin"


# --- unknown coefficients ------------------------------------------------------------------------------


@pytest.mark.parametrize("family", ["advection", "convection_diffusion", "neumann", "robin"])
def test_coefficients_are_found_with_an_interval(family):
    rows = [coverage_case(family, s) for s in specs(family, 3, 4)]
    assert not any(r["error"] for r in rows)
    covered = [c for r in rows for c in r["covered"]]
    assert sum(covered) >= len(covered) - 1


def test_a_nonlinear_equation_is_inverted_too():
    row = coverage_case("burgers", {**specs("burgers", 1, 4)[0], "sensors": 6, "kind": "uniform", "noise": 0.01})
    assert row["error"] is None and row["values"]["nu"] == pytest.approx(row["true"]["nu"], rel=0.1)


def test_coefficients_the_readings_cannot_separate():
    """u_t = (a + b) u_xx: only the sum shows."""
    c = demo_case("heat", 1)
    p = PDEProblem.from_dict({**c.problem.to_dict(), "kind": "twins", "equation": "u_t = a*u_xx + b*u_xx",
                              "coefficients": {"a": 0.03, "b": 0.03}})
    found = find_coefficients(p, c.obs, ["a", "b"], field_wanted=False)
    assert found.state == "unidentifiable" and any("不可辨识" in r for r in found.reasons)


def test_bad_requests_for_coefficients():
    c = demo_case("advection", 1)
    with pytest.raises(ValueError, match="没有系数"):
        find_coefficients(c.problem, c.obs, ["D"])
    with pytest.raises(ValueError):
        find_coefficients(c.problem, c.obs, [])


# --- the check of the equation -------------------------------------------------------------------------


@pytest.mark.parametrize("family", ["heat", "advection", "fisher_kpp", "burgers", "wave"])
def test_the_right_equation_is_not_blamed(family):
    for seed in (1, 2):
        c = demo_case(family, seed)
        assert check_equation(c.problem, c.obs).state in (OK, BLIND)


def test_a_wrong_coefficient_is_named_with_its_value():
    c = misinformed(demo_case("advection", 1))
    check = check_equation(c.problem, c.obs)
    assert check.state == WRONG
    best = check.suspects[0]
    assert best.kind == "coefficient" and best.stated + best.amplitude == pytest.approx(1.0, abs=0.02)
    json.dumps(check.to_dict(), allow_nan=False)


def test_a_missing_term_is_named():
    spec = specs("damped_wave", 1, 3)[0]
    case = wrong_case("no_damping", {**spec, "sensors": 6, "noise": 0.01, "kind": "uniform"})
    check = check_equation(case.problem, case.truth.obs)
    assert check.state == WRONG and check.suspects[0].what == "少了 u_t 项"


def test_an_equation_that_cannot_be_read_is_not_confirmed():
    c = demo_case("heat", 1)
    p = PDEProblem.from_dict({**c.problem.to_dict(), "kind": "odd", "equation": "u_t = alpha*u_xxx"})
    assert check_equation(p, c.obs).state == "unchecked"


@pytest.mark.parametrize("kind", ["no_transport", "no_source", "clamped_ends"])
def test_a_wrong_equation_is_never_verified(kind):
    kept, _ = wrong_specs(kind, 2, 11)
    rows = [judge_wrong(kind, s) for s in kept]
    assert all(r["state"] != "verified" for r in rows)
    assert any(r["check"] == WRONG for r in rows)


def test_every_wrong_kind_and_family_can_be_drawn():
    for kind in WRONG_KINDS:
        kept, _ = wrong_specs(kind, 1, 7)
        assert wrong_case(kind, kept[0]).gap >= 0.1
    assert set(COVERAGE_FAMILIES) >= {"heat", "neumann", "robin"}


def test_candidate_equations_are_ranked():
    c = demo_case("convection_diffusion", 2)
    out = compare_equations(c.problem, c.obs, ["u_t = D*u_xx", "u_t + c*u_x = D*u_xx", "u_t = nonsense("])
    assert out.best.equation == "u_t + c*u_x = D*u_xx"
    assert list(out.failed) == ["u_t = nonsense("]
    json.dumps(out.to_dict(), allow_nan=False)


def test_coefficient_names():
    assert coefficient_names("u_t + c*u_x = D*u_xx + r*sin(pi*x)*u + f") == ("D", "c", "r")


# --- the agent -----------------------------------------------------------------------------------------


def test_a_wrong_heat_coefficient_is_not_verified(tmp_path):
    case = demo_case("heat", 1)
    right = assimilate_with_agent(case.problem, case.obs, 0.1)
    assert right.equation is not None and right.equation.state in (OK, BLIND)
    told = PDEProblem.from_dict({**case.problem.to_dict(), "coefficients": {"alpha": case.problem.coefficients["alpha"] * 2}})
    wrong = assimilate_with_agent(told, case.obs, 0.1)
    assert wrong.state != "verified"


def test_unknown_coefficients_through_the_agent(tmp_path):
    c = misinformed(demo_case("advection", 1), 1.4)
    agent = PDEAgent(home=tmp_path)
    blind = agent.assimilate(c.problem, c.obs)
    assert blind.state == "unverified" and blind.action == "model_mismatch"
    report = agent.assimilate(c.problem, c.obs, unknown=["c"])
    assert report.state == "verified" and c.score(report.result)["space_time"] < 0.1
    assert report.estimate.values["c"] == pytest.approx(1.0, abs=0.02)
    assert "系数 c" in report.text()
    json.dumps(report.to_dict(), allow_nan=False, default=float)


def test_free_ends_are_assimilated(tmp_path):
    spec = {**specs("neumann", 1, 3)[0], "sensors": 6, "noise": 0.01, "kind": "uniform"}
    case = true_case("neumann", spec)
    report = PDEAgent(home=tmp_path).assimilate(case.problem, case.obs)
    assert report.result.info["solver"] == "general.collocation"
    assert case.score(report.result)["space_time"] < 0.1


def test_an_equation_without_a_solver_runs_from_its_text(tmp_path):
    c = demo_case("fisher_kpp", 1)
    report = PDEAgent(home=tmp_path).assimilate(c.problem, c.obs)
    assert report.result.info["solver"] == "general.collocation"
    assert c.score(report.result)["space_time"] < 0.1


def test_the_page_runs_a_misinformed_demo_and_candidates(tmp_path):
    from pde_agent.app import AppState, RequestError

    state = AppState(PDEAgent(home=tmp_path), None)
    demo = {"equation": "advection", "sensors": 6, "seed": 1, "told": "off"}
    out = state.assimilate({"source": "demo", "tol": "0.1", "demo": demo})
    assert out["report"]["equation"]["state"] == "wrong"
    c = demo_case("advection", 1)
    lines = ["x,t,value,sigma"] + [f"{x},{t},{v},{s}" for (x,), t, v, s in
                                   zip(c.obs.coords, c.obs.times, c.obs.values, c.obs.sigma())]
    payload = {"source": "data", "tol": "0.1", "problem": json.dumps(c.problem.to_dict()), "csv": "\n".join(lines),
               "unknown": "c", "candidates": "u_t + c*u_x = 0\nu_t = D*u_xx"}
    out = state.assimilate(payload)
    assert out["comparison"]["best"] == "u_t + c*u_x = 0"
    assert out["report"]["estimate"]["coefficients"][0]["name"] == "c"
    json.dumps(out, allow_nan=False)
    with pytest.raises(RequestError):
        state.assimilate({**payload, "unknown": "a,b,c,d"})


def test_command_line(tmp_path, capsys):
    from pde_agent.cli import main

    args = ["assimilate", "--demo", str(tmp_path / "d"), "--equation", "advection", "--home", str(tmp_path / "h")]
    try:
        code = main([*args, "--unknown", "c"])
    except SystemExit:  # --home is a global option in this version
        code = main(["--home", str(tmp_path / "h"), *args[:-2], "--unknown", "c"])
    assert code == 0 and "95% 区间" in capsys.readouterr().out


def test_readings_outside_are_refused():
    c = demo_case("heat", 1)
    bad = ObservationSet(np.array([[1.5]]), np.array([0.0]), np.array([0.1]), 0.01)
    assert check_equation(c.problem, bad).state == "unchecked"


def test_a_small_exam_runs_and_is_judged(monkeypatch):
    from pde_agent import equation_exam as exam

    monkeypatch.setattr(exam, "COVERAGE_FAMILIES", ("heat", "neumann"))
    monkeypatch.setattr(exam, "WRONG_KINDS", {"no_source": WRONG_KINDS["no_source"]})
    rows = [exam._job(("coverage", f, specs(f, 1, 1)[0], 0.1)) for f in ("heat", "neumann")]
    rows += [exam._job(("wrong", "no_source", wrong_specs("no_source", 1, 1)[0][0], 0.1))]
    rows += [exam._job(("unknown", "heat", specs("heat", 1, 1)[0], 0.1))]
    s = exam.exam_summary(rows, 0.1)
    assert s["totals"]["intervals"] == 3 and s["totals"]["wrong"] == 1 and s["totals"]["unknown"] == 1
    assert exam.exam_failures({**s, "totals": {**s["totals"], "wrong_verified": 1}})
