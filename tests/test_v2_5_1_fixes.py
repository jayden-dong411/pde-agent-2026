"""v2.5.1: fixes from the code audit (PINN yardstick and boundary, BDF2 start, pilot deadline, labels, POST limit)."""

import http.client
import math

import numpy as np
import pytest
from test_app import serve  # noqa: F401  (fixture)
from test_pilot import burgers, pilots

from pde_agent import contract
from pde_agent.agent import PDEAgent
from pde_agent.app import MAX_BODY
from pde_agent.llm import ODE_SKILL_SYSTEM, SKILL_SYSTEM
from pde_agent.equations import builtin_equations
from pde_agent.ode import ODEProblem
from pde_agent.problem import PDEProblem
from pde_agent.solvers import builtin_registry
from pde_agent.solvers.base import SolveResult, grid
from pde_agent.solvers.pinn import _inputs, _Net, _operator_rows, _points, _scale, _terms

REGISTRY = builtin_registry()


def _pinn_parts(problem):
    spans = _inputs(problem)
    net = _Net(spans, 24, _scale(problem), seed=3)
    z = net.normalise(*_points(spans, 60))
    coef = np.random.default_rng(0).normal(size=25)
    return _operator_rows(problem, net, z) @ coef, _terms(problem, net, z, coef)


@pytest.mark.parametrize("kind, coefficients, combine", [
    ("poisson", {"k": 3.0}, lambda t: -t[0]),
    ("heat", {"alpha": 0.01}, lambda t: t[0] - t[1]),
    ("advection", {"c": -2.5}, lambda t: t[0] + t[1]),
    ("wave", {"c": 4.0}, lambda t: t[0] - t[1]),
])
def test_pinn_residual_yardstick_carries_the_coefficients(kind, coefficients, combine):
    # the terms the residual is measured against add up to the operator itself, coefficients included
    problem = PDEProblem(kind=kind, domain=[(0.0, 1.0)], t_final=None if kind == "poisson" else 0.5,
                         coefficients=coefficients, exact="sin(pi*x)*(1 + t)" if kind != "poisson" else "sin(pi*x)")
    operator, terms = _pinn_parts(problem)
    assert np.allclose(combine(terms), operator, rtol=1e-10, atol=1e-10)


def _result_with_boundary_error(problem, n, misfit):
    axes = grid(problem, n)
    u = np.sin(np.pi * axes[0])  # exact at t = 0 on the nodes, so the grid boundary is spotless
    return SolveResult(u=u, grid=axes, n=n, info={"diagnostics": {"boundary_error": misfit}})


def test_boundary_check_sees_a_network_boundary_misfit():
    problem = PDEProblem(kind="poisson", domain=[(0.0, 1.0)], exact="sin(pi*x)")
    equation = builtin_equations().get("poisson")
    clean = contract.boundary_check(equation, problem, _result_with_boundary_error(problem, 32, 0.0), 1e-3)
    assert clean is not None and clean.passed
    hidden = contract.boundary_check(equation, problem, _result_with_boundary_error(problem, 32, 0.3), 1e-3)
    assert not hidden.passed and hidden.value == pytest.approx(0.3) and "方法自身" in hidden.detail


def test_bdf2_start_damps_a_stiff_mode():
    # one step is the start alone: the trapezoid start left (1 - z/2)/(1 + z/2) ~ -1 of a stiff mode,
    # two backward Euler half steps leave 1/(1 + z/2)^2
    problem = ODEProblem(rhs=["-1e6*y1"], initial=["1"], t_final=1.0)
    y = REGISTRY.get("ode.bdf2").run(problem, 1).u
    assert abs(float(y[0])) < 1e-10


def test_bdf2_stays_second_order():
    problem = ODEProblem(rhs=["-2*y1 + cos(t)"], initial=["1"], t_final=1.0,
                         exact=["(3/5)*exp(-2*t) + (2*cos(t) + sin(t))/5"])
    spec = REGISTRY.get("ode.bdf2")
    exact = 0.6 * math.exp(-2.0) + (2 * math.cos(1.0) + math.sin(1.0)) / 5
    errors = [abs(float(spec.run(problem, n).u[0]) - exact) for n in (32, 64, 128)]
    assert math.log2(errors[1] / errors[2]) > 1.8


def test_pilot_respects_the_time_budget(tmp_path):
    report = PDEAgent(home=tmp_path, time_budget=0.0).solve(burgers("sin(2*pi*x)", 0.3), 1e-3, learn=False)
    assert not pilots(report)


def test_piloted_start_is_not_overridden_by_experience(tmp_path):
    agent = PDEAgent(home=tmp_path, time_budget=300)
    problem = burgers("sin(2*pi*x)", 0.3)
    report = agent.solve(problem, 1e-3, learn=False)
    started = {}
    for a in report.attempts:
        if a.status != "pilot":
            started.setdefault(a.method, a.n)
    checked = 0
    for name, p in report.predictions.items():
        if p.piloted and name in started:
            # no exact solution: the first run is the coarse companion of the measured start
            assert started[name] == max(4, report.min_n, p.start // 2)
            checked += 1
    assert checked


def test_contract_labels_a_crashed_check_by_its_own_name(monkeypatch):
    def broken(problem, result):
        raise RuntimeError("boom")

    monkeypatch.setattr(contract, "grid_check", broken)
    problem = PDEProblem(kind="poisson", domain=[(0.0, 1.0)], exact="sin(pi*x)")
    result = REGISTRY.get("poisson.fd2").run(problem, 16)
    out = contract.result_contract(builtin_equations().get("poisson"), REGISTRY.get("poisson.fd2"), problem,
                                   result, 1e-3)
    crashed = [c for c in out.checks if c.status == "inconclusive"]
    assert [c.name for c in crashed] == ["grid"]


def test_post_body_over_the_limit_is_refused_unread(serve):  # noqa: F811
    base = serve()
    host, port = base.removeprefix("http://").split(":")
    conn = http.client.HTTPConnection(host, int(port), timeout=10)
    conn.putrequest("POST", "/api/solve")
    conn.putheader("Content-Type", "application/json")
    conn.putheader("Content-Length", str(MAX_BODY + 1))
    conn.endheaders()
    response = conn.getresponse()
    assert response.status == 413
    conn.close()


def test_skill_prompts_explain_the_selector_keys():
    for system in (SKILL_SYSTEM, ODE_SKILL_SYSTEM):
        for key in ('"traits"', '"cost"', '"accepts"'):
            assert key in system
    assert '"stability"' in ODE_SKILL_SYSTEM
