"""v2.6.0: the assimilation base. Snapshots at save times, a cap on the time step, array initial data."""

import json
import math

import numpy as np
import pytest

from pde_agent.agent import PDEAgent
from pde_agent.problem import PDEProblem
from pde_agent.solvers import builtin_registry
from pde_agent.solvers.base import save_times, time_grid, time_segments
from pde_agent.verify import relative_error, shock_time

REGISTRY = builtin_registry()

HEAT = dict(kind="heat", domain=[(0.0, 1.0)], coefficients={"alpha": 0.3},
            initial="sin(pi*x) + 0.5*sin(3*pi*x)", source="x*(1 - x)*cos(t)", boundary_value="0.2*t*x")
ADVECTION = dict(kind="advection", domain=[(0.0, 1.0)], coefficients={"c": 0.7}, boundary="periodic",
                 initial="exp(sin(2*pi*x))", source="0.3*cos(2*pi*x)*sin(t)")
JUMPS = dict(kind="advection", domain=[(0.0, 1.0)], coefficients={"c": 1.0}, boundary="periodic",
             initial="Heaviside(x - 0.25) - Heaviside(x - 0.5)")
WAVE = dict(kind="wave", domain=[(0.0, 1.0)], coefficients={"c": 1.3}, initial="sin(pi*x)",
            initial_velocity="0.5*sin(2*pi*x)", source="x*cos(3*t)", boundary_value="0.1*sin(t)*x")
BURGERS = dict(kind="burgers_inviscid", domain=[(0.0, 1.0)], boundary="periodic", initial="0.5 + 0.3*sin(2*pi*x)")

CASES = [
    ("heat.ftcs", HEAT, 32),
    ("heat.backward_euler", HEAT, 32),
    ("heat.crank_nicolson", HEAT, 32),
    ("heat.bdf2", HEAT, 32),
    ("advection.upwind", ADVECTION, 64),
    ("advection.lax_wendroff", ADVECTION, 64),
    ("advection.rk4_central4", ADVECTION, 64),
    ("advection.muscl", JUMPS, 64),
    ("advection.weno5", JUMPS, 64),
    ("wave.leapfrog", WAVE, 64),
    ("burgers_inviscid.rusanov", BURGERS, 64),
    ("burgers_inviscid.muscl", BURGERS, 64),
    ("burgers_inviscid.weno5", BURGERS, 64),
]


def problem(data, t_final, **changes):
    return PDEProblem(**{**data, **changes, "t_final": t_final})


# --- the time grid -------------------------------------------------------------------------------------


def test_without_options_the_time_grid_is_the_old_one():
    assert time_segments(0.7, 0.013) == [(0.0, 0.7, *time_grid(0.7, 0.013))]
    assert time_segments(0.7, 0.013, {}) == time_segments(0.7, 0.013, None)


def test_save_times_are_cleaned():
    assert save_times({"save_times": [0.5, 0.1, 0.1, 2.0, 1.0 - 1e-15, 0.0]}, 1.0) == [0.0, 0.1, 0.5, 1.0]
    assert save_times({"save_times": 0.25}, 1.0) == [0.25]
    assert save_times({}, 1.0) == []
    with pytest.raises(ValueError):
        save_times({"save_times": [-0.5]}, 1.0)
    with pytest.raises(ValueError):
        save_times({"save_times": ["soon"]}, 1.0)


def test_save_times_split_the_run_into_stretches():
    segments = time_segments(1.0, 0.03, {"save_times": [0.25, 0.6]})
    assert [(a, b) for a, b, _, _ in segments] == [(0.0, 0.25), (0.25, 0.6), (0.6, 1.0)]
    for a, b, steps, dt in segments:
        assert dt <= 0.03 and steps * dt == pytest.approx(b - a, rel=1e-14)
    assert segments[0][2:] == time_grid(0.25, 0.03)  # the first stretch is the plain run to 0.25


def test_dt_max_caps_the_step():
    (_, _, steps, dt), = time_segments(1.0, 0.1, {"dt_max": 0.01})
    assert dt <= 0.01 and steps == 100
    for bad in (0, -1.0, math.nan, "0.1", True):
        with pytest.raises(ValueError):
            time_segments(1.0, 0.1, {"dt_max": bad})


# --- snapshots -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("method,data,n", CASES, ids=[c[0] for c in CASES])
def test_snapshots_match_a_run_that_stops_there(method, data, n):
    """The acceptance test of v2.6.0: a snapshot agrees with the run to its time to 1e-12."""
    spec = REGISTRY.get(method)
    t1, t2, t_final = 0.13, 0.31, 0.5
    full = spec.run(problem(data, t_final), n, {"save_times": [t2, 0.0, t1, t_final, 9.0]})
    assert full.snapshot_times == [0.0, t1, t2, t_final]
    assert all(s.shape == full.u.shape for s in full.snapshots)
    assert np.array_equal(full.snapshots[-1], full.u)
    first = spec.run(problem(data, t1), n)  # no options at all
    second = spec.run(problem(data, t2), n, {"save_times": [t1]})
    scale = max(1.0, float(np.max(np.abs(full.u))))
    assert np.max(np.abs(full.snapshots[1] - first.u)) <= 1e-12 * scale
    assert np.max(np.abs(full.snapshots[2] - second.u)) <= 1e-12 * scale
    view = problem(data, t_final).for_solver()
    x = full.grid[0]
    initial = np.asarray(view.fn("initial")(x), dtype=float) * np.ones_like(x)
    inner = slice(1, -1) if view.boundary == "dirichlet" else slice(None)
    assert np.allclose(full.snapshots[0][inner], initial[inner], atol=1e-14)


@pytest.mark.parametrize("method,data,n", CASES, ids=[c[0] for c in CASES])
def test_no_save_times_no_snapshots_and_the_same_answer(method, data, n):
    spec = REGISTRY.get(method)
    plain = spec.run(problem(data, 0.4), n)
    again = spec.run(problem(data, 0.4), n, {"save_times": [0.4]})  # only the final time: no extra stop
    assert plain.snapshot_times == [] and plain.snapshots == []
    assert np.array_equal(plain.u, again.u) and plain.steps == again.steps
    assert again.snapshot_times == [0.4]


def test_snapshots_converge_like_the_solution():
    """A snapshot is a solution too: the error at an intermediate time falls with the grid."""
    exact = "exp(-0.3*pi**2*t)*sin(pi*x)"
    p = PDEProblem(kind="heat", domain=[(0.0, 1.0)], t_final=1.0, coefficients={"alpha": 0.3}, exact=exact)
    spec = REGISTRY.get("heat.crank_nicolson")
    errors = []
    for n in (16, 32, 64):
        r = spec.run(p, n, {"save_times": [0.25, 0.5]})
        x = r.grid[0]
        truth = np.exp(-0.3 * math.pi**2 * 0.25) * np.sin(math.pi * x)
        errors.append(relative_error(r.snapshots[0], truth))
    assert errors[0] > 3 * errors[1] > 9 * errors[2]


# --- dt_max ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("method,data,n", CASES, ids=[c[0] for c in CASES])
def test_every_time_stepper_obeys_dt_max(method, data, n):
    spec = REGISTRY.get(method)
    cap = 0.004
    r = spec.run(problem(data, 0.3), n, {"dt_max": cap})
    largest = r.info.get("largest_step", r.dt)
    assert largest <= cap * (1 + 1e-12)
    assert r.steps >= math.ceil(0.3 / cap - 1e-9)


def zero_start_burgers(**changes):
    """u_t + (u^2/2)_x = f from rest, with exact solution u = t*sin(2 pi x) (smooth up to t ~ 0.56)."""
    exact = "t*sin(2*pi*x)"
    source = "sin(2*pi*x) + t**2*sin(2*pi*x)*2*pi*cos(2*pi*x)"
    return PDEProblem(kind="burgers_inviscid", domain=[(0.0, 1.0)], t_final=0.4, boundary="periodic",
                      initial="0", source=source, exact=exact, **changes)


def test_burgers_from_rest_no_longer_jumps_to_the_end_in_one_step():
    p = zero_start_burgers()
    for method in ("burgers_inviscid.rusanov", "burgers_inviscid.muscl", "burgers_inviscid.weno5"):
        r = REGISTRY.get(method).run(p, 128)
        assert r.steps > 10, method
        x = r.grid[0]
        assert relative_error(r.u, 0.4 * np.sin(2 * math.pi * x)) < 0.05, method


def test_burgers_from_rest_meets_the_tolerance_with_dt_max(tmp_path):
    p = zero_start_burgers()
    report = PDEAgent(home=tmp_path, explore=False).solve(p, tol=1e-2, options={"dt_max": 0.002})
    assert report.success, report.message
    x = report.result.grid[0]
    # Burgers answers are judged in L1 (they may hold shocks)
    assert relative_error(report.result.u, 0.4 * np.sin(2 * math.pi * x), "l1") <= 1e-2
    assert report.result.info["largest_step"] <= 0.002 * (1 + 1e-12)


# --- array initial data ---------------------------------------------------------------------------------


def sampled(fn, nodes=65, domain=(0.0, 1.0)):
    x = np.linspace(*domain, nodes)
    return fn(x)


def test_array_initial_data_round_trip_and_validation():
    values = sampled(lambda x: np.sin(math.pi * x))
    p = PDEProblem(kind="heat", domain=[(0.0, 1.0)], t_final=0.1, initial=values)
    assert p.initial_is_array and p.has_field("initial") and p.expr("initial") is None
    assert isinstance(p.initial, tuple) and len(p.initial) == 65
    data = json.loads(json.dumps(p.to_dict()))
    assert "initial_x" not in data
    back = PDEProblem.from_dict(data)
    assert back == p
    x = np.linspace(0.0, 1.0, 65)
    assert np.array_equal(back.fn("initial")(x), values)
    assert np.array_equal(p.for_solver().fn("initial")(x), values)
    # a formula problem stores exactly what it stored before
    assert "initial_x" not in PDEProblem(kind="heat", domain=[(0, 1)], t_final=1, initial="x").to_dict()

    nodes = [0.0, 0.1, 0.5, 1.0]
    q = PDEProblem(kind="heat", domain=[(0.0, 1.0)], t_final=0.1, initial=[0, 1, 2, 3], initial_x=nodes)
    assert q.fn("initial")(np.array([0.3]))[0] == pytest.approx(1.5)
    assert PDEProblem.from_dict(json.loads(json.dumps(q.to_dict()))) == q

    bad = [
        dict(initial=[1.0, math.nan, 2.0]),
        dict(initial=[[1.0, 2.0], [3.0, 4.0]]),
        dict(initial=[1.0]),
        dict(initial=[1.0, 2.0, 3.0], initial_x=[0.0, 1.0]),
        dict(initial=[1.0, 2.0, 3.0], initial_x=[0.0, 0.7, 0.6]),
        dict(initial=[1.0, 2.0, 3.0], initial_x=[0.1, 0.5, 1.0]),
        dict(initial="x", initial_x=[0.0, 1.0]),
    ]
    for changes in bad:
        with pytest.raises(ValueError):
            PDEProblem(kind="heat", domain=[(0.0, 1.0)], t_final=0.1, **changes)
    with pytest.raises(ValueError):
        PDEProblem(kind="heat", domain=[(0, 1), (0, 1)], t_final=0.1, initial=[1.0, 2.0])


def test_array_data_win_over_the_exact_solution_for_the_initial_field():
    """Given both, the solver starts from the array: the exact solution never fills in initial data the user gave."""
    values = np.zeros(33)
    p = PDEProblem(kind="heat", domain=[(0.0, 1.0)], t_final=0.1, initial=values, exact="exp(-t)*sin(pi*x)")
    view = p.for_solver()
    assert view.exact is None
    assert np.array_equal(view.fn("initial")(np.linspace(0, 1, 33)), values)


@pytest.mark.parametrize("method,data,n", [c for c in CASES if c[0] != "wave.leapfrog"],
                         ids=[c[0] for c in CASES if c[0] != "wave.leapfrog"])
def test_array_initial_data_on_the_solver_grid_give_the_same_run(method, data, n):
    spec = REGISTRY.get(method)
    formula = problem(data, 0.2)
    x = np.linspace(0.0, 1.0, n + 1)
    values = np.asarray(formula.fn("initial")(x), dtype=float) * np.ones_like(x)
    array = problem(data, 0.2, initial=values)
    a, b = spec.run(formula, n), spec.run(array, n)
    assert np.max(np.abs(a.u - b.u)) <= 1e-12 * max(1.0, float(np.max(np.abs(a.u))))


@pytest.mark.parametrize("method", ["heat.ftcs", "heat.backward_euler", "heat.crank_nicolson", "heat.bdf2",
                                    "advection.upwind", "advection.lax_wendroff", "advection.rk4_central4"])
def test_restarting_from_a_snapshot_continues_the_run(method):
    """A rolling window restarts from the last snapshot: with data that do not depend on time it is the same run."""
    data = dict(HEAT, source="x*(1 - x)", boundary_value="0.2*x") if method.startswith("heat") \
        else dict(ADVECTION, source="0.3*cos(2*pi*x)")
    spec = REGISTRY.get(method)
    n, t1, t_final = 32, 0.15, 0.4
    whole = spec.run(problem(data, t_final), n, {"save_times": [t1]})
    restart = spec.run(problem(data, t_final - t1, initial=whole.snapshots[0]), n)
    # the second stretch of the whole run takes (t_final - t1) / dt_target steps, the restart the same
    assert np.max(np.abs(restart.u - whole.u)) <= 1e-12 * max(1.0, float(np.max(np.abs(whole.u))))


def test_the_agent_solves_a_problem_with_array_initial_data(tmp_path):
    x = np.linspace(0.0, 1.0, 257)
    values = np.sin(math.pi * x)
    p = PDEProblem(kind="heat", domain=[(0.0, 1.0)], t_final=0.2, coefficients={"alpha": 0.5}, initial=values)
    report = PDEAgent(home=tmp_path, explore=False).solve(p, tol=1e-3, options={"save_times": [0.1]})
    assert report.success, report.message
    xs = report.result.grid[0]
    truth = np.exp(-0.5 * math.pi**2 * 0.2) * np.sin(math.pi * xs)
    assert relative_error(report.result.u, truth) <= 2e-3
    assert report.result.snapshot_times == [0.1]
    middle = np.exp(-0.5 * math.pi**2 * 0.1) * np.sin(math.pi * xs)
    assert relative_error(report.result.snapshots[0], middle) <= 2e-3


def test_sampled_data_screen_for_shocks_from_their_slopes():
    x = np.linspace(0.0, 1.0, 1025)
    p = PDEProblem(kind="burgers_inviscid", domain=[(0.0, 1.0)], t_final=0.5, boundary="periodic",
                   initial=np.sin(2 * math.pi * x))
    assert shock_time(p) == pytest.approx(1 / (2 * math.pi), rel=1e-3)
