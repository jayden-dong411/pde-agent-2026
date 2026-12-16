"""v3.1.1: fixes from the v3.1.0 code audit. One test (or a few) per confirmed finding, numbered as in the audit."""

import json
import math
import time
from dataclasses import replace

import numpy as np
import pytest

from pde_agent import observation as ob
from pde_agent.agent import MAX_N, PDEAgent
from pde_agent.app import AppState, RequestError, _finite_json
from pde_agent.assimilate import assimilate, leave_one_out, low_fidelity
from pde_agent.burgers_da import assimilate_burgers, rolling
from pde_agent.cli import main
from pde_agent.crosscheck import conservation_laws, symbolic_operator
from pde_agent.da_agent import (
    DONE,
    OUT_OF_BUDGET,
    REQUEST_SENSOR,
    AssimilationMemory,
    assimilate_with_agent,
)
from pde_agent.da_eval import DACaseResult, summarize, with_sensor
from pde_agent.da_exam import burgers_case, heat_case
from pde_agent.equations import builtin_equations
from pde_agent.identifiability import CANDIDATE, UNVERIFIED, VERIFIED, Evidence, assess, judge
from pde_agent.inversion import fisher_interval, invert_alpha
from pde_agent.kolmogorov import Grid
from pde_agent.kolmogorov_da import Assimilation2D, coverage_gap, kolmogorov_verdict
from pde_agent.memory import ExperienceStore
from pde_agent.problem import PDEProblem
from pde_agent.skills import static_check
from pde_agent.solvers import builtin_registry
from pde_agent.solvers.base import SolveResult, save_times

# --- P0 ----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("n", [32, 64, 128])
def test_01_dealiasing_drops_the_nyquist_row_and_column(n):
    g = Grid(n, 1e-3)
    kx = np.fft.rfftfreq(n, 1.0 / n)
    ky = np.fft.fftfreq(n, 1.0 / n)
    KX, KY = np.meshgrid(kx, ky)
    expected = (np.abs(KX) < n / 3) & (np.abs(KY) < n / 3)
    assert np.array_equal(g.dealias, expected)
    assert not g.dealias[:, -1].any()  # kx = n/2
    assert not g.dealias[np.abs(KY[:, 0]) == n // 2].any()  # ky = -n/2
    # a mode at the Nyquist frequency does not survive one step of the model
    w = np.cos(n // 2 * g.x)[None, :] * np.ones((n, 1))
    out = g.run(w, [0.0, 1e-3])
    assert np.max(np.abs(out[-1])) < 1e-12 + 1e-3 * np.max(np.abs(g.force))


def test_02_one_sensor_is_judged_not_crashed():
    case = heat_case(seed=0, sensors=1)
    assert list(ob.split_loso(case.obs)) == []
    assert list(ob.k_fold_sensors(case.obs)) == []
    assert math.isnan(leave_one_out(case.problem, case.obs, lf_coefficients=case.lf_coefficients)["rmse"])
    _, verdict, _ = assess(case.problem, case.obs, lf_coefficients=case.lf_coefficients)
    assert verdict.state != VERIFIED and verdict.evidence.loso is None


def _evidence(**changes):
    base = dict(tol=0.1, predicted=0.03, loso=0.03, misfit=1.0, residual=1e-7, boundary=0.0, r_star=8, r_need=4)
    return Evidence(**{**base, **changes})


def test_02_judge_does_not_let_nan_through():
    assert judge(_evidence(loso=math.nan)).state == CANDIDATE
    for field in ("predicted", "misfit", "residual", "boundary"):
        assert judge(_evidence(**{field: math.nan})).state == UNVERIFIED
    assert judge(_evidence()).state == VERIFIED


def test_02_web_json_has_no_nan():
    data = _finite_json({"a": math.nan, "b": [1.0, math.inf, {"c": -math.inf}], "d": "x", "e": 2})
    assert data == {"a": None, "b": [1.0, None, {"c": None}], "d": "x", "e": 2}
    json.dumps(data, allow_nan=False)


def test_03_pilot_prices_no_grid_beyond_the_largest(tmp_path, monkeypatch):
    from pde_agent.solvers import conservation

    seen = []
    real = conservation.grid

    def grid(problem, n):
        seen.append(n)
        return real(problem, n)

    monkeypatch.setattr(conservation, "grid", grid)
    monkeypatch.setattr(PDEAgent, "_try_method", lambda self, spec, report, options, deadline: ("error", None, None, 0.0))
    jump = "1.0 + (-1.0)*Heaviside(x)"
    problem = PDEProblem(kind="burgers_inviscid", domain=[(-1.0, 1.0)], t_final=0.5, initial=jump, boundary="dirichlet",
                         boundary_value=jump, exact="1.0 + (-1.0)*Heaviside(x - 0.5*t)")
    report = PDEAgent(home=tmp_path, time_budget=120).solve(problem, 1e-7, learn=False)
    assert any(a.status == "pilot" for a in report.attempts)  # the pilot ran and priced a grid
    assert max(seen) <= MAX_N[1]


def test_04_csv_text_is_never_a_file_name(tmp_path):
    secret = tmp_path / "secret.csv"
    secret.write_text("x,value\n0.5,42\n")
    with pytest.raises(ValueError):
        ob.from_csv_text(str(secret))  # read as CSV text with a single header line: no readings
    with pytest.raises(ValueError):
        ob.from_csv_text(".")
    assert ob.from_csv(secret).values.tolist() == [42.0]  # the file API still reads files
    with pytest.raises(ValueError):
        ob.from_csv(str(tmp_path))  # a folder is not a file: read as text, rejected cleanly


def test_04_web_assimilate_does_not_read_a_path(tmp_path):
    state = AppState(PDEAgent(home=tmp_path), "deepseek")
    problem = heat_case(seed=0).problem.to_dict()
    with pytest.raises(RequestError) as info:
        state.assimilate({"source": "data", "problem": problem, "csv": str(tmp_path / "secret.csv")})
    assert info.value.status == 400


SOLVER = "SOLVER = {}\ndef solve(problem, n, options):\n    pass\n"


@pytest.mark.parametrize("code", [
    "from typing import sys\nsys.modules['builtins'].open('x')\n",
    "import typing\nx = typing.sys\n",
    "from scipy import io\n",
    "import scipy.io\n",
    "import numpy as np\nf = np.load.__call__\n",
])
def test_05_static_check_closes_module_reexports(code):
    assert static_check(code + SOLVER)


@pytest.mark.parametrize("code", [
    "from typing import Callable\n", "from scipy.sparse.linalg import spsolve\n", "import numpy as np\n",
    "from scipy import sparse\n", "from numpy.lib.stride_tricks import sliding_window_view\n",
])
def test_05_static_check_still_allows_the_usual(code):
    assert static_check(code + SOLVER) == []


def test_06_fisher_interval_does_not_overflow():
    assert fisher_interval(math.log(0.05), 1000.0) == (0.0, math.inf)
    assert fisher_interval(math.log(0.05), math.inf) == (0.0, math.inf)
    lo, hi = fisher_interval(math.log(0.05), 0.1)
    assert lo < 0.05 < hi


@pytest.mark.parametrize("points", [5, 9])
def test_06_sharp_likelihood_gives_an_upright_interval(points):
    # nearly noiseless readings on a coarse search grid: the 95% interval is narrower than a grid cell
    case = heat_case(seed=0, noise=1e-5, alpha_guess=0.1, readings=40, sensors=10)
    inv = invert_alpha(case.problem, case.obs, points=points)
    lo, hi = inv.interval
    assert lo < inv.alpha < hi
    assert inv.covers(case.alpha) or abs(inv.alpha - case.alpha) > 1e-4


def _silent_last_window():
    info = {"per_window": [{"misfit": 1.0}, {"misfit": None}], "coverage": 0.5, "coverage_needed": 0.785,
            "predicted": None, "recommend": [1.0, 1.0], "recommend_why": "x"}
    return Assimilation2D("mfvar", np.zeros(4), np.array([0.0, 1.0]), np.zeros((2, 4, 4)), np.zeros((2, 4, 4)),
                          1.0, None, info)


def test_07_a_last_window_without_readings_is_refused_not_crashed():
    v = kolmogorov_verdict(_silent_last_window())
    assert v["state"] == UNVERIFIED and v["action"] == "request_sensor"
    assert any("没有读数" in r for r in v["reasons"])


def test_07_kolmogorov_exam_times_stay_inside(monkeypatch):
    from pde_agent import da_exam
    from pde_agent.kolmogorov import random_field

    monkeypatch.setattr(da_exam, "kolmogorov_state", lambda *a, **k: random_field(128, 0, size=3.0))
    for t_final, every in ((0.55, 0.2), (0.25, 0.1), (0.3, 0.1)):
        case = da_exam.kolmogorov_case(sensors=9, t_final=t_final, every=every)
        assert case.times[-1] == pytest.approx(t_final)
        assert np.all(case.obs.times <= t_final + 1e-12)
        ob.check_inside(case.obs, case.problem.domain, t_final)


# --- P1 ----------------------------------------------------------------------------------------------------


def test_08_first_order_zero_dirichlet_only_decays():
    eqs = builtin_equations()
    for kind, coefficients, initial in (("burgers_inviscid", {}, "sin(pi*x/2)"), ("advection", {"c": 1.0}, "sin(pi*x)")):
        problem = PDEProblem(kind=kind, domain=[(0, 1)], t_final=0.5, boundary="dirichlet", boundary_value="0",
                             source="0", initial=initial, coefficients=coefficients)
        problem = eqs.complete(problem)
        eq = eqs.get(kind)
        laws = conservation_laws(eq, problem, symbolic_operator(eq, problem.coefficients, 1))
        assert "energy" not in laws and "energy_decay" in laws
    heat = eqs.complete(PDEProblem(kind="heat", domain=[(0, 1)], t_final=0.5, boundary="dirichlet", boundary_value="0",
                                   source="0", initial="sin(pi*x)"))
    eq = eqs.get("heat")
    assert "energy_decay" in conservation_laws(eq, heat, symbolic_operator(eq, heat.coefficients, 1))


def test_08_smooth_outflow_burgers_is_solved(tmp_path):
    problem = PDEProblem(kind="burgers_inviscid", domain=[(0, 1)], t_final=0.5, boundary="dirichlet",
                         boundary_value="0", source="0", initial="sin(pi*x/2)")
    report = PDEAgent(home=tmp_path, time_budget=300).solve(problem, 1e-2, learn=False)
    assert report.success, [a.message for a in report.attempts]


def test_09_coverage_counts_only_last_window_sensors():
    g = Grid(16, 1e-3)
    gap, _ = coverage_gap(g, np.zeros((0, 2)))
    assert gap == math.inf


def test_10_the_checks_work_is_not_the_methods(tmp_path):
    problem = PDEProblem(kind="heat", domain=[(0, 1)], t_final=0.1, coefficients={"alpha": 0.5},
                         initial="sin(pi*x)", boundary_value="0")
    report = PDEAgent(home=tmp_path, time_budget=120).solve(problem, 1e-3, learn=False)
    assert report.success and report.check_work > 0
    trial = report.trials[-1]
    own = sum(a.work for a in report.attempts if a.method == trial["method"])
    assert trial["work"] == pytest.approx(own)


def test_11_an_explicit_kolmogorov_tolerance_is_kept(monkeypatch):
    from pde_agent import kolmogorov_da

    seen = {}

    def fake(problem, obs, method, lf, opts, verify, tol):
        seen["tol"], seen["method"] = tol, method
        raise ValueError("stop here")

    monkeypatch.setattr(kolmogorov_da, "assimilate_kolmogorov", fake)
    problem = PDEProblem(kind="kolmogorov", domain=[(0, 2 * math.pi), (0, 2 * math.pi)], boundary="periodic",
                         t_final=1.0, initial="sin(x)")
    obs = ob.ObservationSet(np.array([[1.0, 1.0]]), [0.0], [0.5], 0.01)
    for tol, expected in ((0.1, 0.1), (None, kolmogorov_da.TOL), (0.3, 0.3)):
        with pytest.raises(ValueError):
            assimilate_with_agent(problem, obs, tol)
        assert seen["tol"] == expected


def test_11_cli_kolmogorov_follows_method(monkeypatch, tmp_path, capsys):
    from pde_agent import kolmogorov_da

    seen = []

    def fake(problem, obs, method, lf, opts, verify=False, tol=None):
        seen.append((method, tol))
        raise ValueError("stop here")

    monkeypatch.setattr(kolmogorov_da, "assimilate_kolmogorov", fake)
    problem = {"kind": "kolmogorov", "domain": [[0, 2 * math.pi], [0, 2 * math.pi]], "boundary": "periodic",
               "t_final": 1.0, "initial": "sin(x)"}
    (tmp_path / "p.json").write_text(json.dumps(problem))
    (tmp_path / "s.csv").write_text("x,y,t,value,sigma\n1.0,1.0,0.5,0.0,0.01\n")
    main(["assimilate", str(tmp_path / "p.json"), "--obs", str(tmp_path / "s.csv"), "--method", "interp", "--tol", "0.1"])
    assert seen == [("interp", 0.1)]


def test_12_exam_summary_uses_the_exam_tolerance():
    row = DACaseResult("c", "under", CANDIDATE, 0.2, 0.2, None, False, recommended_x=0.5, error_after=0.08,
                       random_median=0.1, beats_random=True, state_after=VERIFIED)
    assert summarize([row], 0.1)["flipped_false"] == 0
    assert summarize([row], 0.05)["flipped_false"] == 1


def test_13_sigma_min_is_zero_with_fewer_readings_than_directions():
    from pde_agent.active_sensing import _sigma_min

    S = np.random.default_rng(0).normal(size=(2, 6))
    V = np.linalg.qr(np.random.default_rng(1).normal(size=(6, 4)))[0]
    assert _sigma_min(S, V) == 0.0
    assert _sigma_min(np.random.default_rng(2).normal(size=(9, 6)), V) > 0


def test_13_no_free_candidate_is_an_error_not_a_crash():
    from pde_agent.active_sensing import recommend
    from pde_agent.identifiability import posterior

    case = heat_case(seed=0)
    result = assimilate(case.problem, case.obs, "mfvar", lf_coefficients=case.lf_coefficients)
    post = posterior(case.problem, case.obs, result)
    with pytest.raises(ValueError):
        recommend(post, result.u, case.obs, count=6)  # every candidate sits on one of the 6 sensors


def test_14_gappy_pod_with_boundary_sensors_is_finite():
    case = heat_case(seed=0)
    obs = ob.ObservationSet(np.array([0.0, 1.0, 0.0, 1.0]), [0.2, -0.1, 0.2, -0.1], [0.25, 0.25, 0.5, 0.5], 0.01)
    result = assimilate(case.problem, obs, "gappy_pod", lf_coefficients=case.lf_coefficients)
    assert np.all(np.isfinite(result.u))


def test_15_the_lf_model_changes_the_equation_not_the_data():
    problem = PDEProblem(kind="heat", domain=[(0, 1)], t_final=0.1, coefficients={"alpha": 1.0},
                         source="alpha*pi**2*sin(pi*x)", initial="0")
    lf = low_fidelity(problem, np.linspace(0, 0.1, 3), 32, {"alpha": 2.0})
    # u_t = 2 u_xx + pi^2 sin(pi x): u -> (1 - exp(-2 pi^2 t)) sin(pi x) / 2
    expected = (1 - math.exp(-2 * math.pi**2 * 0.1)) / 2
    assert lf.u[-1].max() == pytest.approx(expected, rel=0.05)
    assert lf.coefficients["alpha"] == 2.0


def test_16_rolling_windows_judge_each_window_on_its_own_trajectory():
    case = burgers_case(seed=0, model_error=0.3)
    roll = rolling(case.problem, case.obs, 4, case.lf_coefficients, {"nt": 16})
    single = assimilate_burgers(case.problem, case.obs, case.lf_coefficients, {"nt": 64})
    # the joins between windows are analysis jumps, not residual of the equation
    assert roll.pde_residual < 10 * max(single.pde_residual, 1e-6)


def test_17_sampled_transport_data_are_treated_as_rough(tmp_path):
    from pde_agent.features import extract

    x = np.linspace(0, 1, 129)
    problem = PDEProblem(kind="advection", domain=[(0, 1)], t_final=0.1, coefficients={"c": 1.0},
                         boundary="periodic", initial=list(np.sin(16 * np.pi * x)))
    feats = extract(problem, 8)
    assert feats.jumps and not feats.smooth
    report = PDEAgent(home=tmp_path, time_budget=60).solve(problem, 1e-2, learn=False)
    assert report.min_n >= 128  # no grid coarser than the data (8 and 16 read the samples as zeros)


def test_18_web_rejects_too_many_added_sensors_before_reading(tmp_path, monkeypatch):
    from pde_agent import da_eval

    monkeypatch.setattr(da_eval, "with_sensor", lambda *a, **k: (_ for _ in ()).throw(AssertionError("read")))
    state = AppState(PDEAgent(home=tmp_path), "deepseek")
    with pytest.raises(RequestError):
        state.assimilate({"source": "demo", "demo": {"equation": "heat"}, "added": [0.5] * 9})


def test_18_web_assimilation_has_its_own_lock(tmp_path):
    state = AppState(PDEAgent(home=tmp_path), "deepseek")
    state._da_lock.acquire()
    try:
        with pytest.raises(RequestError) as info:
            state.assimilate({"source": "demo", "demo": {"equation": "heat"}})
        assert info.value.status == 409
        assert not state.lock.locked()
        state.get_settings()  # other pages keep answering
    finally:
        state._da_lock.release()


def test_19_snapshots_cross_the_process_boundary():
    from pde_agent.sandbox import _plain, result_from_json, result_to_json

    result = SolveResult(u=np.arange(3.0), grid=(np.linspace(0, 1, 3),), n=2, t=1.0,
                         snapshot_times=[0.5, 1.0], snapshots=[np.zeros(3), np.arange(3.0)])
    back = result_from_json(json.loads(json.dumps(result_to_json(result))))
    assert back.snapshot_times == [0.5, 1.0]
    assert np.array_equal(back.snapshots[1], np.arange(3.0))
    assert _plain({"save_times": np.linspace(0, 1, 5)}) == {"save_times": [0.0, 0.25, 0.5, 0.75, 1.0]}
    assert len(_plain({"save_times": list(range(500))}, limit=100_000)["save_times"]) == 500


# --- P2 ----------------------------------------------------------------------------------------------------


def test_20_a_proposal_that_breaks_the_equation_is_rejected():
    from pde_agent.explore import problem_from_proposal

    data = {"problem": {"kind": "heat", "domain": [{"lower": 0, "upper": 1}], "t_final": 1.0, "exact": "sin(pi*x)*exp(-t)",
                        "coefficients": [{"name": "alpha", "value": -1.0}]}, "tol": 1e-3}
    with pytest.raises(ValueError):
        problem_from_proposal(data, builtin_equations())


def test_21_memory_hint_only_from_converged_runs_at_the_same_or_stricter_tol(tmp_path):
    memory = AssimilationMemory(tmp_path / "a.jsonl")
    sig = "heat/1d/dirichlet"
    memory.add({"signature": sig, "tol": 0.1, "lf_n": 4, "action": OUT_OF_BUDGET, "sensors": 6})
    assert memory.suggest_lf_n(sig, 6, 0.1) is None
    memory.add({"signature": sig, "tol": 0.2, "lf_n": 8, "action": DONE, "sensors": 6})
    assert memory.suggest_lf_n(sig, 6, 0.1) is None  # sufficed for a looser tolerance only
    memory.add({"signature": sig, "tol": 0.05, "lf_n": 16, "action": REQUEST_SENSOR, "sensors": 6})
    assert memory.suggest_lf_n(sig, 6, 0.1) == 16


def test_23_unreliable_methods_go_after_untried_ones_without_exploring(tmp_path):
    registry = builtin_registry()
    specs = [s for s in registry if s.kind == "heat" and 1 in s.dims][:3]
    assert len(specs) == 3
    store = ExperienceStore(tmp_path / "e.jsonl")
    sig = "heat/1d/dirichlet"
    good, bad, new = specs
    for _ in range(2):
        store.add({"signature": sig, "tol": 1e-3,
                   "methods": [{"method": good.name, "outcome": "success", "work": 1.0, "n": 32}]})
    for _ in range(3):
        store.add({"signature": sig, "tol": 1e-3, "methods": [{"method": bad.name, "outcome": "failed", "work": 1.0}]})
    order = [s.name for s in store.rank(sig, [bad, new, good], explore=False)]
    assert order == [good.name, new.name, bad.name]


def test_24_periodic_pinn_reports_its_own_end_mismatch():
    from pde_agent.contract import boundary_check

    problem = PDEProblem(kind="advection", domain=[(0, 1)], t_final=0.1, coefficients={"c": 1.0},
                         boundary="periodic", initial="sin(2*pi*x)")
    u = np.sin(2 * np.pi * np.linspace(0, 1, 9))
    result = SolveResult(u=u, grid=(np.linspace(0, 1, 9),), n=8, t=0.1, info={"diagnostics": {"periodic_error": 0.5}})
    check = boundary_check(None, problem, result, 1e-3)
    assert not check.passed
    spec = builtin_registry().get("advection.pinn")
    run = spec.run(problem, 16)
    assert "periodic_error" in run.info["diagnostics"]


def test_25_a_jump_in_the_exact_solution_keeps_the_view_readable():
    problem = PDEProblem(kind="advection", domain=[(0, 1)], t_final=1, coefficients={"c": 1}, boundary="periodic",
                         exact="Heaviside(x - t - 0.5)")
    view = problem.for_solver()
    again = PDEProblem.from_dict(view.to_dict())
    assert "DiracDelta" not in str(again.expr("initial_velocity"))


def test_26_exam_test_solutions_may_name_coefficients(tmp_path):
    from pde_agent.skills import TEMPLATE, SkillCandidate, validate_candidate

    candidate = SkillCandidate(TEMPLATE.read_text(), ["exp(-t)*sin(pi*x)*(1 + 0*D)"])
    report = validate_candidate(candidate, None, timeout=120)
    assert all("unknown names" not in (c.get("error") or "") for c in report.cases)


def test_28_added_sensors_get_noise_of_their_own():
    case = heat_case(seed=0)
    first = with_sensor(case, case.obs, 0.5)
    second = with_sensor(case, first, 0.5, added=1)
    noise_a = first.values[-20:] - case.truth(np.full(20, 0.5), first.times[-20:])
    noise_b = second.values[-20:] - case.truth(np.full(20, 0.5), second.times[-20:])
    assert not np.allclose(noise_a, noise_b)
    assert np.array_equal(with_sensor(case, case.obs, 0.5).values, first.values)  # the first added: as before


def test_29_left_out_fits_run_on_the_results_grid(monkeypatch):
    from pde_agent import identifiability

    case = heat_case(seed=0)
    result = assimilate(case.problem, case.obs, "mfvar", lf_coefficients=case.lf_coefficients,
                        options={"n": 32, "nt": 32})
    seen = {}

    def fake(problem, obs, method, lf=None, lf_coefficients=None, options=None):
        seen.update(options)
        return {"relative": 0.01, "rmse": 0.01, "sensors": []}

    monkeypatch.setattr(identifiability, "leave_one_out", fake)
    post = identifiability.posterior(case.problem, case.obs, result, {"n": 32, "nt": 32})
    identifiability.evidence(case.problem, case.obs, result, post=post)
    assert seen["n"] == 32 and seen["nt"] == 32


def test_30_observation_import_is_strict_about_partial_columns():
    with pytest.raises(ValueError):
        ob.from_records([{"x": 0.1, "y": 0.2, "value": 1}, {"x": 0.3, "value": 2}])
    with pytest.raises(ValueError):
        ob.from_records([{"x": 0.1, "value": 1, "sigma": 0.5}, {"x": 0.3, "value": 2}])
    assert ob.from_json({"x": [0.1], "values": [1], "y": None, "noise_std": None}, noise_std=0.2).noise_std == 0.2
    three = ob.ObservationSet(np.ones((2, 3)), [1, 2])
    assert three.to_csv().splitlines()[0] == "x,y,z,value,sigma"
    assert ob.from_csv(three.to_csv()).dim == 3
    with pytest.raises(ValueError):
        ob.operator(np.array([0.5]), ob.ObservationSet([0.5], [1.0]))


def test_30_assimilators_check_their_coefficients():
    case = heat_case(seed=0)
    data = case.problem.to_dict()
    data["coefficients"] = {"alpha": -0.05}
    with pytest.raises(ValueError):
        assimilate(PDEProblem.from_dict(data), case.obs)
    with pytest.raises(ValueError):
        invert_alpha(case.problem, case.obs, search=(0.1, 0.01))
    bc = burgers_case(seed=0)
    data = bc.problem.to_dict()
    data["coefficients"] = {"nu": -0.01}
    with pytest.raises(ValueError):
        assimilate_burgers(PDEProblem.from_dict(data), bc.obs)


def test_31_cli_rejects_zero_sensors_and_reps(tmp_path):
    assert main(["assimilate", "--demo", str(tmp_path), "--sensors", "0"]) == 2
    with pytest.raises(SystemExit):
        main(["eval", "--da", "--inversion", "--reps", "0"])


def test_32_small_edges():
    from pde_agent.cloud import CloudError, HubClient
    from pde_agent.hub import Hub

    assert save_times({"save_times": [1e-15, 0.5]}, 1.0) == [0.0, 0.5]
    with pytest.raises(ValueError):
        builtin_registry().get("burgers_inviscid.weno5").run(
            PDEProblem(kind="burgers_inviscid", domain=[(0, 1)], t_final=0.1, boundary="periodic",
                       initial="sin(2*pi*x)"), 2)


def test_32_hub_and_cloud_edges(tmp_path):
    import io

    from pde_agent.cloud import CloudError, HubClient
    from pde_agent.hub import Hub

    assert Hub(tmp_path / "hub").download(2**70)["episodes"] == []

    class Reply(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    client = HubClient("http://127.0.0.1:9", "token", opener=lambda request, timeout: Reply(b"[1, 2]"))
    with pytest.raises(CloudError):
        client.stats()


def test_32_exploration_proposes_without_learning(tmp_path, monkeypatch):
    from pde_agent import explore as ex

    agent = PDEAgent(home=tmp_path)
    agent.brain = object()
    asked = []
    monkeypatch.setattr(ex, "plan", lambda *a, **k: None)
    monkeypatch.setattr(ex, "_retry_found", lambda *a, **k: None)
    monkeypatch.setattr(ex, "propose", lambda agent, notebook: asked.append(1) or (_ for _ in ()).throw(ValueError("x")))
    steps = list(ex.explore(agent, steps=2, learn=False, propose_new=2))
    assert len(asked) == 2 and all(s.status == "failed" for s in steps)
