"""v3.10.0 / v3.11.0: assimilation and a trust verdict for any 1-D time-dependent equation."""

import json
import math
from dataclasses import replace

import numpy as np
import pytest

from pde_agent import generic_verdict as gv
from pde_agent.agent import PDEAgent
from pde_agent.da_agent import (
    DONE,
    MODEL_MISMATCH,
    OUT_OF_BUDGET,
    REQUEST_SENSOR,
    assimilate_with_agent,
)
from pde_agent.ensemble_da import (
    answer_levels,
    assimilate_ensemble,
    correction_basis,
    numerical_errors,
    readings_operator,
)
from pde_agent.generic_exam import (
    FAMILIES,
    HIDDEN_FAMILIES,
    SKILLS,
    TUNE_FAMILIES,
    demo_case,
    exam_registry,
    generic_case,
    random_specs,
)
from pde_agent.observation import ObservationSet, relative_l2
from pde_agent.problem import PDEProblem
from pde_agent.solvers import builtin_registry
from pde_agent.solvers.base import SolveResult, SolverRegistry, SolverSpec
from pde_agent.trajectories import RERUN, RESTART, SNAPSHOTS, TrajectoryRunner, run_trajectories

FAST = {"members": 30, "iterations": 2, "nt": 32, "n": 32}


@pytest.fixture(scope="module")
def skills(tmp_path_factory):
    """The built-in solvers plus the exam's skills, admitted by the real exam."""
    return exam_registry(tmp_path_factory.mktemp("skills"))


# --- runs of any solver ---------------------------------------------------------------------------------


def test_restarted_runs_match_snapshots():
    problem = demo_case("advection").problem
    spec = builtin_registry().get("advection.rk4_central4")
    times = [0.0, 0.3, 0.55, 1.0]
    whole = TrajectoryRunner(spec.run, problem, 64, times)

    def forgetful(p, n, options):  # a skill that only returns the final state
        assert "save_times" not in options or options.pop("save_times")
        return spec.run(p, n, options)

    cut = TrajectoryRunner(forgetful, problem, 64, times)
    a, b = whole(), cut()
    assert (whole.mode, cut.mode) == (SNAPSHOTS, RESTART)
    assert relative_l2(b, a) < 1e-4 and whole.dt > 0


def test_a_second_order_equation_is_not_restarted():
    problem = demo_case("wave").problem
    spec = builtin_registry().get("wave.leapfrog")

    def forgetful(p, n, options):
        return spec.run(p, n, {k: v for k, v in options.items() if k != "save_times"})

    runner = TrajectoryRunner(forgetful, problem, 64, [0.0, 0.4, 1.0], time_order=2)
    assert relative_l2(runner(), TrajectoryRunner(spec.run, problem, 64, [0.0, 0.4, 1.0], time_order=2)()) < 5e-3
    assert runner.mode == RERUN


def test_a_learned_skill_runs_a_batch_in_one_process(skills, monkeypatch):
    from pde_agent import sandbox

    calls = []
    real = sandbox.call
    monkeypatch.setattr(sandbox, "call", lambda target, *a, **k: calls.append(target) or real(target, *a, **k))
    problem = demo_case("convection_diffusion").problem
    spec = skills[0].get("convection_diffusion.crank_nicolson")
    x = np.linspace(0, 1, 33)
    starts = [np.sin(2 * math.pi * x), np.full(33, np.nan), np.cos(2 * math.pi * x)]
    fields, work, dt = run_trajectories(spec, problem, starts, 32, [0.0, 0.2, 0.5])
    assert len(calls) == 1 and work > 0 and dt > 0
    assert isinstance(fields[1], Exception) and fields[0].shape == (3, 33) and np.all(np.isfinite(fields[2]))


# --- readings and levels --------------------------------------------------------------------------------


@pytest.mark.parametrize("periodic", [False, True])
def test_the_reading_operator_is_exact_for_cubics_and_wraps(periodic):
    x, times = np.linspace(0, 1, 17), np.array([0.0, 0.5, 1.0])
    obs = ObservationSet(np.array([0.01, 0.4, 0.99]), np.zeros(3), np.array([0.25, 0.5, 1.0]), 0.1)
    f = (lambda s, t: np.sin(2 * np.pi * s) * (1 + t)) if periodic else (lambda s, t: (s**3 - s) * (1 + t))
    u = f(x[None, :], times[:, None])
    got = readings_operator(x, obs, times, periodic) @ u.ravel()
    assert np.allclose(got, f(obs.coords[:, 0], obs.times), atol=2e-3 if periodic else 1e-12)


def test_answer_levels_hold_the_reading_times():
    levels = answer_levels(np.array([0.0, 0.05, 0.35, 1.0]), 1.0, 128)
    assert 129 <= levels.size <= 257 and np.min(np.abs(levels - 0.35)) < 1e-12
    assert answer_levels(np.array([0.0, 1 / math.pi]), 1.0, 128).size == 129  # nothing fits: the plain grid


def test_the_correction_respects_the_boundary():
    x = np.linspace(0, 2, 41)
    assert np.allclose(correction_basis(x, "dirichlet", 5)[0][:, [0, -1]], 0)
    periodic = correction_basis(x, "periodic", 6)[0]
    assert np.allclose(periodic[:, 0], periodic[:, -1]) and len(periodic) == 7


# --- the solver's own error -----------------------------------------------------------------------------


def _upwind(ignore_dt: bool):
    from pde_agent.solvers.base import Snapshots, time_segments

    def solve(problem, n, options):
        x = np.linspace(0, 1, n + 1)
        if ignore_dt:
            options = {k: v for k, v in options.items() if k != "dt_max"}
        snaps, u = Snapshots(options, problem.t_final), np.array(problem.fn("initial")(x))
        snaps.take(0.0, lambda: u)
        largest = 0.0
        for _, t1, steps, dt in time_segments(problem.t_final, 0.5 / n, options):
            for _ in range(steps):
                u = u - dt * n * (u - np.append(u[-2], u[:-1]))
            largest = max(largest, dt)
            snaps.take(t1, lambda: u)
        return snaps.attach(SolveResult(u=u, grid=(x,), n=n, t=problem.t_final, dt=largest, work=1.0))

    return SolverSpec("advection.toy", "advection", (1,), ("periodic",), 1.0, solve)


def test_space_and_time_errors_are_told_apart():
    problem = PDEProblem(kind="advection", domain=[(0.0, 1.0)], t_final=0.5, coefficients={"c": 1.0},
                         boundary="periodic", initial="sin(2*pi*x)")
    x, levels = np.linspace(0, 1, 65), np.array([0.0, 0.25, 0.5])
    out = numerical_errors(problem, _upwind(False), np.sin(2 * np.pi * x), 64, levels)
    # upwind: u_t + u_x = (h - dt)/2 u_xx, so halving h at the small step gains more than halving dt loses
    assert out["space"] > out["time"] > 0
    blind = numerical_errors(problem, _upwind(True), np.sin(2 * np.pi * x), 64, levels)
    assert blind["space"] is None and blind["time"] is None and 0 < blind["total"] < 1


def test_a_solver_that_fails_on_the_finer_grid_has_no_finite_error():
    def solve(problem, n, options):
        if n > 32:
            raise RuntimeError("too fine")
        return _upwind(False).solve(problem, n, options)

    problem = PDEProblem(kind="advection", domain=[(0.0, 1.0)], t_final=0.5, coefficients={"c": 1.0},
                         boundary="periodic", initial="sin(2*pi*x)")
    out = numerical_errors(problem, replace(_upwind(False), solve=solve), np.zeros(33), 32, np.array([0.0, 0.5]))
    assert math.isinf(out["total"]) and "too fine" in out["error"]


# --- the verdict's rules --------------------------------------------------------------------------------


def _evidence(**changes):
    base = dict(tol=0.1, readings=200, sensors=6, misfit=1.0, spread=0.02,
                held={"folds": 3, "ratio": 1.0, "error": 0.0}, numerics={"space": 0.002, "time": 0.001, "total": 0.002})
    return gv.GenericEvidence(**{**base, **changes})


def test_good_evidence_is_verified():
    assert gv.judge(_evidence()).verified


@pytest.mark.parametrize("change, state", [
    ({"spread": 0.06}, "candidate"),
    ({"spread": 0.3}, "unverified"),
    ({"held": {"folds": 3, "ratio": 1.6, "error": 0.1}}, "candidate"),
    # right on average, but only because it expected to miss by half the field (the first acceptance run's one mistake)
    ({"held": {"folds": 2, "ratio": 1.05, "error": 0.52}}, "candidate"),
    ({"held": {"folds": 2, "ratio": 1.05}}, "candidate"),  # not measured is not passed
    ({"held": None}, "candidate"),  # one sensor: nothing to leave out
    ({"misfit": 1.4}, "candidate"),  # 200 readings do not miss by this much by chance
    ({"misfit": 3.0}, "unverified"),
    ({"numerics": {"space": 0.03, "time": 0.0, "total": 0.03}}, "candidate"),
    ({"numerics": {"space": None, "time": None, "total": 0.2}}, "unverified"),
    ({"numerics": None}, "unverified"),
    ({"spread": math.nan}, "unverified"),
    ({"misfit": math.nan}, "unverified"),
    ({"held": {"folds": 3, "ratio": math.nan, "error": 0.0}}, "candidate"),
])
def test_each_weak_piece_of_evidence_blocks_verified(change, state):
    assert gv.judge(_evidence(**change)).state == state


def test_the_misfit_limit_follows_the_number_of_readings():
    few, many = _evidence(readings=20), _evidence(readings=2000)
    assert few.misfit_limit > many.misfit_limit > 1
    assert _evidence(readings=1).misfit_limit <= 2


def test_dishonest_spread_inflates_the_estimate_and_honest_spread_never_shrinks_it():
    assert _evidence(held={"folds": 3, "ratio": 2.0}).predicted > 1.9 * 0.02
    assert _evidence(held={"folds": 3, "ratio": 0.3}).predicted == _evidence().predicted


# --- the agent ------------------------------------------------------------------------------------------


def test_the_agent_verifies_a_well_observed_wave_and_says_why():
    case = demo_case("wave", sensors=7, kind="random")
    report = assimilate_with_agent(case.problem, case.obs, lf_coefficients=case.lf_coefficients, time_order=2)
    assert report.state == "verified" and report.action == DONE
    assert case.score(report.result)["space_time"] <= 0.1
    data = json.loads(json.dumps(report.to_dict(), allow_nan=False))
    assert data["verdict"]["generic"] and data["verdict"]["held_ratio"] > 0 and data["verdict"]["space"] > 0
    assert "留出检查" in report.text() and "时间步减半" in report.text()


def test_evenly_spaced_sensors_that_miss_a_mode_are_not_trusted():
    # six even sensors sit on the nodes of sin(7 pi x): they never see that mode, however well everything else fits
    case = demo_case("wave", sensors=6, kind="uniform")
    report = assimilate_with_agent(case.problem, case.obs, time_order=2)
    assert report.state != "verified" and report.action == REQUEST_SENSOR
    assert report.recommendation.predicted_after < 0.5 * report.recommendation.predicted_before


def test_too_few_sensors_get_a_recommendation():
    case = demo_case("heat", sensors=2, kind="eccentric")
    report = assimilate_with_agent(case.problem, case.obs, options={"method": "ensemble"})
    assert report.state != "verified" and report.action == REQUEST_SENSOR
    advice = report.recommendation
    assert 0 < advice.x < 1 and advice.predicted_after < advice.predicted_before
    assert advice.x > 0.3  # the sensors crowd in the first 30%


def test_a_single_sensor_is_never_verified():
    case = demo_case("advection", sensors=1)
    report = assimilate_with_agent(case.problem, case.obs, options=FAST)
    assert report.state != "verified" and report.verdict.evidence.held is None


def test_readings_of_another_equation_are_a_mismatch():
    case = demo_case("advection", sensors=5)
    wrong = replace(case.problem, coefficients={"c": 2.0})
    report = assimilate_with_agent(wrong, case.obs, options=FAST)
    assert report.state == "unverified" and report.action == MODEL_MISMATCH and report.recommendation is None


def test_the_agent_refines_when_only_the_solver_is_in_the_way():
    case = demo_case("wave", sensors=6)
    strict = {"n": 16, "numerical_tol": 1.0}  # pretend any solver error is fine, so the first round is too coarse
    report = assimilate_with_agent(case.problem, case.obs, options=strict, time_order=2)
    assert len(report.rounds) >= 2 and report.rounds[1].lf_n == 32 and "网格加密到 32" in report.rounds[0].decision
    stuck = assimilate_with_agent(case.problem, case.obs, options={**strict, "max_n": 16}, time_order=2)
    assert stuck.state != "verified" and stuck.action == OUT_OF_BUDGET and len(stuck.rounds) == 1


def test_a_shock_problem_is_a_candidate_at_best():
    problem = PDEProblem(kind="burgers_inviscid", domain=[(0.0, 1.0)], t_final=0.05, boundary="periodic",
                         initial="0.2*sin(2*pi*x)")
    x, t = np.meshgrid([0.1, 0.3, 0.5, 0.7, 0.9], [0.01, 0.02, 0.03, 0.04, 0.05])
    obs = ObservationSet(x.ravel(), 0.2 * np.sin(2 * np.pi * x.ravel()), t.ravel(), 0.01)
    assert assimilate_with_agent(problem, obs, options=FAST).state != "verified"


def test_a_member_that_runs_away_does_not_wreck_the_others():
    # Fisher-KPP from slightly negative data heads for minus infinity: one run did, and took the regression with it
    def solve(problem, n, options):
        x = np.linspace(0, 1, n + 1)
        u = np.array(problem.fn("initial")(x))
        times = options.get("save_times", [problem.t_final])
        grow = 1e5 if u[n // 2] < 0.2 else 1.0
        snaps = [u * (grow if t > 0 else 1.0) for t in times]
        return SolveResult(u=snaps[-1], grid=(x,), n=n, t=problem.t_final, dt=0.1, work=1.0,
                           snapshot_times=list(times), snapshots=snaps)

    registry = SolverRegistry([SolverSpec("toy.hold", "toy", (1,), ("dirichlet",), 2.0, solve)])
    problem = PDEProblem(kind="toy", domain=[(0.0, 1.0)], t_final=1.0, initial="0.5*sin(pi*x)", boundary_value="0")
    x, t = np.meshgrid([0.25, 0.5, 0.75], [0.5, 1.0])
    obs = ObservationSet(x.ravel(), 0.6 * np.sin(np.pi * x.ravel()), t.ravel(), 0.01)
    result = assimilate_ensemble(problem, obs, registry, options=FAST)
    assert result.info["retried"] > 0 and np.max(np.abs(result.u)) < 2


def test_the_heat_equation_keeps_its_own_method():
    case = demo_case("heat")
    assert assimilate_with_agent(case.problem, case.obs).result.method == "mfvar"


def test_the_agent_uses_a_skill_it_has_learned(tmp_path):
    from pde_agent.generic_exam import install_exam_skills

    install_exam_skills(tmp_path / "skills", ("fisher_kpp",))
    agent = PDEAgent(home=tmp_path)
    case = demo_case("fisher_kpp", sensors=6)
    report = agent.assimilate(case.problem, case.obs, options=FAST)
    assert report.result.info["origin"] == "learned" and "大模型写的技能" in report.text()
    assert case.score(report.result)["space_time"] < 0.1


def test_without_a_solver_the_agent_says_what_to_do(tmp_path):
    case = demo_case("fisher_kpp")
    # v3.12.0: an equation whose text can be read has a solver, so this one keeps its text to itself
    unknown = PDEProblem.from_dict({**case.problem.to_dict(), "kind": "unheard_of", "equation": ""})
    with pytest.raises(ValueError, match="求解器"):
        PDEAgent(home=tmp_path).assimilate(unknown, case.obs)


def test_luck_may_not_use_up_the_whole_tolerance():
    """v3.12.0: the numbers of a VERIFIED answer that was off by 0.116: predicted 0.045, yet no room for bad luck."""
    ev = gv.GenericEvidence(0.1, 90, 9, 0.7555, 0.03794, {"folds": 3, "ratio": 0.841, "error": 0.0375},
                         {"space": 0.01199, "time": 0.0002, "total": 0.01214})
    assert ev.predicted < 0.05 and ev.ceiling > 0.1
    verdict = gv.judge(ev)
    assert verdict.state == gv.CANDIDATE and any("运气" in r for r in verdict.reasons)


# --- the exam -------------------------------------------------------------------------------------------


def test_the_exam_covers_six_equations_and_hides_two():
    assert len(FAMILIES) == 6 and set(HIDDEN_FAMILIES).isdisjoint(TUNE_FAMILIES)
    specs = random_specs(3)
    assert len(specs) == 18 and [s for s in random_specs(3, ("wave",))] == [s for s in specs if s["family"] == "wave"]


@pytest.mark.parametrize("family", FAMILIES)
def test_the_truth_solves_the_equation_the_solver_solves(family, skills):
    """The hidden truth and the agent's solver were written apart: from the true initial data they must agree."""
    case = generic_case({**random_specs(1, (family,))[0], "background_error": 0.0, "modes": 4})
    spec = next(s for s in skills[0].for_problem(case.problem) if s.name in (
        "heat.crank_nicolson", "advection.rk4_central4", "wave.leapfrog") or s.origin == "learned")
    times = np.linspace(0, case.problem.t_final, 5)
    x = np.linspace(0, 1, 129)
    (u,), _, _ = run_trajectories(spec, case.problem, [case.truth(x, 0.0)], 128, times, None, case.time_order)
    assert relative_l2(u, case.truth_on(x, times)) < 0.01
    assert relative_l2(case.problem.fn("initial")(x, 0.0, 0.0), case.truth(x, 0.0)) < 1e-6
    assert "exact" not in case.problem.to_dict() or not case.problem.to_dict()["exact"]


def test_exam_skills_pass_the_same_exam(skills):
    learned = [s for s in skills[0] if s.origin == "learned"]
    assert sorted(s.kind for s in learned) == sorted(SKILLS)


def test_a_calibration_row_scores_after_the_verdict():
    from pde_agent.da_eval import generic_calibration_row, generic_calibration_specs, generic_summary

    spec = generic_calibration_specs(1, families=("heat",))[0]
    row = generic_calibration_row(spec)
    assert row["failed"] is None and row["error"] > 0 and row["error_dedicated"] > 0
    assert generic_summary([row])["heat"]["cases"] == 1
    # the thresholds' cases and the acceptance's do not overlap
    assert {s["seed"] for s in generic_calibration_specs(5)}.isdisjoint(s["seed"] for s in random_specs(64))


def test_the_wrong_answer_of_the_first_acceptance_run_is_no_longer_verified():
    """Two sensors, noise 0.5%: spread, fit and left-out ratio all look fine and the field is off by 19%."""
    from pde_agent.da_eval import generic_calibration_row, generic_calibration_specs

    spec = generic_calibration_specs(39, 20_261_223, ("convection_diffusion",))[38]
    row = generic_calibration_row({**spec, "seed": 10_038})
    assert row["name"] == "convection_diffusion-uniform-2-10038" and row["error"] > 0.1
    assert row["evidence"]["held_ratio"] < 1.3 and row["evidence"]["held_error"] > 0.2
    assert row["state"] == "candidate"


def test_every_burgers_case_of_the_acceptance_set_has_an_exact_truth():
    """One draw was too steep for the Cole-Hopf series and stopped a whole run; its data are halved, others kept."""
    from pde_agent.da_eval import generic_calibration_specs

    for spec in generic_calibration_specs(families=("burgers",)):
        case = generic_case({**spec, "family": "burgers"})
        assert np.isfinite(case.truth_on(np.linspace(0, 1, 17), np.array([0.0, case.problem.t_final]))).all()
