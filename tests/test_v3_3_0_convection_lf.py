"""v3.3.0: the convection agent refines the LF grid (64 x 33 -> 128 x 65) when the sensors cover the box but the
answer is not VERIFIED, asks for a sensor when they leave a hole, and moves past a blown-up coarse LF."""

import json

import numpy as np
import pytest

import pde_agent.convection_da as cda
from pde_agent.da_agent import assimilate_with_agent
from pde_agent.identifiability import CANDIDATE, UNVERIFIED, VERIFIED
from pde_agent.observation import ObservationSet
from pde_agent.problem import PDEProblem

PROBLEM = PDEProblem(kind="rayleigh_benard", domain=[(0.0, 4.0), (0.0, 1.0)], boundary="channel", t_final=1.0,
                     components=("b", "u", "v", "p"), coefficients={"Ra": 1e6, "Pr": 1.0, "bottom": 1.0, "top": 0.0})
OBS = ObservationSet(np.array([[1.0, 0.5], [3.0, 0.5]]), np.array([0.5, 0.5]), np.array([1.0, 1.0]), 0.01, ("b",))


def _fake(plan):
    """assimilate_convection stand-in: the verdict (or failure) for each LF grid in ``plan``; records the calls."""
    calls = []

    def run(problem, obs, method="mf_enkf", options=None, verify=False, tol=None):
        nx = int(options["nx"])
        calls.append((nx, int(options["ny"])))
        what = plan[nx]
        if what == "blow":
            raise cda.AssimilationFailed("blew up")
        state, gap = what
        v = {"state": state, "action": "done" if state == VERIFIED else "request_sensor", "tol": 0.5,
             "predicted": 0.2 if state == VERIFIED else 0.6, "held_out_b": 0.1, "consistency": 1.5, "coverage": gap,
             "coverage_needed": 0.3, "reasons": [] if state == VERIFIED else ["not yet"],
             "recommend": None if state == VERIFIED else [1.0, 0.5], "recommend_why": "hole", "judged_from": 0.75}
        info = {"nx": nx, "ny": int(options["ny"]), "frames": 4, "Ra": 1e6, "verdict": v}
        x = np.arange(nx) * 4.0 / nx
        y = np.linspace(0, 1, int(options["ny"]))
        f = np.zeros((4, nx, y.size))
        return cda.ConvectionResult("mf_enkf", x, y, np.arange(1, 5) * 0.25, f, f, f, 0.1, 1.0, info)

    return run, calls


def test_refines_when_covered_but_not_verified(monkeypatch):
    run, calls = _fake({64: (CANDIDATE, 0.2), 128: (VERIFIED, 0.2)})
    monkeypatch.setattr(cda, "assimilate_convection", run)
    report = assimilate_with_agent(PROBLEM, OBS)
    assert calls == [(64, 33), (128, 65)]
    assert report.state == VERIFIED and report.lf_n == 128 and len(report.rounds) == 2
    assert "加密到 128" in report.rounds[0].decision


def test_asks_for_a_sensor_instead_of_refining_when_there_is_a_hole(monkeypatch):
    run, calls = _fake({64: (UNVERIFIED, 0.9), 128: (VERIFIED, 0.9)})
    monkeypatch.setattr(cda, "assimilate_convection", run)
    report = assimilate_with_agent(PROBLEM, OBS)
    assert calls == [(64, 33)]
    assert report.action == "request_sensor" and report.recommendation is not None


def test_stops_at_the_finest_grid_and_respects_the_budget(monkeypatch):
    run, calls = _fake({64: (CANDIDATE, 0.2), 128: (CANDIDATE, 0.2)})
    monkeypatch.setattr(cda, "assimilate_convection", run)
    report = assimilate_with_agent(PROBLEM, OBS)
    assert calls == [(64, 33), (128, 65)] and report.state == CANDIDATE
    run, calls = _fake({64: (CANDIDATE, 0.2), 128: (VERIFIED, 0.2)})
    monkeypatch.setattr(cda, "assimilate_convection", run)
    assimilate_with_agent(PROBLEM, OBS, budget=1)
    assert calls == [(64, 33)]


def test_a_blown_up_coarse_lf_moves_to_the_finer_grid(monkeypatch):
    run, calls = _fake({64: "blow", 128: (CANDIDATE, 0.2)})
    monkeypatch.setattr(cda, "assimilate_convection", run)
    report = assimilate_with_agent(PROBLEM, OBS)
    assert calls == [(64, 33), (128, 65)] and report.state == CANDIDATE
    assert "发散" in report.rounds[0].decision
    json.dumps(report.to_dict(), allow_nan=False)  # the blown-up round has no fit: no NaN in the page's JSON
    assert "nan" not in report.text()
    run, calls = _fake({64: "blow", 128: "blow"})
    monkeypatch.setattr(cda, "assimilate_convection", run)
    with pytest.raises(cda.AssimilationFailed) as info:
        assimilate_with_agent(PROBLEM, OBS)
    # the exam's row names the grid that failed last (the Mac run printed "LF 64" for a case that ran 128 x 65)
    assert info.value.lf_n == 128 and info.value.rounds == 2
    assert "64×33 和 128×65 的低保真都发散了" in str(info.value)


def test_lf_n_option_sets_the_grid(monkeypatch):
    run, calls = _fake({128: (CANDIDATE, 0.2)})
    monkeypatch.setattr(cda, "assimilate_convection", run)
    assimilate_with_agent(PROBLEM, OBS, options={"lf_n": 128})
    assert calls == [(128, 65)]


def test_lf_channel_cap_grows_with_the_grid():
    high = PDEProblem.from_dict({**PROBLEM.to_dict(), "coefficients": {"Ra": 1e8, "Pr": 1.0}})
    assert cda.lf_channel(high).Ra == pytest.approx(3e6)
    assert cda.lf_channel(high, {"nx": 128, "ny": 65}).Ra == pytest.approx(2.4e7)
    assert cda.lf_channel(PROBLEM, {"nx": 128, "ny": 65}).Ra == pytest.approx(1e6)


def test_no_refinement_when_the_finer_lf_still_runs_a_capped_ra(monkeypatch):
    """On The Well's Ra 1e8 the 128 x 65 LF still runs at Ra 2.4e7: it was worse than 64 x 33 and blew up on 4 of
    12 real cases, so the agent stops on 64 x 33 and says why."""
    high = PDEProblem.from_dict({**PROBLEM.to_dict(), "coefficients": {**PROBLEM.coefficients, "Ra": 1e8}})
    run, calls = _fake({64: (CANDIDATE, 0.2), 128: (VERIFIED, 0.2)})
    monkeypatch.setattr(cda, "assimilate_convection", run)
    report = assimilate_with_agent(high, OBS)
    assert calls == [(64, 33)] and report.state == CANDIDATE
    assert "不加密" in report.rounds[0].decision
    low = PDEProblem.from_dict({**PROBLEM.to_dict(), "coefficients": {**PROBLEM.coefficients, "Ra": 2e7}})
    run, calls = _fake({64: (CANDIDATE, 0.2), 128: (VERIFIED, 0.2)})
    monkeypatch.setattr(cda, "assimilate_convection", run)
    assert assimilate_with_agent(low, OBS).state == VERIFIED and calls == [(64, 33), (128, 65)]


def test_a_blown_up_finer_lf_keeps_the_coarse_answer(monkeypatch):
    run, calls = _fake({64: (CANDIDATE, 0.2), 128: "blow"})
    monkeypatch.setattr(cda, "assimilate_convection", run)
    report = assimilate_with_agent(PROBLEM, OBS)
    assert calls == [(64, 33), (128, 65)]
    assert report.state == CANDIDATE and report.lf_n == 64 and len(report.rounds) == 2
    assert "保留上一轮 64×33" in report.rounds[1].decision
    json.dumps(report.to_dict(), allow_nan=False)


def test_hands_back_the_round_its_verdict_rates_best(monkeypatch):
    """A finer LF is not better by itself: when the 128 x 65 answer is rated worse, the 64 x 33 one comes back."""
    run, calls = _fake({64: (CANDIDATE, 0.2), 128: (UNVERIFIED, 0.2)})
    monkeypatch.setattr(cda, "assimilate_convection", run)
    report = assimilate_with_agent(PROBLEM, OBS)
    assert calls == [(64, 33), (128, 65)] and len(report.rounds) == 2
    assert report.state == CANDIDATE and report.lf_n == 64
    assert "交回 64×33" in report.reasons[0]
