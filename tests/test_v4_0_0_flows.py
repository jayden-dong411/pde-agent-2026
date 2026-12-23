"""v4.0.0: any incompressible flow between two walls, from its equation text."""

import math

import numpy as np
import pytest

from pde_agent import flow_exam
from pde_agent.boussinesq import Channel
from pde_agent.convection_da import CONSISTENCY_OK
from pde_agent.flow_da import AssimilationFailed, assimilate_flow, judge
from pde_agent.flows import FlowModel, FlowState, is_flow, read_flow
from pde_agent.observation import ObservationSet
from pde_agent.problem import PDEProblem

RB = ("b_t + u*b_x + v*b_y = K*(b_xx + b_yy); u_t + u*u_x + v*u_y = -p_x + N*(u_xx + u_yy); "
      "v_t + u*v_x + v*v_y + p_y - b = N*(v_xx + v_yy); u_x + v_y = 0")


def convection(Ra=1e5, equation=RB, **more):
    k = Ra**-0.5
    given = dict(kind="flow", domain=[(0, 4), (0, 1)], t_final=20, boundary="channel", components=("b", "u", "v", "p"), equation=equation,
                 coefficients={"K": k, "N": k}, initial="1-y;0;0;0", walls={"b": ("1", "0")})
    return PDEProblem(**{**given, **more})


def test_the_text_gives_the_same_flow_as_the_dedicated_solver():
    p = convection()
    assert is_flow(p)
    model, channel = FlowModel(p, nx=32, ny=17), Channel(32, 17, 1e5)
    start = channel.perturbed((), 1, 1e-1)
    a = channel.run(start, [3.0], dt_max=0.02)[-1]
    b = model.march(FlowState({"b": start.b.copy()}, start.w.copy()), [3.0], dt_max=0.02)[-1]
    assert np.max(np.abs(a.b - b.c["b"])) < 1e-9 and np.max(np.abs(a.w - b.w)) < 1e-9 * np.max(np.abs(a.w))


def test_a_flux_wall_reaches_its_slope():
    p = convection(coefficients={"K": 0.1, "N": 0.1}, initial="0;0;0;0", walls={"b": ("flux -2", "1")},
                   equation=RB.replace("- b = N", "= N"))  # no buoyancy: nothing moves
    m = FlowModel(p, nx=16, ny=17)
    s = m.march(m.from_physical(*m.background()), [60.0], dt_max=0.1)[-1]
    assert np.max(np.abs(m.physical(s.c["b"])[0] - (1 + 2 * (1 - m.y)))) < 1e-5


@pytest.mark.parametrize("text", [
    RB.replace("; u_x + v_y = 0", ""),  # nothing keeps it incompressible
    RB.replace("-p_x", "-2*p_x"),
    RB.replace("N*(u_xx + u_yy)", "N*u_xx"),
])
def test_what_is_not_such_a_flow_is_refused(text):
    p = convection(equation=text)
    with pytest.raises(ValueError):
        FlowModel(p, nx=16, ny=9)


def test_a_flow_heated_from_inside_can_be_run():
    """At rest and uniform at first: the initial data say nothing about how fast it will get, and the step control took
    the first motion for a blow-up."""
    p = flow_exam._problem("heated", 14.0)
    m = FlowModel(p, nx=32, ny=17)
    fields, w = m.background()
    fields["temp"] = fields["temp"] + 0.01 * np.cos(math.pi * m.GX) * np.sin(math.pi * m.GY)
    end = m.on_nodes(m.march(m.from_physical(fields, w), [14.0])[-1])
    assert np.max(np.abs(end["v"])) > 0.05 and 0.3 < np.max(end["temp"]) < 0.8  # moving, below what conduction alone allows


def _readings(p, times, n=24, seed=0, noise=0.01):
    m, rng = FlowModel(p, nx=32, ny=17), np.random.default_rng(seed)
    fields, w = m.background()
    fields["b"] = fields["b"] + 0.1 * np.cos(math.pi * m.GX + 1) * np.sin(math.pi * m.GY)
    from pde_agent.convection_da import operator

    spots = np.c_[rng.uniform(0, 4, n), rng.uniform(0.05, 0.95, n)]
    H = operator(m.x, m.y, 4.0, spots)
    runs = [m.on_nodes(s) for s in m.march(m.from_physical(fields, w), times)]
    values = np.concatenate([H @ r["b"].ravel() for r in runs])
    obs = ObservationSet(np.tile(spots, (len(times), 1)), values + rng.normal(0, noise, values.size), np.repeat(times, n), noise, ("b",))
    return obs, runs


def test_the_velocity_is_found_from_buoyancy_alone():
    p = convection(1e4)
    times = 4.0 + 0.5 * np.arange(1, 13)
    obs, runs = _readings(p, times)
    r = assimilate_flow(p, obs, options={"ny": 17, "max_ny": 17, "members": 16})
    v = np.stack([x["v"] for x in runs])[-3:]
    got = r.fields["v"][-3:]
    assert np.sqrt(np.mean((got - v) ** 2) / np.mean(v**2)) < 0.5
    assert set(r.fields) == {"b", "u", "v"} and r.info["verdict"]["state"] in ("verified", "candidate", "unverified")
    assert r.info["verdict"]["predicted"] is not None
    with pytest.raises(AssimilationFailed, match="时间"):
        assimilate_flow(p, obs, options={"ny": 17, "max_ny": 17, "time_budget": 0.01})


def _info(**more):
    return {"predicted": 0.1, "held_out": 0.2, "consistency": 1.0, "coverage": 0.2, "coverage_needed": 0.3, "thicker": 1.0,
            "each": {"u+v": 0.1}, **more}


def test_the_verdict():
    assert judge(_info())["state"] == "verified"
    assert judge(_info(predicted=0.4, each={"u+v": 0.4}))["state"] == "candidate"
    assert judge(_info(predicted=0.6, each={"u+v": 0.6}))["state"] == "unverified"
    assert judge(_info(predicted=None, held_out=None))["state"] == "unverified"
    assert judge(_info(consistency=CONSISTENCY_OK * 1.1))["action"] == "model_mismatch"
    for never in ({"thicker": 2.0}, {"coverage": 0.5}, {"held_out": 0.6}):
        assert judge(_info(**never))["state"] != "verified", never


# --- the exam ----------------------------------------------------------------------------------------------------------


def test_the_exam_hands_over_two_strings_and_scores_later(tmp_path, monkeypatch):
    monkeypatch.setenv("PDE_AGENT_CACHE", str(tmp_path))
    real = FlowModel
    monkeypatch.setattr("pde_agent.flows.FlowModel", lambda p, nx, ny: real(p, nx=32, ny=17))
    spec = {"flow": "two_scalars", "run": 1, "window": (3.0, 4.0), "sensors": 16, "layout": "uniform"}
    case = flow_exam.make_case(spec)
    monkeypatch.undo()
    assert case["csv"].splitlines()[0] == "x,y,t,temp" and len(case["csv"].splitlines()) == 1 + 4 * 16
    from pde_agent.agent import PDEAgent

    plan, report = flow_exam.whole(case["text"], case["csv"], PDEAgent(home=tmp_path), None,
                                   lambda t: flow_exam.reference_form(case, t), {"ny": 17, "max_ny": 17, "members": 12})
    assert plan.route == "flow" and plan.obs.variables[0] == "temp"
    errors = flow_exam._score(case, report.result)
    assert set(errors) == {"u+v", "temp", "salt"} and all(math.isfinite(e) for e in errors.values())


def test_what_fails_the_exam():
    def row(velocity, dedicated, state="candidate", false=False, error=None):
        return {"flow": "rb", "Ra": 1e6, "velocity": velocity, "state": state, "false": false, "error": error, "seconds": 1.0,
                "dedicated": {"velocity": dedicated, "state": state}}

    assert flow_exam.flow_summary([row(0.2, 0.2), row(0.23, 0.2)])["failures"] == []
    assert "1.50 倍" in flow_exam.flow_summary([row(0.3, 0.2)])["failures"][0]
    assert "假可信" in flow_exam.flow_summary([row(0.2, 0.2, "verified", True)])["failures"][0]
    assert "没算完" in flow_exam.flow_summary([row(None, 0.2, "failed", False, "x")])["failures"][0]


def test_the_exam_never_reuses_a_window():
    for spec in flow_exam.synthetic_specs():
        assert spec["window"][0] >= flow_exam.SEEN[1]
