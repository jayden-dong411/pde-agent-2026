"""v2.8.0: the three-state verdict for assimilation, active sensing and the assimilation exam."""

import json

import numpy as np
import pytest

from pde_agent.active_sensing import STRATEGIES, candidates, random_positions, recommend
from pde_agent.assimilate import assimilate
from pde_agent.cli import main
from pde_agent.da_eval import run_case, summarize, with_sensor
from pde_agent.da_exam import heat_case
from pde_agent.identifiability import (
    CANDIDATE, UNVERIFIED, VERIFIED, Evidence, assess, background_field, judge, posterior, prior_scale, propagator,
)


def test_the_propagator_is_the_crank_nicolson_run():
    """G times an initial correction is the homogeneous Crank-Nicolson run from it."""
    case = heat_case(seed=0)
    r = assimilate(case.problem, case.obs, "mfvar", lf_coefficients=case.lf_coefficients)
    G = propagator(r.x, r.times, 0.05)
    d = np.sin(3 * np.pi * r.x[1:-1])
    field = (G @ d).reshape(r.times.size, r.x.size)
    assert np.allclose(field[:, [0, -1]], 0.0)
    assert np.allclose(field[0, 1:-1], d)
    # the mode decays at the Crank-Nicolson rate of its discrete eigenvalue
    h, dt = r.x[1] - r.x[0], r.times[1] - r.times[0]
    lam = 4 / h**2 * np.sin(3 * np.pi * h / 2) ** 2
    z = 0.05 * dt * lam
    assert np.allclose(field[5, 1:-1], d * ((1 - z / 2) / (1 + z / 2)) ** 5)


def test_the_background_field_is_the_fit_without_readings():
    case = heat_case(seed=1)
    r = assimilate(case.problem, case.obs, "mfvar", lf_coefficients=case.lf_coefficients)
    u_b = background_field(case.problem, r)
    few = case.obs.subset(np.array([0]))
    no_data = assimilate(case.problem, few, "mfvar", lf_coefficients=case.lf_coefficients,
                         options={"sigma_floor": 1e6})  # one reading with a huge noise: the prior alone
    assert np.max(np.abs(no_data.u - u_b)) < 1e-3 * np.max(np.abs(u_b))


def test_the_posterior_predicts_the_error_of_a_good_layout_conservatively():
    case = heat_case(seed=2)
    result, verdict, post = assess(case.problem, case.obs, lf_coefficients=case.lf_coefficients, loso=False)
    true = case.score(result)["space_time"]
    assert true <= verdict.evidence.predicted
    assert post.C.shape == (63, 63) and np.allclose(post.C, post.C.T)
    std = verdict.evidence.variance
    assert std.shape == result.u.shape and np.all(std[:, [0, -1]] < 1e-12)  # the boundary is known


def test_prior_scale_comes_from_the_readings():
    case = heat_case(seed=3)
    r = assimilate(case.problem, case.obs, "mfvar", lf_coefficients=case.lf_coefficients)
    best, high = prior_scale(case.problem, case.obs, r, upper=4.0)
    assert 0.05 <= best <= high <= 4.0
    # readings that contradict the LF guess wildly ask for a larger prior
    loud = case.obs.subset(np.arange(len(case.obs)))
    loud.values = loud.values + 3.0 * np.sin(np.pi * loud.coords[:, 0])
    assert prior_scale(case.problem, loud, r) > best


def _evidence(**changes):
    base = dict(tol=0.1, predicted=0.03, loso=0.03, misfit=1.0, residual=1e-7, boundary=0.0, r_star=8, r_need=4)
    return Evidence(**{**base, **changes})


def test_judge_rules():
    assert judge(_evidence()).state == VERIFIED
    assert judge(_evidence(predicted=0.07)).state == CANDIDATE  # no margin
    assert judge(_evidence(predicted=0.3)).state == UNVERIFIED  # far outside
    assert judge(_evidence(loso=0.2)).state == CANDIDATE
    assert judge(_evidence(misfit=3.0)).state == CANDIDATE
    assert judge(_evidence(misfit=10.0)).state == UNVERIFIED  # the model contradicts the data
    assert judge(_evidence(r_star=2, r_need=5)).state == CANDIDATE
    assert judge(_evidence(residual=1e-2)).state == UNVERIFIED
    text = judge(_evidence(predicted=0.3)).text()
    assert "UNVERIFIED" in text and "传感器定不住" in text


def test_verdicts_on_good_and_crowded_layouts():
    good = heat_case(seed=1, kind="uniform", sensors=6)
    _, v_good, _ = assess(good.problem, good.obs, lf_coefficients=good.lf_coefficients)
    assert v_good.state == VERIFIED
    crowded = heat_case(seed=0, kind="eccentric", sensors=6)
    r, v_bad, _ = assess(crowded.problem, crowded.obs, lf_coefficients=crowded.lf_coefficients)
    assert v_bad.state == UNVERIFIED
    assert v_bad.evidence.loso < 0.05  # leaving a sensor out does not see the problem: the posterior does
    assert v_bad.evidence.worst_x > 0.5  # the uncertain part is far from the sensors


def test_the_verdict_never_sees_the_truth():
    case = heat_case(seed=1)
    a = assess(case.problem, case.obs, lf_coefficients=case.lf_coefficients, loso=False)[1]
    case.amplitudes = case.amplitudes * 0 + 99.0  # another hidden truth, same readings
    b = assess(case.problem, case.obs, lf_coefficients=case.lf_coefficients, loso=False)[1]
    assert a.state == b.state and a.evidence.predicted == b.evidence.predicted


# --- active sensing -------------------------------------------------------------------------------------


def test_candidates_avoid_existing_sensors_and_the_boundary():
    case = heat_case(seed=0)
    r = assimilate(case.problem, case.obs, "mfvar", lf_coefficients=case.lf_coefficients)
    post = posterior(case.problem, case.obs, r)
    existing = case.obs.sensors()[:, 0]
    xs = candidates(post, existing)
    assert np.all((xs > 0) & (xs < 1))
    assert np.min(np.abs(xs[:, None] - existing[None, :])) > 0.5 / 64
    assert set(random_positions(post, case.obs, 5, seed=1)) <= set(xs)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_every_strategy_points_away_from_a_crowded_corner(strategy):
    case = heat_case(seed=1, kind="eccentric", sensors=6)
    r = assimilate(case.problem, case.obs, "mfvar", lf_coefficients=case.lf_coefficients)
    rec = recommend(posterior(case.problem, case.obs, r), r.u, case.obs, strategy)
    assert rec.x > 0.4  # the sensors sit in [0, 0.3]
    assert rec.predicted_after < rec.predicted_before
    assert rec.sigma_min_after >= rec.sigma_min_before
    assert strategy in rec.text() or "建议下一个传感器" in rec.text()


def test_the_crowded_demo_turns_verified_after_one_recommended_sensor():
    """The roadmap's demo: six sensors in a corner are not trusted; the seventh, where the agent says, is."""
    row = run_case("eccentric", 6, 1, "under")
    assert row.state != VERIFIED and row.error > 0.1  # rightly not trusted: the hidden error is over 0.1
    assert row.state_after == VERIFIED and row.error_after < 0.05
    assert row.beats_random


def test_with_sensor_keeps_per_reading_noise():
    case = heat_case(seed=0)
    from pde_agent.observation import from_csv

    obs = from_csv(case.obs.to_csv())  # sigma per reading
    more = with_sensor(case, obs, 0.5)
    assert len(more) == len(obs) + 20 and np.ndim(more.noise_std) == 1


# --- the exam ------------------------------------------------------------------------------------------


def test_exam_rows_summarize():
    rows = [run_case("uniform", 6, 1, "sufficient"), run_case("eccentric", 4, 0, "under")]
    s = summarize(rows)
    assert s["cases"] == 2 and s["false_verified"] == 0 and s["under_flagged"] == 1
    assert s["sensor_asked"] == 1


def test_cli_demo_verdict_and_added_sensor(tmp_path, capsys):
    out = tmp_path / "m.json"
    code = main(["assimilate", "--demo", str(tmp_path / "d"), "--layout", "eccentric", "--seed", "1", "--add", "1",
                 "--no-loso", "--json", str(out)])
    assert code == 0
    text = capsys.readouterr().out
    assert "建议下一个传感器放在" in text and "VERIFIED" in text
    rounds = [r for r in json.loads(out.read_text()) if r["method"] == "verdict"][0]["rounds"]
    assert [r["state"] for r in rounds] == [CANDIDATE, VERIFIED]
    assert len(rounds[1]["sensors"]) == 7
