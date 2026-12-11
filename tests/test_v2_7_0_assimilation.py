"""v2.7.0: sparse observations and the 1-D heat assimilation MVP."""

import json
import math

import numpy as np
import pytest

from pde_agent import observation as ob
from pde_agent.assimilate import ASSIMILATORS, assimilate, leave_one_out, low_fidelity
from pde_agent.cli import main
from pde_agent.da_exam import heat_case
from pde_agent.problem import PDEProblem

# --- observations -------------------------------------------------------------------------------------------


def test_observation_set_checks_its_input():
    ob.ObservationSet([0.1, 0.5], [1.0, 2.0], [0.0, 0.1], 0.01)
    bad = [
        dict(coords=[0.1, 0.5], values=[1.0]),
        dict(coords=[0.1, math.nan], values=[1.0, 2.0]),
        dict(coords=[0.1, 0.5], values=[1.0, 2.0], times=[0.0]),
        dict(coords=[0.1, 0.5], values=[1.0, 2.0], noise_std=-1.0),
        dict(coords=[], values=[]),
    ]
    for kwargs in bad:
        with pytest.raises(ValueError):
            ob.ObservationSet(**kwargs)


def test_csv_and_json_round_trip(tmp_path):
    obs = ob.sample(lambda x, t: np.sin(np.pi * x) * np.exp(-t), [0.2, 0.7], np.array([0.1, 0.2, 0.3]), 0.01, seed=3)
    back = ob.from_csv(obs.to_csv())
    assert np.array_equal(back.coords, obs.coords) and np.array_equal(back.values, obs.values)
    assert np.array_equal(back.times, obs.times) and np.allclose(back.sigma(), 0.01)
    path = tmp_path / "s.json"
    path.write_text(json.dumps(obs.to_dict()))
    again = ob.load(path)
    assert np.array_equal(again.values, obs.values) and again.noise_std == 0.01
    records = ob.from_json([{"x": 0.5, "time": 0.1, "u": 2.0}, {"x": 0.6, "time": 0.1, "u": 3.0}], noise_std=0.1)
    assert records.times.tolist() == [0.1, 0.1] and records.noise_std == 0.1
    csv_path = tmp_path / "s.csv"
    csv_path.write_text("x,t,value\n0.5,0.1,1.0\n0.25,0.2,2.0\n")
    assert len(ob.load(csv_path)) == 2
    with pytest.raises(ValueError):
        ob.from_csv("x,t,value\n0.5,0.1,1.0\n0.25,,2.0\n")  # a time missing for one reading
    with pytest.raises(ValueError):
        ob.from_csv("position,reading\n0.5,1.0\n")


def test_the_operator_interpolates_linearly_in_space_and_time():
    x = np.linspace(0.0, 2.0, 11)
    times = np.linspace(0.0, 1.0, 6)
    tt, xx = np.meshgrid(times, x, indexing="ij")
    field = 3.0 + 2.0 * xx - 5.0 * tt + 0.7 * xx * tt  # bilinear: reproduced exactly
    rng = np.random.default_rng(1)
    px, pt = rng.uniform(0, 2, 50), rng.uniform(0, 1, 50)
    obs = ob.ObservationSet(px, np.zeros(50), pt)
    H = ob.operator(x, obs, times)
    assert H.shape == (50, x.size * times.size) and H.nnz <= 4 * 50
    assert np.allclose(H.sum(axis=1), 1.0)
    assert np.allclose(H @ field.reshape(-1), 3.0 + 2.0 * px - 5.0 * pt + 0.7 * px * pt)
    steady = ob.operator(x, ob.ObservationSet(px, np.zeros(50)))
    assert np.allclose(steady @ (1.0 - x), 1.0 - px)


def test_splits_go_by_sensor():
    obs = ob.sample(lambda x, t: x + t, [0.1, 0.4, 0.6, 0.9], np.array([0.1, 0.2, 0.3]), 0.0)
    folds = list(ob.split_loso(obs))
    assert len(folds) == 4
    for train, held in folds:
        assert np.unique(held.coords).size == 1 and len(held) == 3 and len(train) == 9
        assert held.coords[0, 0] not in train.coords[:, 0]
    seen = []
    for train, held in ob.k_fold_sensors(obs, k=2, seed=5):
        assert len(train) + len(held) == 12
        seen += np.unique(held.coords).tolist()
    assert sorted(seen) == [0.1, 0.4, 0.6, 0.9]


def test_layouts():
    for kind in ob.LAYOUTS:
        pos = ob.layout(kind, 6, (0.0, 2.0), seed=4)
        assert pos.size == 6 and np.all((pos > 0) & (pos < 2.0))
    assert np.all(ob.layout("eccentric", 6) < 0.3)
    occluded = ob.layout("occluded", 6)
    assert not np.any((occluded > 0.35) & (occluded < 0.75))
    assert np.allclose(np.diff(ob.layout("uniform", 6)), 1 / 7)


# --- the LF prior ---------------------------------------------------------------------------------------


def test_the_lf_prior_is_an_independent_coarse_solve():
    case = heat_case(seed=2)
    times = np.linspace(0.0, case.problem.t_final, 9)
    lf = low_fidelity(case.problem, times, 16, case.lf_coefficients)
    assert lf.u.shape == (9, 17) and lf.coefficients["alpha"] == pytest.approx(0.075)
    view = case.problem.for_solver()
    assert np.allclose(lf.u[0][1:-1], view.fn("initial")(lf.x)[1:-1])  # starts from the background guess
    fine = np.linspace(0, 1, 65)
    assert np.allclose(lf.on(fine)[:, ::4], lf.u)


# --- the acceptance test of v2.7.0 ------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(5))
def test_mfvar_with_six_uniform_sensors_halves_the_lf_error_and_beats_the_baselines(seed):
    case = heat_case(seed=seed, sensors=6, kind="uniform")
    scores, runtime = {}, None
    for method in ASSIMILATORS:
        result = assimilate(case.problem, case.obs, method, lf_coefficients=case.lf_coefficients)
        scores[method] = case.score(result)
        if method == "mfvar":
            runtime = result.runtime
            assert result.obs_misfit < 2.0  # fits the readings to the noise level
            assert result.pde_residual < 1e-4
    for norm in ("space_time", "final"):
        assert scores["mfvar"][norm] <= 0.5 * scores["lf"][norm]
        assert scores["mfvar"][norm] < scores["interp"][norm]
        assert scores["mfvar"][norm] < scores["gappy_pod"][norm]
    assert runtime < 2.0


@pytest.mark.parametrize("kind", ["random", "occluded", "eccentric"])
def test_other_layouts_still_improve_on_the_lf_prior(kind):
    case = heat_case(seed=1, kind=kind)
    lf = case.score(assimilate(case.problem, case.obs, "lf", lf_coefficients=case.lf_coefficients))
    mf = case.score(assimilate(case.problem, case.obs, "mfvar", lf_coefficients=case.lf_coefficients))
    assert mf["space_time"] < lf["space_time"]


def test_the_assimilator_never_sees_the_truth():
    """An exact solution on the problem changes nothing: assimilation works on ``for_solver()``."""
    case = heat_case(seed=3)
    g0, g1 = case.ends
    exact = f"{g0!r} + ({g1 - g0!r})*x + " + " + ".join(
        f"({float(a)!r})*exp(-{case.alpha!r}*({k}*pi)**2*t)*sin({k}*pi*x)" for k, a in enumerate(case.amplitudes, 1))
    with_exact = PDEProblem.from_dict({**case.problem.to_dict(), "exact": exact})
    for method in ASSIMILATORS:
        a = assimilate(case.problem, case.obs, method, lf_coefficients=case.lf_coefficients)
        b = assimilate(with_exact, case.obs, method, lf_coefficients=case.lf_coefficients)
        assert np.array_equal(a.u, b.u), method


def test_leave_one_sensor_out_needs_no_truth_and_ranks_the_methods():
    case = heat_case(seed=0)
    mf = leave_one_out(case.problem, case.obs, "mfvar", lf_coefficients=case.lf_coefficients)
    lf = leave_one_out(case.problem, case.obs, "lf", lf_coefficients=case.lf_coefficients)
    assert len(mf["sensors"]) == 6
    assert mf["relative"] < 0.2 * lf["relative"]


def test_results_can_be_read_anywhere():
    case = heat_case(seed=0)
    r = assimilate(case.problem, case.obs, "mfvar", lf_coefficients=case.lf_coefficients)
    assert r.u.shape == (65, 65) and r.final.shape == (65,)
    assert np.allclose(r.at(r.x[[3, 10]], r.times[[5, 64]]), [r.u[5, 3], r.u[64, 10]])


def test_what_assimilation_does_not_take_yet():
    case = heat_case(seed=0)
    advection = PDEProblem(kind="advection", domain=[(0, 1)], t_final=1, initial="sin(2*pi*x)", boundary="periodic")
    with pytest.raises(ValueError):
        assimilate(advection, case.obs)
    outside = ob.ObservationSet([1.5], [0.0], [0.1])
    with pytest.raises(ValueError):
        assimilate(case.problem, outside)
    late = ob.ObservationSet([0.5], [0.0], [2.0])
    with pytest.raises(ValueError):
        assimilate(case.problem, late)
    with pytest.raises(ValueError):
        assimilate(case.problem, case.obs, "magic")


# --- command line ---------------------------------------------------------------------------------------


def test_cli_demo_compares_the_methods(tmp_path, capsys):
    out = tmp_path / "metrics.json"
    code = main(["assimilate", "--demo", str(tmp_path / "demo"), "--compare", "--no-loso", "--json", str(out),
                 "--out", str(tmp_path / "field.npz")])
    assert code == 0
    rows = {row["method"]: row for row in json.loads(out.read_text()) if row["method"] in ASSIMILATORS}
    assert set(rows) == set(ASSIMILATORS)
    assert rows["mfvar"]["true_error"]["space_time"] == min(r["true_error"]["space_time"] for r in rows.values())
    saved = np.load(tmp_path / "field.npz")
    assert saved["u"].shape == (65, 65)
    text = capsys.readouterr().out
    assert "多保真变分同化" in text and "真值不写入文件" in text
    files = sorted(p.name for p in (tmp_path / "demo").iterdir())
    assert files == ["problem.json", "sensors.csv"]  # the truth is not written anywhere


def test_cli_on_files(tmp_path, capsys):
    case = heat_case(seed=4)
    (tmp_path / "p.json").write_text(json.dumps(case.problem.to_dict()))  # a bare problem: LF = the problem's alpha
    (tmp_path / "s.csv").write_text(case.obs.to_csv())
    assert main(["assimilate", str(tmp_path / "p.json"), "--obs", str(tmp_path / "s.csv")]) == 0
    assert "留一传感器" in capsys.readouterr().out
    assert main(["assimilate", str(tmp_path / "p.json")]) == 2
