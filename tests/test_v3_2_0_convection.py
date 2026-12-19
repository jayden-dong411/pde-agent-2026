"""v3.2.0: Rayleigh-Benard convection: own Boussinesq solver, The Well reader, buoyancy-only assimilation, verdict."""

import math

import numpy as np
import pytest

from pde_agent.boussinesq import Channel, chebyshev_gauss, wall_nodes
from pde_agent.convection_da import (
    METHODS,
    ConvectionResult,
    assimilate_convection,
    convection_verdict,
    coverage_gap,
    operator,
    to_grid,
)
from pde_agent.identifiability import CANDIDATE, UNVERIFIED, VERIFIED
from pde_agent.problem import PDEProblem

h5py = pytest.importorskip("h5py")

SMALL = {"nx": 32, "ny": 17, "members": 12, "folds": 2}


@pytest.fixture(scope="module")
def well_file(tmp_path_factory):
    """A small file in The Well's layout: Ra 1e5, 64 x 33 run, y stored on 32 Chebyshev-Gauss nodes."""
    from pde_agent.the_well import write_synthetic

    path = tmp_path_factory.mktemp("well") / "rayleigh_benard_Rayleigh_1e5_Prandtl_1.hdf5"
    write_synthetic(path, Ra=1e5, frames=97, nx=64, ny=33, out_ny=32, seed=3)
    return str(path)


@pytest.fixture(scope="module")
def case(well_file):
    from pde_agent.da_exam import convection_case

    return convection_case(well_file, 0, 18.0, 24.0, sensors=48)


# --- the solver ---------------------------------------------------------------------------------------------


def test_streamfunction_solves_the_poisson_problem():
    ch = Channel(32, 33, Ra=1e4)
    X, Y = np.meshgrid(ch.x, ch.y, indexing="ij")
    psi = np.sin(math.pi * Y) ** 2 * np.cos(2 * math.pi * X / ch.Lx)
    k = 2 * math.pi / ch.Lx
    lap = (np.cos(2 * math.pi * X / ch.Lx) * (2 * math.pi**2 * np.cos(2 * math.pi * Y))
           - k**2 * psi)  # d2/dy2 of sin^2(pi y) = 2 pi^2 cos(2 pi y)
    got = ch.physical(ch.streamfunction(ch.spectral(-lap)))
    assert np.max(np.abs(got - psi)) < 1e-2


def test_wall_nodes_and_chebyshev_nodes():
    y = wall_nodes(33)
    assert y[0] == 0.0 and y[-1] == pytest.approx(1.0) and np.all(np.diff(y) > 0)
    assert np.diff(y)[0] < np.diff(y)[16]  # clustered at the walls
    g = chebyshev_gauss(16)
    assert 0 < g[0] < g[-1] < 1 and g[0] == pytest.approx(1 - g[-1])


def test_below_onset_conduction_stays():
    ch = Channel(32, 17, Ra=1500)
    s = ch.run(ch.perturbed((), 1, size=1e-2), [0.0, 20.0])[-1]
    f = ch.fields(s)
    assert np.max(np.abs(f["u"])) < 1e-2
    assert np.max(np.abs(f["b"] - (1 - ch.y)[None, :])) < 2e-2


def test_convection_starts_above_onset_and_carries_heat():
    ch = Channel(32, 17, Ra=1e4)
    s = ch.run(ch.perturbed((), 2, size=1e-2), [0.0, 60.0])[-1]
    f = ch.fields(s)
    nusselt = -np.mean(np.gradient(f["b"], ch.y, axis=1)[:, 0]) / (ch.bottom - ch.top)
    assert 1.6 < nusselt < 3.2  # about 2.2 at Ra 1e4 for this aspect ratio
    assert np.max(np.abs(f["v"])) > 0.05


def test_ensemble_axes_run_together():
    ch = Channel(16, 9, Ra=1e4)
    s = ch.run(ch.perturbed((3,), 4, size=1e-2), [0.0, 1.0])[-1]
    assert s.b.shape == (3, ch.nk, ch.ny) and np.all(np.isfinite(s.b))


# --- the problem type -------------------------------------------------------------------------------------------


def test_components_and_channel_round_trip():
    p = PDEProblem(kind="rayleigh_benard", domain=[(0, 4), (0, 1)], boundary="channel", t_final=1.0,
                   components=("b", "u", "v", "p"), coefficients={"Ra": 1e6, "Pr": 1.0})
    q = PDEProblem.from_dict(p.to_dict())
    assert q.components == ("b", "u", "v", "p") and q.boundary == "channel"
    assert "components" not in PDEProblem(kind="heat", domain=[(0, 1)], t_final=1.0).to_dict()
    with pytest.raises(ValueError):
        PDEProblem(kind="rayleigh_benard", domain=[(0, 4), (0, 1)], boundary="channel", t_final=1.0,
                   components=("b", "b"))


# --- The Well reader ------------------------------------------------------------------------------------------


def test_reader_finds_parameters_and_chebyshev_y(well_file):
    from pde_agent.the_well import open_file, plates, read, y_nodes

    info = open_file(well_file)
    assert info.Ra == 1e5 and info.Pr == 1.0 and info.trajectories == 1 and info.nx == 64 and info.ny == 32
    assert info.times[1] - info.times[0] == pytest.approx(0.25)
    y, kind, scores = y_nodes(well_file, 0)
    assert kind == "chebyshev"  # the file lists uniform y, the data are on Chebyshev nodes
    assert scores["chebyshev"] < scores["uniform"]
    bottom, top = plates(read(well_file, 0, [0], velocity=False)["b"][0], y)
    assert bottom == pytest.approx(1.0, abs=1e-2) and top == pytest.approx(0.0, abs=1e-2)


def test_reader_layout_matches_the_well(well_file):
    with h5py.File(well_file, "r") as f:
        assert f["t0_fields/buoyancy"].shape == (1, 97, 64, 32)
        assert f["t0_fields/pressure"].shape == (1, 97, 64, 32)
        assert f["t1_fields/velocity"].shape == (1, 97, 64, 32, 2)
        assert np.allclose(np.diff(f["dimensions/y"][()]), np.diff(f["dimensions/y"][()])[0])  # listed uniform


# --- operators -------------------------------------------------------------------------------------------------


def test_operator_is_bilinear_and_periodic():
    ch = Channel(16, 9)
    X, Y = np.meshgrid(ch.x, ch.y, indexing="ij")
    f = 2 * X + 3 * Y
    pts = np.array([[0.3, 0.41], [1.7, 0.9]])
    assert np.allclose(operator(ch.x, ch.y, ch.Lx, pts) @ f.ravel(), 2 * pts[:, 0] + 3 * pts[:, 1])
    g = np.cos(2 * math.pi * X / ch.Lx)
    edge = operator(ch.x, ch.y, ch.Lx, np.array([[ch.Lx - 1e-9, 0.5]])) @ g.ravel()
    assert edge[0] == pytest.approx(1.0, abs=1e-6)


def test_to_grid_keeps_smooth_fields():
    ch = Channel(16, 17)
    y_src = chebyshev_gauss(32)
    x_src = np.arange(64) * 4.0 / 64
    f = np.cos(2 * math.pi * x_src / 4)[:, None] * np.sin(math.pi * y_src)[None, :]
    got = to_grid(f, 64, y_src, ch, (0.0, 0.0))
    want = np.cos(2 * math.pi * ch.x / 4)[:, None] * np.sin(math.pi * ch.y)[None, :]
    assert np.max(np.abs(got - want)) < 5e-3


def test_coverage_gap_sees_holes():
    ch = Channel(16, 9)
    full = np.array([[x, y] for x in np.arange(0.25, 4, 0.5) for y in (0.25, 0.75)])
    assert coverage_gap(ch, full)[0] < 0.4
    left = full[full[:, 0] < 1.0]
    gap, where = coverage_gap(ch, left)
    assert gap > 1.0 and 1.5 < where[0] < 3.5


# --- assimilation ---------------------------------------------------------------------------------------------


def test_filter_beats_the_free_lf_run_on_velocity(case):
    enkf = assimilate_convection(case.problem, case.obs, "mf_enkf", SMALL)
    lf = assimilate_convection(case.problem, case.obs, "lf", SMALL)
    s_enkf, s_lf = case.score(enkf), case.score(lf)
    assert s_enkf["velocity_judged"] < s_lf["velocity_judged"]
    assert s_enkf["b_judged"] < s_lf["b_judged"]
    assert enkf.u.shape == (enkf.times.size, 32, 17)
    assert 0.3 < enkf.obs_misfit < 5


def test_every_method_runs_and_interp_has_no_velocity(case):
    for method in METHODS:
        r = assimilate_convection(case.problem, case.obs, method, SMALL)
        assert np.all(np.isfinite(r.b))
        assert (r.u is None) == (method == "interp")


def test_rejects_wrong_problems(case):
    bad = PDEProblem(kind="heat", domain=[(0, 1)], t_final=1.0)
    with pytest.raises(ValueError):
        assimilate_convection(bad, case.obs)
    with pytest.raises(ValueError):
        assimilate_convection(case.problem, case.obs, "mfvar")


def _fake(info):
    return ConvectionResult("mf_enkf", np.zeros(2), np.zeros(2), np.zeros(1), None, None, None, 0.0, 1.0, info)


def test_verdict_states():
    base = {"consistency_judged": 1.2, "coverage": 0.2, "coverage_needed": 0.3, "held_out_b": 0.1}
    assert convection_verdict(_fake({**base, "predicted": 0.2}), 0.5)["state"] == VERIFIED
    assert convection_verdict(_fake({**base, "predicted": 0.4}), 0.5)["state"] == CANDIDATE
    assert convection_verdict(_fake({**base, "predicted": 0.7}), 0.5)["state"] == UNVERIFIED
    holes = convection_verdict(_fake({**base, "coverage": 0.8, "predicted": 0.2}), 0.5)
    # v3.7.0: a box with a hole is not even CANDIDATE: the held-out check only sees where the sensors are
    assert holes["state"] == UNVERIFIED and holes["action"] == "request_sensor" and holes["reasons"]
    mismatch = convection_verdict(_fake({**base, "consistency_judged": 5.0, "predicted": 0.1}), 0.5)
    assert mismatch["state"] == UNVERIFIED and mismatch["action"] == "model_mismatch"
    few = convection_verdict(_fake({**base, "predicted": None, "held_out_b": None}), 0.5)
    assert few["state"] == UNVERIFIED


def test_agent_route_and_web_json(case, tmp_path):
    from pde_agent.agent import PDEAgent
    from pde_agent.app import da_report_json_convection

    agent = PDEAgent(home=tmp_path)
    report = agent.assimilate(case.problem, case.obs, None, 3, None, SMALL)
    assert report.state in (VERIFIED, CANDIDATE, UNVERIFIED)
    assert report.tol == 0.5 and len(report.rounds) == 1
    page = da_report_json_convection(report, case.obs, case)
    assert page["kind"] == "rayleigh_benard" and page["ny"] == 17
    assert len(page["frames"][0]["v"]) == 17 and len(page["frames"][0]["v"][0]) == 32
    assert "truth_v" in page["frames"][0] and page["true_error"] >= 0
