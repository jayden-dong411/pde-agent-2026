"""v3.1.0: 2-D Kolmogorov flow: pseudo-spectral solver, exact adjoint, 4D-Var with baselines, the 2-D verdict."""

import math

import numpy as np
import pytest
from scipy import fft as sfft

from pde_agent.agent import PDEAgent
from pde_agent.app import da_report_json_2d
from pde_agent.da_agent import assimilate_with_agent
from pde_agent.da_eval import with_sensor_2d
from pde_agent.da_exam import kolmogorov_case, layout_2d
from pde_agent.identifiability import CANDIDATE, UNVERIFIED, VERIFIED
from pde_agent.kolmogorov import L, Grid, coefficients, random_field, resample
from pde_agent.kolmogorov_da import (
    Assimilation2D,
    assimilate_kolmogorov,
    coverage_gap,
    kolmogorov_verdict,
    operator,
)
from pde_agent.observation import ObservationSet
from pde_agent.problem import PDEProblem

FAST = {"maxiter": 40, "window": 0.5, "folds": 3}


@pytest.fixture(scope="module")
def case():
    return kolmogorov_case(seed=0, sensors=144, t_final=0.5)


# --- the solver ---------------------------------------------------------------------------------------------


def test_velocity_is_divergence_free_and_matches_the_vorticity():
    g = Grid(32, 1e-3)
    w = random_field(32, 1, size=3)
    w_hat = sfft.rfft2(w)
    u, v = g.velocity(w_hat)
    div = sfft.irfft2(1j * g.kx * sfft.rfft2(u) + 1j * g.ky * sfft.rfft2(v), s=(32, 32))
    curl = sfft.irfft2(1j * g.kx * sfft.rfft2(v) - 1j * g.ky * sfft.rfft2(u), s=(32, 32))
    assert np.max(np.abs(div)) < 1e-10
    keep = sfft.irfft2(w_hat * (g.k2 > 0) * (np.abs(g.kx) < 16) * (np.abs(g.ky) < 16), s=(32, 32))
    assert np.max(np.abs(curl - keep)) < 1e-5 * np.max(np.abs(keep))


def test_low_reynolds_flow_settles_on_the_laminar_shear():
    c = coefficients({"Re": 10.0, "drag": 0.1, "kf": 4})
    g = Grid(32, c["nu"], c["drag"], c["n"], c["amplitude"])
    w = g.run(np.zeros((32, 32)), [0.0, 30.0])[-1]
    y = g.x[:, None] * np.ones((1, 32))
    laminar = -4 * np.cos(4 * y) / (c["nu"] * 16 + c["drag"])
    assert np.max(np.abs(w - laminar)) < 1e-3 * np.max(np.abs(laminar))


def test_adjoint_of_the_assimilation_model_is_exact():
    g = Grid(32, 1e-3)
    w, v, lam = (random_field(32, s, size=4) for s in (1, 2, 3))
    dt = 0.02

    def run(field):
        W = sfft.rfft2(field)
        for _ in range(4):
            W = g.da_step(W, dt)
        return sfft.irfft2(W, s=(32, 32))

    eps = 1e-6
    jv = (run(w + eps * v) - run(w - eps * v)) / (2 * eps)
    W, kept = sfft.rfft2(w), []
    for _ in range(4):
        W, k = g.da_step(W, dt, keep=True)
        kept.append(k)
    back = sfft.rfft2(lam)
    for k in reversed(kept):
        back = g.da_vjp(k, back, dt)
    a, b = float(np.sum(lam * jv)), float(np.sum(sfft.irfft2(back, s=(32, 32)) * v))
    assert abs(a - b) < 1e-7 * abs(a)


def test_resample_keeps_resolved_modes():
    w = random_field(32, 4, peak=3)
    assert np.allclose(resample(resample(w, 64), 32), w, atol=1e-10)


def test_periodic_bilinear_operator():
    n = 16
    nodes = np.arange(n) * L / n
    xx, yy = np.meshgrid(nodes, nodes)
    field = np.sin(xx) + 2 * np.cos(yy)
    H = operator(n, np.c_[nodes[[3, 0]], nodes[[5, 0]]])
    assert np.allclose(H @ field.ravel(), [field[5, 3], field[0, 0]])
    mid = operator(n, np.array([[L - 0.5 * L / n, 0.0]]))  # halfway between the last column and the first
    assert np.allclose(mid @ field.ravel(), 0.5 * (field[0, -1] + field[0, 0]))


# --- the exam ---------------------------------------------------------------------------------------------


def test_exam_hides_the_truth(case):
    assert not case.problem.has_exact()
    assert case.problem.kind == "kolmogorov" and case.problem.boundary == "periodic"
    assert "exact" not in case.problem.to_dict() or case.problem.to_dict()["exact"] is None
    assert case.frames.shape[-1] == 128 and case.obs.dim == 2
    assert len(case.obs.sensors()) == 144
    background = case.problem.for_solver().fn("initial")
    nodes = np.arange(128) * L / 128
    xx, yy = np.meshgrid(nodes, nodes)
    w_b = background(xx, yy, 0.0)
    assert np.linalg.norm(w_b - case.frames[0]) / np.linalg.norm(case.frames[0]) > 0.5  # the background is poor


def test_layouts_are_inside_the_square():
    for kind in ("uniform", "random", "eccentric", "occluded"):
        p = layout_2d(kind, 64, seed=1)
        assert p.shape[1] == 2 and np.all((p >= 0) & (p < L))
    eccentric = layout_2d("eccentric", 64, seed=1)
    assert np.all(eccentric < L / 2 + 1e-9)


# --- assimilation -----------------------------------------------------------------------------------------


def test_four_d_var_beats_the_baselines(case):
    scores = {}
    for method in ("lf", "interp", "gappy_pod", "mfvar"):
        r = assimilate_kolmogorov(case.problem, case.obs, method, case.lf_coefficients, FAST)
        assert r.w.shape == (r.times.size, 64, 64) and np.all(np.isfinite(r.w))
        scores[method] = case.score(r)["space_time"]
    # v3.1.1: with the Nyquist modes dealiased the truth is another turbulent snapshot, on which interpolation
    # and the LF run come out even (0.659 / 0.659); 4D-Var still beats every baseline
    assert scores["mfvar"] < min(scores["interp"], scores["lf"], scores["gappy_pod"])
    assert scores["mfvar"] < 0.6


def test_rolling_windows_and_verdict(case):
    r = assimilate_kolmogorov(case.problem, case.obs, "mfvar", case.lf_coefficients,
                              {**FAST, "window": 0.25}, verify=True)
    assert len(r.info["per_window"]) == 2
    v = r.info["verdict"]
    assert v["state"] in (VERIFIED, CANDIDATE, UNVERIFIED)
    assert v["predicted"] is not None and v["misfit"] < 2
    s = case.score(r)
    if v["state"] == VERIFIED:
        assert s["last_window"] <= v["tol"]
    assert 0 < r.info["seconds_per_frame"] < 30


def test_point_readings_at_frames(case):
    r = assimilate_kolmogorov(case.problem, case.obs, "interp", case.lf_coefficients, FAST)
    pred = r.at(case.obs.coords[:, 0], case.obs.coords[:, 1], case.obs.times)
    assert pred.shape == case.obs.values.shape
    assert np.sqrt(np.mean((pred - case.obs.values) ** 2)) < 0.5 * np.std(case.obs.values)


def test_rejects_wrong_problems(case):
    heat = PDEProblem(kind="heat", domain=[(0, 1)], t_final=1.0, initial="sin(pi*x)")
    with pytest.raises(ValueError):
        assimilate_kolmogorov(heat, case.obs)
    flat = ObservationSet(case.obs.coords[:, :1], case.obs.values, case.obs.times, 0.1)
    with pytest.raises(ValueError):
        assimilate_kolmogorov(case.problem, flat)


# --- the verdict, in isolation -----------------------------------------------------------------------------


def _fake(predicted, misfit, gap):
    info = {"predicted": predicted, "per_window": [{"misfit": misfit}], "coverage": gap, "coverage_needed": 0.785,
            "recommend": [1.0, 2.0], "recommend_why": "test"}
    return Assimilation2D("mfvar", np.zeros(4), np.zeros(2), np.zeros((2, 4, 4)), None, 0.0, misfit, info)


def test_verdict_states():
    assert kolmogorov_verdict(_fake(0.2, 1.1, 0.4), 0.5)["state"] == VERIFIED
    gap = kolmogorov_verdict(_fake(0.2, 1.1, 2.0), 0.5)  # a held-out check inside a crowd says nothing outside it
    # v3.7.0: not even CANDIDATE (the calibration set found 7 of 9 such answers past the tolerance)
    assert gap["state"] == UNVERIFIED and gap["action"] == "request_sensor"
    assert kolmogorov_verdict(_fake(0.4, 1.1, 0.4), 0.5)["state"] == CANDIDATE
    assert kolmogorov_verdict(_fake(0.8, 1.1, 0.4), 0.5)["state"] == UNVERIFIED
    bad = kolmogorov_verdict(_fake(0.1, 3.0, 0.4), 0.5)
    assert bad["state"] == UNVERIFIED and bad["action"] == "model_mismatch"
    assert kolmogorov_verdict(_fake(None, 1.0, 0.4), 0.5)["state"] == UNVERIFIED


def test_coverage_gap_finds_the_hole():
    g = Grid(32, 1e-3)
    sensors = layout_2d("eccentric", 64, seed=0)
    gap, far = coverage_gap(g, sensors)
    assert gap > 1.5 and far[0] > L / 2 - 0.5 and far[1] > L / 2 - 0.5


# --- the agent and the web tab -----------------------------------------------------------------------------


def test_agent_and_web_json(case, tmp_path):
    agent = PDEAgent(home=tmp_path, remember=True)
    obs = with_sensor_2d(case, case.obs, 1.0, 2.0)
    assert len(obs.sensors()) == 145
    report = agent.assimilate(case.problem, obs, options={**FAST, "window": 0.5})
    assert report.tol == 0.5  # the 1-D default becomes the 2-D one
    assert report.state in (VERIFIED, CANDIDATE, UNVERIFIED)
    data = da_report_json_2d(report, obs, case)
    assert data["dim"] == 2 and len(data["frames"][0]["w"]) == 64 and "truth" in data["frames"][0]
    assert data["true_last_window"] >= 0 and math.isfinite(data["seconds_per_frame"])
    assert (tmp_path / "assimilation.jsonl").exists()
    direct = assimilate_with_agent(case.problem, case.obs, 0.5, 3, case.lf_coefficients, {**FAST})
    assert direct.rounds and direct.rounds[0].misfit < 2
