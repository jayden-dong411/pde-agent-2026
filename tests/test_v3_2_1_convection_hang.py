"""v3.2.1: the Rayleigh-Benard exam hung on The Well's Ra 1e8 under-observed cases.

A member on its way to blowing up kept finite but ever larger velocities, so the CFL step of the whole batched
ensemble shrank towards zero and the run never ended. Now a collapsed step counts as a blow-up, a run has an
optional time budget, and the exam records a failed case as refused instead of crashing or waiting forever."""

import time

import numpy as np
import pytest

from pde_agent.boussinesq import Channel
from pde_agent.convection_da import AssimilationFailed, assimilate_convection
from pde_agent.identifiability import UNVERIFIED

h5py = pytest.importorskip("h5py")


@pytest.fixture(scope="module")
def well_file(tmp_path_factory):
    from pde_agent.the_well import write_synthetic

    path = tmp_path_factory.mktemp("well") / "rayleigh_benard_Rayleigh_1e5_Prandtl_1.hdf5"
    write_synthetic(path, Ra=1e5, frames=97, nx=64, ny=33, out_ny=32, seed=3)
    return str(path)


def _blob(ch):
    X, Y = np.meshgrid(ch.x, ch.y, indexing="ij")
    return np.sin(2 * np.pi * X / ch.Lx) * np.sin(np.pi * Y / ch.Ly)


def test_a_collapsing_step_raises_at_once():
    ch = Channel(16, 9, Ra=1e6)
    s = ch.perturbed((), 1, size=1e-2)
    s.w = ch.spectral(1e6 * _blob(ch))  # finite, but a CFL step about 1e-8: before v3.2.1 this ran for hours
    started = time.perf_counter()
    with pytest.raises(FloatingPointError, match="collapsed"):
        ch.run(s, [1.0])
    assert time.perf_counter() - started < 5


def test_one_bad_member_no_longer_stalls_the_ensemble():
    from pde_agent.convection_da import _Ensemble

    ch = Channel(16, 9, Ra=1e5)
    ens = _Ensemble(ch, 4, 0)
    ens.state.w[2] = ch.spectral(1e6 * _blob(ch))  # one member on its way out
    started = time.perf_counter()
    ens.advance(0.5)
    assert time.perf_counter() - started < 30
    assert getattr(ens, "replaced", 0) == 1
    assert np.all(np.isfinite(ens.state.w))


def test_normal_runs_are_untouched():
    ch = Channel(64, 33, Ra=1e6)  # the LF grid and Ra of the exam: 50 time units ran fine before and still do
    states = ch.run(ch.perturbed((), 2, size=1e-2), [0.0, 50.0])
    assert np.all(np.isfinite(states[-1].b))


def test_time_budget_fails_cleanly(well_file):
    from pde_agent.da_exam import convection_case

    case = convection_case(well_file, 0, 18.0, 24.0, sensors=32)
    with pytest.raises(AssimilationFailed):
        assimilate_convection(case.problem, case.obs, "mf_enkf",
                              {"nx": 32, "ny": 17, "members": 8, "time_budget": 1e-9})
    with pytest.raises(ValueError):  # the CLI and the web page catch ValueError
        assimilate_convection(case.problem, case.obs, "mf_enkf", {"nx": 32, "ny": 17, "time_budget": 1e-9})


def test_exam_records_a_failed_case_as_refused(well_file):
    from pde_agent.da_eval import convection_row

    row = convection_row(("under", "uniform", 16, 0), well_file, window=(18.0, 24.0), budget=1e-9)
    assert row["failed"] and row["state"] == UNVERIFIED and not row["false_verified"]
    assert row["velocity_judged"] is None and not row["beats_lf"]
    assert row["lf_velocity"] is not None  # the baselines still ran
