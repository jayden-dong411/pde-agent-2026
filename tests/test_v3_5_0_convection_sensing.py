"""v3.5.0: where to add a buoyancy sensor in Rayleigh-Benard convection, and the closed loop (advise, read from
the truth, assimilate again)."""

import numpy as np
import pytest

from pde_agent import convection_sensing as cs
from pde_agent.boussinesq import Channel
from pde_agent.convection_da import MIN_SPACING, PLATE_MARGIN

h5py = pytest.importorskip("h5py")

SMALL = {"nx": 32, "ny": 17, "members": 12, "folds": 2}


def _members(ch, m=16, seed=0, hot=(5, 8)):
    """Members whose velocity everywhere follows b at grid point ``hot``; b elsewhere is independent noise."""
    rng = np.random.default_rng(seed)
    b = rng.normal(0.0, 0.1, (m, ch.nx, ch.ny))
    driver = rng.normal(0.0, 1.0, m)
    b[:, hot[0], hot[1]] = driver
    u = driver[:, None, None] * np.ones((1, ch.nx, ch.ny)) + rng.normal(0.0, 0.01, (m, ch.nx, ch.ny))
    v = -u
    return b, u, v


def test_the_gain_peaks_where_buoyancy_explains_the_velocity():
    ch = Channel(32, 17, 1e5)
    members = _members(ch)
    g = cs.expected_gain(ch, members, 0.01, 10.0)  # no taper: one point explains everything
    assert np.all(g >= 0) and g.max() <= 1.0 + 1e-9
    assert int(np.argmax(g)) == 5 * ch.ny + 8
    assert g.max() > 0.9


def test_a_plan_keeps_off_the_plates_spaces_its_sensors_and_learns_from_each_pick():
    ch = Channel(32, 17, 1e5)
    members = _members(ch)
    sensors = np.array([[0.5, 0.5], [3.0, 0.3]])
    for strategy in ("random", "hole", "variance", "gain"):
        picks = cs.plan(strategy, ch, sensors, [members], 3, 0.01, 0.35, np.random.default_rng(0))
        assert len(picks) == 3
        pts = np.array([p.point for p in picks])
        assert np.all(pts[:, 1] >= PLATE_MARGIN * ch.Ly) and np.all(pts[:, 1] <= (1 - PLATE_MARGIN) * ch.Ly)
        allpts = np.vstack([sensors, pts])
        for k in range(len(sensors), len(allpts)):
            d = np.hypot(*(allpts[:k] - allpts[k]).T)
            d = np.minimum(d, np.hypot(ch.Lx - np.abs(allpts[:k, 0] - allpts[k, 0]), allpts[:k, 1] - allpts[k, 1]))
            assert d.min() >= MIN_SPACING - 1e-12
    gains = [p.gain for p in cs.plan("gain", ch, sensors, [members], 2, 0.01, 10.0)]
    assert gains[1] < 0.1 * gains[0]  # once the driver is read, a second reading adds little
    assert cs.choose("none", ch, sensors).point is None
    with pytest.raises(ValueError):
        cs.plan("gain", ch, sensors, None, 1)


@pytest.fixture(scope="module")
def case(tmp_path_factory):
    from pde_agent.da_exam import convection_case
    from pde_agent.the_well import write_synthetic

    path = tmp_path_factory.mktemp("well") / "rayleigh_benard_Rayleigh_1e5_Prandtl_1.hdf5"
    write_synthetic(path, Ra=1e5, frames=97, nx=64, ny=33, out_ny=32, seed=3)
    return convection_case(str(path), 0, 18.0, 24.0, sensors=16)


def test_a_sensor_read_from_the_truth_and_the_loop_runs(case):
    from pde_agent.convection_da import assimilate_convection

    obs = case.with_sensor(case.obs, (1.3, 0.4), seed=0)
    frames = np.unique(case.obs.times).size
    assert len(obs) == len(case.obs) + frames and len(obs.sensors()) == len(case.obs.sensors()) + 1
    new = obs.values[len(case.obs):]
    assert np.all(np.isfinite(new)) and np.std(new) > 0
    result = assimilate_convection(case.problem, case.obs, "mf_enkf", SMALL, verify=True)
    v = result.info["verdict"]
    assert result.member_frames and result.members is not None
    if v["state"] != "verified":
        assert v["recommend"] is not None and v["recommend_strategy"] == cs.ADVISED
        assert PLATE_MARGIN <= v["recommend"][1] <= 1 - PLATE_MARGIN
        again = assimilate_convection(case.problem, case.with_sensor(case.obs, v["recommend"]), "mf_enkf", SMALL)
        assert again.b.shape == result.b.shape
