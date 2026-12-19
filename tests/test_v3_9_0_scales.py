"""v3.9.0: per-scale verdicts for convection (large-scale circulation, Nu, kinetic energy) and the high-Ra ablation."""

import math

import numpy as np
import pytest

from pde_agent import convection_scales as cs
from pde_agent.identifiability import CANDIDATE, UNVERIFIED, VERIFIED


def test_low_pass_keeps_only_the_large_horizontal_modes():
    nx, ny = 64, 9
    x = np.arange(nx) * 4.0 / nx
    X = np.repeat(x[:, None], ny, axis=1)
    big = np.sin(2 * math.pi * 2 * X / 4.0)  # mode 2: kept
    small = np.sin(2 * math.pi * 6 * X / 4.0)  # mode 6: removed
    out = cs.low_pass((big + small)[None])
    assert np.allclose(out[0], big, atol=1e-12)


def test_volume_mean_uses_the_clustered_nodes():
    y = np.array([0.0, 0.1, 0.5, 0.9, 1.0])
    f = np.repeat(y[None, :], 8, axis=0)  # f = y: mean 0.5 whatever the spacing
    assert cs.volume_mean(f, y) == pytest.approx(0.5)


def test_conduction_has_nusselt_one_and_no_energy():
    y = np.linspace(0.0, 1.0, 17)
    b = np.repeat((1.0 - y)[None, :], 32, axis=0)[None]
    zero = np.zeros_like(b)
    assert cs.nusselt(b, zero, y, 1e-3, 1.0, 0.0)[0] == pytest.approx(1.0)
    assert cs.kinetic_energy(zero, zero, y)[0] == 0.0
    # an upward flux of buoyancy adds <v b> H / (kappa dB)
    assert cs.nusselt(b, np.full_like(b, 0.01), y, 1e-3, 1.0, 0.0)[0] == pytest.approx(1.0 + 0.01 * 0.5 / 1e-3)


def _fields(rng, frames=3, nx=32, ny=9, scale=1.0):
    y = np.linspace(0, 1, ny)
    b = np.repeat((1 - y)[None, None, :], nx, axis=1).repeat(frames, axis=0) + 0.05 * rng.standard_normal((frames, nx, ny))
    u = scale * rng.standard_normal((frames, nx, ny))
    v = scale * rng.standard_normal((frames, nx, ny))
    return {"b": b, "u": u, "v": v}, y


def test_evidence_takes_the_larger_of_calibrated_spread_and_refits():
    rng = np.random.default_rng(0)
    main, y = _fields(rng)
    flow = {"kappa": 1e-3, "bottom": 1.0, "top": 0.0}
    members = []
    for f in range(3):  # 6 members near the mean
        b = np.stack([main["b"][f] + 0.01 * rng.standard_normal(main["b"][f].shape) for _ in range(6)])
        u = np.stack([main["u"][f] + 0.01 * rng.standard_normal(main["u"][f].shape) for _ in range(6)])
        v = np.stack([main["v"][f] + 0.01 * rng.standard_normal(main["v"][f].shape) for _ in range(6)])
        members.append((b, u, v))
    far = [{k: main[k] * (1.3 if k != "b" else 1.0) for k in main}]
    e = cs.evidence(main, members, far, y, flow, calibration=2.0)
    for k in cs.SCALES:
        assert e[k]["predicted"] == pytest.approx(max(e[k]["spread_rel"] * 2.0, e[k]["refit_rel"]))
    assert e["lsc"]["refit_rel"] == pytest.approx(0.3, rel=1e-6)  # the refit's velocity is 1.3x the mean's
    assert e["ke"]["refit_rel"] == pytest.approx(1.3 ** 2 - 1, rel=1e-3)
    assert e["nu"]["estimate"] is not None and e["ke"]["estimate"] > 0 and e["lsc"]["estimate"] is None
    none = cs.evidence(main, [], [], y, flow, None)
    assert all(none[k]["predicted"] is None for k in cs.SCALES)


def _info(pred, **kw):
    info = {"consistency_judged": 1.5, "held_out_b": 0.1, "coverage": 0.2, "coverage_needed": 0.3,
            "Ra": 1e6, "Ra_lf": 1e6, "scales": {k: {"predicted": pred, "estimate": 1.0} for k in cs.SCALES}}
    info.update(kw)
    return info


def test_scale_verdicts_follow_the_velocity_rules_with_their_own_tolerance():
    v = cs.scale_verdicts(_info(0.05))
    assert v["nu"]["state"] == VERIFIED and v["lsc"]["state"] == VERIFIED
    assert v["ke"]["state"] == CANDIDATE and cs.NO_VERIFIED["ke"] in v["ke"]["reasons"]  # never VERIFIED
    v = cs.scale_verdicts(_info(0.12))  # above Nu's tol/2 = 0.1, within its tol 0.2; within the circulation's 0.25
    assert v["nu"]["state"] == CANDIDATE and v["lsc"]["state"] == VERIFIED
    assert cs.scale_verdicts(_info(0.05, coverage=0.5))["nu"]["state"] == CANDIDATE  # holes
    assert cs.scale_verdicts(_info(0.05, consistency_judged=4.0))["nu"]["state"] == UNVERIFIED
    assert cs.scale_verdicts(_info(0.05, held_out_b=0.6))["lsc"]["state"] == CANDIDATE
    assert cs.scale_verdicts(_info(0.25))["nu"]["state"] == UNVERIFIED
    assert cs.scale_verdicts(_info(None))["ke"]["state"] == UNVERIFIED


def test_bias_rule_refuses_a_quantity_while_the_lf_model_is_biased():
    capped = _info(0.05, Ra=1e7, Ra_lf=3e6)
    smag = _info(0.05, Ra=1e8, Ra_lf=1e8, closure="smagorinsky")
    assert cs.model_biased(capped) and cs.model_biased(smag) and not cs.model_biased(_info(0.05))
    assert cs.BIAS_RULE  # the calibration found some
    assert set(cs.BIAS_RULE) == set(cs.SCALES)
    for k in cs.BIAS_RULE:
        assert cs.scale_verdicts(capped)[k]["state"] == UNVERIFIED
        assert cs.scale_verdicts(smag)[k]["state"] == UNVERIFIED
        assert cs.BIAS_RULE[k] in cs.scale_verdicts(capped)[k]["reasons"]
        assert cs.scale_verdicts(_info(0.05))[k]["state"] in (VERIFIED, CANDIDATE)


h5py = pytest.importorskip("h5py")


@pytest.fixture(scope="module")
def small_file(tmp_path_factory):
    from pde_agent.the_well import write_synthetic

    path = tmp_path_factory.mktemp("well") / "rayleigh_benard_Rayleigh_1e5_Prandtl_1.hdf5"
    write_synthetic(path, Ra=1e5, frames=97, nx=64, ny=33, out_ny=32, seed=3)
    return str(path)


def test_convection_verdict_carries_the_per_scale_verdicts(small_file):
    from pde_agent.convection_da import assimilate_convection
    from pde_agent.da_exam import convection_case

    case = convection_case(small_file, 0, 18.0, 24.0, sensors=48)
    r = assimilate_convection(case.problem, case.obs, "mf_enkf", {"members": 12, "folds": 2, "nx": 32, "ny": 17},
                              verify=True)
    v = r.info["verdict"]
    assert set(v["scales"]) == set(cs.SCALES)
    for k, q in v["scales"].items():
        assert q["state"] in (VERIFIED, CANDIDATE, UNVERIFIED) and q["tol"] == cs.TOLS[k]
        assert q["predicted"] is not None and q["predicted"] >= 0
    s = case.score(r)["scales"]
    assert s["nu_true"] > 1.0 and s["ke_true"] > 0  # Ra 1e5 convects
    assert {"lsc", "nu", "ke"} <= set(s)
    assert s["nu_estimate"] == pytest.approx(v["scales"]["nu"]["estimate"])  # scored on the reported estimate
    assert "_refits" not in r.info


def test_scale_row_and_summary(small_file):
    from pde_agent.da_eval import scale_ablation_specs, scale_random_specs, scale_row, scale_summary

    specs = scale_ablation_specs()
    assert {s["closure"] for s in specs if s["Ra"] == 1e8} == {"cap", "smagorinsky"}
    assert {s["closure"] for s in specs if s["Ra"] == 1e6} == {"cap"}  # 64 x 33 runs Ra 1e6 as it is
    assert len(specs) == 36 and len(scale_random_specs()) == 40
    assert sum(1 for s in scale_random_specs() if s["Ra"] == 1e8) == 8
    spec = {"set": "random", "split": "tune", "index": 0, "Ra": 1e5, "kind": "uniform", "sensors": 48,
            "lf_n": 32, "closure": "cap", "start": 18.0, "end": 24.0, "noise": 0.01, "seed": 1}
    row = scale_row(spec, path=small_file)
    assert row["failed"] is None and row["velocity"]["error"] >= 0
    for k in ("velocity",) + cs.SCALES:
        assert row[k]["state"] in (VERIFIED, CANDIDATE, UNVERIFIED)
    summary = scale_summary([row])
    assert summary["all"]["nu"]["cases"] == 1 and summary["tune"]["ke"]["cases"] == 1
    assert summary["true_ra"]["lsc"]["cases"] == 1 and summary["biased"]["lsc"]["cases"] == 0


def test_cli_prints_the_per_scale_verdicts(small_file, tmp_path, capsys, monkeypatch):
    from pde_agent import convection_da
    from pde_agent.cli import main

    for k, val in {"members": 12, "folds": 2, "nx": 32, "ny": 17}.items():  # a small filter: the test is the output
        monkeypatch.setitem(convection_da.DEFAULTS, k, val)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PDE_AGENT_HOME", str(tmp_path / "home"))
    code = main(["assimilate", "--demo", "rb", "--equation", "rayleigh_benard", "--data", small_file,
                 "--sensors", "48", "--start", "18", "--end", "24"])
    out = capsys.readouterr().out
    assert code == 0, out
    assert "分尺度判定" in out and "大尺度环流" in out and "Nu（传热）" in out and "真值误差" in out
