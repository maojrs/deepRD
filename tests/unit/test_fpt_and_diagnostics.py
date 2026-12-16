"""
Core-set entry-to-arrival FPT estimator (the project's one evaluation FPT) and
light rollout-diagnostic helpers, on synthetic known-answer trajectories.
"""
import numpy as np
import pytest

import deepRD.noiseSampler.cvaeModels.diagnostics.rollout_diags as rd

from conftest import REPO_ROOT

LO = rd.FPT_X0 + rd.FPT_MARGIN                     # closed core: dx < 0.8
HI = rd.FPT_X0 + 2 * rd.FPT_RAD - rd.FPT_MARGIN    # open core:   dx > 1.2
C, M, O = 0.5, 1.0, 1.5                            # closed / barrier / open


def test_convention_constants():
    assert (rd.FPT_X0, rd.FPT_RAD, rd.FPT_MARGIN) == (0.5, 0.5, 0.3)
    assert (LO, HI) == pytest.approx((0.8, 1.2))


def test_known_answer_both_directions():
    #          t: 0  1  2  3  4  5  6  7  8  9 10 11
    dx = np.array([[C, C, M, M, O, O, M, C, C, M, O, O]])
    dt = 0.25
    # CO: commit to closed at t=0 -> first open at t=4; recommit t=7 -> open t=10
    np.testing.assert_allclose(rd.entry_to_arrival_fpt(dx, LO, HI, "CO", dt), [4 * dt, 3 * dt])
    # OC: commit to open at t=4 -> first closed at t=7; t=10 never returns (censored)
    np.testing.assert_allclose(rd.entry_to_arrival_fpt(dx, LO, HI, "OC", dt), [3 * dt])


def test_flicker_inside_transition_region_does_not_restart_clock():
    # closed, excursion into the barrier and back into closed, then open
    dx = np.array([[C, M, C, M, M, O]])
    # the re-entry at t=2 follows residence in closed (not open) -> not a new commitment
    np.testing.assert_allclose(rd.entry_to_arrival_fpt(dx, LO, HI, "CO", 1.0), [5.0])


def test_labels_are_not_swapped():
    # A trajectory that is slow to open and fast to close must report CO > OC.
    dx = np.array([[C] + [M] * 20 + [O, M, C]])
    co = rd.entry_to_arrival_fpt(dx, LO, HI, "CO", 1.0)
    oc = rd.entry_to_arrival_fpt(dx, LO, HI, "OC", 1.0)
    np.testing.assert_allclose(co, [21.0])
    np.testing.assert_allclose(oc, [2.0])


def test_multiple_trajectories_and_no_transitions():
    dx = np.array([[C, M, O, O], [O, O, O, O], [C, C, C, C]])
    np.testing.assert_allclose(rd.entry_to_arrival_fpt(dx, LO, HI, "CO", 1.0), [2.0])
    assert rd.entry_to_arrival_fpt(dx[1:], LO, HI, "CO", 1.0).size == 0


def test_matches_reference_implementation_when_present():
    ref_path = REPO_ROOT / "tests" / "benchmarkFPTs" / "compute_true_fpt.py"
    if not ref_path.exists():
        pytest.skip("campaign reference implementation not present (gitignored)")
    import importlib.util
    spec = importlib.util.spec_from_file_location("compute_true_fpt", ref_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rng = np.random.default_rng(0)
    # a telegraph-like random walk visiting both cores
    dx = 1.0 + 0.6 * np.sin(np.cumsum(rng.normal(0, 0.3, size=(8, 3000)), axis=1))
    for d in ("CO", "OC"):
        np.testing.assert_array_equal(mod.entry_to_arrival_fpt(dx, LO, HI, d, 0.05),
                                      rd.entry_to_arrival_fpt(dx, LO, HI, d, 0.05))


def test_acf_of_ar1_process():
    rng = np.random.default_rng(1)
    phi, n = 0.8, 20000
    x = np.zeros((4, n))
    for t in range(1, n):
        x[:, t] = phi * x[:, t - 1] + rng.normal(size=4)
    np.random.seed(0)
    acf = rd.acf_tensor(x, 5, mTrajs=4)
    np.testing.assert_allclose(acf, phi ** np.arange(5), atol=0.03)


def test_summary_and_wasserstein_stats_on_identical_data():
    rng = np.random.default_rng(2)
    q, v, r = (rng.normal(size=(2, 50, 6)) for _ in range(3))
    dx, dvx = rng.normal(size=(2, 2, 50))
    stats = rd.compute_summary_stats(q, v, r, dx, dvx, q, v, r, dx, dvx, label="m")
    for key, val in stats.items():
        if key.startswith("bench_"):
            assert stats["m_" + key[len("bench_"):]] == pytest.approx(val)
    w = rd.compute_wasserstein(q, v, r, dx, dvx, q, v, r, dx, dvx)
    assert set(w) >= {"q0", "v5", "r3", "dx", "dvx"}
    assert all(val == pytest.approx(0.0) for val in w.values())


def test_reflected_kde_integrates_to_one_on_half_line():
    rng = np.random.default_rng(3)
    data = rng.exponential(10.0, size=4000)
    grid = np.linspace(0, 150, 3001)
    dens = rd.reflected_kde(data, grid)
    assert np.all(dens >= 0)
    assert np.trapezoid(dens, grid) == pytest.approx(1.0, abs=0.02)
