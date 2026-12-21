"""
Potentials (energy/force consistency) and the reduced ABOBA integrators,
including the r-history shift chain and the conditioning-vector layout that the
learned samplers consume.
"""
import numpy as np
import pytest

import deepRD
from deepRD.diffusionIntegrators import (
    langevin,
    langevinABOBA,
    langevinNoiseSampler,
    langevinNoiseSamplerDimerGlobal,
)
from deepRD.potentials import bistable, harmonic, pairBistable, pairBistableBias

from conftest import BOXSIZE, DT, GAMMA, KBT, MASS, RAD, SCALE, X0


def _dimer(dx=X0, mass=MASS, v1=(0, 0, 0), v2=(0, 0, 0)):
    p1 = deepRD.particle([0.0, 0.0, 0.0], velocity=list(v1), mass=mass)
    p2 = deepRD.particle([dx, 0.0, 0.0], velocity=list(v2), mass=mass)
    return deepRD.particleList([p1, p2])


# ── potentials ────────────────────────────────────────────────────────────────

def test_pair_bistable_minima_and_barrier():
    pot = pairBistable(X0, RAD, SCALE)
    pot.boxsize = [BOXSIZE] * 3
    plist = _dimer()
    for dx, energy in [(X0, 0.0), (X0 + 2 * RAD, 0.0), (X0 + RAD, SCALE)]:
        plist[1].position = np.array([dx, 0.0, 0.0])
        assert pot.evaluate(plist[0], plist[1]) == pytest.approx(energy, abs=1e-12)


@pytest.mark.parametrize("cls", [pairBistable, pairBistableBias])
def test_pair_force_is_negative_gradient_and_newton3(cls):
    pot = cls(X0, RAD, SCALE)
    pot.boxsize = [BOXSIZE] * 3
    rng = np.random.default_rng(0)
    p1 = deepRD.particle(rng.normal(size=3) * 0.3, mass=1.0)
    p2 = deepRD.particle(p1.position + np.array([0.7, 0.4, -0.3]), mass=1.0)
    f1 = pot.calculateForce(p1, p2)
    h = 1e-6
    grad = np.zeros(3)
    for k in range(3):
        e = np.zeros(3)
        e[k] = h
        p1.position = p1.position + e
        up = pot.evaluate(p1, p2)
        p1.position = p1.position - 2 * e
        down = pot.evaluate(p1, p2)
        p1.position = p1.position + e
        grad[k] = (up - down) / (2 * h)
    np.testing.assert_allclose(f1, -grad, rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(pot.calculateForce(p2, p1), -f1, atol=1e-12)


def test_pair_force_uses_minimal_image():
    pot = pairBistable(X0, RAD, SCALE)
    pot.boxsize = [BOXSIZE] * 3
    near = pot.calculateForce(deepRD.particle([0.0, 0, 0]), deepRD.particle([0.8, 0, 0]))
    wrapped = pot.calculateForce(deepRD.particle([2.2, 0, 0]), deepRD.particle([-2.0, 0, 0]))
    np.testing.assert_allclose(wrapped, near, atol=1e-12)


def test_harmonic_force():
    k = np.array([1.0, 2.0, 3.0])
    p = deepRD.particle([0.4, -0.3, 0.2])
    np.testing.assert_allclose(harmonic(k).calculateForce(p), -2 * k * p.position)
    np.testing.assert_allclose(harmonic(2.0).calculateForce(p), -4.0 * p.position)


@pytest.mark.xfail(strict=True, raises=AttributeError,
                   reason="harmonic.evaluate uses the misspelt attribute self.konstant")
def test_harmonic_evaluate():
    harmonic(1.0).evaluate(deepRD.particle([0.4, -0.3, 0.2]))


def test_external_potentials_force_matches_gradient():
    for pot in (bistable(1.5, [1.0, 0.5, 0.25], scale=2.0),):
        p = deepRD.particle([0.4, -0.3, 0.2])
        f = pot.calculateForce(p)
        h = 1e-6
        grad = np.zeros(3)
        for k in range(3):
            e = np.zeros(3)
            e[k] = h
            p.position = p.position + e
            up = pot.evaluate(p)
            p.position = p.position - 2 * e
            down = pot.evaluate(p)
            p.position = p.position + e
            grad[k] = (up - down) / (2 * h)
        np.testing.assert_allclose(f, -grad, rtol=1e-5, atol=1e-7)


# ── plain Langevin ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("cls", [langevin, langevinABOBA])
def test_langevin_shapes_and_seeded_determinism(cls):
    def run():
        np.random.seed(3)
        integ = cls(DT, 1, 1.0, GAMMA, KBT, BOXSIZE, "periodic", 0)
        integ.setPairPotential(pairBistable(X0, RAD, SCALE))
        return integ.propagate(_dimer(mass=MASS))
    t1, x1, v1 = run()
    t2, x2, v2 = run()
    n = int(round(1.0 / DT))
    assert t1.shape == (n,) and x1.shape == (n, 2, 3) and v1.shape == (n, 2, 3)
    np.testing.assert_array_equal(x1, x2)
    np.testing.assert_array_equal(v1, v2)
    assert np.all(np.abs(x1) <= BOXSIZE / 2)


def test_aboba_free_particle_equipartition():
    # light particle, strong friction: velocity decorrelates within a few steps
    np.random.seed(0)
    mass = 1.0
    plist = deepRD.particleList([deepRD.particle([0.0, 0, 0], velocity=[0, 0, 0], mass=mass)])
    integ = langevinABOBA(0.1, 1, 400.0, 2.0, KBT, None, "none", 50)
    _, _, v = integ.propagate(plist)
    assert np.var(v) == pytest.approx(KBT / mass, rel=0.1)


# ── reduced (noise-sampler) integrators ──────────────────────────────────────

class RecordingSampler:
    """Returns step-indexed constants and records every conditioning vector."""

    def __init__(self, dim):
        self.dim = dim
        self.calls = []

    def sample(self, c):
        self.calls.append(np.array(c, dtype=float))
        k = len(self.calls)
        return np.full(self.dim, 1e-4 * k) + 1e-6 * np.arange(self.dim)


def test_single_particle_r_history_shift():
    sampler = RecordingSampler(3)
    plist = deepRD.particleList([deepRD.particle([0.1, 0, 0], velocity=[0, 0, 0], mass=MASS)])
    integ = langevinNoiseSampler(DT, 1, 6.5 * DT, GAMMA, sampler, KBT, BOXSIZE, "periodic", 0, "piririm")
    integ.propagate(plist, outputAux=True)
    assert len(sampler.calls) == integ.timesteps >= 4
    outs =[np.full(3, 1e-4 * k) + 1e-6 * np.arange(3) for k in range(1, len(sampler.calls) + 1)]
    # conditioning at call k is [v, r^{k-1}, r^{k-2}] of previously emitted samples
    for k, c in enumerate(sampler.calls):
        r_n = outs[k - 1] if k >= 1 else np.zeros(3)
        r_nm1 = outs[k - 2] if k >= 2 else np.zeros(3)
        np.testing.assert_allclose(c[3:6], r_n)
        np.testing.assert_allclose(c[6:9], r_nm1)
    p = plist[0]
    np.testing.assert_allclose(p.aux1, outs[-1])
    np.testing.assert_allclose(p.aux2, outs[-2])
    np.testing.assert_allclose(p.aux4, outs[-3])
    np.testing.assert_allclose(p.aux5, outs[-4])


def test_noise_sampler_with_exact_ou_noise_reproduces_equipartition():
    """With r = the exact ABOBA OU noise, the reduced integrator IS Langevin."""
    mass, gamma, dt = 1.0, 2.0, 0.1
    xi = np.sqrt(KBT * mass * (1 - np.exp(-2 * gamma * dt / mass))) / mass

    class OUSampler:
        def sample(self, c):
            return xi * np.random.normal(size=3)

    np.random.seed(1)
    plist = deepRD.particleList([deepRD.particle([0.0, 0, 0], velocity=[0, 0, 0], mass=mass)])
    integ = langevinNoiseSampler(dt, 1, 400.0, gamma, OUSampler(), KBT, None, "none", 50, "pi")
    _, _, v = integ.propagate(plist)
    assert np.var(v) == pytest.approx(KBT / mass, rel=0.1)


@pytest.mark.parametrize("cond, layout", [
    # slice -> meaning, for the vectors the learned samplers unpack
    ("E3_base", dict(q=(0, 6), v=(6, 12), vprev=(12, 18), r=(18, 24), rprev=(24, 30), size=30)),
    ("local_dqipipimririm", dict(q=(0, 6), dx=6, v=(7, 13), vprev=(13, 19), r=(19, 25), rprev=(25, 31), size=31)),
])
def test_dimer_global_conditioning_layout_and_history(cond, layout):
    sampler = RecordingSampler(6)
    plist = _dimer(dx=0.9, v1=(0.01, 0.02, 0.0), v2=(-0.01, 0.0, 0.03))
    integ = langevinNoiseSamplerDimerGlobal(DT, 1, 5.5 * DT, GAMMA, sampler, KBT, BOXSIZE, "periodic", 0, cond)
    integ.setPairPotential(pairBistable(X0, RAD, SCALE))
    t, X, V, R = integ.propagate(plist, outputAux=True)
    calls = sampler.calls
    n = integ.timesteps
    assert len(calls) == n == 5 and all(c.shape == (layout["size"],) for c in calls)
    outs = [np.full(6, 1e-4 * k) + 1e-6 * np.arange(6) for k in range(1, n + 1)]

    def sl(c, key):
        a, b = layout[key]
        return c[a:b]

    for k, c in enumerate(calls):
        np.testing.assert_allclose(sl(c, "r"), outs[k - 1] if k >= 1 else np.zeros(6))
        np.testing.assert_allclose(sl(c, "rprev"), outs[k - 2] if k >= 2 else np.zeros(6))
        q = sl(c, "q")
        if "dx" in layout:
            rel = q[3:6] - q[0:3]
            rel -= BOXSIZE * np.round(rel / BOXSIZE)
            assert c[layout["dx"]] == pytest.approx(np.linalg.norm(rel))
        if k >= 1:
            # v^{n-1} slot equals the v^n slot of the previous call's pre-kick velocity
            np.testing.assert_allclose(sl(c, "vprev"), sl(calls[k - 1], "v"))
    # the saved r is the sampled r (bead 1 = first 3, bead 2 = last 3)
    # deeper history slots used by the 3- and 4-lag conditionings
    for b, sl6 in ((0, slice(0, 3)), (1, slice(3, 6))):
        np.testing.assert_allclose(plist[b].aux1, outs[-1][sl6])
        np.testing.assert_allclose(plist[b].aux2, outs[-2][sl6])
        np.testing.assert_allclose(plist[b].aux4, outs[-3][sl6])
        np.testing.assert_allclose(plist[b].aux5, outs[-4][sl6])
    np.testing.assert_allclose(R[-1][0], outs[-1][:3])
    np.testing.assert_allclose(R[-1][1], outs[-1][3:])
    assert X.shape == V.shape == R.shape == (5, 2, 3)
