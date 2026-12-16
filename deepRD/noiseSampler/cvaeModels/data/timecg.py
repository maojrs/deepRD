"""
Temporal coarse-graining of the dimer auxiliary variable r.

r is the interaction-noise velocity increment that the ABOBA integrator adds. For a
jump n -> n+k with dt_eff = k*dt the coarse r is

    r_cg = v_{n+k} - v_det(q_n, v_n; dt_eff),

with v_det the noise-free ABOBA velocity update (force at the half-step position),
i.e. ``langevinNoiseSamplerDimer.integrateOne`` with the noise term dropped. At k = 1
this returns the recorded r to float32 round-off (unit test). The bistable analogue is
``deepRD.noiseSampler.cvaeModels.cvae.datasets.compute_r_cg_from_fine``.

Differences from the bistable version: the force is the pairBistable PAIR force, equal
and opposite on the two particles; and dimer files interleave the two particles along
the time axis (``q[:, 0::2]`` = particle 1), so everything is split, coarsened and
re-interleaved.

Promoted from ``tests/dimer_timecg/timecg_data.py`` and
``tests/dimer_dt0005/make_cg_k10.py`` (2026-12-08). ``coarse_rows`` reproduces the
stored ``bench_k10_train`` files exactly.
"""
import multiprocessing as mp
from pathlib import Path

import h5py
import numpy as np
import torch

import deepRD.tools.analysisTools as analysisTools

# pairBistable(x0, rad, scale) for the dimer benchmark. Provenance: the
# labeling-diagnostics campaign established the benchmark used the UNBIASED
# pairBistable; the numbers match tests/DAG/dag_utils.py::PAIR and every
# scripts/stochasticClosureCVAE/dimer/benchmark*Gen.py.
X0, RAD, SCALE = 0.5, 0.5, 2.0


def split_particles(x):
    """[n, 2T, 3] interleaved -> ([n, T, 3], [n, T, 3])."""
    return x[:, 0::2, :], x[:, 1::2, :]


def interleave_particles(x1, x2):
    """Inverse of `split_particles`."""
    n, T, d = x1.shape
    out = torch.empty((n, 2 * T, d), dtype=x1.dtype, device=x1.device)
    out[:, 0::2, :] = x1
    out[:, 1::2, :] = x2
    return out


def minimal_image(rel, boxsize):
    """Nearest-image displacement, matching potentials.py::relativePosition.

    That routine shifts by exactly one box length when a component exceeds half
    the box, which for |rel| < 1.5 * boxsize is the same as round(). Positions
    are never wrapped here because the pair force depends only on `rel`, which
    is invariant under wrapping either particle.
    """
    return rel - boxsize * torch.round(rel / boxsize)


def pair_force(q1, q2, x0=X0, rad=RAD, scale=SCALE, boxsize=5.0):
    """Force on particle 1 from `pairBistable`; particle 2 gets the negative.

    Mirrors `pairBistable.calculateForce(p1, p2)`, whose `relPos` is
    `relativePosition(p2.position, p1.position)` = minimal-image (q1 - q2).
    """
    rel = minimal_image(q1 - q2, boxsize)
    x = torch.linalg.norm(rel, dim=-1, keepdim=True)
    arg = (x - (x0 + rad)) / rad
    dVdr = 4.0 * (1.0 - arg ** 2) * arg / rad
    return scale * dVdr * rel / x


def aboba_deterministic_step_dimer(q1, q2, v1, v2, dt_eff, Gamma, mass,
                                   boxsize=5.0, x0=X0, rad=RAD, scale=SCALE):
    """Noise-free ABOBA velocity update for both dimer particles.

    Returns (v_det1, v_det2). Structure copied from
    `langevinNoiseSamplerDimer.integrateOne`: A(dt/2) -> force at the half-step
    position -> BOB(dt) -> A(dt/2). Only the velocity half matters for r.
    """
    q1_half = q1 + v1 * (dt_eff / 2.0)
    q2_half = q2 + v2 * (dt_eff / 2.0)

    F1 = pair_force(q1_half, q2_half, x0, rad, scale, boxsize)
    F2 = -F1

    expterm = float(np.exp(-Gamma * dt_eff / mass))
    v_det1 = v1 * expterm + (1.0 + expterm) * F1 * (dt_eff / (2.0 * mass))
    v_det2 = v2 * expterm + (1.0 + expterm) * F2 * (dt_eff / (2.0 * mass))
    return v_det1, v_det2


def compute_r_cg_from_fine_dimer(q, v, k, parameters, boxsize=5.0,
                                 x0=X0, rad=RAD, scale=SCALE):
    """Dimer analogue of `datasets.compute_r_cg_from_fine`.

    q, v : [n_traj, 2T, 3] interleaved fine trajectories (r is NOT needed —
           the coarse r is reconstructed, not subsampled).
    k    : coarse-graining stride, dt_eff = k * dt.

    Returns (q_eff, v_eff, r_eff), each [n_traj, 2*T_cg, 3] interleaved on the
    coarse grid, ready for `construct_rc_dimer_local_frame`.

    Indexing follows the bistable version exactly: r_end[n] is the noise of the
    jump n -> n+k and is stored end-aligned, so the coarse grid takes end
    indices k, 2k, 3k, ... for (q, v) and start indices 0, k, 2k, ... for r.
    """
    assert q.shape == v.shape and q.ndim == 3 and q.shape[-1] == 3
    assert k >= 1
    if q.shape[1] % 2:
        raise ValueError("dimer trajectories must have an even time axis (p1/p2 interleaved)")

    dt = float(parameters["dt"])
    Gamma = float(parameters["Gamma"])
    mass = float(parameters["mass"])
    dt_eff = k * dt

    q1, q2 = split_particles(q)
    v1, v2 = split_particles(v)
    T = q1.shape[1]
    T_cg = T - k
    if T_cg <= 0:
        raise ValueError(f"not enough timesteps T={T} for k={k}")

    v_det1, v_det2 = aboba_deterministic_step_dimer(
        q1[:, :T_cg, :], q2[:, :T_cg, :], v1[:, :T_cg, :], v2[:, :T_cg, :],
        dt_eff, Gamma, mass, boxsize, x0, rad, scale,
    )
    r_end1 = v1[:, k:, :] - v_det1
    r_end2 = v2[:, k:, :] - v_det2

    q_eff = interleave_particles(q1[:, k::k, :], q2[:, k::k, :])
    v_eff = interleave_particles(v1[:, k::k, :], v2[:, k::k, :])
    r_eff = interleave_particles(r_end1[:, 0::k, :], r_end2[:, 0::k, :])
    assert q_eff.shape == v_eff.shape == r_eff.shape
    return q_eff, v_eff, r_eff


# ------------------------------------------------------------------ benchmark files

def coarse_rows(raw, k, params):
    """One benchmark file's ``msmrd_data`` rows [2T, 11] -> coarse rows on the k*dt grid.

    Layout is kept: [t, q(3), v(3), state, r(3)], particles interleaved, with r replaced
    by the coarse r, so a coarse file reads like an ordinary benchmark file.
    """
    x = torch.from_numpy(raw)[None]
    q_cg, v_cg, r_cg = compute_r_cg_from_fine_dimer(x[..., 1:4], x[..., 4:7], k, params)
    t1, t2 = split_particles(x[..., [0, 7]])
    ts = interleave_particles(t1[:, k::k], t2[:, k::k])[:, : q_cg.shape[1]]
    return torch.cat([ts[..., :1], q_cg, v_cg, ts[..., 1:2], r_cg], dim=-1)[0].numpy().astype(raw.dtype)


def _convert(args):
    i, src, out, k, params = args
    dst = out / f"simMoriZwanzig_{i:04d}.h5"
    if dst.exists():
        return i
    with h5py.File(src / f"simMoriZwanzig_{i:04d}.h5", "r") as f:
        raw = f["msmrd_data"][:]
    row = coarse_rows(raw, k, params)
    tmp = dst.with_suffix(".tmp")
    with h5py.File(tmp, "w") as f:
        f.create_dataset("msmrd_data", data=row)
    tmp.rename(dst)
    return i


def coarse_grain_dir(src, out, k, workers=10, fine_dt=None, record_stride=None):
    """Coarse-grain every file of a benchmark directory by k (resumable).

    If the source files are already decimated (parameters ``stride`` > 1), pass k = 1:
    the coarse step is then integrated on the source grid dt * stride, which equals k*dt
    on the fine data because coarse r needs only (q, v) at the coarse points.
    ``record_stride`` is written to the output parameters as ``coarseGrainStride``.
    """
    src, out = Path(src), Path(out)
    p = analysisTools.readParameters(str(src / "parameters"))
    if k == 1:
        p = dict(p, dt=float(p["dt"]) * int(p.get("stride", 1)), stride=1)
    n = int(p["numFiles"])
    out.mkdir(parents=True, exist_ok=True)
    with mp.Pool(workers) as pool:
        for j, _ in enumerate(pool.imap_unordered(_convert, [(i, src, out, k, p) for i in range(n)],
                                                  chunksize=8)):
            if (j + 1) % 250 == 0:
                print(f"  {out.name}: {j + 1}/{n}", flush=True)
    with h5py.File(out / "simMoriZwanzig_0000.h5", "r") as f:
        T_cg = f["msmrd_data"].shape[0] // 2
    newp = dict(p)
    newp.update(dt=float(p["dt"]) * k, stride=1, timesteps=T_cg - 1, coarseGrainedFrom=str(src),
                coarseGrainStride=record_stride if record_stride is not None else k,
                fineDt=fine_dt if fine_dt is not None else float(p["dt"]))
    analysisTools.writeParameters(str(out / "parameters"), newp)
    print(f"{out.name}: wrote {n} files  dt={newp['dt']}  frames={T_cg}", flush=True)
    return newp


def check_decimation_equivalence(fine_file, params_fine, k, rows=20002):
    """Coarse-graining by k on fine data == k = 1 on the every-k-th-step data. Returns max |dr|."""
    with h5py.File(fine_file, "r") as f:
        raw = f["msmrd_data"][:rows]
    a = coarse_rows(raw, k, params_fine)
    dec = raw.reshape(-1, 2, raw.shape[-1])[::k].reshape(-1, raw.shape[-1])
    b = coarse_rows(dec, 1, dict(params_fine, dt=float(params_fine["dt"]) * k))
    n = min(len(a), len(b))
    err = float(np.abs(a[:n, 8:11] - b[:n, 8:11]).max())
    assert np.allclose(a[:n, 1:7], b[:n, 1:7]) and err < 1e-6, err
    return err
