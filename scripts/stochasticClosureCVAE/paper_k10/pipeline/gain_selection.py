"""
Fix-A gain of the EQ model, selected on the velocity marginal in two stages.

Rule (paper): the smallest scalar gain whose rollout bond-velocity std ``sigma(dvx)``
lies within ``tol`` (1 %) of the benchmark, else the closest gain. First-passage times
are never consulted.

* stage 1 (coarse): gains 0-0.8, 20 cold-start simulations x 300 ns, 60 benchmark
  files as reference -> g1;
* stage 2 (fine): [g1, g1 + 0.2] in steps of 0.05, 33 simulations x 1000 ns,
  200 benchmark files -> the selected gain.

Stage 2 only looks upward from g1 (e3_s302: stage 1 gave 0.60, stage 2 gave 0.75).
Each simulation runs the reduced dimer integrator with the FD-corrected E3 sampler,
cold start plus equilibration as in the production rollouts, seeded by its index.
``select_gain.py`` calls ``two_stage``.
"""
import multiprocessing as mp
from functools import partial
from pathlib import Path

import numpy as np
import torch

import deepRD
import deepRD.tools.analysisTools as analysisTools
import deepRD.tools.trajectoryTools as trajectoryTools
from deepRD.diffusionIntegrators import langevinNoiseSamplerDimerGlobal
from deepRD.noiseSampler.cvaeModels.e3cvae.diagnostics import load_trained_model
from deepRD.noiseSampler.cvaeModels.e3cvae.fd_sampler import E3DimerRolloutSamplerFD
from deepRD.potentials import pairBistable

COARSE = {"gain_list": [0.0, 0.2, 0.3, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8], "num_sims": 20, "tfinal": 300.0,
          "equil": 2500, "n_ref": 60}
FINE = {"width": 0.2, "step": 0.05, "num_sims": 33, "tfinal": 1000.0, "equil": 2500, "n_ref": 200}


def minimal_image(rel, boxsize):
    return rel - boxsize * np.round(rel / boxsize)


def run_one(simnumber, run_dir, params, gain, gains_path, Tr, Tz, tfinal, equil, boxsize):
    torch.set_num_threads(1)
    np.random.seed(simnumber)
    torch.manual_seed(simnumber)
    device = torch.device("cpu")
    _, normalizer, model, _ = load_trained_model(Path(run_dir), device)
    sampler = E3DimerRolloutSamplerFD(model, normalizer, boxsize, device,
                                      Tr=Tr, Tz=Tz, gains_path=gains_path, gain=gain)

    diameter = 0.5
    x0 = 1.0 * diameter
    p1 = deepRD.particle([0.0, 0.0, 0.0], velocity=[0.0, 0.0, 0.0], mass=params["mass"])
    p2 = deepRD.particle([x0, 0.0, 0.0], velocity=[0.0, 0.0, 0.0], mass=params["mass"])
    plist = deepRD.particleList([p1, p2])
    integ = langevinNoiseSamplerDimerGlobal(
        params["dt"], 1, tfinal, params["Gamma"], sampler, params["KbT"],
        boxsize, params["boundaryType"], equil, "E3_base")
    integ.setPairPotential(pairBistable(x0, 1.0 * diameter, 2))

    _, X, V, R = integ.propagate(plist, outputAux=True)
    X = np.asarray(X); V = np.asarray(V); R = np.asarray(R)
    rel = minimal_image(X[:, 1, :] - X[:, 0, :], boxsize)
    dx = np.linalg.norm(rel, axis=-1)
    e = rel / np.clip(dx[:, None], 1e-12, None)
    dvx = np.sum((V[:, 1, :] - V[:, 0, :]) * e, axis=-1)
    return {"v": V.reshape(-1, 3), "dx": dx, "dvx": dvx, "r": R.reshape(-1, 3)}


def benchmark_reference(dataset_dir, n_ref, n_total, boxsize):
    base = str(Path(dataset_dir) / "simMoriZwanzig_")
    V, DX, DVX, RC = [], [], [], []
    got = 0
    for fnum in range(n_total):
        if got >= n_ref:
            break
        try:
            traj = trajectoryTools.loadTrajectory(base, fnum)
        except Exception:
            continue
        q = np.stack([traj[0::2, 1:4], traj[1::2, 1:4]], axis=1)
        v = np.stack([traj[0::2, 4:7], traj[1::2, 4:7]], axis=1)
        r = np.stack([traj[0::2, 8:11], traj[1::2, 8:11]], axis=1)
        rel = minimal_image(q[:, 1, :] - q[:, 0, :], boxsize)
        dxb = np.linalg.norm(rel, axis=-1)
        e = rel / np.clip(dxb[:, None], 1e-12, None)
        V.append(v.reshape(-1, 3)); DX.append(dxb)
        DVX.append(np.sum((v[:, 1, :] - v[:, 0, :]) * e, axis=-1))
        RC.append(r.reshape(-1, 3)); got += 1
    return (np.concatenate(V), np.concatenate(DX), np.concatenate(DVX), np.concatenate(RC))


def sweep(run_dir, gains_path, gain_list, benchmark_dir, num_sims=20, tfinal=300.0,
          equil=2500, Tr=1.0, Tz=1.0, workers=6, n_ref=60):
    """Run the sweep; return (ref, {gain: (v_ratio, dvx_ratio, r_ratio, dxmean)})."""
    params = analysisTools.readParameters(str(Path(benchmark_dir) / "parameters"))
    boxsize = float(params["boxsize"])
    Vb, DXb, DVXb, RCb = benchmark_reference(benchmark_dir, n_ref, int(params["numFiles"]), boxsize)
    ref = {"vstd": float(Vb.std()), "dvxstd": float(DVXb.std()), "rstd": float(RCb.std()),
           "dxmean": float(DXb.mean()), "dxstd": float(DXb.std())}
    print(f"steps/sim ~ {int(tfinal/params['dt'])}  equil={equil}  num_sims={num_sims}  Tr={Tr}")
    print(f"{'BENCHMARK':>10} | v_std={ref['vstd']:.5f} (1.000x) | dvx_std={ref['dvxstd']:.5f} "
          f"(1.000x) | dx={ref['dxmean']:.4f} | r_std={ref['rstd']:.5f} (1.000x)")

    out = {}
    for gain in gain_list:
        worker = partial(run_one, run_dir=run_dir, params=params, gain=gain,
                         gains_path=gains_path, Tr=Tr, Tz=Tz, tfinal=tfinal,
                         equil=equil, boxsize=boxsize)
        if workers <= 1:
            outs = [worker(i) for i in range(num_sims)]
        else:
            with mp.Pool(workers) as pool:
                outs = pool.map(worker, list(range(num_sims)))
        V = np.concatenate([o["v"] for o in outs])
        DX = np.concatenate([o["dx"] for o in outs])
        DVX = np.concatenate([o["dvx"] for o in outs])
        RC = np.concatenate([o["r"] for o in outs])
        rec = {"v": float(V.std()) / ref["vstd"], "dvx": float(DVX.std()) / ref["dvxstd"],
               "r": float(RC.std()) / ref["rstd"], "dxmean": float(DX.mean())}
        out[gain] = rec
        print(f"{'gain='+format(gain, '.2f'):>10} | v_std={V.std():.5f} ({rec['v']:.3f}x) "
              f"| dvx_std={DVX.std():.5f} ({rec['dvx']:.3f}x) | dx={DX.mean():.4f} "
              f"| r_std={RC.std():.5f} ({rec['r']:.3f}x)")
    return ref, out


def select_gain(results, tol=0.01):
    """Smallest gain with |dvx_std/bench - 1| <= tol; else closest to 1.0."""
    ok = sorted(g for g, r in results.items() if abs(r["dvx"] - 1.0) <= tol)
    if ok:
        return ok[0], True
    closest = min(results, key=lambda g: abs(results[g]["dvx"] - 1.0))
    return closest, False


def fine_grid(g1, width=FINE["width"], step=FINE["step"]):
    """[g1, g1 + width] in ``step`` increments, rounded to 2 decimals."""
    n = int(round(width / step)) + 1
    return [round(g1 + step * i, 2) for i in range(n)]


def two_stage(model_dir, gains_path, benchmark_dir, coarse=None, fine=None, tol=0.01, workers=11):
    """Run stage 1 and stage 2; return a JSON-serializable record with the selected gain."""
    coarse = {**COARSE, **(coarse or {})}
    fine = {**FINE, **(fine or {})}
    out = {"model": "eq", "model_dir": str(model_dir), "gains_path": str(gains_path),
           "benchmark_dir": str(benchmark_dir), "tol": tol}
    ref1, res1 = sweep(str(model_dir), str(gains_path), coarse["gain_list"], str(benchmark_dir),
                       num_sims=coarse["num_sims"], tfinal=coarse["tfinal"], equil=coarse["equil"],
                       workers=workers, n_ref=coarse["n_ref"])
    g1, ok1 = select_gain(res1, tol=tol)
    print(f"[stage 1] gain = {g1:.2f} ({'within tol' if ok1 else 'closest'})", flush=True)
    grid = fine_grid(g1, fine["width"], fine["step"])
    ref2, res2 = sweep(str(model_dir), str(gains_path), grid, str(benchmark_dir),
                       num_sims=fine["num_sims"], tfinal=fine["tfinal"], equil=fine["equil"],
                       workers=workers, n_ref=fine["n_ref"])
    g2, ok2 = select_gain(res2, tol=tol)
    print(f"[stage 2] gain = {g2:.2f} ({'within tol' if ok2 else 'closest'})", flush=True)
    out["stage1"] = {"settings": coarse, "reference": ref1, "results": {str(k): v for k, v in res1.items()},
                     "selected": g1, "within_tol": ok1}
    out["stage2"] = {"settings": {**fine, "gain_list": grid}, "reference": ref2,
                     "results": {str(k): v for k, v in res2.items()}, "selected": g2, "within_tol": ok2}
    out["selected"] = g2
    return out
