"""
Fix-A gain selection on the velocity marginal, two stages.

Rule (paper): the smallest scalar gain whose rollout bond-velocity std
``sigma(dvx)`` lies within ``tol`` (1 %) of the benchmark, else the closest gain.
First-passage times are never consulted.

* stage 1 (coarse): gains 0-0.8, 20 cold-start simulations x 300 ns, 60 benchmark
  files as reference -> g1;
* stage 2 (fine): [g1, g1 + 0.2] in steps of 0.05, 33 simulations x 1000 ns,
  200 benchmark files -> the selected gain.

Stage 2 only looks upward from g1, as for the paper EQ model (e3_s302: stage 1 gave
0.60, stage 2 gave 0.75). The per-gain simulation, the benchmark reference and the
selection are those of ``deepRD.noiseSampler.e3cvae.reproduce.gain_sweep``; this
module adds the LF sampler and the two-stage driver.
"""
import multiprocessing as mp
from functools import partial
from pathlib import Path

import numpy as np
import torch

import deepRD
import deepRD.tools.analysisTools as analysisTools
from deepRD.diffusionIntegrators import langevinNoiseSamplerDimerGlobal
from deepRD.noiseSampler.e3cvae.reproduce import gain_sweep as eq_sweep
from deepRD.noiseSampler.e3cvae.reproduce.gain_sweep import benchmark_reference, minimal_image, select_gain
from deepRD.potentials import pairBistable

COARSE = {"gain_list": [0.0, 0.2, 0.3, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8], "num_sims": 20, "tfinal": 300.0,
          "equil": 2500, "n_ref": 60}
FINE = {"width": 0.2, "step": 0.05, "num_sims": 33, "tfinal": 1000.0, "equil": 2500, "n_ref": 200}


def fine_grid(g1, width=FINE["width"], step=FINE["step"]):
    """[g1, g1 + width] in ``step`` increments, rounded to 2 decimals."""
    n = int(round(width / step)) + 1
    return [round(g1 + step * i, 2) for i in range(n)]


def run_one_lf(simnumber, model_dir, gains, params, gain, tfinal, equil, boxsize):
    """One cold-start LF rollout (CVAE_LF_RBF_FD), seeds = sim number."""
    from deepRD.noiseSampler.corrections.friction import load_lf_fd
    from deepRD.noiseSampler.cvae.rbf import INTEGRATOR_COND

    torch.set_num_threads(1)
    np.random.seed(simnumber)
    torch.manual_seed(simnumber)
    sampler = load_lf_fd(model_dir, gains, gain, boxsize=boxsize)
    diameter = 0.5
    x0 = 1.0 * diameter
    p1 = deepRD.particle([0.0, 0.0, 0.0], velocity=[0.0, 0.0, 0.0], mass=params["mass"])
    p2 = deepRD.particle([x0, 0.0, 0.0], velocity=[0.0, 0.0, 0.0], mass=params["mass"])
    integ = langevinNoiseSamplerDimerGlobal(
        params["dt"], 1, tfinal, params["Gamma"], sampler, params["KbT"],
        boxsize, params["boundaryType"], equil, INTEGRATOR_COND)
    integ.setPairPotential(pairBistable(x0, 1.0 * diameter, 2))
    _, X, V, R = integ.propagate(deepRD.particleList([p1, p2]), outputAux=True)
    X, V, R = np.asarray(X), np.asarray(V), np.asarray(R)
    rel = minimal_image(X[:, 1, :] - X[:, 0, :], boxsize)
    dx = np.linalg.norm(rel, axis=-1)
    e = rel / np.clip(dx[:, None], 1e-12, None)
    dvx = np.sum((V[:, 1, :] - V[:, 0, :]) * e, axis=-1)
    return {"v": V.reshape(-1, 3), "dx": dx, "dvx": dvx, "r": R.reshape(-1, 3),
            "finite": bool(np.isfinite(X).all() and np.isfinite(V).all())}


def sweep(model, model_dir, gains_path, gain_list, benchmark_dir, num_sims, tfinal, equil, n_ref,
          workers=11):
    """Velocity-marginal ratios vs benchmark for each gain. ``model`` is 'lf' or 'eq'.

    Returns (reference, {gain: {"v", "dvx", "r", "dxmean"}}).
    """
    if model == "eq":
        return eq_sweep.sweep(str(model_dir), str(gains_path), gain_list, str(benchmark_dir),
                              num_sims=num_sims, tfinal=tfinal, equil=equil, workers=workers, n_ref=n_ref)
    if model != "lf":
        raise ValueError(f"model must be 'lf' or 'eq', got {model!r}")
    import json
    gains = json.loads(Path(gains_path).read_text())
    params = analysisTools.readParameters(str(Path(benchmark_dir) / "parameters"))
    boxsize = float(params["boxsize"])
    Vb, DXb, DVXb, RCb = benchmark_reference(benchmark_dir, n_ref, int(params["numFiles"]), boxsize)
    ref = {"vstd": float(Vb.std()), "dvxstd": float(DVXb.std()), "rstd": float(RCb.std()),
           "dxmean": float(DXb.mean())}
    print(f"steps/sim ~ {int(tfinal / params['dt'])}  equil={equil}  num_sims={num_sims}  n_ref={n_ref}")
    print(f"{'BENCHMARK':>10} | v_std={ref['vstd']:.5f} | dvx_std={ref['dvxstd']:.5f} | "
          f"dx={ref['dxmean']:.4f} | r_std={ref['rstd']:.5f}", flush=True)
    res = {}
    for gain in gain_list:
        worker = partial(run_one_lf, model_dir=model_dir, gains=gains, params=params, gain=gain,
                         tfinal=tfinal, equil=equil, boxsize=boxsize)
        if workers <= 1:
            outs = [worker(i) for i in range(num_sims)]
        else:
            with mp.Pool(workers) as pool:
                outs = pool.map(worker, list(range(num_sims)))
        V = np.concatenate([o["v"] for o in outs]); DX = np.concatenate([o["dx"] for o in outs])
        DVX = np.concatenate([o["dvx"] for o in outs]); RC = np.concatenate([o["r"] for o in outs])
        rec = {"v": float(V.std()) / ref["vstd"], "dvx": float(DVX.std()) / ref["dvxstd"],
               "r": float(RC.std()) / ref["rstd"], "dxmean": float(DX.mean()),
               "n_nonfinite": int(sum(not o["finite"] for o in outs))}
        res[gain] = rec
        print(f"{'gain=' + format(gain, '.2f'):>10} | v {rec['v']:.3f}x | dvx {rec['dvx']:.3f}x | "
              f"dx={rec['dxmean']:.4f} | r {rec['r']:.3f}x | nonfinite={rec['n_nonfinite']}", flush=True)
    return ref, res


def two_stage(model, model_dir, gains_path, benchmark_dir, coarse=None, fine=None, tol=0.01, workers=11):
    """Run stage 1 and stage 2; return a JSON-serializable record with the selected gain."""
    coarse = {**COARSE, **(coarse or {})}
    fine = {**FINE, **(fine or {})}
    out = {"model": model, "model_dir": str(model_dir), "gains_path": str(gains_path),
           "benchmark_dir": str(benchmark_dir), "tol": tol}
    ref1, res1 = sweep(model, model_dir, gains_path, coarse["gain_list"], benchmark_dir,
                       coarse["num_sims"], coarse["tfinal"], coarse["equil"], coarse["n_ref"], workers)
    g1, ok1 = select_gain(res1, tol=tol)
    print(f"[stage 1] gain = {g1:.2f} ({'within tol' if ok1 else 'closest'})", flush=True)
    grid = fine_grid(g1, fine["width"], fine["step"])
    ref2, res2 = sweep(model, model_dir, gains_path, grid, benchmark_dir,
                       fine["num_sims"], fine["tfinal"], fine["equil"], fine["n_ref"], workers)
    g2, ok2 = select_gain(res2, tol=tol)
    print(f"[stage 2] gain = {g2:.2f} ({'within tol' if ok2 else 'closest'})", flush=True)
    out["stage1"] = {"settings": coarse, "reference": ref1, "results": {str(k): v for k, v in res1.items()},
                     "selected": g1, "within_tol": ok1}
    out["stage2"] = {"settings": {**fine, "gain_list": grid}, "reference": ref2,
                     "results": {str(k): v for k, v in res2.items()}, "selected": g2, "within_tol": ok2}
    out["selected"] = g2
    return out
