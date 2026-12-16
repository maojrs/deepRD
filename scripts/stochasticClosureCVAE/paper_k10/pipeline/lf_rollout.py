"""
Reduced-dimer rollouts with the LF model (CVAE_LF_RBF), optionally friction-corrected,
and with the raw-conditioning CVAE_LF comparison models (``cond_type``).

Each simulation: two particles at rest at distance 0.5, unbiased pairBistable
(x0 = rad = 0.5, scale 2), ``equilibration_steps`` discarded, then ``tfinal`` ns at the
benchmark dt; seeds (random, numpy, torch) = simulation number. Output files are
``simMoriZwanzigReduced_{n:04d}.h5`` plus a ``parameters`` file, as for the benchmark.

Promoted from ``tests/rbf_dx/gen_rollout_rbf.py`` (2026-12-08); with ``gain = 0`` (the
paper LF model) the sampler and integrator calls are unchanged, and the golden check
reproduces the archived paper rollout bitwise.
"""
import json
import multiprocessing
import random
import shutil
from functools import partial
from pathlib import Path

import numpy as np
import torch

import deepRD
import deepRD.tools.analysisTools as analysisTools
import deepRD.tools.trajectoryTools as trajectoryTools
from deepRD.diffusionIntegrators import langevinNoiseSamplerDimerGlobal
from deepRD.noiseSampler.cvaeModels.cvae.rbf import RAW_MINUS_DX, RBF_COND_TYPE, load_lf_rbf
from deepRD.noiseSampler.cvaeSampler import CVAE_LF
from deepRD.potentials import pairBistable

STRIDE = 1
PHYSICAL_KEYS = ("dt", "Gamma", "KbT", "mass", "boxsize", "boundaryType")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def physical_parameters(bench_dir):
    """dt, Gamma, KbT, mass, boxsize, boundaryType from a benchmark ``parameters`` file.

    Gamma and mass are not 1 for the dimer (0.3 and 54.0) and are recorded only there.
    """
    p = analysisTools.readParameters(str(Path(bench_dir) / "parameters"))
    return {k: (p[k] if k == "boundaryType" else float(p[k])) for k in PHYSICAL_KEYS}


def make_sampler(checkpoint, hidden=(256, 256), zdim=3, gains=None, gain=0.0, cond_type=RBF_COND_TYPE):
    if cond_type not in RAW_MINUS_DX:   # raw-conditioning CVAE_LF (scalar Δx / conditioning ladder)
        if gains is not None and float(gain) != 0.0:
            raise ValueError("the friction correction is implemented for CVAE_LF_RBF only")
        return load_lf_rbf(checkpoint, zdim=zdim, hidden=hidden, cond_type=cond_type, cls=CVAE_LF)
    if gains is None or float(gain) == 0.0:
        return load_lf_rbf(checkpoint, zdim=zdim, hidden=hidden)
    from deepRD.noiseSampler.cvaeModels.corrections.friction import load_lf_fd
    return load_lf_fd(Path(checkpoint).parent if Path(checkpoint).suffix == ".pt" else checkpoint,
                      gains, gain, zdim=zdim, hidden=hidden)


def run_sim(simnumber, checkpoint, parameters, basefilename, tfinal, equilibration_steps,
            hidden=(256, 256), zdim=3, gains=None, gain=0.0, cond_type=RBF_COND_TYPE):
    set_seed(int(simnumber))
    torch.set_num_threads(1)
    model = make_sampler(checkpoint, hidden, zdim, gains, gain, cond_type)

    particle_diameter = 0.5
    x0 = 1.0 * particle_diameter
    rad = 1.0 * particle_diameter
    scalefactor = 2

    particle1 = deepRD.particle([0.0, 0.0, 0.0], velocity=[0.0, 0.0, 0.0], mass=parameters["mass"])
    particle2 = deepRD.particle([x0, 0.0, 0.0], velocity=[0.0, 0.0, 0.0], mass=parameters["mass"])
    particle_list = deepRD.particleList([particle1, particle2])

    integrator = langevinNoiseSamplerDimerGlobal(
        parameters["dt"], STRIDE, tfinal, parameters["Gamma"], model,
        parameters["KbT"], parameters["boxsize"], parameters["boundaryType"],
        equilibration_steps, cond_type.replace("_rbf16", ""),
    )
    integrator.setPairPotential(pairBistable(x0, rad, scalefactor))

    t, X, V, Raux = integrator.propagate(particle_list, outputAux=True)
    traj = trajectoryTools.convert2trajectory(t, [X, V, Raux])
    trajectoryTools.writeTrajectory(traj, basefilename, simnumber)
    print(f"Simulation {simnumber}, done.", flush=True)


def generate(checkpoint, sim_dir, parameters, num_simulations=60, tfinal=10000.0, equilibration_steps=10000,
             start_index=0, num_workers=None, gains_path=None, gain=0.0, hidden=(256, 256), zdim=3,
             cond_type=RBF_COND_TYPE, overwrite=False):
    """Run ``num_simulations`` rollouts into ``sim_dir`` (parallel over simulations)."""
    checkpoint, sim_dir = Path(checkpoint), Path(sim_dir)
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    gains = json.loads(Path(gains_path).read_text()) if gains_path else None   # before touching sim_dir
    if sim_dir.exists():
        if not overwrite:
            raise FileExistsError(f"{sim_dir} exists; pass overwrite=True")
        shutil.rmtree(sim_dir)
    sim_dir.mkdir(parents=True)
    analysisTools.writeParameters(str(sim_dir / "parameters"), {
        "numFiles": num_simulations, "dt": parameters["dt"], "Gamma": parameters["Gamma"],
        "KbT": parameters["KbT"], "mass": parameters["mass"], "tfinal": tfinal, "stride": STRIDE,
        "boxsize": parameters["boxsize"], "boundaryType": parameters["boundaryType"],
        "equilibrationSteps": equilibration_steps, "conditionedOn": cond_type,
        "modelType": "CVAE_LF_RBF" if cond_type in RAW_MINUS_DX else "CVAE_LF", "runDir": str(checkpoint.parent), "Tr": 1.0, "Tz": 1.0,
        "fdGainsPath": str(gains_path) if gains_path else "", "fdGain": float(gain)})
    basefilename = str(sim_dir / "simMoriZwanzigReduced_")
    sims = list(range(start_index, start_index + num_simulations))
    workers = num_workers if num_workers is not None else max(multiprocessing.cpu_count() - 1, 1)
    worker = partial(run_sim, checkpoint=str(checkpoint), parameters=parameters, basefilename=basefilename,
                     tfinal=tfinal, equilibration_steps=equilibration_steps, hidden=tuple(hidden), zdim=zdim,
                     gains=gains, gain=gain, cond_type=cond_type)
    if workers == 1:
        for s in sims:
            worker(s)
    else:
        with multiprocessing.Pool(processes=workers) as pool:
            pool.map(worker, sims)
    (sim_dir / "DONE").touch()
    return sim_dir
