"""
EQ production rollouts: the friction-corrected E3 sampler (``E3DimerRolloutSamplerFD``) in
the reduced dimer integrator (``langevinNoiseSamplerDimerGlobal``, key ``E3_base``,
unbiased ``pairBistable``), cold start at dx = 0.5.

``generate`` writes ``<out_dir>/parameters`` and ``simMoriZwanzigReduced_*`` trajectories,
the layout the benchmark FPT and diagnostics tools read. Each simulation re-seeds NumPy
and torch with its index, so a given ``num_simulations`` reproduces the same trajectories.
``rollout.py --config eq.yaml`` calls this.
"""
import multiprocessing
import shutil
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


def run_sim(simnumber, run_dir, gains_path, gain, tfinal, stride, equilibration_steps, Tr, Tz, params,
            basefilename):
    torch.set_num_threads(1)
    np.random.seed(int(simnumber))
    torch.manual_seed(int(simnumber))
    device = torch.device("cpu")
    _, normalizer, model, _ = load_trained_model(Path(run_dir), device)
    sampler = E3DimerRolloutSamplerFD(model, normalizer, params["boxsize"], device,
                                      Tr=Tr, Tz=Tz, gains_path=gains_path, gain=gain)
    diameter = 0.5
    x0 = 1.0 * diameter
    p1 = deepRD.particle([0.0, 0.0, 0.0], velocity=[0.0, 0.0, 0.0], mass=params["mass"])
    p2 = deepRD.particle([x0, 0.0, 0.0], velocity=[0.0, 0.0, 0.0], mass=params["mass"])
    plist = deepRD.particleList([p1, p2])
    integ = langevinNoiseSamplerDimerGlobal(
        params["dt"], stride, tfinal, params["Gamma"], sampler, params["KbT"],
        params["boxsize"], params["boundaryType"], equilibration_steps, "E3_base")
    integ.setPairPotential(pairBistable(x0, 1.0 * diameter, 2))
    t, X, V, R = integ.propagate(plist, outputAux=True)
    traj = trajectoryTools.convert2trajectory(t, [X, V, R])
    trajectoryTools.writeTrajectory(traj, basefilename, simnumber)
    print(f"sim {simnumber} done", flush=True)


def generate(run_dir, gains_path, gain, out_dir, benchmark_dir, num_simulations=60, tfinal=10000.0,
             equilibration_steps=10000, num_workers=11, stride=1, Tr=1.0, Tz=1.0, overwrite=False):
    """Roll out the EQ model in ``run_dir`` at Fix-A ``gain`` into ``out_dir``."""
    out_dir = Path(out_dir)
    if out_dir.exists() and overwrite:
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    params = analysisTools.readParameters(str(Path(benchmark_dir) / "parameters"))

    pd = {
        "numFiles": num_simulations, "dt": params["dt"], "Gamma": params["Gamma"],
        "KbT": params["KbT"], "mass": params["mass"], "tfinal": tfinal,
        "stride": stride, "boxsize": params["boxsize"],
        "boundaryType": params["boundaryType"], "equilibrationSteps": equilibration_steps,
        "conditionedOn": "E3_base", "modelConditioning": "dqpipimririm",
        "modelType": "E3DimerCVAE_FD", "runDir": str(run_dir),
        "Tr": Tr, "Tz": Tz, "fd_gain": gain,
    }
    analysisTools.writeParameters(str(out_dir / "parameters"), pd)

    basefilename = str(out_dir / "simMoriZwanzigReduced_")
    print(f"Generating {num_simulations} FD rollouts (gain={gain}) -> {out_dir}")
    worker = partial(run_sim, run_dir=str(run_dir), gains_path=str(gains_path), gain=gain, tfinal=tfinal,
                     stride=stride, equilibration_steps=equilibration_steps, Tr=Tr, Tz=Tz, params=params,
                     basefilename=basefilename)
    nums = list(range(num_simulations))
    if num_workers <= 1:
        for n in nums:
            worker(n)
    else:
        with multiprocessing.Pool(num_workers) as pool:
            pool.map(worker, nums)
    print(f"Done -> {out_dir}")
