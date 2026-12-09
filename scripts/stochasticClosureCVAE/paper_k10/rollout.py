"""Production rollouts (60 x 10 000 ns, 10 000 equilibration steps) of a paper model. CPU.

    python rollout.py --config configs/lf_m1.yaml [--workers 11]
    python rollout.py --config configs/eq_s302.yaml [--gain 0.75] [--extra-gains]

Seeds = simulation number, so a rollout is reproducible on the same platform; the archived
paper rollouts are regenerated bitwise (checked on simulation 0, first 2 000 steps).
"""
import argparse
import subprocess
import sys
from pathlib import Path

from _common import gain_tag, load_config


def roll_eq(c, gain, workers):
    r = c["rollout"]
    name = r["name"].replace("g{gain:03d}", gain_tag(gain))
    subprocess.run([sys.executable, "-m", "deepRD.noiseSampler.e3cvae.reproduce.generate_rollout",
                    "--run-dir", c["out"], "--gains-path", c["out"] + "/fd_gains.json", "--gain", str(gain),
                    "--output-root", r["root"], "--output-name", name, "--run-name", r["run"],
                    "--num-simulations", str(r["num_simulations"]), "--tfinal", str(r["tfinal"]),
                    "--equilibration-steps", str(r["equilibration_steps"]),
                    "--benchmark-dir", c["train"]["dataset_dir"], "--num-workers", str(workers), "--overwrite"],
                   check=True)
    (Path(r["root"]) / name / r["run"] / "DONE").touch()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--gain", type=float, default=None, help="default: the config's gain")
    ap.add_argument("--extra-gains", action="store_true", help="EQ: also the comparison gains")
    ap.add_argument("--workers", type=int, default=11)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    c = load_config(a.config)
    gain = c["gain"] if a.gain is None else a.gain
    if c["model"] == "eq":
        for g in [gain] + (c["rollout"].get("extra_gains", []) if a.extra_gains else []):
            roll_eq(c, g, a.workers)
        return
    from deepRD.noiseSampler.cvae import lf_rollout
    r = c["rollout"]
    ckpt = r.get("checkpoint") or str(Path(c["out"]) / c["stage"] / "checkpoint.pt")
    gains = str(Path(ckpt).parent / "fd_gains.json") if gain else None
    params = lf_rollout.physical_parameters(c["recipe"]["bench_dir"])
    lf_rollout.generate(ckpt, r["out"], params, num_simulations=r["num_simulations"], tfinal=r["tfinal"],
                        equilibration_steps=r["equilibration_steps"], num_workers=a.workers, gains_path=gains,
                        gain=gain, cond_type=c["recipe"].get("cond_type", "local_dqipipimririm_rbf16"),
                        overwrite=a.overwrite)


if __name__ == "__main__":
    main()
