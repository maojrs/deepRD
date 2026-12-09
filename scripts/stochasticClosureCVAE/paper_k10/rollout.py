"""Production rollouts (60 x 10 000 ns, 10 000 equilibration steps) of a paper model. CPU.

    python rollout.py --config lf.yaml --model m1 [--stage STD] [--workers 11]
    python rollout.py --config eq.yaml [--gain 0.75] [--extra-gains]

Seeds = simulation number, so a rollout is reproducible on the same platform (the paper
rollouts were regenerated bitwise, checked on simulation 0). Refuses to replace an existing
rollout unless --overwrite.
"""
import argparse
import subprocess
import sys
from pathlib import Path

from _common import gain_tag, lf_model, lf_stage_dir, load_config, refuse_overwrite


def roll_eq(c, gain, workers, overwrite):
    r = c["rollout"]
    name = r["name"].replace("g{gain:03d}", gain_tag(gain))
    run_dir = Path(r["root"]) / name / r["run"]
    refuse_overwrite([run_dir], overwrite)
    subprocess.run([sys.executable, "-m", "deepRD.noiseSampler.e3cvae.reproduce.generate_rollout",
                    "--run-dir", c["out"], "--gains-path", c["out"] + "/fd_gains.json", "--gain", str(gain),
                    "--output-root", r["root"], "--output-name", name, "--run-name", r["run"],
                    "--num-simulations", str(r["num_simulations"]), "--tfinal", str(r["tfinal"]),
                    "--equilibration-steps", str(r["equilibration_steps"]),
                    "--benchmark-dir", c["train"]["dataset_dir"], "--num-workers", str(workers)]
                   + (["--overwrite"] if overwrite else []), check=True)
    (run_dir / "DONE").touch()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", help="LF: entry of lf.yaml")
    ap.add_argument("--stage", help="LF: STD or DAG1 (default: the model's last stage)")
    ap.add_argument("--gain", type=float, default=None, help="Fix-A gain (default: EQ the config's, LF 0)")
    ap.add_argument("--extra-gains", action="store_true", help="EQ: also the comparison gains")
    ap.add_argument("--workers", type=int, default=11)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    c = load_config(a.config)
    if c["model"] == "eq":
        gain = c["gain"] if a.gain is None else a.gain
        for g in [gain] + (c["rollout"].get("extra_gains", []) if a.extra_gains else []):
            roll_eq(c, g, a.workers, a.overwrite)
        return
    from deepRD.noiseSampler.cvae import lf_rollout
    e = lf_model(c, a.model)
    stage = a.stage or e["final_stage"]
    if stage not in e["rollouts"]:
        raise SystemExit(f"no rollout name for stage {stage} of {a.model} in lf.yaml")
    gain = a.gain or 0.0
    ckpt = lf_stage_dir(e, stage) / "checkpoint.pt"
    r = c["rollout"]
    run_dir = Path(c["rollouts_root"]) / e["rollouts"][stage] / "60x10000"
    refuse_overwrite([run_dir], a.overwrite)
    lf_rollout.generate(ckpt, run_dir,
                        lf_rollout.physical_parameters(c["bench_dir"]), num_simulations=r["num_simulations"],
                        tfinal=r["tfinal"], equilibration_steps=r["equilibration_steps"], num_workers=a.workers,
                        gains_path=ckpt.parent / "fd_gains.json" if gain else None, gain=gain,
                        cond_type=e["recipe"].get("cond_type", "local_dqipipimririm_rbf16"), overwrite=a.overwrite)


if __name__ == "__main__":
    main()
