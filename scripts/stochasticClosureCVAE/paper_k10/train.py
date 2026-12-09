"""Train one paper model from its config.

    python train.py --config configs/lf_m1.yaml      # LF: STD -> DAG1 (GPU if available)
    python train.py --config configs/eq_s302.yaml    # EQ: e3cvae/reproduce/train.py, deep4 recipe

GPU training is not bitwise reproducible; the archived checkpoints are the paper models.
"""
import argparse
import subprocess
import sys

from _common import load_config


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--skip-std", action="store_true", help="LF: reuse an existing STD model")
    a = ap.parse_args()
    c = load_config(a.config)
    if c["model"] == "lf":
        from deepRD.noiseSampler.cvae.lf_recipe import LFRecipe, train_lf
        recipe = LFRecipe.from_dict(c["recipe"])
        train_lf(recipe, c["out"], c.get("work", c["out"] + "/dagger_work"), skip_std=a.skip_std,
                 dagger=c.get("dagger", True), provenance={"config": str(a.config)})
    elif c["model"] == "eq":
        t = c["train"]
        subprocess.run([sys.executable, "-m", "deepRD.noiseSampler.e3cvae.reproduce.train", "--seed", str(t["seed"]),
                        "--out", c["out"], "--dataset-dir", t["dataset_dir"],
                        "--total-trajectories", str(t["total_trajectories"]), "--device", t.get("device", "cuda")],
                       check=True)
    else:
        raise SystemExit(f"unknown model {c['model']!r}")


if __name__ == "__main__":
    main()
