"""Train one paper model.

    python train.py --config lf.yaml --model m1     # LF: STD -> DAG1 (GPU if available)
    python train.py --config eq.yaml                # EQ: e3cvae/reproduce/train.py, deep4 recipe

Refuses to write over an existing model (e.g. the archived paper models) unless --overwrite.
GPU training is not bitwise reproducible; the archived checkpoints are the paper models.
"""
import argparse
import subprocess
import sys
from pathlib import Path

from _common import lf_model, lf_stage_dir, load_config, refuse_overwrite


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", help="LF: entry of lf.yaml (m1 ... m6, scalar, ladder_*)")
    ap.add_argument("--skip-std", action="store_true", help="LF: reuse an existing STD model")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    c = load_config(a.config)
    if c["model"] == "lf":
        from deepRD.noiseSampler.cvae.lf_recipe import LFRecipe, train_lf, train_std
        e = lf_model(c, a.model)
        recipe = LFRecipe.from_dict(e["recipe"])
        if not e["dagger"]:
            refuse_overwrite([e["dir"] / "checkpoint.pt"], a.overwrite)
            train_std(recipe, e["dir"])
            return
        targets = [lf_stage_dir(e, "DAG1") / "checkpoint.pt"]
        if not a.skip_std:
            targets.append(lf_stage_dir(e, "STD") / "checkpoint.pt")
        refuse_overwrite(targets, a.overwrite)
        train_lf(recipe, e["dir"], e["dir"] / "dagger_work", skip_std=a.skip_std,
                 provenance={"config": str(a.config), "model": a.model})
    elif c["model"] == "eq":
        t = c["train"]
        out = Path(c["out"])
        refuse_overwrite([out / "checkpoint.pt"], a.overwrite)
        for f in ("checkpoint.pt", "final.pt", "fd_gains.json", "gain_selection.json",
                  "selected_gain.txt", "selected_gain_fine.txt"):     # nothing of the old model survives
            (out / f).unlink(missing_ok=True)
        subprocess.run([sys.executable, "-m", "deepRD.noiseSampler.e3cvae.reproduce.train", "--seed", str(t["seed"]),
                        "--out", c["out"], "--dataset-dir", t["dataset_dir"],
                        "--total-trajectories", str(t["total_trajectories"]), "--device", t.get("device", "cuda")],
                       check=True)
    else:
        raise SystemExit(f"unknown model {c['model']!r}")


if __name__ == "__main__":
    main()
