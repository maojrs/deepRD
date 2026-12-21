"""Fix A: teacher-forced friction deficit per channel -> fd_gains.json in the model directory.

    python calibrate.py --config eq.yaml                # corrections.friction.calibrate_eq (held-out training data)
    python calibrate.py --config lf.yaml --model m1     # corrections.friction.calibrate_lf (on bench_k10_score)
"""
import argparse
import json
from pathlib import Path

from _common import lf_model, lf_stage_dir, load_config, refuse_overwrite


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", help="LF: entry of lf.yaml")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    c = load_config(a.config)
    import torch
    from deepRD.noiseSampler.cvaeModels.corrections.friction import calibrate_eq, calibrate_lf
    torch.set_num_threads(4)
    if c["model"] == "eq":
        out = Path(c["out"]) / "fd_gains.json"
        refuse_overwrite([out], a.overwrite)
        g = calibrate_eq(c["out"], dataset_dir=c["train"]["dataset_dir"])
        for ch in ("par", "perp", "com"):
            print(f"  {ch:>4}: b_true={g['b_' + ch + '_true']:+.5f}  b_model={g['b_' + ch + '_model']:+.5f}  "
                  f"gamma_add={g['gamma_' + ch]:+.6f}")
        out.write_text(json.dumps(g, indent=2))
        print(f"wrote {out}")
        return
    e = lf_model(c, a.model)
    model_dir = lf_stage_dir(e)
    out = model_dir / "fd_gains.json"
    refuse_overwrite([out], a.overwrite)
    g = calibrate_lf(model_dir, Path(c["bench_dir"]).parent / "bench_k10_score")
    out.write_text(json.dumps(g, indent=2))
    for ch in ("par", "perp", "com"):
        print(f"  {ch:>4}: friction ratio {g['friction_ratio_' + ch]:.3f}  gamma_add {g['gamma_' + ch]:+.6f}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
