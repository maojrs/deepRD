"""Fix-A gain by the two-stage velocity-marginal rule (corrections.gain_selection). CPU.

    python select_gain.py --config eq.yaml [--workers 11]
    python select_gain.py --config lf.yaml --model m1

Writes gain_selection.json and selected_gain.txt next to fd_gains.json.
"""
import argparse
import json
from pathlib import Path

from _common import lf_model, lf_stage_dir, load_config, refuse_overwrite

from deepRD.noiseSampler.corrections.gain_selection import two_stage


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", help="LF: entry of lf.yaml")
    ap.add_argument("--workers", type=int, default=11)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    c = load_config(a.config)
    if c["model"] == "eq":
        model_dir, rule = Path(c["out"]), c.get("gain_rule", {})
        bench = rule["benchmark_dir"]
    else:
        model_dir, rule, bench = lf_stage_dir(lf_model(c, a.model)), {}, c["bench_dir"]
    outs = [model_dir / "gain_selection.json", model_dir / "selected_gain.txt"]
    refuse_overwrite(outs, a.overwrite)
    res = two_stage(c["model"], model_dir, model_dir / "fd_gains.json", bench, coarse=rule.get("coarse"),
                    fine=rule.get("fine"), tol=rule.get("tol", 0.01), workers=a.workers)
    outs[0].write_text(json.dumps(res, indent=2))
    outs[1].write_text(f"{res['selected']}\n")
    print(f"selected gain {res['selected']} -> {outs[1]}")


if __name__ == "__main__":
    main()
