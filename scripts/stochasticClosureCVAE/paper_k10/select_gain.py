"""Fix-A gain of the EQ model by the two-stage velocity-marginal rule
(corrections.gain_selection). CPU.

    python select_gain.py --config eq.yaml [--workers 11]

Writes, next to fd_gains.json and as in the archive: gain_selection.json (both stages),
selected_gain.txt (stage 1) and selected_gain_fine.txt (stage 2, the gain rollout.py uses).
EQ only: the paper keeps LF at g = 0 (see corrections/friction.py).
"""
import argparse
import json
from pathlib import Path

from _common import load_config, refuse_overwrite

from deepRD.noiseSampler.corrections.gain_selection import two_stage


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--workers", type=int, default=11)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    c = load_config(a.config)
    if c["model"] != "eq":
        raise SystemExit("select_gain.py is for the EQ model; the paper keeps LF at g = 0 "
                         "(see deepRD/noiseSampler/corrections/friction.py)")
    model_dir, rule = Path(c["out"]), c["gain_rule"]
    outs = [model_dir / "gain_selection.json", model_dir / "selected_gain.txt", model_dir / "selected_gain_fine.txt"]
    refuse_overwrite(outs, a.overwrite)
    res = two_stage("eq", model_dir, model_dir / "fd_gains.json", rule["benchmark_dir"], coarse=rule.get("coarse"),
                    fine=rule.get("fine"), tol=rule.get("tol", 0.01), workers=a.workers)
    outs[0].write_text(json.dumps(res, indent=2))
    outs[1].write_text(f"{res['stage1']['selected']}\n")
    outs[2].write_text(f"{res['selected']}\n")
    print(f"selected gain {res['selected']} -> {outs[2]}")


if __name__ == "__main__":
    main()
