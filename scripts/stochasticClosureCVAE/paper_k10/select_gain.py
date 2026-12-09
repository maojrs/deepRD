"""Fix-A gain by the two-stage velocity-marginal rule (corrections.gain_selection).

    python select_gain.py --config configs/eq_s302.yaml [--workers 11]

Writes gain_selection.json and selected_gain.txt next to fd_gains.json. CPU only.
"""
import argparse
import json
from pathlib import Path

from _common import load_config

from deepRD.noiseSampler.corrections.gain_selection import two_stage


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--gains-path", default=None)
    ap.add_argument("--workers", type=int, default=11)
    a = ap.parse_args()
    c = load_config(a.config)
    model_dir = Path(c["out"]) if c["model"] == "eq" else Path(c["out"]) / c["stage"]
    gains = a.gains_path or model_dir / "fd_gains.json"
    rule = c.get("gain_rule", {})
    bench = rule.get("benchmark_dir", c.get("recipe", {}).get("bench_dir"))
    res = two_stage(c["model"], model_dir, gains, bench, coarse=rule.get("coarse"), fine=rule.get("fine"),
                    tol=rule.get("tol", 0.01), workers=a.workers)
    (model_dir / "gain_selection.json").write_text(json.dumps(res, indent=2))
    (model_dir / "selected_gain.txt").write_text(f"{res['selected']}\n")
    print(f"selected gain {res['selected']} -> {model_dir / 'selected_gain.txt'}")


if __name__ == "__main__":
    main()
