"""Config loading for the paper pipeline scripts.

Configs are YAML; ``${VAR}`` is replaced by the environment variable VAR (an error if it
is unset). The paper configs use ``DEEPRD_DATA`` (data sets, models, rollouts; the layout
of the Zenodo archive) and ``DEEPRD_MD`` (the raw MD directory).
"""
import os
import re
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
if str(REPO) not in sys.path:      # run from a checkout without `pip install -e .`
    sys.path.insert(0, str(REPO))

_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
LF_KEYS = ("dir", "dagger", "rollouts")     # lf.yaml model fields that are not LFRecipe fields


def _expand(x):
    if isinstance(x, str):
        def sub(m):
            if m.group(1) not in os.environ:
                raise SystemExit(f"config uses ${{{m.group(1)}}}, which is not set (see README.md)")
            return os.environ[m.group(1)]
        return _VAR.sub(sub, x)
    if isinstance(x, dict):
        return {k: _expand(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_expand(v) for v in x]
    return x


def load_config(path):
    path = Path(path)
    if not path.exists() and (HERE / "configs" / path).exists():
        path = HERE / "configs" / path
    return _expand(yaml.safe_load(path.read_text()))


def lf_model(c, name):
    """One entry of lf.yaml -> recipe dict, model dir, stages, rollout names."""
    if name not in c["models"]:
        raise SystemExit(f"--model must be one of {sorted(c['models'])}")
    m = c["models"][name]
    recipe = {"bench_dir": c["bench_dir"], **{k: v for k, v in m.items() if k not in LF_KEYS}}
    dagger = m.get("dagger", True)
    return {"name": name, "recipe": recipe, "dir": Path(c["models_root"]) / m["dir"], "dagger": dagger,
            "rollouts": m["rollouts"], "final_stage": "DAG1" if dagger else "STD"}


def lf_stage_dir(entry, stage=None):
    """Directory of a trained stage. STD-only models live directly in their dir."""
    stage = stage or entry["final_stage"]
    return entry["dir"] / stage if entry["dagger"] else entry["dir"]


def refuse_overwrite(paths, overwrite):
    """Stop if any output already exists (e.g. an archived paper model), unless --overwrite."""
    existing = [str(p) for p in paths if Path(p).exists()]
    if existing and not overwrite:
        raise SystemExit("refusing to overwrite (pass --overwrite to replace):\n  " + "\n  ".join(existing))


def rollout_todo(run_dir, overwrite):
    """True if the rollout in run_dir should be generated. A finished one (DONE) is skipped
    unless --overwrite; an unfinished one (folder without DONE) stops the script."""
    run_dir = Path(run_dir)
    if overwrite or not run_dir.exists():
        return True
    if (run_dir / "DONE").exists():
        print(f"{run_dir}: done, skipping (pass --overwrite to redo it)")
        return False
    raise SystemExit(f"{run_dir} exists but has no DONE (an unfinished run): delete it or pass --overwrite")


def gain_tag(g):
    """0.75 -> 'g075' (hundredths, as in the archived rollout names)."""
    return f"g{int(round(float(g) * 100)):03d}"
