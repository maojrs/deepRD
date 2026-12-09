"""
Repository completeness: every tracked module imports, every tracked script
compiles, and the argparse CLIs at least parse ``--help``.

Known defects (first recorded at commit 3a04985) are marked ``xfail(strict)``
so the suite stays green today and flags the day one is fixed.
"""
import importlib
import py_compile
import subprocess
import sys

import pytest

from conftest import REPO_ROOT


def _tracked(pattern):
    out = subprocess.run(["git", "ls-files", pattern], cwd=REPO_ROOT,
                         capture_output=True, text=True)
    if out.returncode != 0:
        pytest.skip("not a git checkout")
    return [p for p in out.stdout.split() if p]


PACKAGE_FILES = _tracked("deepRD/*.py")
SCRIPT_FILES = _tracked("scripts/*.py") + _tracked("paper/*.py")

KNOWN_IMPORT_FAILURES = {}


def _module_name(path):
    mod = path[:-3].replace("/", ".")
    return mod[: -len(".__init__")] if mod.endswith(".__init__") else mod


@pytest.mark.parametrize("module", [
    pytest.param(_module_name(p), marks=pytest.mark.xfail(
        reason=KNOWN_IMPORT_FAILURES[_module_name(p)], strict=True))
    if _module_name(p) in KNOWN_IMPORT_FAILURES else _module_name(p)
    for p in PACKAGE_FILES
])
def test_package_module_imports(module):
    importlib.import_module(module)


@pytest.mark.parametrize("path", PACKAGE_FILES + SCRIPT_FILES)
def test_tracked_python_compiles(path, tmp_path):
    py_compile.compile(str(REPO_ROOT / path), cfile=str(tmp_path / "x.pyc"), doraise=True)


def test_required_dependencies_importable():
    for name in ("numpy", "scipy", "torch", "e3nn", "h5py", "yaml", "sklearn",
                 "joblib", "matplotlib", "tqdm"):
        importlib.import_module(name)


def test_setup_py_lists_model_subpackages():
    text = (REPO_ROOT / "setup.py").read_text()
    for pkg in ("deepRD.noiseSampler.cvae", "deepRD.noiseSampler.e3cvae",
                "deepRD.noiseSampler.diagnostics", "deepRD.noiseSampler.corrections",
                "deepRD.noiseSampler.data"):
        assert pkg in text


# Only scripts that use argparse: legacy scripts without it would start a
# simulation (and some prompt on stdin) instead of printing help.
CLI_OK = [
    "deepRD/noiseSampler/e3cvae/diagnostics.py",
    "deepRD/noiseSampler/e3cvae/train_dimer.py",
    "deepRD/noiseSampler/e3cvae/reproduce/calibrate_gains.py",
    "deepRD/noiseSampler/e3cvae/reproduce/gain_sweep.py",
    "deepRD/noiseSampler/e3cvae/reproduce/generate_rollout.py",
    "deepRD/noiseSampler/e3cvae/reproduce/run_pipeline.py",
    "deepRD/noiseSampler/e3cvae/reproduce/train.py",
    "scripts/stochasticClosureCVAE/bistable/benchmarkReducedBistableCVAEGen.py",
    "scripts/stochasticClosureCVAE/bistable/bistableRolloutDiagnostics.py",
    "scripts/stochasticClosureCVAE/bistable/trainReducedBistableCVAEGen.py",
    "scripts/stochasticClosureCVAE/dimer/benchmarkReducedDimerCVAEGen.py",
    "scripts/stochasticClosureCVAE/dimer/benchmarkReducedDimerE3Gen.py",
    "scripts/stochasticClosureCVAE/dimer/dimerDiagnosticsComparison.py",
    "scripts/stochasticClosureCVAE/dimer/dimerRolloutDiagnostics.py",
    "scripts/stochasticClosureCVAE/paper_k10/prepare_data.py",
    "scripts/stochasticClosureCVAE/paper_k10/train.py",
    "scripts/stochasticClosureCVAE/paper_k10/calibrate.py",
    "scripts/stochasticClosureCVAE/paper_k10/select_gain.py",
    "scripts/stochasticClosureCVAE/paper_k10/rollout.py",
    "scripts/stochasticClosureCVAE/paper_k10/compare.py",
    "scripts/stochasticClosureCVAE/paper_k10/fd_balance.py",
    "paper/fig_results.py",
    "paper/fig_cond_ladder.py",
    "paper/fig_condmean_potential.py",
]
CLI_KNOWN_BROKEN = {}


def _run_help(path):
    # Run with cwd outside the repo and only the repo root on sys.path, so a
    # script that silently relies on the working directory is caught.
    env = {"PYTHONPATH": str(REPO_ROOT), "MPLBACKEND": "Agg",
           "CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin"}
    return subprocess.run([sys.executable, str(REPO_ROOT / path), "--help"],
                          cwd="/", env=env, capture_output=True, text=True,
                          stdin=subprocess.DEVNULL, timeout=180)


@pytest.mark.cli
@pytest.mark.parametrize("path", CLI_OK)
def test_cli_help(path):
    res = _run_help(path)
    assert res.returncode == 0, res.stderr[-2000:]
    assert "usage" in res.stdout.lower()


@pytest.mark.cli
@pytest.mark.skipif(not CLI_KNOWN_BROKEN, reason="no known-broken CLI")
@pytest.mark.parametrize("path", sorted(CLI_KNOWN_BROKEN) or [None])
def test_cli_help_known_broken(path):
    """Documents the defect: flips to XPASS-strict failure once fixed."""
    res = _run_help(path)
    if res.returncode != 0:
        pytest.xfail(CLI_KNOWN_BROKEN[path])
    pytest.fail(f"{path} --help now succeeds; move it to CLI_OK")


def test_library_and_scripts_do_not_import_tests():
    """tests/ campaigns are ignored by git, so library or script code that reaches
    into them works in this working tree but breaks in a clean clone."""
    offenders = []
    for path in PACKAGE_FILES + SCRIPT_FILES:
        source = (REPO_ROOT / path).read_text()
        if '"tests" /' in source or "'tests' /" in source or "/tests/" in source:
            offenders.append(path)
    assert not offenders, offenders


_NO_TORCH = """
import sys, importlib.abc
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in ("torch", "e3nn"):
            raise ImportError("blocked " + name)
sys.meta_path.insert(0, Block())
import deepRD.tools.trajectoryTools
from deepRD.diffusionIntegrators import langevinNoiseSamplerDimerGlobal
import deepRD.noiseSampler.binning
"""


def test_integrators_import_without_torch():
    """torch is an optional extra (setup.py 'nn'); the integrators and the binning
    sampler must keep working without it."""
    res = subprocess.run([sys.executable, "-c", _NO_TORCH], cwd=REPO_ROOT,
                         capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr[-2000:]
