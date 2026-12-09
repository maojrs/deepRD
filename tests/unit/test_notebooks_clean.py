"""
Tracked notebooks carry no outputs, execution counts or environment metadata.

The nbstripout clean filter is configured per clone and can be missing, so this
test is the guard that travels with the repository. It reads the staged/committed
blob (``git show :path``), not the working copy. Notebooks marked ``-filter`` in
``.gitattributes`` (maojrs' notebooks, kept byte-identical to master) are exempt.
"""
import json
import subprocess

import pytest

from conftest import REPO_ROOT

VOLATILE_METADATA = ("kernelspec", "language_info", "widgets")


def _git(*args):
    out = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True)
    if out.returncode != 0:
        pytest.skip("not a git checkout")
    return out.stdout


def _exempt():
    paths = set()
    attrs = REPO_ROOT / ".gitattributes"
    if attrs.exists():
        for line in attrs.read_text().splitlines():
            parts = line.split()
            if len(parts) > 1 and not line.lstrip().startswith("#") and "-filter" in parts[1:]:
                paths.add(parts[0])
    return paths


NOTEBOOKS = [p for p in _git("ls-files", "*.ipynb").split("\n") if p and p not in _exempt()]


def test_exempt_notebooks_are_tracked():
    tracked = set(_git("ls-files", "*.ipynb").split())
    missing = sorted(_exempt() - tracked)
    assert not missing, f".gitattributes exempts notebooks that are not tracked: {missing}"


@pytest.mark.parametrize("path", NOTEBOOKS or [pytest.param(None, marks=pytest.mark.skip(
    reason="no tracked notebooks outside the exempt list"))])
def test_notebook_is_stripped(path):
    nb = json.loads(_git("show", f":{path}"))
    problems = []
    for key in VOLATILE_METADATA:
        if key in nb.get("metadata", {}):
            problems.append(f"notebook metadata.{key}")
    for i, cell in enumerate(nb.get("cells", [])):
        if cell.get("outputs"):
            problems.append(f"cell {i}: outputs")
        if cell.get("execution_count") is not None:
            problems.append(f"cell {i}: execution_count")
    assert not problems, (f"{path} is not stripped; run `nbstripout --extra-keys "
                          f"'metadata.kernelspec metadata.language_info' {path}`: {problems[:10]}")
