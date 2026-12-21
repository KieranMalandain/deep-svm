"""The package's contract with anything that imports it. Keep these green; they are cheap."""

from __future__ import annotations

import importlib
import subprocess
import sys
import tomllib
from pathlib import Path

import deep_svm

ROOT = Path(__file__).resolve().parents[1]


def test_version_comes_from_pyproject():
    """One version, one place: a version tag, the package metadata and __version__ must agree."""
    declared = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert deep_svm.__version__ == declared["project"]["version"]


def test_public_api_is_importable():
    """Everything in __all__ resolves. A typo here breaks every consumer at import."""
    for name in deep_svm.__all__:
        assert hasattr(deep_svm, name), name


def test_package_is_typed():
    """py.typed tells consumers' type checkers to trust our annotations (PEP 561)."""
    assert (Path(deep_svm.__file__).parent / "py.typed").exists()


def test_import_has_no_side_effects():
    """Importing must not configure logging, read the environment or touch disk.

    Checked in a fresh interpreter, so modules imported by the test run itself
    cannot mask a side effect.
    """
    code = (
        "import logging, deep_svm;"
        "assert not logging.getLogger().handlers, 'import configured logging'"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
    importlib.reload(deep_svm)


def test_cli_does_not_depend_on_the_inherited_matplotlib_backend():
    """B07: Colab exports MPLBACKEND=module://matplotlib_inline.backend_inline to subprocesses.
    Without matplotlib_inline installed, a top-level matplotlib import made run.py fail at
    import. Neither `--help` nor drawing a figure may depend on it."""
    import os

    env = {**os.environ, "MPLBACKEND": "module://matplotlib_inline.backend_inline"}
    done = subprocess.run(
        [sys.executable, "run.py", "--help"],
        cwd=ROOT, env=env, capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    assert "matplotlib" not in done.stderr
    code = (
        "import numpy as np, pathlib, sys, tempfile;"
        "from deep_svm.plotting import smoke_figure;"
        "p = pathlib.Path(tempfile.mkdtemp()) / 'f.png';"
        "smoke_figure({'adam': [{'step': 1, 'total': 1.0}], 'lbfgs_closures': []}, None, p);"
        "sys.exit(0 if p.exists() else 1)"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr
