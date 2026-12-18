"""deep_svm — deep-svm is a physics-informed deep operator network
for O(1) option pricing under the Heston stochastic volatility model (SVM)

Layout discipline (REPO_BUILD_GUIDE §4.1):
  src/  is imported and tested. NEVER run directly.
  scripts/ is run directly. NEVER imported.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

__all__ = ["__version__"]

# The version lives in ONE place, pyproject.toml. Reading it from the installed
# metadata means a version tag, the package and this attribute cannot disagree.
try:
    __version__ = version("deep-svm")
except PackageNotFoundError:  # running from a source tree that was never installed
    __version__ = "0+unknown"
