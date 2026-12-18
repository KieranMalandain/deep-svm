#!/usr/bin/env python
"""THE verification command. One definition of "green", used by humans and CI.

    uv run python scripts/check.py            # everything
    uv run python scripts/check.py --fast     # skip the slow test marker
    uv run python scripts/check.py --fix      # let ruff repair what it can first

Why a Python script and not a Makefile: it needs nothing but uv, runs the same
on every OS, and gives humans, agents and CI one identical command. Why a
script and not four commands in a README: because four commands in a README
drift, and the fourth one gets skipped.

Exit code 0 means every gate passed. Anything else means it did not, and the
per-step output above the summary says which.

STDLIB ONLY. This must run before dependencies are installed correctly, since
one of the things it checks is whether they are.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Step:
    name: str
    cmd: list[str]
    why: str


def build_steps(*, fast: bool, fix: bool) -> list[Step]:
    steps: list[Step] = []

    if fix:
        steps.append(
            Step(
                "ruff --fix",
                ["uv", "run", "ruff", "check", "--fix", "."],
                "auto-repair lint findings before gating on them",
            )
        )
        steps.append(
            Step("ruff format", ["uv", "run", "ruff", "format", "."], "rewrite formatting")
        )

    steps += [
        Step(
            "lockfile",
            ["uv", "lock", "--check"],
            "uv.lock matches pyproject.toml — catches a dependency added without syncing",
        ),
        Step("ruff lint", ["uv", "run", "ruff", "check", "."], "lint"),
        Step(
            "ruff format",
            ["uv", "run", "ruff", "format", "--check", "."],
            "formatting is canonical",
        ),
        Step("pyrefly", ["uv", "run", "pyrefly", "check"], "static types"),
    ]

    marks = "not live and not needs_data"
    if fast:
        marks += " and not slow"
    steps.append(
        Step(
            "pytest",
            ["uv", "run", "pytest", "-q", "-m", marks],
            "tests, excluding anything needing a live system or uncommitted data",
        )
    )
    return steps


def run(step: Step) -> tuple[bool, float]:
    print(f"\n=== {step.name}  ({step.why})")
    print(f"$ {' '.join(step.cmd)}", flush=True)
    t0 = time.monotonic()
    proc = subprocess.run(step.cmd, cwd=REPO_ROOT)
    return proc.returncode == 0, time.monotonic() - t0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast", action="store_true", help="skip tests marked slow")
    parser.add_argument("--fix", action="store_true", help="run ruff's autofix first")
    args = parser.parse_args()

    if shutil.which("uv") is None:
        print(
            "uv is not on PATH. Install it (see docs/SETUP.md) — this repo does not "
            "support pip, venv, poetry or conda.",
            file=sys.stderr,
        )
        return 127

    results: list[tuple[str, bool, float]] = []
    for step in build_steps(fast=args.fast, fix=args.fix):
        ok, secs = run(step)
        results.append((step.name, ok, secs))
        # Keep going: seeing every failure in one run beats fixing them one at a
        # time, six CI runs deep.

    width = max(len(name) for name, _, _ in results)
    print("\n" + "=" * (width + 20))
    for name, ok, secs in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name:<{width}}  {secs:6.1f}s")
    print("=" * (width + 20))

    failed = [name for name, ok, _ in results if not ok]
    if failed:
        print(f"\n{len(failed)} gate(s) failed: {', '.join(failed)}")
        return 1
    print("\nAll gates passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
