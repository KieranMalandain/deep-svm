# Setup

Clone to green tests on a new machine. About 15 minutes, most of it waiting on
downloads.

## 1. Tools (once per machine)

Install these from their official pages:

| Tool | Why | Install |
| --- | --- | --- |
| git | version control | <https://git-scm.com/downloads> |
| GitHub CLI (`gh`) | auth, PRs, repo creation | <https://cli.github.com/> |
| uv | Python, the venv and every dependency | <https://docs.astral.sh/uv/getting-started/installation/> |
| VS Code (optional) | editor with the recommended extensions | <https://code.visualstudio.com/> |

Open a **new** terminal afterwards so `PATH` updates. Verify:

```bash
git --version
gh --version
uv --version
```

You do **not** install Python yourself. `uv` reads `.python-version` and fetches
the interpreter this repo pins. That is the point of the pin: the same minor
version on every machine, so a wheel that exists for only one of them cannot
fail somewhere else months from now.

## 2. Authenticate with GitHub

```bash
gh auth login          # choose HTTPS
gh auth setup-git      # gh becomes git's credential helper
gh auth status
```

## 3. Clone and sync

```bash
git clone https://github.com/KieranMalandain/deep-svm.git
cd deep-svm
uv sync --locked
uv run pre-commit install
```

`uv sync` creates `.venv/` and installs exactly what `uv.lock` pins. **Never
activate the venv manually and never use `pip`** — mixing tools is how lockfiles
drift, and a drifted lockfile means "works on my machine" is no longer evidence.

## 4. Verify

```bash
uv run python scripts/check.py
```

That is the gate. It runs the lockfile check, ruff lint, ruff format, pyrefly and
pytest, and prints a pass/fail table. CI runs the same script, plus a
runtime-only import check and a gitleaks scan — so a red result here is always
red there, and a green one almost always green.

Then run the nine-case Heston reference check. It needs the committed
configuration and runs on CPU:

```bash
uv run python run.py reference
```

Validation arrays, labels and checkpoints are not in git; [CLI](CLI.md) says which commands need them.

## 5. Editor

Open the folder in VS Code and accept the recommended extensions
(`.vscode/extensions.json`). Ruff formats on save; pyrefly reports types inline.
If VS Code picks the wrong interpreter, choose the one inside `.venv/`.

## Where to put the repo and run outputs

The maintainer's checkout sits under `~/Documents`, which syncs to iCloud. Long runs write to
`~/deep-svm-runs/` (outside iCloud) via `OUT_ROOT` (see [CLI](CLI.md)). The checkout is planned to move out
of `~/Documents` later. GPU runs (Colab A100, Bouchet) do not use a local checkout: see
[the GPU runbook](BOUCHET_HPC.md).

## Maintenance

```bash
uv sync --locked                 # match the lockfile after pulling
uv add polars                    # add a runtime dependency (read §3.2 first)
uv add --dev pytest-cov          # add a dev dependency
uv lock --upgrade-package polars # bump one package, then run the gate
uv run pre-commit run --all-files
```

A `uv.lock` change is a reviewable event: it goes in its own commit with a note
on why, and is never hand-edited.

## Troubleshooting

**`uv: command not found` after installing.** You are in the old shell. Open a
new one.


**`ruff format --check` fails in CI but passes locally.** Line endings. Confirm
`.gitattributes` is present and run `git add --renormalize .`.

**pre-commit blocks a commit citing gitleaks on `uv.lock`.** The lockfile's
SHA256 hashes read as high-entropy secrets. `uv.lock` is already excluded in
`.pre-commit-config.yaml`; if you are seeing this, the exclusion was removed —
restore it rather than passing `--no-verify`.

**`UnicodeEncodeError` when printing a frame.** The terminal is not UTF-8. Set
`PYTHONUTF8=1` in your shell profile (CI sets it too) and open a new terminal.

**A test is skipped with "needs data".** Correct. Tests marked `needs_data` or
`live` require a real store or a live external system and are excluded from the
gate by design.

**If pytest cannot import deep_svm**, run `uv sync --locked --reinstall-package deep-svm`
and verify with `uv run python -c "import deep_svm; print(deep_svm.__file__)"`.
On macOS, inspect `ls -lO .venv/lib/python3.11/site-packages/*deep*.pth`.
Python skips hidden path files. If the editable file points to this checkout's
src directory and has the hidden flag, clear that flag on that file only with
`chflags nohidden .venv/lib/python3.11/site-packages/_editable_impl_deep_svm.pth`.
Rerun the gate. A clean clone should need no such repair.

If the flag returns, use a fresh uv-managed location outside the affected tree
in the same shell. This leaves the checkout and the existing environment intact.

```bash
export UV_PROJECT_ENVIRONMENT="$(mktemp -d)/deep-svm"
uv sync --locked
uv run python scripts/check.py
```
