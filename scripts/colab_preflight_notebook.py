# ruff: noqa: E501  (a paste-into-notebook script: long banner/table lines are deliberate)
"""B06C: first CUDA evidence from a Colab A100, driven from a browser notebook.

WHY THIS EXISTS. The `colab` CLI cannot allocate an A100/H100 right now (POST /tun/m/assign -> 503,
google-colab-cli issues #273, #282, #292), while the Colab web UI can. So Kieran opens an A100 runtime in
the browser and pastes this file, cell by cell, into notebook cells. Nothing here needs `!` or `%%bash`:
it is plain Python (subprocess), so `python -m py_compile` passes. Run it with
the runtime type set to **A100 GPU** (Runtime > Change runtime type). If the GPU is not an A100 (check
CELL 0's printout), STOP and disconnect: T4/L4 have about 1/64 fp64 throughput and would mislead.

RULES. Uploads nothing from the Mac and touches no labels, checkpoints or sealed data: it clones the public
repo at TAG (set in CELL 0; CELL 1 resolves its commit with `git ls-remote`, nothing hardcoded) and generates
everything from seeds. P10 (needs labels) is skipped. `scripts/` is
run directly, never imported.

SPLITTING. Paste each block between the `# ===== CELL n` banners into its own cell, in order. CELL 0 only
defines helpers and MUST be re-run first after any disconnect or kernel restart (it is cheap). Every later
cell is idempotent: it skips work whose `.done` marker already exists in /content/b06c, and long jobs run
detached (nohup-style, a new session) so a browser disconnect does not kill them; re-running the cell
re-attaches and waits. If the runtime itself was recycled, /content is gone: start again at CELL 0.

                      what it does                                  time (A100)   if it fails
CELL 0  helpers, nvidia-smi, torch-free GPU facts               <1 min        no GPU -> change runtime type
CELL 1  install uv, clone TAG, `uv sync --locked`          5-10 min      re-run; network errors are
                                                                              transient (3.1 GiB of wheels)
CELL 2  torch/CUDA probe in the locked env                       <1 min        see CELL 3 (fallback runs
                                                                              automatically if CUDA is unusable)
CELL 3  run.py preflight --device cuda (P0-P9; P10 skipped)       25-50 min     re-run to re-attach; read the
                                                                              printed log tail, keep going
CELL 4  timing: 20 Adam + 8 L-BFGS at chunk 2048/8192/32768      10-25 min     re-run; finished chunks are
                                                                              skipped; an OOM is a result
CELL 5  fallback torch 2.14.1+cu126 (ONLY if CELL 2 said CUDA    0 or 10-15    evidence only, never committed;
        is unusable); evidence only, scratch env                              failure is a result
CELL 6  tarball /content/b06c_results.tar.gz + one-screen summary  <1 min       re-run any time; it just repacks
A verdict in preflight.json marks CELL 3 done even when it is NO-GO (a result); a crash before one does not.
MEASURED on 2026-12-21: the whole preflight took 152 s and cost about 2.3 units in all (A100 9.59 units/h).
Total: about 45-100 min of A100 (about 5-10 compute units). Disconnect the runtime when CELL 6 is done
(Runtime > Disconnect and delete runtime) so it stops billing.

DOWNLOAD the tarball: Files pane (folder icon, left) > /content > right-click b06c_results.tar.gz >
Download; or run in a cell:
    from google.colab import files; files.download("/content/b06c_results.tar.gz")
Send it to Kieran's agent session; it writes the result file from it.
"""

# ===== CELL 0: helpers + GPU facts (<1 min). Re-run FIRST after any disconnect =====
import glob
import json
import os
import pathlib
import shlex
import subprocess
import tarfile
import time

ROOT = pathlib.Path("/content/b06c")
RES = ROOT / "results"
REPO = ROOT / "deep-svm"
TAG = "v1.4.0rc1"  # any pinned tag of the public repo; the expected commit is resolved from it in CELL 1
URL = "https://github.com/KieranMalandain/deep-svm"
UVBIN = str(pathlib.Path.home() / ".local/bin")
VENV = str(ROOT / "venv")
ENV = {
    **os.environ,
    "PATH": f"{UVBIN}:{os.environ['PATH']}",
    "UV_PROJECT_ENVIRONMENT": VENV,
    "UV_CACHE_DIR": str(ROOT / "uv-cache"),
    "UV_LINK_MODE": "copy",
    "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
    "OMP_NUM_THREADS": "4",
    # Colab exports a notebook-only matplotlib backend; `import matplotlib` in our venv rejects it.
    "MPLBACKEND": "Agg",
}
ROOT.mkdir(parents=True, exist_ok=True)
RES.mkdir(parents=True, exist_ok=True)


def sh(cmd, cwd=None, log=None, check=True, env=None):
    """Run a shell line, echo and optionally tee it to a log file under RES."""
    print(f"$ {cmd}", flush=True)
    p = subprocess.run(
        cmd,
        shell=True,
        cwd=cwd,
        env=env or ENV,
        text=True,
        capture_output=True,
        executable="/bin/bash",
    )
    out = (p.stdout or "") + (p.stderr or "")
    print(out[-4000:], flush=True)
    if log:
        with open(RES / log, "a") as f:
            f.write(f"$ {cmd}\n{out}\n[exit {p.returncode}]\n")
    if check and p.returncode != 0:
        raise RuntimeError(f"failed (exit {p.returncode}): {cmd}")
    return p


def done(name):
    return (RES / f"{name}.done").exists()


def mark(name, payload=""):
    (RES / f"{name}.done").write_text(payload or time.strftime("%F %T"))


def run_detached(name, cmd, cwd, poll_s=30, max_wait_s=3 * 3600):
    """Run `cmd` in a new session writing RES/<name>.log and <name>.rc; re-attach if already running."""
    rc, log, pid = RES / f"{name}.rc", RES / f"{name}.log", RES / f"{name}.pid"
    if rc.exists():
        return int(rc.read_text())
    alive = False
    if pid.exists():
        try:
            os.kill(int(pid.read_text()), 0)
            alive = True
        except OSError:
            alive = False
    proc = None
    if not alive:
        wrapped = f"({cmd}) > {shlex.quote(str(log))} 2>&1; echo $? > {shlex.quote(str(rc))}"
        proc = subprocess.Popen(
            ["bash", "-c", wrapped],
            cwd=cwd,
            env=ENV,
            start_new_session=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        pid.write_text(str(proc.pid))
        print(f"started {name} (pid {proc.pid}); log {log}")

    def running():
        if proc is not None:
            return proc.poll() is None  # also reaps the child
        try:
            os.kill(int(pid.read_text()), 0)
            return True
        except OSError:
            return False

    t0 = time.time()
    while not rc.exists():
        if time.time() - t0 > max_wait_s:
            print("still running after the wait limit; re-run this cell to re-attach")
            return None
        if not running():
            time.sleep(2)
            if rc.exists():
                break
            print(
                "process ended without an exit code (runtime restart?): delete the .pid file, re-run"
            )
            return None
        time.sleep(poll_s)
        tail = log.read_text().splitlines()[-1:] if log.exists() else []
        print(f"[{time.time() - t0:5.0f}s] {tail[0][:150] if tail else ''}", flush=True)
    return int(rc.read_text())


smi = sh("nvidia-smi", log="nvidia_smi.txt", check=False)
sh(
    "nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader",
    log="gpu_facts.txt",
    check=False,
)
sh(
    "ldd --version | head -1; nproc; python3 --version; cat /etc/os-release | head -2",
    log="host_facts.txt",
    check=False,
)
gpu_line = sh("nvidia-smi --query-gpu=name --format=csv,noheader", check=False).stdout.strip()
print("\nGPU:", gpu_line)
if "A100" not in gpu_line and "H100" not in gpu_line:
    raise SystemExit(
        "NOT an A100/H100: change the runtime type and start again (fp64 timings would mislead)"
    )

# ===== CELL 1: uv, clone at the tag, locked sync (5-10 min) =====
if not done("cell1"):
    if not (pathlib.Path(UVBIN) / "uv").exists():
        sh("curl -LsSf https://astral.sh/uv/install.sh | sh", log="setup.log")
    sh("uv --version", log="setup.log")
    if not REPO.exists():
        sh(f"git clone --depth 1 --branch {TAG} {URL} {REPO}", log="setup.log")
    sha = sh("git rev-parse HEAD", cwd=REPO).stdout.strip()
    print("HEAD:", sha)
    # The peeled line (^{}) is the commit an annotated tag points to; a lightweight tag has only the plain line.
    ls = sh(f"git ls-remote {URL} refs/tags/{TAG} 'refs/tags/{TAG}^{{}}'").stdout.split()
    refs = {ls[i + 1]: ls[i] for i in range(0, len(ls) - 1, 2)}
    expect = refs.get(f"refs/tags/{TAG}^{{}}") or refs.get(f"refs/tags/{TAG}")
    assert expect, f"tag {TAG} not found on the remote"
    assert sha == expect, (
        f"tag {TAG} is {expect} on the remote but the clone is {sha}: STOP and tell Kieran"
    )
    sh("git status --short", cwd=REPO, log="setup.log")
    sh("uv sync --locked", cwd=REPO, log="setup.log")
    (RES / "commit.txt").write_text(sha + "\n")
    mark("cell1")
print("CELL 1 done:", (RES / "commit.txt").read_text().strip())

# ===== CELL 2: torch/CUDA probe in the locked environment (<1 min) =====
PROBE = (
    "import json,torch;d={'torch':torch.__version__,'cuda_build':torch.version.cuda,"
    "'available':torch.cuda.is_available()};\n"
    "d['device']=torch.cuda.get_device_name(0) if d['available'] else None\n"
    "d['capability']=list(torch.cuda.get_device_capability(0)) if d['available'] else None\n"
    "d['mem_gb']=round(torch.cuda.get_device_properties(0).total_memory/2**30,1) if d['available'] else None\n"
    "if d['available']:\n"
    "    x=torch.randn(2048,2048,dtype=torch.float64,device='cuda');torch.cuda.synchronize();"
    "d['fp64_matmul_ok']=bool(torch.isfinite(x@x).all())\n"
    "print(json.dumps(d))"
)
if not done("cell2"):
    (RES / "probe.py").write_text(PROBE)
    p = sh(
        f"uv run --frozen --no-sync python {RES / 'probe.py'}",
        cwd=REPO,
        check=False,
        log="torch_probe.txt",
    )
    probe_line = [ln for ln in p.stdout.splitlines() if ln.startswith("{")]
    probe = (
        json.loads(probe_line[-1]) if probe_line else {"available": False, "error": p.stderr[-500:]}
    )
    (RES / "torch_probe.json").write_text(json.dumps(probe, indent=2))
    mark("cell2")
probe = json.loads((RES / "torch_probe.json").read_text())
print(probe)
CUDA_OK = bool(probe.get("available"))
if not CUDA_OK:
    print(
        "torch 2.16.0 cannot use the GPU here: CELL 3/4 will fail by design; run CELL 5 (fallback evidence)"
    )

# ===== CELL 3: the A06 preflight on CUDA, off Slurm (25-50 min) =====
# No --partition-max (there is no partition), --lead-seconds left at 600 (informational off Slurm),
# no --labels (P10 needs labels, which never leave the Mac). Slurm-only checks will SKIP/WARN/FAIL:
# keep whatever it prints; do not edit anything.
if CUDA_OK and not done("cell3"):
    (ROOT / "preflight").mkdir(exist_ok=True)
    (ROOT / "runs").mkdir(exist_ok=True)
    cmd = (
        "uv run --frozen --no-sync python run.py preflight --device cuda "
        f"--out {ROOT / 'preflight'} --run-dir-parent {ROOT / 'runs'} --p7-budget-s 900"
    )
    rc = run_detached("preflight", cmd, REPO)
    print("preflight exit code:", rc)
    # A verdict (GO or NO-GO, any exit code) is a result; a crash before one is not: clear the
    # run state so that re-running this cell runs the preflight again.
    pj = ROOT / "preflight" / "preflight.json"
    has_verdict = pj.exists() and "final" in json.loads(pj.read_text())
    if rc is not None and has_verdict:
        mark("cell3")
    elif rc is not None:
        for ext in ("rc", "pid"):
            (RES / f"preflight.{ext}").unlink(missing_ok=True)
        print("no verdict in preflight.json: read the log tail below, fix, then re-run this cell")
if (RES / "preflight.log").exists():
    print("\n".join((RES / "preflight.log").read_text().splitlines()[-60:]))


# ===== CELL 4: timing at chunk 2048 / 8192 / 32768 (10-25 min) =====
# Temporary copies of config/baseline_b.yaml (device cuda, 20 Adam updates, 8 L-BFGS iterations,
# segment 4). A copy never overwrites the committed config. Warm-up (first Adam updates) is included
# in the per-update figure; the L-BFGS figure is closures only. An OOM at a chunk is a result.
def timing_config(path):
    text = (REPO / "config/baseline_b.yaml").read_text()
    out, section = [], None
    for line in text.splitlines():
        s = line.strip()
        if line and not line.startswith(" ") and not line.startswith("#"):
            section = s.split(":")[0]
        if section == "adam" and s.startswith("steps:"):
            line = "  steps: 20"
        elif section == "lbfgs" and s.startswith("iterations:"):
            line = "  iterations: 8"
        elif section == "lbfgs" and s.startswith("segment:"):
            line = "  segment: 4"
        out.append(line)
    pathlib.Path(path).write_text("\n".join(out) + "\n")


def peak_mb(obj):
    best = 0.0
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "gpu_peak_mb" and isinstance(v, (int, float)):
                best = max(best, float(v))
            else:
                best = max(best, peak_mb(v))
    elif isinstance(obj, list):
        for v in obj:
            best = max(best, peak_mb(v))
    return best


if CUDA_OK:
    cfg = ROOT / "timing_b.yaml"
    timing_config(cfg)
    for chunk in (2048, 8192, 32768):
        name = f"timing_{chunk}"
        if done(name):
            continue
        out = ROOT / "runs" / name
        if out.exists():
            sh(f"rm -rf {out}")
        cmd = f"uv run --frozen --no-sync python run.py train --config {cfg} --out {out} --chunk-size {chunk}"
        t0 = time.time()
        rc = run_detached(name, cmd, REPO, poll_s=15)
        wall = time.time() - t0
        row = {"chunk": chunk, "exit": rc, "wall_s_incl_setup": round(wall, 1)}
        sj = out / "summary.json"
        if rc == 0 and sj.exists():
            s = json.loads(sj.read_text())
            hist = out / "history.json"
            row.update(
                adam_steps=s["adam_steps"],
                adam_s=s["wall"]["adam_s"],
                s_per_adam_update=s["wall"]["adam_s"] / s["adam_steps"],
                lbfgs_iterations=s["lbfgs"]["iterations"],
                closures=s["lbfgs"]["closure_evaluations"],
                lbfgs_s=s["wall"]["lbfgs_s"],
                s_per_closure=s["wall"]["lbfgs_s"] / max(1, s["lbfgs"]["closure_evaluations"]),
                peak_gpu_mb=peak_mb(s)
                or (peak_mb(json.loads(hist.read_text())) if hist.exists() else 0.0),
                setup_s=s["wall"].get("setup_s"),
            )
            (RES / f"summary_{chunk}.json").write_text(json.dumps(s, indent=1))
        elif (out / "oom.json").exists():
            row["oom"] = json.loads((out / "oom.json").read_text())
            (RES / f"oom_{chunk}.json").write_text(json.dumps(row["oom"], indent=1))
        (RES / f"{name}_row.json").write_text(json.dumps(row, indent=1))
        print(row)
        if rc == 0 or "oom" in row:  # an OOM is a result; any other failure is re-run next time
            mark(name)
        else:
            for ext in ("rc", "pid"):
                (RES / f"{name}.{ext}").unlink(missing_ok=True)
            print(
                f"chunk {chunk} failed (exit {rc}): see {RES / (name + '.log')}; re-run this cell"
            )

# ===== CELL 5: torch 2.14.1+cu126 fallback, ONLY if CELL 2 found CUDA unusable (0 or 10-15 min) =====
# Evidence only, in a scratch env on this VM; never committed, no pyproject/lock change.
if not CUDA_OK and not done("cell5"):
    fb = str(ROOT / "venv_fallback")
    env = {**ENV, "UV_PROJECT_ENVIRONMENT": fb}
    sh("uv sync --locked", cwd=REPO, env=env, log="fallback.log", check=False)
    sh(
        "uv pip install --reinstall 'torch==2.14.1' --index-url https://download.pytorch.org/whl/cu126 "
        "--extra-index-url https://pypi.org/simple",
        cwd=REPO,
        env=env,
        log="fallback.log",
        check=False,
    )
    sh(
        f"uv run --frozen --no-sync python {RES / 'probe.py'}",
        cwd=REPO,
        env=env,
        log="fallback.log",
        check=False,
    )
    sm = ROOT / "smoke_gpu.yaml"
    sm.write_text(
        (REPO / "config/training_smoke.yaml").read_text().replace("device: cpu", "device: cuda")
    )
    sh(f"rm -rf {ROOT / 'runs' / 'fb_smoke'}")
    sh(
        f"uv run --frozen --no-sync python run.py train --config {sm} --out {ROOT / 'runs' / 'fb_smoke'}",
        cwd=REPO,
        env=env,
        log="fallback.log",
        check=False,
    )
    mark("cell5")


# ===== CELL 6: results tarball + one-screen summary (<1 min; safe to re-run) =====
def summarise():
    lines = ["==== B06C summary ===="]
    lines.append(
        f"commit: {(RES / 'commit.txt').read_text().strip() if (RES / 'commit.txt').exists() else '?'}"
    )
    pr = RES / "torch_probe.json"
    lines.append(f"probe: {pr.read_text().replace(chr(10), ' ') if pr.exists() else 'not run'}")
    pj = ROOT / "preflight" / "preflight.json"
    if pj.exists():
        rep = json.loads(pj.read_text())
        lines.append(f"preflight final: {rep.get('final', '(partial: crashed or still running)')}")
        for r in rep.get("rows", []):
            lines.append(
                f"  [{r['status']:4}] {r['id']:<4} {r['name'][:55]} | {r.get('measured', '')[:60]}"
            )
    for chunk in (2048, 8192, 32768):
        rp = RES / f"timing_{chunk}_row.json"
        if rp.exists():
            r = json.loads(rp.read_text())
            if "s_per_adam_update" in r:
                f = (5000 * 1.08) * r["s_per_closure"] / 3600
                lines.append(
                    f"  chunk {chunk:>6}: {r['s_per_adam_update']:.4f} s/update, "
                    f"{r['s_per_closure']:.4f} s/closure, peak {r['peak_gpu_mb']:.0f} MB, "
                    f"5000 it x1.08 closures ~ {f:.2f} h L-BFGS"
                )
            else:
                lines.append(f"  chunk {chunk:>6}: {json.dumps(r)[:200]}")
    return "\n".join(lines)


text = summarise()
(RES / "summary.txt").write_text(text + "\n")
print(text)
tgz = "/content/b06c_results.tar.gz"
with tarfile.open(tgz, "w:gz") as t:
    for p in sorted(glob.glob(str(RES / "*"))):
        t.add(p, arcname="b06c/results/" + os.path.basename(p))
    for extra in (ROOT / "preflight").glob("*"):
        if extra.suffix in (".json", ".txt"):
            t.add(str(extra), arcname="b06c/preflight/" + extra.name)
    for sj in (ROOT / "runs").glob("*/summary.json"):
        t.add(str(sj), arcname=f"b06c/runs/{sj.parent.name}/summary.json")
print(
    f"\nwrote {tgz} ({os.path.getsize(tgz) / 1e6:.1f} MB). Download it (see header), then disconnect the runtime."
)
