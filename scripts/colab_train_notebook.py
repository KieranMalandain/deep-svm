# ruff: noqa: E501  (a paste-into-notebook script: long banner/table lines are deliberate)
"""B09: unattended Phase B training on a browser Colab A100 or G4: everything on Drive, then the VM ends itself.

KEEP THE BROWSER TAB OPEN. Colab Pro does not guarantee that a notebook keeps executing with the tab
closed or the laptop asleep. Start it, approve the Drive mount, keep the tab open, and walk away from the
SCREEN (not from the tab). If the tab or the runtime does die, see "AFTER A DISCONNECT" below.

WHY THIS EXISTS. The `colab` CLI cannot allocate an A100 (google-colab-cli issues #273, #282, #292) but the web UI can, so this is
a paste-in script, like `scripts/colab_preflight_notebook.py` (proven on a browser A100 at v0.3.0rc2). It is plain
Python (subprocess), so `python -m py_compile` passes. Set the runtime type to **A100 GPU** first; if Colab has none free,
**G4 GPU** (RTX PRO 6000 Blackwell). L4 and T4 are refused: their float64 rate is a quarter or less of the G4's.

HOW. Paste each block between the `# ===== CELL n` banners into its own notebook cell, in order:

  CELL 1  Drive mount ALONE (you approve it here, interactively), then a writable check.
  CELL 2  Settings you edit by hand: TAG, RUNS, DRIVE_DIR, CHUNK, AUTO_STOP, KEEP, ALLOWED_GPUS.
  CELL 3  Everything else, unattended, to the end: GPU check, clone TAG and verify its commit, `uv sync --locked`,
          then for each run: train (foreground, throttled log tail) while a background thread copies EVERY new or
          changed file of the run directory to Drive; at the end of each run sync again, sha256-verify every file
          against Drive, and only then write `DONE`. After the last run: `MANIFEST.json`, `drive.flush_and_unmount()`,
          then `google.colab.runtime.unassign()` (the VM, its disk and the billing end).

WHAT LANDS ON DRIVE (DRIVE_DIR):  <run>/ (every checkpoint, summary.json, history.json, train.log, any oom.json, DONE,
STATUS.json and HARDWARE.json: the GPU models it ran on), `_session/` (driver log, nvidia-smi, torch probe, fp64 rate, commit), and `MANIFEST.json` (path, bytes, sha256 of
every file). `runtime.unassign()` destroys the VM disk, so anything not on Drive is lost: the run directory lives on the
VM's local disk (/content/runs) because training on the Drive FUSE mount is slow and unsafe, and is copied across.

THE ORDER THAT PROTECTS THE DATA. unassign is called at most once, and only after: every run directory and `_session`
passed a sha256 check against a re-read of the Drive copy (a failed file is re-copied and re-checked; if it still fails,
the runtime is LEFT UP with a loud warning), MANIFEST.json was written and cross-checked, and flush_and_unmount returned
without an exception. A crash, a non-zero exit or an OOM still goes through all of that, then ends the runtime, so a
failure at 2 a.m. does not bill for hours; such a run is never marked DONE (STATUS.json says what happened). The driver
stops at the first failed run (a second run on the same hardware would likely fail the same way). If YOU interrupt the
cell (stop button) it syncs and verifies but does NOT unmount or unassign: you are present.

EXPECTED COST. A100 is 9.59 units/h. An Eq. 10 run took about 36 min (6-7 units) and the V2-B run 44 min (about 7 units);
the default three runs: about 2 h 15 min and 21-22 units. About 2 GB per run stays on Drive (1.9 GB measured):
check you have the space. Copy time and bytes are measured and recorded in MANIFEST.json.
G4 is NOT measured: an estimate is 1 to 2.5 h a run. The driver prints the float64 rate before the first run and, after the
second L-BFGS segment of each run, that run's projected hours (units only for the A100, whose rate is known).

AFTER A DISCONNECT (tab closed, runtime recycled, Drive unmounted): open a fresh A100 or G4 runtime and re-run CELLS 1-3. A run
with a DONE marker on Drive is skipped; a run without one is resumed from its ckpt_latest.pt on Drive (`--resume-latest`)
with its checkpoints, history and train.log restored first. Resuming is bit-compatible with an uninterrupted run on the
same GPU model (A04/B06C: P5 resumes pass at the documented tolerance); across models it is not checked, so the driver logs
it and DONE says `mixed_hardware`. If Drive already holds a full run, nothing is retrained.

FETCH on the Mac: `scripts/fetch_colab_runs.sh` (docs/BOUCHET_HPC.md section 10) copies DRIVE_DIR into
~/deep-svm-runs/colab/<TAG>/ and checks every sha256 against MANIFEST.json. Then B05 evaluates there.

RULES. Uploads nothing from the Mac and touches no labels, validation data or sealed inputs: it clones the public repo at
TAG and generates all data from seeds. `scripts/` is run directly, never imported (the tests load the cells by path).
"""

# ===== CELL 1: mount Google Drive, and nothing else. You approve the pop-up here. =====
from google.colab import drive  # pyrefly: ignore [missing-import]  (exists only on Colab)

drive.mount("/content/drive")
import os
import pathlib
import uuid

_probe = pathlib.Path("/content/drive/MyDrive") / f".deep_svm_write_check_{uuid.uuid4().hex}"
_probe.write_text("ok")
assert _probe.read_text() == "ok"
_probe.unlink()
print("Drive is mounted and writable:", os.listdir("/content/drive/MyDrive")[:5])

# ===== CELL 2: settings. Edit by hand, then run. =====
# TAG: a pinned tag of the PUBLIC repo that contains every config in RUNS. v1.4.0rc1 is the first tag with
# config/baseline_b_iv.yaml (roadmap v1.4) and the seed-29/43 configs of V2-B.
TAG = "v1.4.0rc1"
# RUNS: committed config paths, relative to the repo root, run in this order. Each needs a distinct file name.
# This session: v1.4 at seed 17, then V2-B at seeds 29 and 43.
RUNS = [
    "config/baseline_b_iv.yaml",
    "config/baseline_b_bs_s29.yaml",
    "config/baseline_b_bs_s43.yaml",
]
# Older runs. To repeat one, set BOTH lines, so TAG (and with it DRIVE_DIR) names the code that made it:
# the V2-B run at seed 17 (Black-Scholes base, Q-B03):
# TAG = "v0.3.0rc4"
# RUNS = ["config/baseline_b_bs.yaml"]
# the Eq. 10 pair at seed 17 (v0.3.0rc2 has these configs but not this driver):
# TAG = "v0.3.0rc3"
# RUNS = ["config/baseline_r.yaml", "config/baseline_b.yaml"]
# the Eq. 10 replicates:
# TAG = "v0.3.0rc3"
# RUNS = ["config/baseline_r_s29.yaml", "config/baseline_b_s29.yaml", "config/baseline_r_s43.yaml", "config/baseline_b_s43.yaml"]
# DRIVE_DIR: everything is kept here (created if missing). One folder per TAG keeps results from mixing.
DRIVE_DIR = f"/content/drive/MyDrive/deep-svm-runs/{TAG}/"
CHUNK = 65536  # the preflight's choice (B06C: about 0.31 s/closure at 65,536)
AUTO_STOP = True  # True: end the runtime after a verified sync (billing stops). False: leave it up.
# KEEP: "all" (default; recommended) copies every checkpoint. A list of fnmatch patterns such as
# ["ckpt_final.pt", "ckpt_adam_end.pt", "ckpt_lbfgs_*0.pt"] is opt-in; ckpt_latest.pt, ckpt_final.pt and every
# non-checkpoint file are always copied.
KEEP = "all"
# ALLOWED_GPUS: the driver trains only if the GPU's name contains one of these (case ignored). "RTX PRO 6000" is
# Colab's G4, for when no A100 is free. Do not add L4 or T4: their float64 is too slow for this work.
ALLOWED_GPUS = ["A100", "H100", "RTX PRO 6000"]

# ===== CELL 3: unattended: set up, train every run, sync, verify, manifest, unmount, unassign =====
import fnmatch
import hashlib
import json
import os
import pathlib
import re
import shlex
import shutil
import subprocess
import threading
import time
import traceback

SYNC_INTERVAL_S = 30.0  # background copy pass
SETTLE_S = (
    3.0  # a background pass skips files written in the last few seconds (the final pass does not)
)
LOG_TAIL_EVERY_S = 60.0  # at most one training log line per minute reaches the cell output
URL = "https://github.com/KieranMalandain/deep-svm"
RUNS_LOCAL = (
    "/content/runs"  # the VM's local disk: destroyed by unassign, hence everything is copied
)
WORK = "/content/b09"
ALWAYS_KEPT = ("ckpt_latest.pt", "ckpt_final.pt")
# CELL 2 sets ALLOWED_GPUS; this is what applies if an older pasted CELL 2 does not.
DEFAULT_ALLOWED_GPUS = ("A100", "H100", "RTX PRO 6000")
UNITS_PER_HOUR = {"A100": 9.59}  # measured (B05/B06C). No other GPU's rate has been measured here.
# float64 matmul, warm-up then 4 timed products (about 0.55 TFLOP). The process exits, so no GPU memory is held.
FP64_PROBE = (
    "import time,torch;n=4096;a=torch.rand(n,n,dtype=torch.float64,device='cuda');a@a;torch.cuda.synchronize();"
    "t=time.perf_counter();[a@a for _ in range(4)];torch.cuda.synchronize();"
    "print(8*n**3/(time.perf_counter()-t)/1e12)"
)
RESTORE_SKIP = (
    "DONE",
    "STATUS.json",
    "HARDWARE.json",
)  # Drive-only markers: never restored to the local run directory
STATUS_BY_EXIT = {0: "done", 3: "oom", 75: "interrupted"}


# ---- pure logic: no Colab, no GPU, no network. The tests drive these with a temp dir standing in for Drive ----
def sha256_file(path, block=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(block):
            h.update(chunk)
    return h.hexdigest()


def is_kept(rel, keep="all"):
    """Whether run-directory file REL is copied. Temp names (the trainer's `.tmp`, our `.copying`) never are."""
    name = pathlib.PurePosixPath(rel).name
    if name.endswith((".tmp", ".copying")):
        return False
    if keep == "all" or not name.startswith("ckpt_"):
        return True
    return name in ALWAYS_KEPT or any(fnmatch.fnmatch(name, pat) for pat in keep)


def list_files(root, keep="all"):
    """Relative POSIX paths of every regular file under ROOT that is to be kept, sorted."""
    root = pathlib.Path(root)
    if not root.is_dir():
        return []
    rels = (p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())
    return sorted(r for r in rels if is_kept(r, keep))


def atomic_copy(src, dst):
    """Copy SRC to DST so DST is never half-written: temp name in the same directory, then rename."""
    src, dst = pathlib.Path(src), pathlib.Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".copying")
    shutil.copyfile(src, tmp)
    tmp.replace(dst)
    return dst.stat().st_size


def atomic_write_json(path, obj):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".copying")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")
    tmp.replace(path)


def run_stems(runs):
    """Run-directory names from config paths (the file stem); refuses duplicates and empty lists."""
    stems = [pathlib.PurePosixPath(r).stem for r in runs]
    if not stems or len(set(stems)) != len(stems):
        raise ValueError(f"RUNS needs one or more configs with distinct file names: {list(runs)}")
    if any(s.startswith("_") or not s for s in stems):
        raise ValueError(f"run names may not start with an underscore: {stems}")
    return stems


def plan_run(drive_run):
    """'skip' (DONE marker on Drive), 'resume' (a ckpt_latest.pt there, no DONE) or 'fresh'."""
    drive_run = pathlib.Path(drive_run)
    if (drive_run / "DONE").is_file():
        return "skip"
    if (drive_run / "ckpt_latest.pt").is_file():
        return "resume"
    return "fresh"


def restore_from_drive(drive_run, local_run):
    """Bring a half-finished run back to local disk: ckpt_latest.pt plus every non-checkpoint file (history, train.log).

    Older named checkpoints stay on Drive only: `--resume-latest` needs just ckpt_latest.pt, and the syncer
    never deletes anything on Drive. Returns the relative paths restored.
    """
    drive_run, local_run = pathlib.Path(drive_run), pathlib.Path(local_run)
    out = []
    for rel in list_files(drive_run):
        name = pathlib.PurePosixPath(rel).name
        if name in RESTORE_SKIP or (name.startswith("ckpt_") and name != "ckpt_latest.pt"):
            continue
        atomic_copy(drive_run / rel, local_run / rel)
        out.append(rel)
    return out


class Syncer:
    """Copies every new or changed kept file of LOCAL to DRIVE, atomically; remembers what it copied."""

    def __init__(self, local, drive, keep="all", settle_s=SETTLE_S):
        self.local, self.drive = pathlib.Path(local), pathlib.Path(drive)
        self.keep, self.settle_s = keep, settle_s
        self.sig = {}  # rel -> (size, mtime_ns) of the source when last copied
        self.copy_s = 0.0
        self.copy_bytes = 0
        self.files_copied = 0

    def sync_once(self, final=False, force=()):
        """One pass. The final pass copies even files written a moment ago; FORCE re-copies named files anyway."""
        copied = 0
        now = time.time()
        for rel in list_files(self.local, self.keep):
            src = self.local / rel
            st = src.stat()
            sig = (st.st_size, st.st_mtime_ns)
            if not final and now - st.st_mtime < self.settle_s:
                continue
            if self.sig.get(rel) == sig and rel not in force:
                continue
            t0 = time.time()
            atomic_copy(src, self.drive / rel)
            self.copy_s += time.time() - t0
            self.copy_bytes += st.st_size
            self.files_copied += 1
            self.sig[rel] = sig
            copied += 1
        return copied


class BackgroundSync:
    """Runs Syncer.sync_once every INTERVAL_S in a thread until stop(); an error is recorded, never fatal."""

    def __init__(self, syncer, interval_s=SYNC_INTERVAL_S, log=print):
        self.syncer, self.interval_s, self.log = syncer, interval_s, log
        self.errors = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        while not self._stop.wait(self.interval_s):
            try:
                self.syncer.sync_once()
            except Exception as exc:  # the final sync_and_verify is what decides; log and go on
                self.errors.append(repr(exc))
                self.log(f"background sync error (will be retried): {exc!r}")

    def start(self):
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        self._thread.join()


def verify_run(local, drive, keep="all"):
    """sha256 of every kept local file against a re-read of the Drive copy.

    Returns (problems, shas): problems are (relative path, reason), shas maps path -> sha256.
    """
    local, drive = pathlib.Path(local), pathlib.Path(drive)
    problems, shas = [], {}
    for rel in list_files(local, keep):
        mine = sha256_file(local / rel)
        shas[rel] = mine
        theirs = drive / rel
        if not theirs.is_file():
            problems.append((rel, "missing on Drive"))
        elif theirs.stat().st_size != (local / rel).stat().st_size:
            problems.append((rel, "size differs"))
        elif sha256_file(theirs) != mine:
            problems.append((rel, "sha256 differs"))
    return problems, shas


def sync_and_verify(syncer, attempts=3, log=print):
    """Final sync, then verify; failed files are force re-copied and re-verified. Returns (ok, shas)."""
    problems, shas = [], {}
    force = ()
    for attempt in range(1, attempts + 1):
        try:
            syncer.sync_once(final=True, force=force)
            problems, shas = verify_run(syncer.local, syncer.drive, syncer.keep)
        except (
            OSError
        ) as exc:  # Drive full, FUSE hiccup: a failed attempt, never a reason to skip the check
            problems, shas = [("<copy>", f"{exc!r}")], {}
        if not problems:
            return True, shas
        log(f"verify attempt {attempt}/{attempts}: {len(problems)} problem(s): {problems[:5]}")
        force = tuple(rel for rel, _ in problems)
    return False, shas


def classify(rc):
    return STATUS_BY_EXIT.get(rc, "crashed" if rc is None else "failed")


def build_manifest(drive_dir, stems, extra=None):
    """Every file of every run (and _session) as it is on Drive: path, bytes, sha256 of a fresh re-read."""
    drive_dir = pathlib.Path(drive_dir)
    files = []
    for name in (*stems, "_session"):
        for rel in list_files(drive_dir / name):
            p = drive_dir / name / rel
            files.append(
                {"path": f"{name}/{rel}", "bytes": p.stat().st_size, "sha256": sha256_file(p)}
            )
    return {"format": 1, "files": files, **(extra or {})}


def cross_check(manifest, local_shas):
    """Manifest hashes of Drive files against the local hashes taken this session: list of (path, reason)."""
    by_path = {f["path"]: f["sha256"] for f in manifest["files"]}
    problems = []
    for path, sha in local_shas.items():
        if path not in by_path:
            problems.append((path, "not in manifest"))
        elif by_path[path] != sha:
            problems.append((path, "manifest sha256 differs from the local file"))
    return problems


def pick_tag_commit(ls_remote_output, tag):
    """The commit a tag points to from `git ls-remote URL refs/tags/TAG refs/tags/TAG^{}`: the peeled line wins."""
    plain = peeled = None
    for line in ls_remote_output.splitlines():
        parts = line.split()
        if len(parts) != 2:
            continue
        sha, ref = parts
        if ref == f"refs/tags/{tag}^{{}}":
            peeled = sha
        elif ref == f"refs/tags/{tag}":
            plain = sha
    sha = peeled or plain
    if not sha:
        raise RuntimeError(f"tag {tag!r} not found on the remote")
    return sha


def gpu_allowed(name, allowed):
    """Case-insensitive substring match: "RTX PRO 6000" does not match "Quadro RTX 6000" or "RTX 6000 Ada"."""
    return any(a.lower() in name.lower() for a in allowed)


class Projection:
    """Projected hours (and units, where the rate is known) of one run, said once, from the trainer's log.

    Times the first whole L-BFGS segment: the gap between the first two `lbfgs iter` lines. The first line alone
    would include whatever came before it (Adam's end, or a resume's set-up). It never stops the training.
    """

    LINE = re.compile(r"lbfgs iter (\d+)/(\d+)")

    def __init__(self, gpu, start):
        self.gpu, self.start = gpu, start
        self.first = None
        self.said = False

    def feed(self, line, now):
        m = self.LINE.search(line)
        if self.said or not m:
            return None
        done, total = int(m[1]), int(m[2])
        if self.first is None or done <= self.first[0]:
            self.first = (done, now)
            return None
        self.said = True
        per_iteration = (now - self.first[1]) / (done - self.first[0])
        hours = (now - self.start + (total - done) * per_iteration) / 3600
        rate = next((u for k, u in UNITS_PER_HOUR.items() if k in self.gpu), None)
        units = (
            f"about {hours * rate:.1f} units at {rate} units/h"
            if rate
            else "units: rate not measured for this GPU, see Colab's Resources panel"
        )
        return (
            f"projection for this run in this session: about {hours:.1f} h ({units}); "
            f"rough, from L-BFGS iterations {self.first[0]}-{done}"
        )


def hardware_record(drive_run, plan, gpu):
    """Note on Drive, BEFORE training (a dead VM writes nothing afterwards), which GPU models a run has used."""
    path = pathlib.Path(drive_run) / "HARDWARE.json"
    rec = {"started": gpu, "gpus": []}
    if plan == "resume":
        rec = json.loads(path.read_text()) if path.is_file() else {"started": None, "gpus": []}
    if gpu not in rec["gpus"]:
        rec["gpus"].append(gpu)
    atomic_write_json(path, rec)
    return rec


class Log:
    """Print with a timestamp and append to a local file that the session sync copies to Drive."""

    def __init__(self, path):
        self.path = pathlib.Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.to_file = True

    def __call__(self, msg):
        line = f"[{time.strftime('%F %T')}] {msg}"
        print(line, flush=True)
        if self.to_file:
            with open(self.path, "a") as f:
                f.write(line + "\n")


# ---- the real Colab / GPU / network side, replaceable in tests ----
class ColabHooks:
    """Everything that needs a GPU, the network or google.colab. Tests substitute fakes."""

    def __init__(self, work=WORK, runs_local=RUNS_LOCAL):
        self.work = pathlib.Path(work)
        uvbin = str(pathlib.Path.home() / ".local/bin")
        self.env = {
            **os.environ,
            "PATH": f"{uvbin}:{os.environ['PATH']}",
            "UV_PROJECT_ENVIRONMENT": str(self.work / "venv"),
            "UV_CACHE_DIR": str(self.work / "uv-cache"),
            "UV_LINK_MODE": "copy",
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            "OMP_NUM_THREADS": "4",
            # Colab exports a notebook-only matplotlib backend that our venv rejects (B06C).
            "MPLBACKEND": "Agg",
        }
        self.uvbin = uvbin
        self.gpu = ""

    def _sh(self, cmd, cwd=None, log=None, check=True):
        p = subprocess.run(
            cmd,
            shell=True,
            cwd=cwd,
            env=self.env,
            text=True,
            capture_output=True,
            executable="/bin/bash",
        )
        out = (p.stdout or "") + (p.stderr or "")
        if log:
            log(f"$ {cmd}\n{out[-1500:]}[exit {p.returncode}]")
        if check and p.returncode != 0:
            raise RuntimeError(f"failed (exit {p.returncode}): {cmd}\n{out[-1500:]}")
        return p

    def gpu_name(self):
        p = self._sh("nvidia-smi --query-gpu=name --format=csv,noheader", check=False)
        self.gpu = p.stdout.strip()
        return self.gpu

    def fp64_rate(self, repo):
        """float64 TFLOPS of a matrix product, in the training venv's Python."""
        p = self._sh(f"uv run --frozen --no-sync python -c {shlex.quote(FP64_PROBE)}", cwd=repo)
        return float(p.stdout.split()[-1])

    def setup(self, tag, log):
        """uv, clone TAG, verify HEAD is the tag's commit (resolved with ls-remote, never hardcoded), `uv sync --locked`."""
        self.work.mkdir(parents=True, exist_ok=True)
        # Colab's installer puts uv in /usr/local/bin, not ~/.local/bin: look on PATH first so a re-run does not reinstall.
        if not (
            shutil.which("uv", path=self.env["PATH"]) or (pathlib.Path(self.uvbin) / "uv").exists()
        ):
            self._sh("curl -LsSf https://astral.sh/uv/install.sh | sh", log=log)
        repo = self.work / "deep-svm"
        ls = self._sh(
            f"git ls-remote {URL} refs/tags/{shlex.quote(tag)} 'refs/tags/{tag}^{{}}'", log=log
        )
        expect = pick_tag_commit(ls.stdout, tag)
        if not repo.exists():
            self._sh(f"git clone --depth 1 --branch {shlex.quote(tag)} {URL} {repo}", log=log)
        head = self._sh("git rev-parse HEAD", cwd=repo).stdout.strip()
        if head != expect:
            raise RuntimeError(
                f"checkout is {head} but tag {tag} is {expect}: stop and tell Kieran"
            )
        self._sh("git status --short", cwd=repo, log=log)
        self._sh("uv sync --locked", cwd=repo, log=log)
        return repo, head

    def env_facts(self, session_dir, repo, commit):
        """nvidia-smi, host facts, the torch probe and the commit into SESSION_DIR (synced to Drive)."""
        session_dir = pathlib.Path(session_dir)
        session_dir.mkdir(parents=True, exist_ok=True)
        probe = (
            "import json,torch;d={'torch':torch.__version__,'cuda_build':torch.version.cuda,"
            "'available':torch.cuda.is_available()};"
            "d['device']=torch.cuda.get_device_name(0) if d['available'] else None;print(json.dumps(d))"
        )
        facts = {
            "nvidia_smi.txt": "nvidia-smi",
            "gpu_facts.txt": "nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader",
            "host_facts.txt": "ldd --version | head -1; nproc; python3 --version; head -2 /etc/os-release",
            "torch_probe.txt": f"uv run --frozen --no-sync python -c {shlex.quote(probe)}",
        }
        for name, cmd in facts.items():
            p = self._sh(cmd, cwd=repo, check=False)
            (session_dir / name).write_text((p.stdout or "") + (p.stderr or ""))
        (session_dir / "commit.txt").write_text(commit + "\n")

    def train(self, repo, cfg, out, chunk, log):
        """Foreground training, the whole output to OUT/train.log (appended), one throttled line to the cell."""
        out = pathlib.Path(out)
        out.mkdir(parents=True, exist_ok=True)
        cmd = [
            "uv", "run", "--frozen", "--no-sync", "python", "run.py", "train",
            "--config", cfg, "--out", str(out), "--chunk-size", str(chunk), "--resume-latest",
        ]  # fmt: skip
        log("$ " + " ".join(cmd))
        proc = subprocess.Popen(
            cmd, cwd=repo, env=self.env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
        )
        last = 0.0
        projection = Projection(self.gpu, time.time())
        assert proc.stdout is not None
        with open(out / "train.log", "a") as f:
            for line in proc.stdout:
                f.write(line)
                f.flush()
                if said := projection.feed(line, time.time()):
                    log(f"{pathlib.Path(cfg).stem}: {said}")
                if time.time() - last >= LOG_TAIL_EVERY_S:
                    print(f"[train {pathlib.Path(cfg).stem}] {line.rstrip()[:160]}", flush=True)
                    last = time.time()
        return proc.wait()

    def flush_and_unmount(self):
        from google.colab import drive  # pyrefly: ignore [missing-import]

        drive.flush_and_unmount()

    def unassign(self):
        from google.colab import runtime  # pyrefly: ignore [missing-import]

        runtime.unassign()


# ---- orchestration ----
def run_one(stem, cfg, ctx):
    """Train one run with a background Drive sync, then sync + verify. Never marks DONE unless it finished.

    CTX: dict of hooks, repo, chunk, keep, drive_dir, local_root, log, commit, results, sync_interval_s.
    The result is stored in CTX["results"] before anything is re-raised, so end_session always sees it.
    """
    log, drive_dir = ctx["log"], pathlib.Path(ctx["drive_dir"])
    local, drive = pathlib.Path(ctx["local_root"]) / stem, drive_dir / stem
    plan = plan_run(drive)
    if plan == "skip":
        log(f"{stem}: DONE marker on Drive, skipping")
        ctx["results"][stem] = {"status": "skipped", "exit_code": 0, "verified": True, "shas": {}}
        return ctx["results"][stem]
    if plan == "resume":
        restored = restore_from_drive(drive, local)
        log(f"{stem}: resuming from Drive ckpt_latest.pt; restored {restored}")
    gpu = ctx["gpu"]
    hw = hardware_record(drive, plan, gpu)
    mixed = len(hw["gpus"]) > 1
    if mixed:
        log(
            f"{stem}: MIXED HARDWARE: started on {hw['started']!r}, now on {gpu!r} (all: {hw['gpus']})"
        )
    local.mkdir(parents=True, exist_ok=True)
    syncer = Syncer(local, drive, ctx["keep"])
    bg = BackgroundSync(syncer, ctx.get("sync_interval_s", SYNC_INTERVAL_S), log).start()
    t0 = time.time()
    rc, error, fatal = None, None, None
    try:
        rc = ctx["hooks"].train(ctx["repo"], cfg, local, ctx["chunk"], log)
    except (
        BaseException
    ) as exc:  # sync and record first, then re-raise only if the USER interrupted
        error = traceback.format_exc()
        if isinstance(exc, KeyboardInterrupt):
            fatal = exc
        log(f"{stem}: training raised {exc!r}")
    finally:
        bg.stop()
    wall = time.time() - t0
    ok, shas = sync_and_verify(syncer, log=log)
    status = "interrupted_by_user" if fatal else classify(rc)
    info = {
        "status": status,
        "exit_code": rc,
        "wall_s": round(wall, 1),
        "commit": ctx["commit"],
        "config": cfg,
        "gpu": gpu,
        "gpu_started": hw["started"],
        "gpus": hw["gpus"],
        "mixed_hardware": mixed,
        "verified": ok,
        "copy_seconds": round(syncer.copy_s, 1),
        "copy_bytes": syncer.copy_bytes,
        "error": error,
    }
    atomic_write_json(drive / "STATUS.json", info)
    if status == "done" and ok:
        atomic_write_json(drive / "DONE", {**info, "files": shas})
        log(f"{stem}: DONE in {wall / 60:.1f} min, {len(shas)} files verified on Drive")
    else:
        log(f"{stem}: NOT done (status {status}, exit {rc}, verified {ok}); no DONE marker written")
    ctx["results"][stem] = {**info, "shas": shas}
    if fatal:
        raise fatal
    return ctx["results"][stem]


def end_session(drive_dir, stems, results, outcome, auto_stop, hooks, log, session_syncer):
    """Verify, write the manifest, unmount and (at most once) unassign. The only place unassign is called."""
    drive_dir = pathlib.Path(drive_dir)
    verified = all(r.get("verified", False) for r in results.values())
    if outcome["error"]:
        log("session ended with an error: " + outcome["error"].splitlines()[-1])
    log(f"final sync of the session files; all runs verified so far: {verified}")
    log.to_file = (
        False  # the driver log is final from here on: what is on Drive is what was verified
    )
    ok, session_shas = sync_and_verify(session_syncer, log=print)
    verified = verified and ok
    local_shas = {
        f"{s}/{rel}": sha for s, r in results.items() for rel, sha in r.get("shas", {}).items()
    }
    local_shas.update({f"_session/{rel}": sha for rel, sha in session_shas.items()})
    runs_meta = {
        s: {
            k: r.get(k)
            for k in ("status", "exit_code", "wall_s", "verified", "copy_seconds", "copy_bytes")
        }
        for s, r in results.items()
    }
    manifest = build_manifest(
        drive_dir,
        stems,
        {
            "tag": outcome.get("tag"),
            "commit": outcome.get("commit"),
            "runs": runs_meta,
            "all_verified": False,  # provisional, set below
            "session_error": outcome["error"],
            "copy_seconds": round(sum(r.get("copy_seconds") or 0 for r in results.values()), 1),
            "copy_bytes": sum(r.get("copy_bytes") or 0 for r in results.values()),
        },
    )
    bad = cross_check(manifest, local_shas)
    verified = verified and not bad
    manifest["all_verified"] = verified
    manifest["cross_check_problems"] = bad
    atomic_write_json(drive_dir / "MANIFEST.json", manifest)
    if not verified:
        print(
            "\n"
            + "!" * 78
            + "\n!! VERIFICATION FAILED: NOT stopping the runtime and NOT unmounting Drive.\n"
            "!! Data may exist only on this VM's disk (/content/runs). Look at the messages above, re-run the\n"
            "!! sync by hand, and only then disconnect. Cost is accruing while it stays up.\n"
            + "!"
            * 78,
            flush=True,
        )
        return "left_up_verify_failed"
    if outcome["interrupted"]:
        print(
            "You interrupted the cell: everything is verified on Drive; the runtime is left up and Drive mounted."
        )
        return "left_up_interrupted"
    try:
        hooks.flush_and_unmount()
    except Exception as exc:
        print(
            f"!! drive.flush_and_unmount() failed ({exc!r}): NOT stopping the runtime; the Drive copy may be unflushed."
        )
        return "left_up_unmount_failed"
    if not auto_stop:
        print(
            "AUTO_STOP is False: Drive is flushed and unmounted; disconnect the runtime yourself."
        )
        return "left_up_auto_stop_off"
    print(
        "All files verified, manifest written, Drive flushed: unassigning the runtime now.",
        flush=True,
    )
    hooks.unassign()
    return "unassigned"


def execute(
    tag,
    runs,
    drive_dir,
    chunk,
    auto_stop,
    keep="all",
    hooks=None,
    local_root=RUNS_LOCAL,
    sync_interval_s=SYNC_INTERVAL_S,
    allowed_gpus=None,
):
    """The whole of CELL 3. Returns what end_session decided (a string), for the tests."""
    hooks = hooks or ColabHooks()
    stems = run_stems(runs)
    drive_dir, local_root = pathlib.Path(drive_dir), pathlib.Path(local_root)
    session_local = local_root / "_session"
    log = Log(session_local / "driver.log")
    drive_dir.mkdir(parents=True, exist_ok=True)
    outcome: dict = {"error": None, "interrupted": False, "tag": tag, "commit": None}
    results = {}
    session_syncer = Syncer(session_local, drive_dir / "_session")
    session_bg = BackgroundSync(
        session_syncer, sync_interval_s, log
    ).start()  # the driver log survives a VM death
    log(
        f"B09 driver: tag {tag}, runs {stems}, chunk {chunk}, auto_stop {auto_stop}, keep {keep}, drive {drive_dir}"
    )
    try:
        gpu = hooks.gpu_name()
        log(f"GPU: {gpu}")
        allowed = allowed_gpus or DEFAULT_ALLOWED_GPUS
        if not gpu_allowed(gpu, allowed):
            raise RuntimeError(
                f"NOT an {'/'.join(allowed)} ({gpu!r}): its float64 rate is too low for this work (L4 and T4 have a "
                "quarter or less of the G4's); refusing to train. Pick Runtime > Change runtime type > A100 GPU, "
                "or G4 GPU if no A100 is free, then re-run cells 1-3."
            )
        repo, commit = hooks.setup(tag, log)
        outcome["commit"] = commit
        log(f"checkout verified: {tag} = {commit}")
        hooks.env_facts(session_local, repo, commit)
        missing = [c for c in runs if not (pathlib.Path(repo) / c).is_file()]
        if missing:
            raise RuntimeError(f"configs not in {tag}: {missing} (cut a tag that contains them)")
        try:
            rate = hooks.fp64_rate(repo)
            log(f"float64 matrix-product rate on this GPU: {rate:.2f} TFLOPS")
            (session_local / "fp64_rate.txt").write_text(f"{gpu}: {rate:.3f} TFLOPS\n")
        except Exception as exc:  # information only: never a reason not to train
            log(f"float64 timing failed (not fatal, training goes on): {str(exc)[-300:]}")
        ctx = {
            "gpu": gpu,
            "hooks": hooks, "repo": repo, "chunk": chunk, "keep": keep, "drive_dir": drive_dir,
            "local_root": local_root, "log": log, "commit": commit, "results": results,
            "sync_interval_s": sync_interval_s,
        }  # fmt: skip
        for stem, cfg in zip(stems, runs, strict=True):
            run_one(stem, cfg, ctx)
            if results[stem]["status"] not in ("done", "skipped"):
                log(
                    f"{stem} did not finish: stopping here so no more units are spent; syncing and ending"
                )
                break
    except KeyboardInterrupt:
        outcome["interrupted"] = True
        outcome["error"] = "KeyboardInterrupt"
        log("interrupted by the user")
    except Exception:
        outcome["error"] = traceback.format_exc()
        log(outcome["error"])
        # a run that crashed inside run_one already synced; this covers a crash before/between runs
        for stem in stems:
            if stem not in results and (local_root / stem).is_dir():
                ok, shas = sync_and_verify(
                    Syncer(local_root / stem, drive_dir / stem, keep), log=log
                )
                results[stem] = {"status": "crashed", "verified": ok, "shas": shas}
    session_bg.stop()
    return end_session(drive_dir, stems, results, outcome, auto_stop, hooks, log, session_syncer)


if (
    __name__ == "__main__"
):  # in a notebook cell __name__ is "__main__"; the tests load this under another name
    execute(
        TAG, RUNS, DRIVE_DIR, CHUNK, AUTO_STOP, KEEP, allowed_gpus=globals().get("ALLOWED_GPUS")
    )
