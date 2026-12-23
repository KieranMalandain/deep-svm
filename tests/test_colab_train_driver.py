"""B09: the unattended Colab training driver, the seed configs and the fetch script.

The driver is a paste-in notebook script (``scripts/`` is run directly, never imported), so these
tests load CELL 2 and CELL 3 by path under a name other than ``__main__`` (the final call is
guarded) and never CELL 1, which needs ``google.colab``. A temporary directory stands in for Drive
and the GPU/network hooks are fakes. A stub ``google.colab`` module records ``unassign`` calls: it
must happen exactly once, only after the final sync, a passing verify, the manifest and the
unmount, and never when the verify fails. Nothing here needs a GPU, Colab or the network.
"""

from __future__ import annotations

import json
import py_compile
import re
import subprocess
import sys
import types
from pathlib import Path

import pytest
import yaml

from deep_svm.config import ROOT, train_config
from deep_svm.train.checkpoint import config_fingerprint

SCRIPT = ROOT / "scripts" / "colab_train_notebook.py"
FETCH = ROOT / "scripts" / "fetch_colab_runs.sh"
PREFLIGHT = ROOT / "scripts" / "colab_preflight_notebook.py"


def _load() -> dict:
    text = SCRIPT.read_text()
    cells = text.split("# ===== CELL 2")
    assert "# ===== CELL 1" in cells[0] and len(cells) == 2
    ns: dict = {"__name__": "colab_train_notebook_under_test"}
    exec(compile("# ===== CELL 2" + cells[1], str(SCRIPT), "exec"), ns)
    return ns


NS = _load()
D = types.SimpleNamespace(**NS)


# ------------------------------------------------------------------------------- the files


def test_scripts_compile_and_cell_1_is_the_mount_alone():
    py_compile.compile(str(SCRIPT), doraise=True)
    py_compile.compile(str(PREFLIGHT), doraise=True)
    subprocess.run(["/bin/bash", "-n", str(FETCH)], check=True)
    text = SCRIPT.read_text()
    cell1 = text.split("# ===== CELL 1")[1].split("# ===== CELL 2")[0]
    assert 'drive.mount("/content/drive")' in cell1
    assert "runtime" not in cell1 and "subprocess" not in cell1 and "unassign" not in cell1
    assert len(re.findall(r"^# ===== CELL [123]:", text, flags=re.M)) == 3


NEXT_SESSION = [
    "config/baseline_b_iv.yaml",
    "config/baseline_b_bs_s29.yaml",
    "config/baseline_b_bs_s43.yaml",
]


def test_cell_2_defaults_are_the_spec():
    assert D.RUNS == NEXT_SESSION
    assert all((ROOT / c).is_file() for c in D.RUNS)
    assert D.DRIVE_DIR == f"/content/drive/MyDrive/deep-svm-runs/{D.TAG}/"
    assert (D.CHUNK, D.AUTO_STOP, D.KEEP) == (65536, True, "all")
    assert (D.SYNC_INTERVAL_S > 0) and D.TAG.startswith("v")


def test_preflight_resolves_the_tag_commit_instead_of_hardcoding_it():
    text = PREFLIGHT.read_text()
    assert "EXPECT_SHA" not in text and "v0.3.0rc1" not in text and "git ls-remote" in text


def _cfg(name: str) -> dict:
    return yaml.safe_load((ROOT / f"config/{name}.yaml").read_text())


def test_seed_configs_differ_from_their_baseline_only_in_seed():
    for k in "rb":
        base = _cfg(f"baseline_{k}")
        assert base["seed"] == 17
        for seed in (29, 43):
            rep = _cfg(f"baseline_{k}_s{seed}")
            assert rep["seed"] == seed
            rep["seed"] = base["seed"]
            assert rep == base
            assert train_config(Path(f"config/baseline_{k}_s{seed}.yaml")).seed == seed


def test_seed_17_fingerprints_unchanged_and_replicates_all_differ():
    assert config_fingerprint(train_config(Path("config/baseline_r.yaml"))).startswith("9425c881")
    assert config_fingerprint(train_config(Path("config/baseline_b.yaml"))).startswith("cf57ec5b")
    fps = {
        config_fingerprint(train_config(Path(f"config/baseline_{k}{s}.yaml")))
        for k in "rb"
        for s in ("", "_s29", "_s43")
    }
    assert len(fps) == 6


# ------------------------------------------------------------------------------- pure logic


def test_is_kept_never_takes_temp_names_and_keep_is_opt_in():
    assert not D.is_kept("ckpt_adam_100.pt.tmp") and not D.is_kept("x.json.copying")
    assert D.is_kept("ckpt_adam_100.pt") and D.is_kept("summary.json")
    keep = ["ckpt_lbfgs_*0.pt"]
    assert D.is_kept("ckpt_latest.pt", keep) and D.is_kept("ckpt_final.pt", keep)
    assert D.is_kept("ckpt_lbfgs_250.pt", keep) and not D.is_kept("ckpt_adam_100.pt", keep)
    assert D.is_kept("history.json", keep)


def test_atomic_copy_leaves_no_temp_and_never_a_partial_file(tmp_path: Path, monkeypatch):
    src, dst = tmp_path / "a.pt", tmp_path / "drive" / "r" / "a.pt"
    src.write_bytes(b"x" * 1000)
    assert D.atomic_copy(src, dst) == 1000 and dst.read_bytes() == src.read_bytes()
    assert [p.name for p in dst.parent.iterdir()] == ["a.pt"]
    # a failure after the temp write but before the rename leaves the OLD final file untouched
    src.write_bytes(b"y" * 10)
    monkeypatch.setattr(Path, "replace", lambda *a, **k: (_ for _ in ()).throw(OSError("boom")))
    with pytest.raises(OSError):
        D.atomic_copy(src, dst)
    assert dst.read_bytes() == b"x" * 1000


def test_plan_run_skip_resume_fresh_and_restore(tmp_path: Path):
    drive, local = tmp_path / "drive" / "r", tmp_path / "local" / "r"
    assert D.plan_run(drive) == "fresh"
    drive.mkdir(parents=True)
    (drive / "ckpt_adam_100.pt").write_bytes(b"1")
    assert D.plan_run(drive) == "fresh"  # a named checkpoint alone is not a resume point
    (drive / "ckpt_latest.pt").write_bytes(b"L")
    (drive / "train.log").write_text("old\n")
    (drive / "STATUS.json").write_text("{}")
    assert D.plan_run(drive) == "resume"
    restored = D.restore_from_drive(drive, local)
    assert sorted(restored) == ["ckpt_latest.pt", "train.log"]
    assert not (local / "STATUS.json").exists() and not (local / "ckpt_adam_100.pt").exists()
    (drive / "DONE").write_text("{}")
    assert D.plan_run(drive) == "skip"  # DONE wins over a checkpoint


def test_syncer_copies_new_and_changed_files_only_and_skips_unsettled_ones(tmp_path: Path):
    local, drive = tmp_path / "l", tmp_path / "d"
    local.mkdir()
    (local / "ckpt_adam_1.pt").write_bytes(b"a")
    (local / "ckpt_adam_2.pt.tmp").write_bytes(b"half")  # the trainer's temp file
    s = D.Syncer(local, drive, settle_s=0)
    assert s.sync_once() == 1 and sorted(p.name for p in drive.iterdir()) == ["ckpt_adam_1.pt"]
    assert s.sync_once() == 0  # nothing changed
    (local / "ckpt_latest.pt").write_bytes(b"1")
    (local / "ckpt_latest.pt").write_bytes(b"22")  # rewritten in place by the trainer
    assert s.sync_once() == 1 and (drive / "ckpt_latest.pt").read_bytes() == b"22"
    assert s.copy_bytes == 3 and s.files_copied == 2
    fresh = D.Syncer(local, tmp_path / "d2", settle_s=3600)
    assert (
        fresh.sync_once() == 0 and fresh.sync_once(final=True) == 2
    )  # the final pass ignores settling


def test_verify_catches_missing_size_and_content_and_a_resync_repairs_it(tmp_path: Path):
    local, drive = tmp_path / "l", tmp_path / "d"
    local.mkdir()
    for n in ("a.pt", "b.pt", "c.pt"):
        (local / n).write_bytes(n.encode() * 100)
    s = D.Syncer(local, drive, settle_s=0)
    ok, shas = D.sync_and_verify(s, log=lambda m: None)
    assert ok and sorted(shas) == ["a.pt", "b.pt", "c.pt"]
    (drive / "a.pt").unlink()
    (drive / "b.pt").write_bytes(b"short")
    (drive / "c.pt").write_bytes(b"c" * (len(b"c.pt") * 100 - 1) + b"X")  # same size, other bytes
    problems, _ = D.verify_run(local, drive)
    assert sorted(r for _, r in problems) == ["missing on Drive", "sha256 differs", "size differs"]
    ok, _ = D.sync_and_verify(s, log=lambda m: None)  # force re-copy of the problem files
    assert ok and D.verify_run(local, drive)[0] == []


def test_manifest_covers_every_drive_file_and_cross_check_flags_a_changed_one(tmp_path: Path):
    drive = tmp_path / "d"
    (drive / "r").mkdir(parents=True)
    (drive / "_session").mkdir()
    (drive / "r" / "ckpt_final.pt").write_bytes(b"abc")
    (drive / "r" / "ckpt_x.pt.copying").write_bytes(b"temp")  # never in a manifest
    (drive / "_session" / "driver.log").write_text("hi")
    m = D.build_manifest(drive, ["r"], {"tag": "v0"})
    assert [f["path"] for f in m["files"]] == ["r/ckpt_final.pt", "_session/driver.log"]
    assert m["files"][0] == {
        "path": "r/ckpt_final.pt",
        "bytes": 3,
        "sha256": D.sha256_file(drive / "r" / "ckpt_final.pt"),
    }
    good = {f["path"]: f["sha256"] for f in m["files"]}
    assert D.cross_check(m, good) == []
    assert D.cross_check(m, {**good, "r/ckpt_final.pt": "0" * 64}) != []
    assert D.cross_check(m, {"r/other.pt": "1"}) == [("r/other.pt", "not in manifest")]


def test_pick_tag_commit_prefers_the_peeled_line_and_rejects_a_missing_tag():
    out = "aaa\trefs/tags/v1\nbbb\trefs/tags/v1^{}\n"
    assert D.pick_tag_commit(out, "v1") == "bbb"
    assert D.pick_tag_commit("ccc\trefs/tags/v1\n", "v1") == "ccc"
    with pytest.raises(RuntimeError):
        D.pick_tag_commit("ccc\trefs/tags/v2\n", "v1")
    with pytest.raises(ValueError):
        D.run_stems(["config/a.yaml", "other/a.yaml"])


# ------------------------------------------------------------------------------- the whole cell


class FakeHooks:
    """No GPU, no network: `train` writes checkpoints like the trainer (temp name then rename)."""

    def __init__(self, tmp: Path, rcs: dict[str, int] | None = None, gpu="NVIDIA A100-SXM4-40GB"):
        self.repo = tmp / "repo"
        (self.repo / "config").mkdir(parents=True, exist_ok=True)
        for n in ("r", "b"):
            (self.repo / f"config/baseline_{n}.yaml").write_text("seed: 17\n")
        self.rcs, self.gpu = rcs or {}, gpu
        self.events: list[str] = []
        self.trained: list[str] = []

    def gpu_name(self):
        return self.gpu

    def fp64_rate(self, repo):
        return 1.9

    def setup(self, tag, log):
        return self.repo, "c" * 40

    def env_facts(self, session_dir, repo, commit):
        (Path(session_dir) / "commit.txt").write_text(commit)

    def train(self, repo, cfg, out, chunk, log):
        stem = Path(cfg).stem
        self.trained.append(stem)
        out = Path(out)
        for i in (1, 2):
            tmp = out / f"ckpt_adam_{i}.pt.tmp"
            tmp.write_bytes(bytes([i]) * 1000)
            tmp.replace(out / f"ckpt_adam_{i}.pt")
        (out / "ckpt_latest.pt").write_bytes(b"latest-" + stem.encode())
        (out / "train.log").write_text("log\n")
        rc = self.rcs.get(stem, 0)
        if rc == 0:
            (out / "summary.json").write_text("{}")
        if rc == -1:
            raise RuntimeError("segfault")
        return rc

    def flush_and_unmount(self):
        self.events.append("flush")

    def unassign(self):
        self.events.append("unassign")


def _go(tmp: Path, hooks, runs=None, **kw):
    runs = runs or ["config/baseline_r.yaml", "config/baseline_b.yaml"]
    drive = tmp / "drive" / "v0"
    out = D.execute(
        "v0", runs, drive, 65536, kw.pop("auto_stop", True), hooks=hooks,
        local_root=tmp / "local", sync_interval_s=0.05, **kw,
    )  # fmt: skip
    return out, drive


def test_happy_path_copies_everything_marks_done_and_unassigns_once_last(tmp_path: Path):
    h = FakeHooks(tmp_path)
    out, drive = _go(tmp_path, h)
    assert out == "unassigned" and h.events == ["flush", "unassign"]
    for stem in ("baseline_r", "baseline_b"):
        for rel in (
            "ckpt_adam_1.pt",
            "ckpt_adam_2.pt",
            "ckpt_latest.pt",
            "summary.json",
            "train.log",
        ):
            assert (drive / stem / rel).is_file()
        done = json.loads((drive / stem / "DONE").read_text())
        assert (
            done["exit_code"] == 0
            and done["commit"] == "c" * 40
            and "ckpt_latest.pt" in done["files"]
        )
    assert not list(drive.rglob("*.tmp")) and not list(drive.rglob("*.copying"))
    m = json.loads((drive / "MANIFEST.json").read_text())
    assert m["all_verified"] and m["tag"] == "v0" and m["commit"] == "c" * 40
    on_drive = {p.relative_to(drive).as_posix() for p in drive.rglob("*") if p.is_file()}
    assert {f["path"] for f in m["files"]} == on_drive - {"MANIFEST.json"}
    assert "_session/driver.log" in {f["path"] for f in m["files"]} and m["copy_bytes"] > 0
    for f in m["files"]:
        assert D.sha256_file(drive / f["path"]) == f["sha256"]
    # Drive copies are byte-identical to the local run directory
    for stem in ("baseline_r", "baseline_b"):
        assert D.verify_run(tmp_path / "local" / stem, drive / stem)[0] == []


def test_a_done_run_is_skipped_and_a_half_run_resumes_from_drive(tmp_path: Path):
    h = FakeHooks(tmp_path)
    _go(tmp_path, h)
    assert h.trained == ["baseline_r", "baseline_b"]
    # second session on a fresh VM (local disk gone): B lost its DONE, only checkpoints on Drive
    import shutil

    shutil.rmtree(tmp_path / "local")
    (tmp_path / "drive/v0/baseline_b/DONE").unlink()
    h2 = FakeHooks(tmp_path)
    out, drive = _go(tmp_path, h2)
    assert (
        h2.trained == ["baseline_b"] and out == "unassigned"
    )  # R skipped, B resumed and re-finished
    log = (tmp_path / "local/_session/driver.log").read_text()
    assert "baseline_r: DONE marker on Drive, skipping" in log and "baseline_b: resuming" in log
    assert (drive / "baseline_b" / "DONE").is_file()


@pytest.mark.parametrize("rc,status", [(3, "oom"), (2, "failed"), (-1, "crashed")])
def test_a_failed_run_is_synced_and_verified_never_done_stops_the_queue_then_unassigns(
    tmp_path, rc, status
):
    h = FakeHooks(tmp_path, rcs={"baseline_r": rc})
    out, drive = _go(tmp_path, h)
    assert h.trained == ["baseline_r"]  # B is not started after R failed
    assert out == "unassigned" and h.events == ["flush", "unassign"]
    assert not (drive / "baseline_r" / "DONE").exists()
    st = json.loads((drive / "baseline_r" / "STATUS.json").read_text())
    assert st["status"] == status and st["verified"] is True
    assert (drive / "baseline_r" / "ckpt_latest.pt").is_file()  # what existed was kept
    assert (
        json.loads((drive / "MANIFEST.json").read_text())["runs"]["baseline_r"]["status"] == status
    )


def test_a_wrong_gpu_trains_nothing_but_still_ends_the_session(tmp_path: Path):
    h = FakeHooks(tmp_path, gpu="Tesla T4")
    out, drive = _go(tmp_path, h)
    assert h.trained == [] and out == "unassigned"
    assert "NOT an A100" in (drive / "_session" / "driver.log").read_text()
    assert json.loads((drive / "MANIFEST.json").read_text())["session_error"]


def test_a_config_missing_from_the_tag_is_refused_before_any_training(tmp_path: Path):
    h = FakeHooks(tmp_path)
    out, drive = _go(tmp_path, h, runs=["config/baseline_r.yaml", "config/baseline_r_s29.yaml"])
    assert h.trained == [] and "configs not in v0" in (drive / "_session/driver.log").read_text()


def test_auto_stop_false_flushes_but_never_unassigns(tmp_path: Path):
    h = FakeHooks(tmp_path)
    out, _ = _go(tmp_path, h, auto_stop=False)
    assert out == "left_up_auto_stop_off" and h.events == ["flush"]


def test_a_failing_verify_never_unassigns_and_says_so(tmp_path: Path, monkeypatch, capsys):
    """Drive corrupts a checkpoint on every copy: verify cannot pass, so the runtime stays up."""
    h = FakeHooks(tmp_path)
    real = D.atomic_copy

    def corrupting(src, dst):
        n = real(src, dst)
        if Path(src).name == "ckpt_latest.pt":
            Path(dst).write_bytes(b"CORRUPT")
        return n

    monkeypatch.setitem(NS, "atomic_copy", corrupting)  # the functions look names up in NS
    out, drive = _go(tmp_path, h)
    assert out == "left_up_verify_failed" and h.events == []  # neither unmount nor unassign
    assert "VERIFICATION FAILED" in capsys.readouterr().out
    assert not (drive / "baseline_r" / "DONE").exists()  # R never got DONE; the queue stopped
    assert json.loads((drive / "MANIFEST.json").read_text())["all_verified"] is False


def test_a_failing_unmount_never_unassigns(tmp_path: Path):
    h = FakeHooks(tmp_path)

    def bad():
        raise RuntimeError("flush failed")

    h.flush_and_unmount = bad  # type: ignore[method-assign]
    out, _ = _go(tmp_path, h)
    assert out == "left_up_unmount_failed" and h.events == []


def test_a_user_interrupt_verifies_but_leaves_the_runtime_up(tmp_path: Path):
    h = FakeHooks(tmp_path)

    def interrupted(repo, cfg, out, chunk, log):
        (Path(out) / "ckpt_latest.pt").write_bytes(b"partial")
        raise KeyboardInterrupt

    h.train = interrupted  # type: ignore[method-assign]
    out, drive = _go(tmp_path, h)
    assert out == "left_up_interrupted" and h.events == []
    assert (drive / "baseline_r" / "ckpt_latest.pt").read_bytes() == b"partial"
    assert not (drive / "baseline_r" / "DONE").exists()


def _stub_colab(monkeypatch) -> list[str]:
    calls: list[str] = []
    google, colab = types.ModuleType("google"), types.ModuleType("google.colab")
    drive_m, runtime_m = (
        types.ModuleType("google.colab.drive"),
        types.ModuleType("google.colab.runtime"),
    )
    drive_m.flush_and_unmount = lambda: calls.append("flush_and_unmount")  # type: ignore[attr-defined]
    runtime_m.unassign = lambda: calls.append("unassign")  # type: ignore[attr-defined]
    colab.drive, colab.runtime, google.colab = drive_m, runtime_m, colab  # type: ignore[attr-defined]
    for name, mod in (
        ("google", google),
        ("google.colab", colab),
        ("google.colab.drive", drive_m),
        ("google.colab.runtime", runtime_m),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    return calls


def test_the_real_colab_hooks_call_flush_then_unassign_exactly_once(tmp_path: Path, monkeypatch):
    calls = _stub_colab(monkeypatch)
    h = FakeHooks(tmp_path)
    h.flush_and_unmount = D.ColabHooks.flush_and_unmount.__get__(
        h
    )  # the REAL methods, on the fake's state
    h.unassign = D.ColabHooks.unassign.__get__(h)
    out, drive = _go(tmp_path, h)
    assert out == "unassigned" and calls == ["flush_and_unmount", "unassign"]
    assert (drive / "MANIFEST.json").is_file()  # written before either call


def test_the_manifest_exists_and_all_files_are_verified_before_unassign_is_reached(tmp_path: Path):
    h = FakeHooks(tmp_path)
    seen: dict = {}

    def unassign():
        drive = tmp_path / "drive" / "v0"
        m = json.loads((drive / "MANIFEST.json").read_text())
        seen["verified"] = m["all_verified"]
        seen["flushed"] = "flush" in h.events
        seen["done"] = all((drive / s / "DONE").is_file() for s in ("baseline_r", "baseline_b"))
        seen["n"] = seen.get("n", 0) + 1

    h.unassign = unassign  # type: ignore[method-assign]
    _go(tmp_path, h)
    assert seen == {"verified": True, "flushed": True, "done": True, "n": 1}


# ------------------------------------------------------------------------------- fetch script


def _drive_folder(tmp: Path) -> Path:
    h = FakeHooks(tmp)
    _go(tmp, h)
    return tmp / "drive" / "v0"


def _fetch(src: Path, dest: Path | None, home: Path) -> subprocess.CompletedProcess[str]:
    args = ["/bin/bash", str(FETCH), str(src), *([str(dest)] if dest else [])]
    return subprocess.run(
        args,
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin", "HOME": str(home)},
    )


def test_fetch_copies_verifies_and_refuses_a_corrupt_or_unverified_folder(tmp_path: Path):
    src = _drive_folder(tmp_path)
    home = tmp_path / "home"
    home.mkdir()
    done = _fetch(src, None, home)
    assert done.returncode == 0, done.stderr
    dest = home / "deep-svm-runs/colab/v0"  # tag read from the manifest
    assert (dest / "baseline_b/ckpt_latest.pt").is_file() and "files verified" in done.stdout
    # a flipped byte at the destination is caught (same size, other content)
    victim = dest / "baseline_b/ckpt_latest.pt"
    data = victim.read_bytes()
    victim.write_bytes(data[:-1] + b"Z")
    src_victim = src / "baseline_b/ckpt_latest.pt"
    src_victim.write_bytes(data[:-1] + b"Z")  # corrupt at the source too, so rsync cannot repair it
    bad = _fetch(src, dest, home)
    assert bad.returncode == 1 and "VERIFY FAILED" in bad.stderr
    # iCloud destinations are refused
    src_victim.write_bytes(data)  # repair the source so the rest can succeed
    for bad_dest in (
        "Library/Mobile Documents/x",
        "Documents/runs",
        "Desktop/runs",
        "Library/CloudStorage/GoogleDrive-a@b.c/runs",
    ):
        assert _fetch(src, home / bad_dest, home).returncode == 2, bad_dest
    (home / "elsewhere").mkdir()
    (home / "link").symlink_to(home / "Documents")  # a symlink into Documents cannot dodge it
    (home / "Documents").mkdir(exist_ok=True)
    assert _fetch(src, home / "link" / "runs", home).returncode == 2
    assert (
        _fetch(src, home / "Documents/../elsewhere/ok", home).returncode == 0
    )  # resolved: allowed
    # an unverified manifest is refused outright
    m = json.loads((src / "MANIFEST.json").read_text())
    m["all_verified"] = False
    (src / "MANIFEST.json").write_text(json.dumps(m))
    assert _fetch(src, tmp_path / "x", home).returncode == 3


# ------------------------------------------------------------------------------- B10


def test_v2b_config_differs_from_baseline_b_only_in_model_base():
    """Q-B03: the V2-B run is the baseline_b recipe with a Black-Scholes base and nothing else."""
    bs, base = _cfg("baseline_b_bs"), _cfg("baseline_b")
    assert bs["model"].pop("base") == "black_scholes" and "base" not in base["model"]
    assert bs == base
    cfg = train_config(Path("config/baseline_b_bs.yaml"))
    assert (cfg.model.base, cfg.seed, cfg.data.warp, cfg.device) == (
        "black_scholes",
        17,
        "B",
        "cuda",
    )
    fp_b = config_fingerprint(train_config(Path("config/baseline_b.yaml")))
    assert fp_b.startswith("cf57ec5b") and config_fingerprint(cfg) != fp_b


def test_cell_2_pins_v14_in_both_drivers_and_keeps_the_older_runs_as_examples():
    text = SCRIPT.read_text()
    assert D.TAG == "v1.4.0rc1" and 'TAG = "v1.4.0rc1"' in PREFLIGHT.read_text()
    assert D.RUNS == NEXT_SESSION
    # each older run is a commented-out pair: the tag that holds it, then its configs
    for tag, runs in (
        ("v0.3.0rc4", '"config/baseline_b_bs.yaml"'),
        ("v0.3.0rc3", '"config/baseline_r.yaml", "config/baseline_b.yaml"'),
        (
            "v0.3.0rc3",
            '"config/baseline_r_s29.yaml", "config/baseline_b_s29.yaml", '
            '"config/baseline_r_s43.yaml", "config/baseline_b_s43.yaml"',
        ),
    ):
        assert f'# TAG = "{tag}"\n# RUNS = [{runs}]\n' in text


def test_v2b_seed_configs_differ_from_v2b_only_in_seed():
    base = _cfg("baseline_b_bs")
    assert base["seed"] == 17
    fps = {config_fingerprint(train_config(Path("config/baseline_b_bs.yaml")))}
    for seed in (29, 43):
        rep = _cfg(f"baseline_b_bs_s{seed}")
        assert rep["seed"] == seed
        rep["seed"] = base["seed"]
        assert rep == base
        cfg = train_config(Path(f"config/baseline_b_bs_s{seed}.yaml"))
        assert cfg.seed == seed and cfg.model.base == "black_scholes"
        fps.add(config_fingerprint(cfg))
    assert len(fps) == 3


def test_the_next_session_survives_a_disconnect_between_its_three_runs(tmp_path: Path):
    """C04: run 2 is cut short, only Drive survives, and a new session finishes all three."""
    import shutil

    def hooks() -> FakeHooks:
        h = FakeHooks(tmp_path)
        for cfg in D.RUNS:
            (h.repo / cfg).write_text("seed: 17\n")
        return h

    iv, s29, s43 = (Path(c).stem for c in D.RUNS)
    first = hooks()
    real_train = first.train

    def lost(repo, cfg, out, chunk, log):
        if Path(cfg).stem != s29:
            return real_train(repo, cfg, out, chunk, log)
        (Path(out) / "ckpt_latest.pt").write_bytes(b"half")
        raise KeyboardInterrupt  # the only in-process way to stop without unassigning

    first.train = lost  # type: ignore[method-assign]
    out, drive = _go(tmp_path, first, runs=D.RUNS)
    assert out == "left_up_interrupted" and (drive / iv / "DONE").is_file()
    shutil.rmtree(tmp_path / "local")
    second = hooks()
    out, drive = _go(tmp_path, second, runs=D.RUNS)
    assert out == "unassigned" and second.events == ["flush", "unassign"]
    assert second.trained == [s29, s43]
    log = (tmp_path / "local/_session/driver.log").read_text()
    assert f"{iv}: DONE marker on Drive, skipping" in log and f"{s29}: resuming" in log
    assert all((drive / s / "DONE").is_file() for s in (iv, s29, s43))
    assert json.loads((drive / "MANIFEST.json").read_text())["all_verified"]


def _setup_with_fake_sh(tmp_path: Path, monkeypatch, uv_dir: Path | None):
    """Run ColabHooks.setup with every shell command faked; return the commands seen."""
    h = D.ColabHooks(work=tmp_path / "work", runs_local=tmp_path / "runs")
    home_bin = tmp_path / "nohome"
    h.uvbin = str(home_bin)
    h.env = {"PATH": f"{uv_dir}:/nonexistent" if uv_dir else "/nonexistent"}
    (tmp_path / "work" / "deep-svm").mkdir(parents=True)
    seen: list[str] = []

    def fake_sh(cmd, cwd=None, log=None, check=True):
        seen.append(cmd)
        out = "abc\trefs/tags/v0\n" if cmd.startswith("git ls-remote") else "abc\n"
        return types.SimpleNamespace(stdout=out, stderr="", returncode=0)

    monkeypatch.setattr(h, "_sh", fake_sh)
    monkeypatch.setattr(D, "pick_tag_commit", lambda out, tag: "abc")
    h.setup("v0", lambda m: None)
    return seen


def test_setup_does_not_reinstall_uv_found_on_path(tmp_path: Path, monkeypatch):
    """B10: uv in /usr/local/bin (Colab) is found on PATH, so a re-run does not reinstall it."""
    uv_dir = tmp_path / "bin"
    uv_dir.mkdir()
    uv = uv_dir / "uv"
    uv.write_text("#!/bin/sh\n")
    uv.chmod(0o755)
    assert not any(
        "astral.sh" in c for c in _setup_with_fake_sh(tmp_path / "a", monkeypatch, uv_dir)
    )
    assert any("astral.sh" in c for c in _setup_with_fake_sh(tmp_path / "b", monkeypatch, None))


# ------------------------------------------------------------------------------- C06: the G4

A100 = "NVIDIA A100-SXM4-40GB"
G4 = "NVIDIA RTX PRO 6000 Blackwell Server Edition"


@pytest.mark.parametrize(
    "gpu", [A100, "NVIDIA A100-SXM4-80GB", "NVIDIA H100 80GB HBM3", G4, G4.lower()]
)
def test_allowed_gpus_train(tmp_path: Path, gpu):
    h = FakeHooks(tmp_path, gpu=gpu)
    out, drive = _go(tmp_path, h)
    assert h.trained == ["baseline_r", "baseline_b"] and out == "unassigned"
    done = json.loads((drive / "baseline_r" / "DONE").read_text())
    assert done["gpu"] == done["gpu_started"] == gpu and done["mixed_hardware"] is False
    log = (tmp_path / "local/_session/driver.log").read_text()
    assert "1.90 TFLOPS" in log and "MIXED" not in log
    assert gpu in (drive / "_session" / "fp64_rate.txt").read_text()


@pytest.mark.parametrize(
    "gpu",
    [
        "Tesla T4",
        "NVIDIA L4",
        "Quadro RTX 6000",
        "NVIDIA RTX 6000 Ada Generation",
        "Tesla V100",
        "",
    ],
)
def test_refused_gpus_never_clone_or_train_and_are_told_what_to_pick(tmp_path: Path, gpu):
    assert D.ALLOWED_GPUS == ["A100", "H100", "RTX PRO 6000"] == list(D.DEFAULT_ALLOWED_GPUS)
    h = FakeHooks(tmp_path, gpu=gpu)
    h.setup = lambda *a: pytest.fail("cloned on a refused GPU")  # type: ignore[method-assign]
    out, drive = _go(tmp_path, h)
    assert h.trained == [] and out == "unassigned" and h.events == ["flush", "unassign"]
    log = (drive / "_session" / "driver.log").read_text()
    assert "G4 GPU" in log and "A100 GPU" in log and "1/64" not in log


def test_cell_2_list_is_what_cell_3_checks(tmp_path: Path):
    h = FakeHooks(tmp_path, gpu=G4)
    _go(tmp_path, h, allowed_gpus=["A100"])
    assert h.trained == []
    assert 'allowed_gpus=globals().get("ALLOWED_GPUS")' in SCRIPT.read_text()


def test_a_failed_timing_does_not_stop_training(tmp_path: Path):
    h = FakeHooks(tmp_path)
    h.fp64_rate = lambda repo: (_ for _ in ()).throw(RuntimeError("no cuda"))  # type: ignore[method-assign]
    out, _ = _go(tmp_path, h)
    assert h.trained == ["baseline_r", "baseline_b"] and out == "unassigned"
    assert "float64 timing failed" in (tmp_path / "local/_session/driver.log").read_text()


@pytest.mark.parametrize("second", [G4, A100])
def test_a_resume_on_another_gpu_is_logged_and_recorded(tmp_path: Path, second):
    import shutil

    first = FakeHooks(tmp_path, gpu=A100)

    def lost(repo, cfg, out, chunk, log):
        (Path(out) / "ckpt_latest.pt").write_bytes(b"half")
        raise KeyboardInterrupt

    first.train = lost  # type: ignore[method-assign]
    _go(tmp_path, first)
    shutil.rmtree(tmp_path / "local")
    out, drive = _go(tmp_path, FakeHooks(tmp_path, gpu=second))
    done = json.loads((drive / "baseline_r" / "DONE").read_text())
    assert out == "unassigned" and done["gpu_started"] == A100 and done["gpu"] == second
    assert done["mixed_hardware"] is (second != A100)
    log = (tmp_path / "local/_session/driver.log").read_text()
    assert ("baseline_r: MIXED HARDWARE" in log) is (second != A100)
    assert "baseline_b: MIXED" not in log  # B started fresh on the second GPU
    assert not (tmp_path / "local/baseline_r/HARDWARE.json").exists()


def test_projection_is_said_once_from_one_whole_segment():
    def lines(gpu):
        p = D.Projection(gpu, start=0.0)
        assert p.feed("adam 10000/10000 loss=1", 500.0) is None
        assert p.feed("lbfgs iter 250/5000 closures=267", 700.0) is None
        said = p.feed("lbfgs iter 500/5000 closures=539", 880.0)  # 180 s per 250 iterations
        assert p.feed("lbfgs iter 750/5000 closures=800", 1060.0) is None
        return said

    # 880 s so far plus 18 segments of 180 s = 4120 s
    assert "about 1.1 h (about 11.0 units at 9.59 units/h)" in lines(A100)
    assert "about 1.1 h (units: rate not measured" in lines(G4)


def test_the_real_train_hook_prints_the_projection_and_keeps_the_log(tmp_path: Path, monkeypatch):
    out_lines = ["lbfgs iter 250/5000 x\n", "lbfgs iter 500/5000 x\n", "lbfgs iter 750/5000 x\n"]
    proc = types.SimpleNamespace(stdout=iter(out_lines), wait=lambda: 0)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: proc)
    said: list[str] = []
    h = D.ColabHooks(work=tmp_path / "w")
    h.gpu = G4
    assert h.train(tmp_path, "config/a.yaml", tmp_path / "out", 1, said.append) == 0
    assert sum("a: projection for this run" in m for m in said) == 1
    assert (tmp_path / "out" / "train.log").read_text() == "".join(out_lines)
