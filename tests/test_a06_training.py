"""A06 hardening of the training path, tested on the Mac (CPU) with signals, mocks and fakes.

Each test names the CUDA-readiness-review finding it covers. Nothing here needs a GPU: CUDA-only
branches are exercised by monkeypatching the torch.cuda queries they make, and the module
docstring of each such test says so. What a mock cannot show (real device placement, real
memory) is listed in docs/findings/preflight_mac_2026-12-20.md as untested on CUDA.
"""

from __future__ import annotations

import errno
import hashlib
import importlib.util
import json
import os
import platform
import signal
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml
from typer.testing import CliRunner

from deep_svm import provenance
from deep_svm.config import ROOT, TrainConfig, train_config
from deep_svm.train import loop
from deep_svm.train.checkpoint import (
    diff_checkpoints,
    load_checkpoint,
    save_checkpoint,
)
from deep_svm.train.loop import (
    EXIT_INTERRUPTED,
    EXIT_OOM,
    TrainingInterrupted,
    TrainingOutOfMemory,
    enforce_determinism,
    restore_cuda_rng,
    run_training,
)

REPO = ROOT
_smoke = importlib.import_module("test_training_smoke")  # tests/ is on sys.path; no package needed
TINY: dict[str, Any] = _smoke.TINY
tiny = _smoke.tiny


def _run_cli() -> Any:
    spec = importlib.util.spec_from_file_location("run_cli", REPO / "run.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ------------------------------------------------- CPU stays bit-identical to the A04 smoke (I4)

# What the A04 code (epic commit c3cdb88, before any A06 change) produced for the TINY config,
# in two forms. Both come from `python scripts`-free steps documented in the A06b result section:
#   * exact SHA-256 over every model, Adam and pool byte plus the counters, valid ONLY on the
#     machine type that made it (macOS arm64): float64 reductions and libm differ in the last bits
#     elsewhere, and the repo rule (the A02 lesson) is no bit-equality across platforms;
#   * per-tensor numeric fingerprints (norm, sum, three fixed random projections), compared with
#     a relative tolerance everywhere else. The test is never skipped.
_GOLDEN = {
    "adam_end": "6d74ed4216a967440168f7cacf2a4104812e05ced3cd6a9021758091ab506bb7",
    "final": "bb502beae341c347e085cd0c820d3715c63a238a00346b753e36fedc344866fd",
}
_GOLDEN_PLATFORM = ("darwin", "arm64")
_GOLDEN_FINGERPRINTS = json.loads(
    (Path(__file__).parent / "fixtures" / "a04_tiny_fingerprints.json").read_text()
)
# Tolerances, relative to each tensor's L2 norm. Evidence for the size of honest platform noise:
# the review measured a 1e-16 weight perturbation growing to about 2e-15 through Adam and to
# about 1.7e-11 in the final weights after L-BFGS (its line search amplifies). The Adam-stage
# tolerance leaves ~5 orders of margin over that noise, the final one ~4. What a real regression
# does is far larger: a 1% learning-rate change moves the tiny model's weights by ~1e-4 relative,
# a changed seed, batch draw, RAR slot or Adam epsilon moves them by 1e-6 to 1, and any counter
# or pool-row error is compared exactly or at 1e-9 here.
_FINGERPRINT_TOLERANCE = {"adam_end": 1e-9, "final": 1e-7}


def _fingerprint(payload: dict[str, Any]) -> str:
    h = hashlib.sha256()

    def feed(t: torch.Tensor) -> None:
        h.update(t.detach().cpu().contiguous().numpy().tobytes())

    for key in sorted(payload["model"]):
        feed(payload["model"][key])
    for pid in sorted(payload["adam"]["state"]):
        state = payload["adam"]["state"][pid]
        for key in sorted(state):
            feed(state[key])
    for name in sorted(payload["pools"]):
        feed(payload["pools"][name]["branch"])
        feed(payload["pools"][name]["trunk"])
    h.update(json.dumps(payload["counters"], sort_keys=True).encode())
    return h.hexdigest()


def tensor_fingerprints(payload: dict[str, Any]) -> dict[str, Any]:
    """Numeric fingerprints of everything ``_fingerprint`` hashes, keyed by tensor path."""
    from deep_svm.preflight import fingerprint_state

    tensors: dict[str, torch.Tensor] = {}
    for key, value in payload["model"].items():
        tensors[f"model/{key}"] = value
    for pid, state in payload["adam"]["state"].items():
        for key, value in state.items():
            tensors[f"adam/{pid}/{key}"] = torch.as_tensor(value, dtype=torch.float64)
    for name, pool in payload["pools"].items():
        for part, value in pool.items():
            tensors[f"pools/{name}/{part}"] = value
    return fingerprint_state(tensors)


def test_cpu_training_matches_the_a04_code(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    """A06 changes nothing numerically on CPU.

    On the machine type that produced the reference (macOS arm64) the match is bit-exact. On any
    other platform the same run is compared tensor by tensor with a stated relative tolerance;
    the measured differences are printed so the CI log records the platform noise.
    """
    from deep_svm.preflight import compare_fingerprints

    run_training(tiny(), tmp_path)
    exact = (sys.platform, platform.machine()) == _GOLDEN_PLATFORM
    measured = {}
    for name, golden in _GOLDEN.items():
        payload = load_checkpoint(tmp_path / f"ckpt_{name}.pt")
        reference = _GOLDEN_FINGERPRINTS[name]
        measured[name] = compare_fingerprints(tensor_fingerprints(payload), reference["tensors"])
        assert payload["counters"] == reference["counters"], name
        if exact:
            assert _fingerprint(payload) == golden, name
    with capsys.disabled():
        print(
            f"\n[a04-golden] platform={sys.platform}/{platform.machine()} "
            f"exact_sha_checked={exact} "
            + " ".join(f"{k}_rel={v:.3e}" for k, v in measured.items())
        )
    for name, error in measured.items():
        assert error <= _FINGERPRINT_TOLERANCE[name], (name, error)


def _strip_additive(payload: dict[str, Any]) -> dict[str, Any]:
    """Drop the keys A06 added to RAR events so a pre-A06 checkpoint can be diffed exactly."""
    for event in payload["rar_events"]:
        event.pop("best_sha256", None)
        event.pop("slots_sha256", None)
    return payload


@pytest.mark.needs_data
def test_smoke_run_is_bit_identical_to_the_committed_a04_reference(tmp_path: Path):
    """The real Gate A smoke (data/a04_smoke, not committed) against a fresh A06 run, exact."""
    reference = REPO / "data/a04_smoke/uninterrupted/ckpt_final.pt"
    if not reference.exists():
        pytest.skip("data/a04_smoke is not present")
    result = run_training(train_config(Path("config/training_smoke.yaml")), tmp_path)
    diff = diff_checkpoints(
        load_checkpoint(reference), _strip_additive(load_checkpoint(result.final_checkpoint))
    )
    assert diff["bit_identical"] and diff["passed"], diff["max_abs_by_section"]


# ------------------------------------------------------------------------------ signals (I1)


def _signal_after(monkeypatch: pytest.MonkeyPatch, *, adam_step: int | None = None,
                  saved: str | None = None) -> None:  # fmt: skip
    """Deliver a real SIGUSR1 to this process at a chosen point inside the loop."""
    if adam_step is not None:
        original = loop._Run.adam_update

        def adam_update(self: loop._Run) -> None:
            original(self)
            if self.state.adam_step == adam_step:
                signal.raise_signal(signal.SIGUSR1)

        monkeypatch.setattr(loop._Run, "adam_update", adam_update)
    if saved is not None:
        save = loop._Run.save

        def after_save(self: loop._Run, name: str, **kwargs: Any) -> Path:
            path = save(self, name, **kwargs)
            if name == saved:
                signal.raise_signal(signal.SIGUSR1)
            return path

        monkeypatch.setattr(loop._Run, "save", after_save)


@pytest.mark.parametrize(
    ("kind", "where"),
    [
        ("adam", 2),  # right after a regular adam checkpoint
        ("adam", 3),  # a RAR update: rar_before is written, RAR is still due
        ("adam", 5),  # no regular checkpoint at this update: only ckpt_latest is written
        ("saved", "lbfgs_000002"),  # between L-BFGS segments
    ],
)
def test_sigusr1_stops_at_a_safe_point_and_the_resume_is_bit_identical(
    kind: str, where: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = tiny()
    uninterrupted = run_training(cfg, tmp_path / "u")
    with monkeypatch.context() as m:
        _signal_after(m, **({"adam_step": where} if kind == "adam" else {"saved": where}))
        with pytest.raises(TrainingInterrupted) as stopped:
            run_training(cfg, tmp_path / "r")
    assert stopped.value.checkpoint == tmp_path / "r" / "ckpt_latest.pt"
    assert not (tmp_path / "r" / ".train.pid").exists()  # cleaned up on the way out
    assert signal.getsignal(signal.SIGUSR1) in (signal.SIG_DFL, signal.SIG_IGN) or callable(
        signal.getsignal(signal.SIGUSR1)
    )
    assert not (tmp_path / "r" / "ckpt_final.pt").exists()  # it really stopped early
    resumed = run_training(cfg, tmp_path / "r", resume=stopped.value.checkpoint)
    diff = diff_checkpoints(
        load_checkpoint(uninterrupted.final_checkpoint), load_checkpoint(resumed.final_checkpoint)
    )
    assert diff["bit_identical"], (diff["mismatches"][:3], diff["max_abs_by_section"])


def test_the_stop_flag_is_never_honoured_mid_closure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """A signal raised INSIDE the loss evaluation is deferred to the next safe point."""
    calls = {"n": 0}
    original = loop.evaluate_loss

    def evaluate(*args: Any, **kwargs: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 2:
            signal.raise_signal(signal.SIGUSR1)  # inside the 2nd Adam closure
        return original(*args, **kwargs)

    monkeypatch.setattr(loop, "evaluate_loss", evaluate)
    with pytest.raises(TrainingInterrupted) as stopped:
        run_training(tiny(), tmp_path)
    payload = load_checkpoint(stopped.value.checkpoint)
    # Update 2 finished completely (counter and history agree) before the process stopped.
    assert payload["adam_step"] == 2 and len(payload["history"]) == 2
    assert payload["counters"]["adam_closures"] == 2


def test_cli_exit_code_is_75_after_a_signal_stop(tmp_path: Path):
    """A real subprocess, a real SIGUSR1, the real exit code Slurm's requeue logic keys on."""
    config = tmp_path / "tiny.yaml"
    config.write_text(yaml.safe_dump(TINY), encoding="utf-8")
    runner = tmp_path / "driver.py"
    runner.write_text(
        textwrap.dedent(
            f"""
            import os, signal, sys
            sys.path.insert(0, {str(REPO)!r})
            from deep_svm.train import loop
            import run
            original = loop._Run.adam_update
            def adam_update(self):
                original(self)
                if self.state.adam_step == 3:
                    os.kill(os.getpid(), signal.SIGUSR1)
            loop._Run.adam_update = adam_update
            run.app(["train", "--config", {str(config)!r}, "--out", {str(tmp_path / "o")!r}])
            """
        ),
        encoding="utf-8",
    )
    done = subprocess.run(
        [sys.executable, "-I", str(runner)], capture_output=True, text=True, check=False
    )
    assert done.returncode == EXIT_INTERRUPTED == 75, done.stderr[-500:]
    assert json.loads(done.stdout.strip().splitlines()[-1])["status"] == "interrupted"
    assert (tmp_path / "o" / "ckpt_latest.pt").exists()


def test_handler_only_sets_a_flag():
    flag = loop.StopFlag()
    assert not flag.requested
    flag(signal.SIGUSR1, None)
    assert flag.requested


# ------------------------------------------------------------------------------- OOM (I8)


def test_out_of_memory_writes_oom_json_exits_3_and_writes_no_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    original = loop.evaluate_loss
    calls = {"n": 0}

    def evaluate(*args: Any, **kwargs: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 3:  # the third Adam closure: after the update-2 checkpoint
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 20.00 GiB")
        return original(*args, **kwargs)

    monkeypatch.setattr(loop, "evaluate_loss", evaluate)
    out = tmp_path / "run"
    with pytest.raises(TrainingOutOfMemory) as oom:
        run_training(tiny(), out)
    record = json.loads((out / "oom.json").read_text())
    assert oom.value.record == out / "oom.json"
    assert record["chunk_size"] == 16 and record["stage"] == "adam" and record["adam_step"] == 2
    assert "out of memory" in record["error"] and "memory_summary" in record
    # Only what the loop wrote BEFORE the failure; the handler wrote no checkpoint of its own.
    assert sorted(p.name for p in out.glob("ckpt_*.pt")) == [
        "ckpt_adam_000002.pt",
        "ckpt_latest.pt",
    ]
    assert load_checkpoint(out / "ckpt_latest.pt")["adam_step"] == 2

    cli = _run_cli()
    calls["n"] = 0
    config = tmp_path / "tiny.yaml"
    config.write_text(yaml.safe_dump(TINY), encoding="utf-8")
    result = CliRunner().invoke(
        cli.app, ["train", "--config", str(config), "--out", str(tmp_path / "cli")]
    )
    assert result.exit_code == EXIT_OOM == 3


# ---------------------------------------------------------------- determinism and CUDA guards


def test_determinism_is_required_on_cuda_and_untouched_on_cpu(monkeypatch: pytest.MonkeyPatch):
    """Mock: no GPU needed to test the policy (review I4)."""
    seen: list[bool] = []
    monkeypatch.setattr(torch, "use_deterministic_algorithms", lambda flag: seen.append(flag))
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    enforce_determinism(torch.device("cpu"))
    assert seen == []
    with pytest.raises(ValueError, match="CUBLAS_WORKSPACE_CONFIG"):
        enforce_determinism(torch.device("cuda"))
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:2")
    with pytest.raises(ValueError, match="CUBLAS_WORKSPACE_CONFIG"):
        enforce_determinism(torch.device("cuda"))
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    enforce_determinism(torch.device("cuda"))
    assert seen == [True]


def test_cuda_rng_restore_is_guarded_for_fewer_visible_gpus(monkeypatch: pytest.MonkeyPatch):
    """Mock: saved 4 states, 1 visible GPU, review N5."""
    restored: list[int] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "set_rng_state", lambda state, index: restored.append(index))
    states = [torch.zeros(16, dtype=torch.uint8) for _ in range(4)]
    assert restore_cuda_rng(states) == 1 and restored == [0]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert restore_cuda_rng(states) == 0


def test_cpu_runs_do_not_save_a_cuda_rng_state(tiny_checkpoint: Path):
    assert "torch_cuda" not in load_checkpoint(tiny_checkpoint)["rng"]


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("a06_tiny")
    return run_training(tiny(), out).final_checkpoint


def test_resume_loads_the_checkpoint_to_cpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Review N1: the payload is loaded on CPU whatever the training device."""
    devices: list[Any] = []
    original = loop.load_checkpoint

    def spy(path: Path, device: Any = "cpu") -> dict[str, Any]:
        devices.append(device)
        return original(path, device)

    monkeypatch.setattr(loop, "load_checkpoint", spy)
    first = run_training(tiny(), tmp_path / "a")
    run_training(tiny(), tmp_path / "b", resume=first.out / "ckpt_adam_000002.pt")
    assert devices == ["cpu"]


def test_the_directory_is_fsynced_after_the_atomic_replace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Review N6: the rename is made durable by fsync of the containing directory."""
    events: list[str] = []
    real_replace, real_fsync, real_open = os.replace, os.fsync, os.open
    dir_fds: set[int] = set()

    def replace(src: Any, dst: Any) -> None:
        events.append("replace")
        real_replace(src, dst)

    def opener(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        fd = real_open(path, flags, *args, **kwargs)
        if Path(path).is_dir():
            dir_fds.add(fd)
        return fd

    def fsync(fd: int) -> None:
        events.append("fsync-dir" if fd in dir_fds else "fsync-file")
        real_fsync(fd)

    monkeypatch.setattr(os, "replace", replace)
    monkeypatch.setattr(os, "open", opener)
    monkeypatch.setattr(os, "fsync", fsync)
    save_checkpoint(tmp_path / "x.pt", {"a": torch.zeros(2)})
    assert events == ["fsync-file", "replace", "fsync-dir"]


def test_a_filesystem_that_cannot_fsync_a_directory_is_tolerated_but_eio_is_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    def failing(code: int):
        def fsync(fd: int) -> None:
            if os.fstat(fd).st_mode & 0o040000:
                raise OSError(code, os.strerror(code))

        return fsync

    monkeypatch.setattr(os, "fsync", failing(errno.EINVAL))
    save_checkpoint(tmp_path / "ok.pt", {"a": torch.zeros(1)})
    monkeypatch.setattr(os, "fsync", failing(errno.EIO))
    with pytest.raises(OSError, match="Input/output"):
        save_checkpoint(tmp_path / "bad.pt", {"a": torch.zeros(1)})


# ------------------------------------------------------------------ RAR hashes (I9), sessions (I3)


def test_every_rar_event_carries_the_selection_hashes(tiny_checkpoint: Path):
    events = load_checkpoint(tiny_checkpoint)["rar_events"]
    assert len(events) == 2
    for event in events:
        assert len(event["best_sha256"]) == len(event["slots_sha256"]) == 64
    assert events[0]["best_sha256"] != events[1]["best_sha256"]


def test_sessions_are_appended_at_each_process_start_and_ignored_by_diffs(tmp_path: Path):
    cfg = tiny()
    first = run_training(cfg, tmp_path / "a")
    resumed = run_training(cfg, tmp_path / "b", resume=first.out / "ckpt_adam_000002.pt")
    sessions = load_checkpoint(first.final_checkpoint)["sessions"]
    assert len(sessions) == 1
    both = load_checkpoint(resumed.final_checkpoint)["sessions"]
    assert len(both) == 2  # the first process's record (inside the snapshot) plus this one
    assert both[0]["config_sha256"] == sessions[0]["config_sha256"]
    assert both[1]["started_unix"] >= both[0]["started_unix"]
    session = sessions[0]
    assert session["git"]["sha"] and session["uv_lock_sha256"] and session["config_sha256"]
    assert session["torch"] == torch.__version__ and session["determinism"] is not None
    assert session["device"] == "cpu" and session["gpu"] is None
    diff = diff_checkpoints(
        load_checkpoint(first.final_checkpoint), load_checkpoint(resumed.final_checkpoint)
    )
    assert diff["bit_identical"]


def test_gpu_change_on_resume_is_recorded_as_a_warning():
    previous = [{"gpu": {"name": "NVIDIA A100"}}]
    now: dict[str, Any] = {"gpu": {"name": "NVIDIA H100"}}
    loop._warn_if_gpu_changed(previous, now)
    assert "A100" in now["warnings"][0] and "H100" in now["warnings"][0]
    same: dict[str, Any] = {"gpu": {"name": "NVIDIA A100"}}
    loop._warn_if_gpu_changed(previous, same)
    assert "warnings" not in same


# -------------------------------------------------------------------------------- provenance


def _git(cwd: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(cwd), "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    return done.stdout.strip()


def test_provenance_works_from_git_and_from_a_git_archive_without_dot_git(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    for name in (".gitattributes", provenance.SOURCE_COMMIT_FILE):
        (repo / name).write_text((REPO / name).read_text(), encoding="utf-8")
    (repo / "uv.lock").write_text("lock\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "x")
    _git(repo, "tag", "v9.9.9")
    sha = _git(repo, "rev-parse", "HEAD")
    live = provenance.git_state(repo)
    assert live == {"source": "git", "sha": sha, "dirty": False, "describe": "v9.9.9"}
    (repo / "uv.lock").write_text("changed\n", encoding="utf-8")
    assert provenance.git_state(repo)["dirty"] is True
    archive = tmp_path / "a.tar"
    _git(repo, "archive", "-o", str(archive), "HEAD")
    export = tmp_path / "export"
    export.mkdir()
    subprocess.run(["tar", "-xf", str(archive), "-C", str(export)], check=True)
    assert not (export / ".git").exists()
    assert provenance.git_state(export) == {
        "source": "export-subst", "sha": sha, "dirty": None, "describe": "v9.9.9",
    }  # fmt: skip
    # In an ordinary checkout the placeholder is literal text and must not be mistaken for a SHA.
    assert provenance.parse_source_commit((REPO / provenance.SOURCE_COMMIT_FILE).read_text()) == {
        "sha": None, "describe": None,
    }  # fmt: skip
    assert provenance.git_state(tmp_path / "nowhere")["source"] == "unknown"


def test_production_configs_refuse_a_dirty_or_unknown_tree_unless_allowed():
    clean = {"source": "git", "sha": "a" * 40, "dirty": False}
    dirty = {**clean, "dirty": True}
    unknown = {"source": "unknown", "sha": None, "dirty": None}
    export = {"source": "export-subst", "sha": "a" * 40, "dirty": None}
    prod, trial = Path("config/baseline_r.yaml"), Path("config/training_smoke.yaml")
    provenance.enforce_clean(prod, clean, False)
    provenance.enforce_clean(prod, export, False)
    provenance.enforce_clean(trial, dirty, False)  # only baseline_* is production
    provenance.enforce_clean(None, dirty, False)
    provenance.enforce_clean(prod, dirty, True)
    with pytest.raises(ValueError, match="dirty"):
        provenance.enforce_clean(prod, dirty, False)
    with pytest.raises(ValueError, match="cannot be established"):
        provenance.enforce_clean(prod, unknown, False)


def test_a_dirty_tree_blocks_a_baseline_run_before_any_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(
        provenance, "git_state", lambda root=ROOT: {"source": "git", "sha": "b" * 40, "dirty": True}
    )
    with pytest.raises(ValueError, match="production config"):
        run_training(tiny(), tmp_path / "a", config_path=Path("config/baseline_b.yaml"))
    assert not (tmp_path / "a").exists()  # refused before the run directory was touched
    result = run_training(
        tiny(), tmp_path / "b", config_path=Path("config/baseline_b.yaml"), allow_dirty=True
    )
    session = load_checkpoint(result.final_checkpoint)["sessions"][0]
    assert session["allow_dirty"] is True and session["git"]["dirty"] is True
    assert session["config_file"] == "baseline_b.yaml"


def test_glibc_comparison_handles_no_glibc():
    assert provenance.glibc_at_least((2, 28), "2.35") is True
    assert provenance.glibc_at_least((2, 28), "2.17") is False
    assert provenance.glibc_at_least((2, 28), None) is None or provenance.glibc_version()


# -------------------------------------------------------------------- checkpoint-diff modes (I5)


def _perturbed(payload: dict[str, Any], **edits: Any) -> dict[str, Any]:
    import copy

    out = copy.deepcopy(payload)
    for dotted, fn in edits.items():
        node: Any = out
        *head, last = dotted.split("__")

        def key(container: Any, part: str) -> Any:
            if isinstance(container, list) or (part not in container and part.isdigit()):
                return int(part)
            return part

        for part in head:
            node = node[key(node, part)]
        node[key(node, last)] = fn(node[key(node, last)])
    return out


def test_modes_apply_the_section_rules(tiny_checkpoint: Path):
    base = load_checkpoint(tiny_checkpoint)
    weight = next(iter(base["model"]))
    tiny_noise = _perturbed(base, **{f"model__{weight}": lambda t: t * (1 + 1e-12)})
    assert not diff_checkpoints(base, tiny_noise)["passed"]  # exact: any bit counts
    assert diff_checkpoints(base, tiny_noise, mode="resume")["passed"]
    assert diff_checkpoints(base, tiny_noise, mode="cross-device")["passed"]
    big = _perturbed(base, **{f"model__{weight}": lambda t: t * (1 + 1e-6)})
    assert not diff_checkpoints(base, big, mode="resume")["passed"]
    assert diff_checkpoints(base, big, mode="resume", rel_tol=1e-5)["passed"]
    # Counters, stage, RNG, pools and RAR hashes are exact in every mode.
    for edit in (
        {"counters__lbfgs_closures": lambda v: v + 1},
        {"stage": lambda v: "adam"},
        {"adam_step": lambda v: v + 1},
    ):
        assert not diff_checkpoints(base, _perturbed(base, **edit), mode="resume")["passed"], edit
    hashed = _perturbed(base, rar_events__0__best_sha256=lambda v: "0" * 64)
    assert not diff_checkpoints(base, hashed, mode="resume")["passed"]
    pool = _perturbed(base, pools__interior__trunk=lambda t: t + 1e-15)
    verdict = diff_checkpoints(base, pool, mode="resume")
    assert not verdict["passed"] and verdict["violations"][0]["rule"] == "exact"
    rng = _perturbed(base, rng__interior_sobol_offset=lambda v: v + 1)
    assert not diff_checkpoints(base, rng, mode="cross-device")["passed"]


def test_lbfgs_internals_and_trial_rows_are_reported_never_judged(tiny_checkpoint: Path):
    base = load_checkpoint(tiny_checkpoint)
    inner = base["lbfgs"]["state"]
    key = next(iter(inner))
    moved = _perturbed(
        base,
        **{
            f"lbfgs__state__{key}__t": lambda t: t * 1.01,
            f"lbfgs__state__{key}__d": lambda d: d * 1.01,
            "lbfgs_log__0__1": lambda v: v * 1.5,
        },
    )
    verdict = diff_checkpoints(base, moved, mode="resume")
    assert verdict["passed"], verdict["violations"]
    assert verdict["reported_only"]["lbfgs.t"]["max_rel"] > 1e-3
    assert verdict["reported_only"]["lbfgs.d"]["max_rel"] > 1e-3
    assert "lbfgs_log" in verdict["reported_only"]
    assert not diff_checkpoints(base, moved)["passed"]  # exact mode judges everything
    # A changed L-BFGS COUNTER is still a violation: only the tensors are reported.
    counter = _perturbed(base, **{f"lbfgs__state__{key}__n_iter": lambda v: v + 1})
    assert not diff_checkpoints(base, counter, mode="resume")["passed"]


def test_cross_device_ignores_the_device_config_hash_and_cuda_rng(tiny_checkpoint: Path):
    base = load_checkpoint(tiny_checkpoint)
    gpu = _perturbed(base, config__device=lambda v: "cuda", config_sha256=lambda v: "f" * 64)
    gpu["rng"]["torch_cuda"] = [torch.ones(16, dtype=torch.uint8)]
    assert not diff_checkpoints(base, gpu, mode="resume")["passed"]
    assert diff_checkpoints(base, gpu, mode="cross-device")["passed"]
    with pytest.raises(ValueError, match="mode"):
        diff_checkpoints(base, base, mode="loose")


def test_checkpoint_diff_cli_takes_a_mode(tiny_checkpoint: Path):
    cli = _run_cli()
    result = CliRunner().invoke(
        cli.app,
        ["checkpoint-diff", str(tiny_checkpoint), str(tiny_checkpoint), "--mode", "resume"],
    )
    assert result.exit_code == 0
    assert json.loads(result.stdout)["passed"] is True


def test_lbfgs_segment_length_does_not_change_the_trajectory(tmp_path: Path):
    """Why the preflight may recommend a shorter segment to fit the SIGUSR1 lead time: with the
    tolerance stops off, one 4-iteration step and four 1-iteration steps end at the same weights."""
    whole = run_training(tiny(lbfgs={"segment": 4}), tmp_path / "whole")
    pieces = run_training(tiny(lbfgs={"segment": 1}), tmp_path / "pieces")
    a, b = load_checkpoint(whole.final_checkpoint), load_checkpoint(pieces.final_checkpoint)
    for name in a["model"]:
        torch.testing.assert_close(a["model"][name], b["model"][name], rtol=1e-9, atol=1e-12)


def test_train_config_baselines_still_validate():
    for name in ("baseline_r", "baseline_b"):
        assert isinstance(train_config(Path(f"config/{name}.yaml")), TrainConfig)


# ------------------------------------------------------------------------------- review round


def test_a_nan_in_the_last_parameters_gradient_is_caught(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """The finiteness check must look at EVERY gradient, not just the first (review nit d)."""
    original = loop.evaluate_loss
    calls = {"n": 0}

    def evaluate(model: Any, *args: Any, **kwargs: Any) -> Any:
        parts = original(model, *args, **kwargs)
        calls["n"] += 1
        if calls["n"] == 2:
            list(model.parameters())[-1].grad[...] = float("nan")
        return parts

    monkeypatch.setattr(loop, "evaluate_loss", evaluate)
    with pytest.raises(loop.NonFiniteLossError, match="non-finite"):
        run_training(tiny(), tmp_path)


@pytest.mark.parametrize(
    ("message", "is_oom"),
    [
        ("CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling cublasCreate", True),
        ("CUDA error: out of memory", True),
        ("CUDA error: an illegal memory access was encountered", False),
        ("boom", False),
    ],
)
def test_only_allocation_failures_count_as_out_of_memory(
    message: str, is_oom: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    original = loop.evaluate_loss
    calls = {"n": 0}

    def evaluate(*args: Any, **kwargs: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError(message)
        return original(*args, **kwargs)

    monkeypatch.setattr(loop, "evaluate_loss", evaluate)
    if is_oom:
        with pytest.raises(TrainingOutOfMemory):
            run_training(tiny(), tmp_path)
        record = json.loads((tmp_path / "oom.json").read_text())
        assert "fresh run" in record["advice"] and "refused" in record["advice"]
    else:
        with pytest.raises(RuntimeError, match=message):
            run_training(tiny(), tmp_path)
        assert not (tmp_path / "oom.json").exists()


def test_the_handler_is_installed_before_the_pid_file_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    events: list[str] = []
    real_signal, real_write = signal.signal, Path.write_text

    def spy_signal(num: Any, handler: Any) -> Any:
        if num == signal.SIGUSR1 and isinstance(handler, loop.StopFlag):
            events.append("handler")
        return real_signal(num, handler)

    def spy_write(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self.name == ".train.pid":
            events.append("pid")
        return real_write(self, *args, **kwargs)

    monkeypatch.setattr(loop.signal, "signal", spy_signal)
    monkeypatch.setattr(Path, "write_text", spy_write)
    run_training(tiny(), tmp_path)
    assert events == ["handler", "pid"]


def test_a_failed_git_status_makes_the_production_guard_refuse(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "f").write_text("x")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "x")
    real = provenance._git

    def broken_status(root: Path, *args: str) -> str | None:
        return None if args and args[0] == "status" else real(root, *args)

    monkeypatch.setattr(provenance, "_git", broken_status)
    state = provenance.git_state(repo)
    assert state["source"] == "git" and state["dirty"] is None
    with pytest.raises(ValueError, match="git status. failed"):
        provenance.enforce_clean(Path("config/baseline_r.yaml"), state, False)
    provenance.enforce_clean(Path("config/baseline_r.yaml"), state, True)  # recorded override
    provenance.enforce_clean(Path("config/training_smoke.yaml"), state, False)
