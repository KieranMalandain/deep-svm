"""B01: the Mac pilot configs and launch script.

Config rules, enforced on parsed YAML (never on text): the pilots differ from their baselines only
in device, lbfgs.iterations and lbfgs.segment, and from each other in the x warp. The baseline
fingerprints are pinned so a stray edit to a baseline is loud. The script tests use a throwaway git
repo and fake uv/caffeinate on PATH: they test the shell logic only, never a training run.
"""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import time
from pathlib import Path

import yaml

from deep_svm.config import ROOT, train_config
from deep_svm.train.checkpoint import config_fingerprint

SCRIPT = ROOT / "scripts" / "pilot_mac.sh"


def _load(name: str) -> dict:
    return yaml.safe_load((ROOT / f"config/{name}.yaml").read_text())


def test_pilot_differs_from_its_baseline_only_in_the_three_allowed_keys():
    for k in "rb":
        pilot, base = _load(f"pilot_cpu_{k}"), _load(f"baseline_{k}")
        assert (pilot["device"], pilot["lbfgs"]["iterations"], pilot["lbfgs"]["segment"]) == (
            "cpu",
            500,
            50,
        )
        assert (base["device"], base["lbfgs"]["iterations"], base["lbfgs"]["segment"]) == (
            "cuda",
            5000,
            250,
        )
        for d in (pilot, base):
            d["device"] = d["lbfgs"]["iterations"] = d["lbfgs"]["segment"] = None
        assert pilot == base


def test_pilots_differ_from_each_other_in_the_x_warp_only():
    r, b = _load("pilot_cpu_r"), _load("pilot_cpu_b")
    assert (r["data"]["warp"], b["data"]["warp"]) == ("R", "B")
    r["data"]["warp"] = b["data"]["warp"] = "x"
    assert r == b
    assert train_config(Path("config/pilot_cpu_r.yaml")).seed == 17


def test_baseline_fingerprints_are_unchanged():
    assert config_fingerprint(train_config(Path("config/baseline_r.yaml"))).startswith("9425c881")
    assert config_fingerprint(train_config(Path("config/baseline_b.yaml"))).startswith("cf57ec5b")


PILOT_R_FP, PILOT_B_FP = "c370d164", "d2d7c532"
V2 = {
    "ctl": ("payoff_signed", None),
    "a010": ("smooth_payoff", 0.10),
    "a030": ("smooth_payoff", 0.30),
    "bs": ("black_scholes", None),
}


def test_v2_pilots_differ_from_the_b_pilot_only_in_model_base_and_epsilon():
    """B04M: the Eq. 10 B pilot is the comparison, so nothing else may differ."""
    for name, (base, epsilon) in V2.items():
        pilot, ref = _load(f"pilot_v2_{name}"), _load("pilot_cpu_b")
        model = pilot["model"]
        assert model.pop("base") == base and model.pop("epsilon", None) == epsilon
        assert pilot == ref
        cfg = train_config(Path(f"config/pilot_v2_{name}.yaml"))
        assert (cfg.model.base, cfg.model.epsilon) == (base, epsilon)
        assert cfg.seed == 17 and cfg.data.warp == "B" and cfg.device == "cpu"


def test_b01_pilot_fingerprints_are_unchanged_and_v2_ones_differ():
    """Pinned at B04M time, computed with the pre-B04M code (the default dump omits base)."""
    pins = {"pilot_cpu_r": PILOT_R_FP, "pilot_cpu_b": PILOT_B_FP}
    for name, pin in pins.items():
        assert config_fingerprint(train_config(Path(f"config/{name}.yaml"))).startswith(pin)
    fps = {config_fingerprint(train_config(Path(f"config/pilot_v2_{n}.yaml"))) for n in V2}
    fps.add(config_fingerprint(train_config(Path("config/pilot_cpu_b.yaml"))))
    assert len(fps) == len(V2) + 1


# ------------------------------------------------------------------------------------ script


def _repo(tmp: Path, dirty: bool) -> tuple[Path, dict[str, str]]:
    repo = tmp / "repo"
    (repo / "scripts").mkdir(parents=True)
    shutil.copy(SCRIPT, repo / "scripts" / "pilot_mac.sh")
    (repo / "config").mkdir()
    (repo / ".gitignore").write_text("data/\n")  # as in the real repo: runs are not "dirt"
    for k in ("pilot_cpu_r", "pilot_cpu_b", *(f"pilot_v2_{n}" for n in V2)):
        (repo / f"config/{k}.yaml").write_text("seed: 17\n")
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp), "GIT_CONFIG_GLOBAL": "/dev/null"}
    for args in (
        ["init", "-q"],
        ["add", "-A"],
        ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"],
    ):
        subprocess.run(["git", *args], cwd=repo, env=env, check=True)
    if dirty:
        (repo / "scripts" / "stray.txt").write_text("x")
    bin_dir = tmp / "bin"
    bin_dir.mkdir()
    fakes = {
        # uv records its arguments and the thread env, writes the pid file like run.py, then sleeps.
        "uv": (
            "#!/bin/bash\n"
            'echo "uv $* OMP=$OMP_NUM_THREADS MKL=$MKL_NUM_THREADS" >> "$FAKE_LOG"\n'
            'if [[ "$1" == "sync" ]]; then exit 0; fi\n'
            'out=""; while [[ $# -gt 0 ]]; do [[ "$1" == --out ]] && out="$2"; shift; done\n'
            'echo $$ > "$out/.train.pid"\n'
            "trap 'exit 75' USR1\n"
            "for i in $(seq 1 300); do sleep 0.1; done\n"
        ),
        "caffeinate": '#!/bin/bash\necho "caffeinate $1" >> "$FAKE_LOG"\nshift\nexec "$@"\n',
    }
    for name, body in fakes.items():
        path = bin_dir / name
        path.write_text(body)
        path.chmod(path.stat().st_mode | stat.S_IEXEC)
    env["PATH"] = f"{bin_dir}:/usr/bin:/bin"
    env["FAKE_LOG"] = str(tmp / "log.txt")
    return repo, env


def _run(repo: Path, env: dict[str, str], *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["/bin/bash", "scripts/pilot_mac.sh", *args],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_script_is_valid_bash():
    subprocess.run(["/bin/bash", "-n", str(SCRIPT)], check=True)


def test_dirty_tree_is_refused_even_for_a_dry_run(tmp_path: Path):
    repo, env = _repo(tmp_path, dirty=True)
    for args in ((), ("--dry-run",)):
        done = _run(repo, env, *args)
        assert done.returncode == 1 and "dirty" in done.stderr
    assert not (tmp_path / "log.txt").exists() and not (repo / "data").exists()


def test_dry_run_prints_both_commands_and_starts_nothing(tmp_path: Path):
    repo, env = _repo(tmp_path, dirty=False)
    done = _run(repo, env, "--dry-run")
    assert done.returncode == 0, done.stderr
    for k in "RB":
        assert f"--config config/pilot_cpu_{k.lower()}.yaml --out data/b01_pilot/{k}" in done.stdout
    assert "OMP_NUM_THREADS=4" in done.stdout and "--resume-latest" in done.stdout
    assert not (tmp_path / "log.txt").exists() and not (repo / "data").exists()


def test_start_detaches_both_runs_then_stop_checkpoints_them(tmp_path: Path):
    repo, env = _repo(tmp_path, dirty=False)
    done = _run(repo, {**env, "THREADS": "3"})
    assert done.returncode == 0, done.stderr
    pids = []
    for k in "RB":
        pidfile = repo / f"data/b01_pilot/{k}/.train.pid"
        for _ in range(100):
            if pidfile.exists() and pidfile.read_text().strip():
                break
            time.sleep(0.1)
        pids.append(int(pidfile.read_text()))
    log = (tmp_path / "log.txt").read_text()
    assert log.count("caffeinate -i") == 2 and log.count("OMP=3 MKL=3") == 2
    assert log.count("--resume-latest") == 2 and "uv sync --locked" in log
    # A second launch while alive is refused rather than starting a duplicate.
    again = _run(repo, env)
    assert again.returncode == 1 and "already running" in again.stderr
    stop = _run(repo, env, "--stop")
    assert stop.returncode == 0 and stop.stdout.count("SIGUSR1 to pid") == 2
    for pid in pids:
        for _ in range(100):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.1)
        else:
            os.kill(pid, 9)
            raise AssertionError(f"pid {pid} survived SIGUSR1")


def test_runs_list_dry_run_names_each_run_with_its_own_threads(tmp_path: Path):
    repo, env = _repo(tmp_path, dirty=False)
    runs = "ctl:config/pilot_v2_ctl.yaml a010:config/pilot_v2_a010.yaml:2"
    done = _run(repo, {**env, "RUNS": runs, "THREADS": "3"}, "--dry-run")
    assert done.returncode == 0, done.stderr
    assert "ctl: OMP_NUM_THREADS=3" in done.stdout and "a010: OMP_NUM_THREADS=2" in done.stdout
    assert "--config config/pilot_v2_a010.yaml --out data/b04m_pilot/a010" in done.stdout
    assert "b01_pilot" not in done.stdout and not (repo / "data").exists()


def test_bad_runs_are_refused_before_anything_starts(tmp_path: Path):
    repo, env = _repo(tmp_path, dirty=False)
    bad = (
        "onlyname", "a:x.yaml a:y.yaml", "a/b:x.yaml", "a:x:2:3",
        "a:config/pilot_v2_ctl.yaml:two",  # threads not an integer
        "a:config/pilot_v2_ctl.yaml:0",  # zero threads
        "a:config/missing.yaml",  # config must exist
        "a:config/*.yaml",  # no glob expansion: the literal path does not exist
        "a;b:config/pilot_v2_ctl.yaml",  # unsafe name
    )  # fmt: skip
    for runs in bad:
        done = _run(repo, {**env, "RUNS": runs})
        assert done.returncode == 2, (runs, done.stderr)
    assert not (tmp_path / "log.txt").exists() and not (repo / "data").exists()


def test_runs_list_starts_each_run_in_its_own_directory_then_stop_reaches_all(tmp_path: Path):
    repo, env = _repo(tmp_path, dirty=False)
    runs = "ctl:config/pilot_cpu_r.yaml bs:config/pilot_cpu_b.yaml:2"
    done = _run(repo, {**env, "RUNS": runs, "THREADS": "3"})
    assert done.returncode == 0, done.stderr
    pids = []
    for k in ("ctl", "bs"):
        pidfile = repo / f"data/b04m_pilot/{k}/.train.pid"
        for _ in range(100):
            if pidfile.exists() and pidfile.read_text().strip():
                break
            time.sleep(0.1)
        pids.append(int(pidfile.read_text()))
    log = (tmp_path / "log.txt").read_text()
    assert "OMP=3 MKL=3" in log and "OMP=2 MKL=2" in log and log.count("caffeinate -i") == 2
    assert not (repo / "data/b01_pilot").exists()
    stop = _run(repo, {**env, "RUNS": runs}, "--stop")
    assert stop.returncode == 0 and stop.stdout.count("SIGUSR1 to pid") == 2
    for pid in pids:
        for _ in range(100):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.1)
        else:
            os.kill(pid, 9)
            raise AssertionError(f"pid {pid} survived SIGUSR1")


def test_out_root_moves_every_run_and_stop_uses_the_same_path(tmp_path: Path):
    repo, env = _repo(tmp_path, dirty=False)
    out = tmp_path / "elsewhere"
    default = _run(repo, {**env, "OUT_ROOT": str(out)}, "--dry-run")
    assert default.returncode == 0, default.stderr
    for k in "RB":
        assert f"--out {out}/{k} " in default.stdout
    runs = {**env, "OUT_ROOT": str(out), "RUNS": "ctl:config/pilot_v2_ctl.yaml"}
    done = _run(repo, runs, "--dry-run")
    assert f"--out {out}/ctl " in done.stdout and "data/b04m_pilot" not in done.stdout
    # real start, then --stop with the same OUT_ROOT reaches the pid file there
    started = _run(repo, {**runs, "THREADS": "1"})
    assert started.returncode == 0, started.stderr
    pidfile = out / "ctl/.train.pid"
    for _ in range(100):
        if pidfile.exists() and pidfile.read_text().strip():
            break
        time.sleep(0.1)
    pid = int(pidfile.read_text())
    stop = _run(repo, runs, "--stop")
    assert "ctl: SIGUSR1" in stop.stdout and not (repo / "data").exists()
    for _ in range(100):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        os.kill(pid, 9)
        raise AssertionError("survived SIGUSR1")
