"""C02: the ``integrated_variance`` base, Black-Scholes at w = theta tau + (nu - theta) g(tau).

``tests/test_model_bases.py`` runs its generic checks (exact terminal, finite derivatives and
parameter gradients at tau = 0, tiny tau and x = 0, signed head, continuous Delta) on this base too.
Here: what is specific to it. Tolerances scale with the roundoff autodiff must have: a first
x-derivative divides float64 epsilon by sqrt(w), a second one by w.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import yaml

from deep_svm.config import ROOT, TrainConfig, train_config
from deep_svm.model import (
    BRANCH_HIGH,
    BRANCH_LOW,
    BRANCH_NAMES,
    TRUNK_HIGH,
    TRUNK_LOW,
    TRUNK_NAMES,
    DeepONet,
    DeepONetConfig,
)
from deep_svm.pde import derivatives, greeks, operator_value, residual
from deep_svm.pipeline import run_jump_check
from deep_svm.reference import Point, deterministic, fourier
from deep_svm.train.checkpoint import config_fingerprint, diff_checkpoints, load_checkpoint
from deep_svm.train.loop import run_training

F64 = torch.float64
EPS = float(np.finfo(np.float64).eps)
TAUS = (None, 1e-1, 1e-2, 1e-3, 1e-6, 1e-10)  # None: uniform on [0, 1]


def _base(name: str = "integrated_variance") -> DeepONet:
    return DeepONet(DeepONetConfig(width=8, p=8, depth=2, base=name))


def _rows(n: int, tau: float | None, strip: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Uniform paper-box rows. ``strip`` moves x to |x| <= 6 sqrt(nu tau), where Gamma lives."""
    g = torch.Generator().manual_seed(2)

    def draw(low: tuple[float, ...], high: tuple[float, ...]) -> torch.Tensor:
        lo, hi = torch.tensor(low, dtype=F64), torch.tensor(high, dtype=F64)
        return lo + (hi - lo) * torch.rand(n, len(low), generator=g, dtype=F64)

    branch, trunk = draw(BRANCH_LOW, BRANCH_HIGH), draw(TRUNK_LOW, TRUNK_HIGH)
    if tau is not None:
        trunk[:, 2] = tau
    if strip:
        trunk[:, 0] *= 3 * torch.sqrt(trunk[:, 1] * trunk[:, 2])
    return branch, trunk


def _point(branch: torch.Tensor, trunk: torch.Tensor) -> Point:
    values = [float(v) for v in torch.cat([branch, trunk])]
    fields: dict[str, Any] = dict(zip(BRANCH_NAMES + TRUNK_NAMES, values, strict=True))
    return Point(point_id="c02", case_id="c02", strike=1.0, **fields)


def _variance(branch: torch.Tensor, trunk: torch.Tensor) -> np.ndarray:
    """w, written here on its own in numpy."""
    kappa, theta = branch[:, 0].numpy(), branch[:, 1].numpy()
    nu, tau = trunk[:, 1].numpy(), trunk[:, 2].numpy()
    return theta * tau - (nu - theta) * np.expm1(-kappa * tau) / kappa


@pytest.mark.parametrize("strip", [False, True])
@pytest.mark.parametrize("tau", TAUS)
def test_price_delta_and_gamma_match_the_reference(tau: float | None, strip: bool):
    branch, trunk = _rows(400, tau, strip)
    ours = [v.numpy() for v in greeks(_base().base_value, branch, trunk)]
    ref = np.array([deterministic(_point(b, t)) for b, t in zip(branch, trunk, strict=True)]).T
    w = _variance(branch, trunk)
    # 1e-14 on price also rejects 1 - exp(-kappa tau) without expm1: 1e-12 off at tau = 1e-10.
    tolerances = (1e-14, 1e-14 + 20 * EPS / np.sqrt(w), 1e-13 + 20 * EPS / w)
    for name, a, b, tol in zip(("u", "delta", "k_gamma"), ours, ref, tolerances, strict=True):
        assert (np.abs(a - b) <= tol).all(), (name, tau, strip, float(np.abs(a - b).max()))


def test_it_is_the_heston_price_at_zero_vol_of_vol():
    """Against the Fourier pricer at sigma = 0, which never forms w, so w itself is checked."""
    branch, trunk = _rows(12, None, strip=False)
    trunk[:, 2] = 0.05 + 0.95 * trunk[:, 2]
    branch[:, 2] = 0.0
    ours = [v.numpy() for v in greeks(_base().base_value, branch, trunk)]
    ref = np.array([fourier(_point(b, t)) for b, t in zip(branch, trunk, strict=True)]).T
    for a, b in zip(ours, ref, strict=True):
        assert np.abs(a - b).max() < 1e-11


@pytest.mark.parametrize("strip", [False, True])
@pytest.mark.parametrize("tau", TAUS)
def test_the_residual_is_only_the_two_sigma_terms(tau: float | None, strip: bool):
    branch, trunk = _rows(1000, tau, strip)
    base = _base().base_value
    d = derivatives(base, branch, trunk, create_graph=False)
    e = (d.u_tau - operator_value(d, branch, trunk)).numpy()
    _, _, sigma, rho, r = branch.numpy().T
    x, nu, t = trunk.numpy().T
    allowed = 1e-12 + 100 * EPS / t
    autodiff = -rho * sigma * nu * d.u_xnu.numpy() - sigma**2 * nu / 2 * d.u_nunu.numpy()
    assert (np.abs(e - autodiff) <= allowed).all()
    # and the same two terms in closed form: u_xnu = g B_xw, u_nunu = g^2 B_ww
    w = _variance(branch, trunk)
    g = -np.expm1(-branch[:, 0].numpy() * t) / branch[:, 0].numpy()
    s = np.sqrt(w)
    d1 = (x + r * t + w / 2) / s
    b_w = np.exp(x - d1**2 / 2) / (2 * s * math.sqrt(2 * math.pi))
    b_xw, b_ww = b_w * (1 - d1 / s), b_w * (d1 * (d1 - s) - 1) / (2 * w)
    closed = -rho * sigma * nu * g * b_xw - sigma**2 * nu / 2 * g**2 * b_ww
    assert (np.abs(e - closed) <= allowed).all()
    if strip:
        assert np.abs(e).max() > 100 * allowed.max()  # the terms are there to be seen
    # sigma -> 0: linear in sigma (the correlation term), and nothing at all at sigma = 0
    for size in (1e-3, 0.0):
        small = branch.clone()
        small[:, 2] = size
        left = residual(base, small, trunk, create_graph=False).abs().numpy()
        bound = size * nu * (np.abs(rho * g * b_xw) + size / 2 * np.abs(g**2 * b_ww))
        assert (left <= bound + allowed).all()


def test_nu_equal_to_theta_gives_the_black_scholes_base():
    """Variance that starts at its mean stays there. Equal to roundoff, not bit for bit."""
    for tau in TAUS:
        branch, trunk = _rows(1000, tau, strip=tau is not None)
        trunk[:, 1] = branch[:, 1]
        iv = _base().base_value(branch, trunk)
        assert float((iv - _base("black_scholes").base_value(branch, trunk)).abs().max()) < 4e-15


def test_variance_is_positive_at_every_corner_of_the_box():
    """w > 0 for tau > 0, so no square root or division in the base can fail."""
    kappa, theta, nu, tau = (
        v.ravel()
        for v in np.meshgrid((0.5, 3.0), (0.01, 0.2), (0.01, 0.4), (1e-18, 1e-9, 1e-3, 0.1, 1.0))
    )
    branch = torch.tensor(np.stack([kappa, theta, *([np.zeros_like(nu)] * 3)], -1))
    trunk = torch.tensor(np.stack([np.zeros_like(nu), nu, tau], -1))
    # at x = r = 0 the base is 2 N(sqrt(w) / 2) - 1, so this reads w off the model itself
    u = _base().base_value(branch, trunk).numpy()
    w = _variance(branch, trunk)
    assert (w >= np.minimum(nu, theta) * tau * (1 - 1e-14)).all()
    assert (u > 0).all()
    assert np.abs(u - np.array([math.erf(v) for v in np.sqrt(w / 8)])).max() < 2e-15


# ------------------------------------------------------------------------- config and training


def test_config_differs_from_its_parent_only_in_model_base():
    iv, bs = (
        yaml.safe_load((ROOT / f"config/baseline_b_{k}.yaml").read_text()) for k in ("iv", "bs")
    )
    assert (iv["model"].pop("base"), bs["model"].pop("base")) == (
        "integrated_variance",
        "black_scholes",
    )
    assert iv == bs
    cfg = train_config(Path("config/baseline_b_iv.yaml"))
    assert (cfg.model.base, cfg.seed, cfg.data.warp) == ("integrated_variance", 17, "B")


def test_every_older_config_keeps_its_fingerprint():
    """Computed with the code before C02 (c232688). A change here orphans existing checkpoints."""
    pins = {
        "baseline_b": "cf57ec5b9e2b57b7", "baseline_b_bs": "2fc7722ebc806d0e",
        "baseline_b_s29": "1323cc15b7c98fdb", "baseline_b_s43": "ebecbf0279bb3151",
        "baseline_r": "9425c881e51de802", "baseline_r_s29": "90f093d117ffd095",
        "baseline_r_s43": "dfb90873a121e8ad", "pilot_cpu_b": "d2d7c532f2aff0ec",
        "pilot_cpu_r": "c370d164418cbf52", "pilot_v2_a010": "c1672d2ff7ab4493",
        "pilot_v2_a030": "13e098d9a6b5c724", "pilot_v2_bs": "ac0974e0f0a96c73",
        "pilot_v2_ctl": "83d2088b237ca0e6", "training_smoke": "fdc42cadf0a85a54",
    }  # fmt: skip
    got = {n: config_fingerprint(train_config(Path(f"config/{n}.yaml"))) for n in pins}
    assert {n: v[:16] for n, v in got.items()} == pins
    new = config_fingerprint(train_config(Path("config/baseline_b_iv.yaml")))
    assert new not in got.values()


def test_training_resumes_bit_identically_and_jump_check_expects_no_jump(tmp_path: Path):
    cfg = TrainConfig.model_validate(
        {
            "seed": 7, "device": "cpu", "chunk_size": 16, "validation_every": 3,
            "model": {"width": 16, "p": 16, "depth": 2, "base": "integrated_variance"},
            "data": {"warp": "B", "interior": 64, "atm": 8, "boundary": 8, "validation": 16},
            "adam": {"steps": 4, "lr0": 1e-3, "halving_steps": 4, "batching": "minibatch",
                     "batch": {"interior": 24, "atm": 4, "boundary": 4}},
            "rar": {"every": 3, "candidates": 20, "replace": 7},
            "lbfgs": {"iterations": 4, "history": 5, "extra_boundary": 4, "segment": 2},
            "checkpoint": {"adam_every": 2},
        }
    )  # fmt: skip
    run = run_training(cfg, tmp_path / "full")
    whole = load_checkpoint(run.final_checkpoint)
    for name in ("ckpt_adam_000002", "ckpt_lbfgs_000002"):
        resumed = run_training(cfg, tmp_path / name, resume=run.out / f"{name}.pt")
        diff = diff_checkpoints(whole, load_checkpoint(resumed.final_checkpoint))
        assert diff["bit_identical"], (name, diff["mismatches"][:3])
    # jump-check reads the base from the checkpoint. Its target is 0 here, so max_err is |J|.
    table = run_jump_check(run.final_checkpoint)
    assert max(v for rows in table["max_ratio"].values() for v in rows) <= 1.0
    finest = table["epsilons"].index(min(table["epsilons"]))
    assert max(rows[finest] for rows in table["max_err"].values()) < 1e-4
