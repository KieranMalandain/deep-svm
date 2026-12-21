STATUS: GREEN
PROCEED: YES-WITH-CAVEATS
BLOCKED-ON: NONE
SUMMARY: model.base (ctl, V2-A 0.1/0.3, V2-B) and RUNS launcher added; eq10 bit-identical; 4 pilots forecast 5.3 h at once

# B04M — Base-function option and V2 pilot setup (Mac, PILOT)

| | |
| --- | --- |
| **Branch** | `phase-b/B04M-base-functions` |
| **Agent / date** | Claude Sonnet 5.5, 2026-12-21 |
| **Wall clock** | about 1.5 h (budget: 4 h) |
| **Commits** | 4, listed below. **Opus review required before merge** (model code). |

---

## 1. What was done

`DeepONetConfig` / `ModelSettings` gain `base` (`eq10` default, `payoff_signed`, `smooth_payoff`, `black_scholes`) and
`epsilon`. `DeepONet.base_value` builds each base with the double-where pattern (τ = 0 rows get τ = 1 inside the smooth
formula, then `where(τ > 0, smooth, payoff)`), the head of the new bases is signed (`correction = τ·(b·t)`), and
`eq10` still runs the original two lines. Four pilot configs, a generalised launcher (`RUNS`), tests, and a timing sample
were added. `loop.py` and `evaluate.py` only pass the settings through (`ModelSettings.network()`); `evaluate.py` also
handles the smooth bases in `delta_one_sided_limits` and `unit_delta_jump` (expected jump 0 rather than 1).

## 2. Definition of Done

- [x] **Backward compatibility.** See §4.1. `ModelSettings` has a `model_serializer` that omits `base` and `epsilon`
  from the canonical dump while they hold their defaults. The fingerprint hashes that dump, so every config and
  checkpoint written before B04M is unchanged and an old checkpoint's stored config still validates. A non-default
  base does change the fingerprint (resume under another base is refused, shown in §4.1). Chosen over a
  fixed-schema fingerprint bump because that would invalidate the B01 checkpoints' `config_sha256`.
  - baseline_r `9425c881…`, baseline_b `cf57ec5b…` (existing test, untouched, passes); pilot_cpu_r `c370d164…`,
    pilot_cpu_b `d2d7c532…` pinned in a new test (values computed with the pre-B04M code).
  - A04/A06 trajectory and fingerprint tests, `tests/test_platform_portability.py` and its fixture: untouched, pass.
  - The B01 `ckpt_final.pt` of R and B load (`base = eq10`, stored `config_sha256` `c370d164` / `d2d7c532`); the B
    final headline re-score into scratch equals `data/b03_eval/B/final/headline/scorecard_headline.json` exactly
    (all keys equal after dropping `seconds` and `checkpoint`). Nothing was written under `data/b01_pilot` or `data/b03_eval`.
- [x] **Model tests** (`tests/test_model_bases.py`, 15 tests): τ = 0 terminal exact (`torch.equal`) on random weights
  including x = 0; u, u_x, u_xx, u_ν, u_νν, u_xν, u_νx, u_τ and the parameter gradients through them finite at
  τ ∈ {0, 1e-9, 1e-6, 1e-3, 1}, x ∈ {−2, 0, 2}, ν ∈ {0.01, 0.4}; BS base vs scipy `ndtr` and put–call parity
  (< 1e-14, x = ±2, τ ∈ {1e-6, 1e-3, 1}, ν ∈ {0.01, 0.4}); smooth base vs closed form (< 1e-13) and ε → 0 limit; signed
  head; Delta continuity (smooth, `|J| = O(ε)`) vs unit jump (kinked); ε validation in `DeepONetConfig` and `ModelSettings`;
  eq10 unchanged.
- [x] **Configs.** `config/pilot_v2_{ctl,a010,a030,bs}.yaml`; a test compares parsed dicts to `pilot_cpu_b.yaml`
  (only `model.base` / `model.epsilon` differ) and checks the five fingerprints are distinct.
- [x] **Launcher.** `RUNS="name:config[:threads]"`, output `data/b04m_pilot/<name>/`; default unchanged (B01 pair into
  `data/b01_pilot/`, the existing B01 script tests pass untouched). Kept: dirty-tree refusal, `--dry-run`, `--stop`,
  `--resume-latest`, caffeinate, nohup/disown. Three new script tests (per-run threads, bad RUNS refused, start/stop of a RUNS list).
- [x] **Timing sample** (not the pilot), §4.3.
- [x] **Gate and result.** §3. `--no-dev` runtime check: `uv sync --locked --no-dev` (scratch env), all 25 modules in
  `deep_svm` import, `run.py --help` runs, `pilot_v2_bs.yaml` loads.

## 3. The gate

```text
PASS  lockfile        0.0s
PASS  ruff lint       0.0s
PASS  ruff format     0.0s
PASS  pyrefly         0.7s
PASS  pytest         90.6s (276 passed, 3 deselected)
All gates passed.
```

## 4. Measurements

### 4.1 Backward compatibility, evidence beyond the tests

Same-machine ad-hoc runs (not CI tests): `training_smoke.yaml` (50 Adam, RAR, 5 L-BFGS) trained with the pre-B04M code
(`epic/phase-b` worktree via PYTHONPATH) and with this branch. `run.py checkpoint-diff --mode exact` on
`ckpt_final.pt` (1,010 leaves), `ckpt_adam_end.pt` and `ckpt_rar_after_000050.pt` (752 leaves): `bit_identical: true`,
`max_abs 0.0`, including the stored `config` and its `config_sha256` (`fdc42cad…`).
V2 sanity (scratch, smoke recipe, smooth ε = 0.1): a resume from `ckpt_lbfgs_000002.pt` reaches the same
`ckpt_final.pt` as the uninterrupted run under `checkpoint-diff --mode resume` (890 leaves); `eval --vectors 4` and `jump-check` work on
the V2 checkpoint; resuming a black_scholes run's directory with the smooth config is refused ("config fingerprints differ").

### 4.2 Base reference checks and the base's own PDE residual (evidence, not a gate)

N_Heston[base] − ∂τ base on a 2,001-point x grid in [−1, 1], κ=2, θ=0.04, σ=0.3, ρ=−0.5, r=0.03. `e = u_τ − N[u]`
(scratch script `base_residual.py`, not committed):

```text
nu=0.04 tau=0.25 payoff_signed  e(0)=+0.0000 e(+.5)=-0.0300 (= -r) max|e|=0.0300
nu=0.04 tau=0.25 smooth eps=0.1 e(0)=-0.1433 e(-.5)=+0.0064 e(+.5)=+0.0036 max|e|=0.1466 @x=-0.006
nu=0.04 tau=0.25 smooth eps=0.3 e(0)=+0.0856 e(-.5)=+0.0540 e(+.5)=+0.0319 max|e|=0.0963 @x=-0.101
nu=0.04 tau=0.25 black_scholes  e(0)=+0.0104 e(+-.5)~0                    max|e|=0.0214 @x=-0.066 (= max|nu-terms| 0.0214)
nu=0.04 tau=1.0  smooth eps=0.1 max|e|=0.0684 | eps=0.3 max|e|=0.0551 | black_scholes max|e|=0.0293 (= nu-terms)
nu=0.10 tau=0.25 smooth eps=0.1 max|e|=0.4427 | eps=0.3 max|e|=0.0688 | black_scholes max|e|=0.0516 (= nu-terms)
```

The control's base has residual 0 away from the kink (−r on x > 0) and, in autodiff, nothing at x = 0 (the strike source is
invisible to it). For `smooth_payoff` the bump near x = 0 is **not** the strike source: it is the mismatch between h's ATM
time value (about ε√τ/2) and the true one (about √(ντ/2π)). The base residual near x = 0 scales like |ν − ε²|/(4ε√τ) and
vanishes at ε² = ν. Consequence: V2-A's exact correction f = (u* − h)/τ grows like 1/√τ near x = 0, and the loss sees it.
For `black_scholes` the residual equals the ν-derivative terms of the operator exactly (checked to the printed digits), 0.02
to 0.05 at these points. Opus-review measurements (reviewer's, not re-run here): f(0) = 0.76 at ν = 0.1, τ = 0.01 (a010);
base-only residuals near x = 0 at ν = 0.4, τ = 1e-4 of 97 (a010), 26 (a030) and at most 0.23 (bs). On a seeded ATM-pool
draw the 0.9% of rows with τ < 0.01 carry 48% of the base-only ATM loss for a010, 14% for a030 and 0% for bs.

Smoothness of the exact correction f = (u* − h)/τ (reviewer, from `reference.fourier`; h = 1e-3, ν = 0.04, τ = 0.05):

| base | f_xx at −h / 0 / +h |
| --- | --- |
| control | 190 / −19,820 / 169 (the kink, c_b reproduced) |
| a010 | −266 / −265 / −262 |
| a030 | 31 / 30 / 30 |
| bs | 1.6 / 1.1 / 0.6, with \|f\| ≤ 0.009 near ATM |

Reading: BS vs control is the cleanest test of Q-B02. A weak a010/a030 result, especially at high ν and short τ, would count
against fixed-ε V2-A, not against smooth bases in general. **B05M must report residuals and errors by τ band (τ < 0.01,
0.01 to 0.05, rest) and by ν.**

### 4.3 Timing sample (scratch, 20 Adam updates + 5 L-BFGS iterations, pilot-size pools, temporary configs not committed)

**Caveat: the machine was heavily loaded by other work (load average 27 to 77 during the sample)**, so these numbers are if anything
pessimistic. The Eq. 10 pilot (B03: 2 runs × 4 threads) measured 0.30 s/update and 16.4 s/closure.

| layout | run | s/update | L-BFGS closures (5 iter) | s/closure |
| --- | --- | --- | --- | --- |
| 4 runs × 2 threads | ctl | 0.376 | 6 | 27.4 |
| | a010 | 0.380 | 8 | 26.5 |
| | a030 | 0.379 | 6 | 27.7 |
| | bs | 0.385 | 6 | 27.8 |
| 2 runs × 4 threads (ctl+bs, then a010+a030) | ctl | 0.244 | 6 | 16.4 |
| | bs | 0.248 | 6 | 16.7 |
| | a010 | 0.253 | 8 | 16.7 |
| | a030 | 0.253 | 6 | 17.2 |

The four bases cost the same as one another (within 3%) and as Eq. 10 (16.4 s/closure at 2×4).

**Forecast** (10,000 Adam updates, about 550 closures = 500 × 1.1, plus about 100 s of RAR, validation and setup):

| schedule | Adam | L-BFGS | total |
| --- | --- | --- | --- |
| all four at once, THREADS=2 | 10,000 × 0.38 = 3,800 s | 550 × 27.5 = 15,100 s | about 19,000 s = **5.3 h** |
| two waves of two, THREADS=4 | 2,530 s | 550 × 16.8 = 9,240 s | about 11,900 s = 3.3 h per wave, **6.6 h** for both |

**Recommendation: all four at once**, `THREADS=2` (8 of 10 cores; the two efficiency cores stay free), 5.3 h against 6.6 h and
all four finish together so B05M can compare them at once. Command from a clean committed epic tip:
`THREADS=2 RUNS="ctl:config/pilot_v2_ctl.yaml a010:config/pilot_v2_a010.yaml a030:config/pilot_v2_a030.yaml bs:config/pilot_v2_bs.yaml" scripts/pilot_mac.sh`
(`--stop` and the same command to resume). Changing THREADS between a start and a resume changes only BLAS summation order.
If other jobs keep the Mac loaded the forecast grows roughly in proportion; a010 needed 8 closures for 5 iterations (line-search
backtracks), so closures per iteration may exceed 1.1 for the smooth bases (sensitivity: 1.3 gives about 6 h).

## 5. What was ruled out, and by what evidence

- A fixed-schema fingerprint (always dumping `base`): rejected, it would change `c370d164…` / `d2d7c532…` and the B01 checkpoints could no longer resume or be compared.
- Selecting ε here: not done; the plan selects it on validation, two values (0.1, 0.3) bracket the label transition width, PILOT-only.
- Asserting `u ≥ discounted lower bound` or `u ≤ y` for V2-A: not enforced (task text); evaluation reports them.

## 6. Caveats

- `PROCEED: YES-WITH-CAVEATS`: model code needs the Opus review before merge. The timing sample ran under a loaded machine (§4.3).
- Fix round (Opus APPROVE-WITH-NITS): `smooth_payoff` backward gave NaN at tiny τ > 0 (unselected branch had s == a, 0/0);
  each branch now gets its own safe input, forward values bit-identical on a 96,024-value grid, and the finiteness test
  covers τ down to 1e-18 and fails on the old code. Also: independent BS PDE test (κ = σ = 0), stricter launcher
  validation, `OUT_ROOT`.
- `preflight.py` still builds Eq. 10 models from its smoke configs (out of scope, correct for them).
- Float64 CPU only, as specified; no dtype or MPS option.

## 7. Observations

- `jump-check` on a smooth-base checkpoint reports `|J|` (expected 0); the table's tolerance is the same mean-value bound with the full-u slope, and `all_within_tolerance` is evidence only.
- `smooth_payoff` ε = 0.1 has the largest base residual near the strike at high ν (0.44 at ν = 0.1); the head must cancel it.

## 8. Questions raised

NONE

## 9. Commits

```text
161dfc8  Add the model.base option so the V2 pilots can test whether a smooth base fixes the ATM shortfall
a0e7330  Document the base option and the RUNS launcher so the pilot commands are findable
b89f2d7  Record the B04M result with the compatibility proof, base checks and pilot timing forecast
(fourth commit, the Opus fix round: smooth_payoff NaN fix, BS PDE test, launcher validation and OUT_ROOT, result wording)
```

## 10. Files changed

```text
config/pilot_v2_{ctl,a010,a030,bs}.yaml, docs/ARCHITECTURE.md, docs/CLI.md, scripts/pilot_mac.sh,
src/deep_svm/{config,model}.py, src/deep_svm/train/{evaluate,loop}.py, tests/test_model_bases.py (new),
tests/test_pilot_configs.py, this file. No pyproject.toml or uv.lock change.
```
