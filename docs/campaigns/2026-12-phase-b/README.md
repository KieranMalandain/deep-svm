# Phase B · Controlled R vs B baseline comparison

Base branch `epic/phase-b`, cut from `main` at `v0.2.0` (`4db0b16`). The orchestrator
owns this directory, dispatches tasks, reviews evidence and merges reviewed tasks
directly into the epic with `git merge --no-ff`. Kieran reviews and merges the epic
PR into `main`, and only Kieran tags.

**Protocol.** [`../2026-12-phase-a/04_AGENT_PROTOCOL.md`](../2026-12-phase-a/04_AGENT_PROTOCOL.md)
applies unchanged, with these substitutions: `epic/phase-a` becomes `epic/phase-b`,
task branches are `phase-b/<TASK_ID>-<slug>`, and results go in `results/` here.
Background: research plan §3 Phase B and Gate B, `docs/findings/`, and the Phase A
results in `../2026-12-phase-a/results/`.

**Compute.** Bouchet is unreachable until Yale re-verifies VPN access, and its
NVIDIA driver version is unknown (torch 2.16.0 needs ≥ 580). Until then, work that
the Mac can do runs here, on CPU in float64. Mac results are **pilot** results:
label them so, and never present them as the Phase B baseline.

| Task | Deliverable | Dependency |
| --- | --- | --- |
| [B01](tasks/B01.md) | **Mac CPU pilot setup** · pilot R/B configs (full Phase B recipe, L-BFGS cut to 500 iterations) and a detached Mac launch script | Ready |
| [B02](tasks/B02.md) | **Stress PDE and Fig. 3** · run Phase A's optional A05 on this epic | Ready, parallel with B01 |
| [B03](tasks/B03.md) | **Mac pilot evaluation** · scorecards, A1 on trained weights, dense-strike Delta, paired R vs B, measured L-BFGS cost | Merged (`518cd78`) |
| [B04M](tasks/B04M.md) | **V2 base functions (Mac PILOT)** · `model.base` option (control, V2-A ε 0.1/0.3, V2-B) and launcher; Q-B02 | Merged (`297b0ee`); pilots launched 2026-12-21 11:47 to `~/deep-svm-runs/b04m_pilot/` (outside iCloud) |
| B05M | **V2 pilot evaluation** · scorecards vs the Eq. 10 pilot | After the V2 pilots finish |
| [B06C](tasks/B06C.md) | **First CUDA session (Colab A100)** · preflight from `v0.3.0rc1`, driver/torch check, float64 timing at 3 chunk sizes; ≤ 30 compute units | Ready |
| [B08](tasks/B08.md) | **Docs and repo-state sync** before Colab production | Ready |
| B04 | **Bouchet bring-up** · preflight GO, chunk size, measured forecast | Bouchet access and driver |
| B05+ | **Seed 17, then 29 and 43, full R and B on Bouchet**; Gate B | B04 GO |

Never open, price, inspect or regenerate `sealed_inputs`.
