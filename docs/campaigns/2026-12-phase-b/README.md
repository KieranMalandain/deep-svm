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

**Compute.** Production runs on a Colab A100 from a pinned tag, not on Bouchet. Bouchet is
still unreachable (Yale VPN re-verification) and its NVIDIA driver is unknown (torch 2.16.0
needs ≥ 580), so it stays a documented option, not the plan. The first CUDA session
(B06C, driver 580.82, torch 2.16.0+cu132) ended in a clean `PREFLIGHT GO` from `v0.3.0rc2`. One
full run (R or B) takes about 37 min and about 6 compute units (measured in B05) at 1.10 closures per
L-BFGS iteration (budget 6–7). Kieran's balance refills by 200 a month, up to 600. The `colab`
CLI cannot allocate an A100 (google-colab-cli issues #292, #282, #273) and H100 has no
entitlement, so runs go through a browser notebook that Kieran pastes
(`scripts/colab_preflight_notebook.py` for the preflight, B09 for training), and results come
back through Drive or a tarball. Labels never leave the Mac, and evaluation runs on the Mac.
[`docs/BOUCHET_HPC.md`](../../BOUCHET_HPC.md) is the GPU runbook for both platforms.

Work the Mac can do runs here, on CPU in float64. Mac results are **pilot** results: label
them so, and never present them as the Phase B baseline. Pilot outputs go to `~/deep-svm-runs/`,
outside the iCloud-synced `~/Documents`.

**Tags.** `v0.3.0rc1` (`15e9e2b`), `rc2` (`636b883`), `rc3` (`133f772`) and `rc4` (`553dda4`) are
pre-release pins on this epic, tagged by Kieran (build guide §16.5, step 4). The epic releases as
`v1.0.0`, tagged on `main`; there is no `v0.3.0`. Production runs cite the tag they ran from. The
[changelog header](../../../CHANGELOG.md) says how model versions and tags relate.

**Order of work (Kieran, 2026-12-21).** First confirm a faithful rebuild of DeepSVM v1.0.0, errors
included (run R; B11: faithful with listed exceptions, on three seeds). Then diagnose the errors through
v1.y.z. Then architecture improvements as v2.y.z. The V2 results so far (B05M, and the V2-B run on
Colab) are exploratory and are parked until the release.

Status comes from git: merge SHAs below are from `git log --merges` on this epic.

| Task | Deliverable | Status |
| --- | --- | --- |
| [B01](tasks/B01.md) | **Mac CPU pilot setup** · pilot R/B configs (full Phase B recipe, L-BFGS cut to 500 iterations) and a detached Mac launch script | Merged (`fe2638c`) |
| [B02](tasks/B02.md) | **Stress PDE and Fig. 3** · Phase A's optional A05, run on this epic | Merged (`a0f158d`) |
| [B03](tasks/B03.md) | **Mac pilot evaluation** · scorecards, A1 on trained weights, dense-strike Delta, paired R vs B, measured L-BFGS cost | Merged (`518cd78`) |
| [B04M](tasks/B04M.md) | **V2 base functions (Mac PILOT)** · `model.base` option (control, V2-A ε 0.1/0.3, V2-B) and launcher; Q-B02 | Merged (`297b0ee`). Pilots finished; scored in B05M |
| [B06C](tasks/B06C.md) | **First CUDA session (Colab A100)** · preflight, driver and torch check, float64 timing at several chunk sizes | Merged (`44a8af8`). rc1 gave NO-GO from a deliberate VM patch and found two bugs |
| [B07](tasks/B07.md) | **Fix the two bugs the first CUDA session found** · P0 GPU row `TypeError`, inherited `MPLBACKEND` import failure | Merged (`7712bcc`); `v0.3.0rc2` gives a clean `PREFLIGHT GO` on a Colab A100 (`72ae062`) |
| [B08](tasks/B08.md) | **Docs and repo-state sync** before Colab production | Merged (`2d82946`) |
| [B09](tasks/B09.md) | **Unattended Colab training driver** · Drive mount in its own cell, whole run directory copied to Drive and sha256-verified, then `runtime.unassign()`; seed 29/43 configs; Mac fetch | Merged (`a7e0b58`); first tag with it: `v0.3.0rc3` |
| [B10](tasks/B10.md) | **Full-length V2-B config** (Q-B03 answered: add one run) and the driver's uv-path fix | Merged (`0610be3`); first tag with it: `v0.3.0rc4` |
| [B05](tasks/B05.md) | **Seed 17, R and B, on Colab** (`v0.3.0rc3`), then evaluation on the Mac | Merged (`9810b98`) after Opus review. R ≈ B (both sit close to c_b); ATM shortfall unchanged at full length |
| [B05M](tasks/B05M.md) | **V2 pilot evaluation (Q-B02 test)** · five-arm comparison (Eq. 10 B, ctl, V2-A ε 0.10/0.30, V2-B) by τ band and ν, bounds, Delta near the strike | Merged (`b5c91b3`) after Opus review; raised Q-B03 |
| [B11](tasks/B11.md) | **v1.0.0 fidelity check** · original Fig. 2–4 network curves against our R, with criteria fixed in advance | Merged. Faithful with listed exceptions |
| [B12](tasks/B12.md) | **External check of the c_b trap** · predict the errors an independent group measured on their DeepSVM rebuild | Merged. Supported, but other smooth ramps also pass |
| [B13](tasks/B13.md) | **Related work and roadmap** · v1.0.0 → v1.y.z diagnosis → v2.0.0, with the integrated-variance base scored untrained | Merged (`f484245`). [Roadmap](../../ROADMAP.md) |
| [B14](tasks/B14.md) | **Seeds 29 and 43** · R and B against seed 17, and B11's criteria per seed; rules fixed before scoring | Merged after Opus review. Seeds agree with seed 17; v1.1 (sampling) fails its test |
| [B15](tasks/B15.md) | **Release documents** · every live document true for v1.0.0, changelog and PR drafts | Merged |

The earlier B04 (Bouchet bring-up) and B05+ (Bouchet production) rows are replaced by the Colab
plan above. Bouchet bring-up can be revived if access returns: its steps are in the runbook.

Never open, price, inspect or regenerate `sealed_inputs`.
