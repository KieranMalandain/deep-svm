# Gate A acceptance contract

Phase A completes the remaining items of [plan Phase A](../../deepsvm-research-plan.md#phase-a--build-once-validate-before-training)
and clears **Gate A**:

1. **Production package (`A01`):**
   - Template `demo` removed; `src/deep_svm/` implements the approved numerical
     schema ([SPEC.md §4](../../SPEC.md#4-canonical-schema)), Fourier & QuantLib
     reference pricing, frozen-split loader, and sliced scorecard (including
     explicit failed-row retention).
   - `run.py` remains a thin Typer CLI (`REPO_BUILD_GUIDE.md §6`) with no
     business logic. `uv run python scripts/check.py` and CI (`check`,
     `runtime-deps`, `secrets`) are green.
2. **Bulk validation reference labels (`A02`):**
   - Frozen `validation` split (`413,696` headline + `446,464` dense-strike) and
     historical diagnostics (10 Slide 8 cases, 3 Fig. 3 cases, expiry, scale)
     priced via Fourier + QuantLib cross-checks, with a stratified PDE audit
     subsample verifying consistency against P02 floors.
   - `sealed_inputs` is **never** opened or priced.
   - All attempted IDs reconciled; any non-convergent/stress points retained
     honestly as `unresolved` (or `failed`/`undefined`) with null floors.
3. **Model & physical derivative gate (`A03`):**
   - PyTorch (and Matplotlib) added cleanly in `pyproject.toml`/`uv.lock` so
     macOS arm64 dev and Bouchet Linux CUDA share one reproducible lockfile.
   - DeepONet (5 branch / 3 trunk, in-graph $[-1,1]$ scaling, 4 residual GELU
     layers, Eq. 10 ansatz), physical-coordinate autodiff operator $\mathcal{N}[u]$
     (Eqs. 5–13), boundary targets, and both $x$ warps (**R** Eq. 14 and **B**
     inverse-tanh) implemented and tested in `src/deep_svm/`.
   - Analytic tests pass in float64: $\mathcal{N}[1]=-r$, $\mathcal{N}[e^x]=0$,
     $\mathcal{N}[x\nu]=(r-\nu/2)\nu+\rho\sigma\nu+\kappa(\theta-\nu)x-rx\nu$,
     mixed-partial symmetry $u_{x\nu}=u_{\nu x}$, finite-difference agreement
     away from $x=0$, and chunk-size gradient invariance.
   - **A1 unit $\Delta$ jump test** passes on random weights at
     $x = \pm 10^{-2}, \dots, \pm 10^{-7}$ (right limit minus left limit $\to 1$).
4. **Restartable smoke run & Bouchet readiness (`A04`):**
   - End-to-end training loop (Adam + RAR + L-BFGS) runs on smoke sizes (2,000
     interior, 128 ATM, 64 boundary; 50 Adam steps + 1 RAR refinement + 5 L-BFGS
     steps), writes a checkpoint mid-run, and a resumed run matches the
     uninterrupted run to tight numerical tolerance.
   - Wall-clock time and peak memory measured to forecast full **R**/**B** run
     cost; Slurm job template and Bouchet HPC runbook documented.
