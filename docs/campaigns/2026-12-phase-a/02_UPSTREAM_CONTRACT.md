# Upstream contracts & invariants

Binding across all Phase A tasks:

- **Physical units ([SPEC.md §2](../../SPEC.md#2-physical-conventions)):**
  $x = \log(S/K)$, $\tau = T - t$, $u = V/K$, $\Delta = e^{-x} u_x$,
  $K\Gamma = e^{-2x}(u_{xx} - u_x)$. Variance $\nu$ is a coordinate — never
  square it again. Never clip extrapolation points.
- **Frozen Phase 0 manifests:** `docs/campaigns/2026-12-phase0/results/P03_manifest.json`
  defines the canonical `validation` (`ea6d2a4a942d8797...`) and `sealed_inputs`
  (`81852ebb1be800f2...`) suite hashes and diagnostic arrays. Do not alter the
  frozen seeds, offsets, or suite hashes. Keep `docs/campaigns/2026-12-phase0/`
  intact until `A01` explicitly migrates or preserves every referenced manifest.
- **Sealed test isolation:** Never open, price, or inspect `sealed_inputs`
  during Phase A, B, or C. Sealed evaluation happens once in Phase D.
- **Keyed joins only:** Every comparison joins one-to-one on
  `(suite_hash, point_id)` and checks identical physical coordinates. Reject
  duplicates, missing IDs, and nonfinite predictions on eligible rows.
- **Layout & dependencies (`REPO_BUILD_GUIDE.md §§3.2, 4.1`):**
  - `src/` is imported and tested; never run directly.
  - `scripts/` is run directly; never imported.
  - Every runtime import is a direct entry in `[project.dependencies]`.
  - No data files (`.npy`, `.parquet`, `.csv`, `.pt`, `.ckpt`) committed to Git.
