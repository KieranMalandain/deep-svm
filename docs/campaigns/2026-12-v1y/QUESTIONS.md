# Questions · v1.y

## Q-C01 · May the orchestrator merge reviewed tasks into `epic/v1y`?

**Status: ANSWERED** (Kieran, 2026-12-22: "Yes, same as before"). **Raised:** 2026-12-22 by the orchestrator.

`AGENTS.md` lets the orchestrator merge reviewed task branches without a pull request, for `epic/phase-a` and
`epic/phase-b` only. **Proposed:** the same for `epic/v1y`. Kieran still merges the epic into `main` and tags.

## Q-C02 · What comes after Heston, and may we run one labelled test?

**Status: OPEN.** **Raised:** 2026-12-22 by the orchestrator from [C03](../../findings/next_problem_2026-12.md). **Blocks:** nothing
before v1.4 is scored.

1. **Direction.** **Proposed:** start no new physics-only pricing project now; finish v1.y and publish the diagnosis. American
   options on many assets stay an open question. American options on futures are dropped. Storage is a separate project.
2. **Break-even test, after v1.4** (about 6 units). It asks how expensive a solver price must be before physics-only training pays.
   It trains on freshly generated prices, so it needs approval under roadmap decision 6. **Proposed:** decide once v1.4 is scored:
   if neither v1.4 nor the labelled networks beat the untrained formula on price and KΓ, the test is void.

**Until answered:** the roadmap's "next problem" text is unchanged and no labelled training runs.
