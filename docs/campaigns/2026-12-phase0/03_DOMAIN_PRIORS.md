# Checks before interpreting errors

| Expectation | Basis | If it fails |
| --- | --- | --- |
| Scaling S and K by a leaves u, Delta and KΓ unchanged | Paper Eqs. 3, 15–16 | Inspect units and strike restoration. |
| As σ tends to zero, integrated variance tends to θτ+(ν−θ)(1−exp(−κτ))/κ | Integrate the deterministic variance ODE | Check the constant-variance subcase first. |
| Short ATM contracts may need more resolution | Payoff kink at expiry | Refine independently and record the stopping error. |
| Only slide IDs 3 and 10 pass strict Feller | Audit of slide 8 | Recheck parameter order and signs. |
| Report Eq. 10 produces a unit Delta jump | One-sided limits in the audit | Check tie handling and use shrinking offsets. |

A prior cannot qualify a label. Keep challenging regimes even if a solver fails.
