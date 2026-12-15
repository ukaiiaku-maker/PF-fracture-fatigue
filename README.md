# PF-fracture-fatigue

Development repository for the unified anisotropic Arrhenius sharp-front fracture and fatigue model. The integrated implementation is developed on `v10.0-unified-sharp-front-mpz`.

## Updated final DBTT parameterizations

These are the two final parameterizations used in the completed full native 2D comparison. They are the later positive-floor generation, separately identified from the earlier corrected-joint-search named V2 set. “Updated” labels the final pair and its barrier convention; the executed numerical parameters are preserved exactly.

| Final result | Stable catalog alias | Exact candidate | Completed 2D cases | Target |
| --- | --- | --- | ---: | ---: |
| Stronger rate sensitivity — Anchor 34 | `DBTT_ANCHOR34_R0030` | `peierls_v4_0267` | 60 | 1,000 µm |
| Weak rate sensitivity — sharp reference | `DBTT_SHARP_R0030` | `sharp_v3_local_02_08` | 81 | 1,000 µm |

The native loading factors are 0.01, 1 and 100. Both use an evolving 0.03 µm initial/minimum kinetic tip radius and the original qualified 2D mesh and operators. The sharp set contains 60 matched primary cases plus 21 supplementary transition conditions. These are the completed 1,000 µm campaigns, distinct from later bounded 100 µm closure-study replays.

At the existing common-level initiation descriptor, the low-to-high-rate temperature shift is about 143 K for Anchor 34 (grid-bracket bounds 100–200 K) and about 3 K for the sharp reference (bounds −10–15 K). The few-kelvin value is unresolved against the grid brackets. The loading factors have not been calibrated to experimental strain rates.


[Open the updated EXP-floor guide and exact parameter files](UPDATED_DBTT_EXP_FLOOR_PARAMETERIZATIONS.md). The catalog contains the full-precision inputs, completed 2D validation, equations, barrier evaluator and provenance.
