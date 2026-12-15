# Updated final DBTT parameterizations: explicit EXP floors

These are the two final parameterizations used in the completed full native 2D comparison. They are the later positive-floor generation, separately identified from the earlier corrected-joint-search named V2 set. “Updated” labels the final pair and its barrier convention; the executed numerical parameters are preserved exactly.

| Final result | Stable catalog alias | Exact candidate | Completed 2D cases | Target |
| --- | --- | --- | ---: | ---: |
| Stronger rate sensitivity — Anchor 34 | `DBTT_ANCHOR34_R0030` | `peierls_v4_0267` | 60 | 1,000 µm |
| Weak rate sensitivity — sharp reference | `DBTT_SHARP_R0030` | `sharp_v3_local_02_08` | 81 | 1,000 µm |

The native loading factors are 0.01, 1 and 100. Both use an evolving 0.03 µm initial/minimum kinetic tip radius and the original qualified 2D mesh and operators. The sharp set contains 60 matched primary cases plus 21 supplementary transition conditions. These are the completed 1,000 µm campaigns, distinct from later bounded 100 µm closure-study replays.

At the existing common-level initiation descriptor, the low-to-high-rate temperature shift is about 143 K for Anchor 34 (grid-bracket bounds 100–200 K) and about 3 K for the sharp reference (bounds −10–15 K). The few-kelvin value is unresolved against the grid brackets. The loading factors have not been calibrated to experimental strain rates.

## Use the correct EXP-floor form

The exact registry fields are `barrier_version=positive_exp_family_v2`, `floor_law=independent_affine`, `stress_law=logistic`, and `tail_power=0`. For each plasticity channel (emission, Peierls and Taylor), with energies in eV, stresses in Pa and temperature in K:

```text
kB = 8.617333262145e-5 eV/K
Tref = 481.33 K
G0(T) = Gref + gT*(T-Tref)
F(T) = floor_Gref - kB*floor_entropy_kB*(T-Tref)
sigma_c(T) = emit_sigc0_GPa*1e9 *
             [q + (1-q)/(1+exp((T-transition_K)/transition_width_K))]
G(stress,T) = F(T) + [G0(T)-F(T)] *
              exp(-exp_a*(max(stress,0)/sigma_c(T))**exp_n)
rate = nu0*exp(-G/(kB*T))
```

The three channels share the emission reference stress scale and its temperature law, with separate barrier shapes and floors. `q` is `sigma_min_ratio`. For emission use `emit_G00_eV`, `emit_gT_eV_per_K` and native `nu0=1e11/s`; for transport use `*_H0_eV` as reference free energy at Tref, `gT=-kB*activation_entropy_kB` and the explicit native attempt frequency. Do not add a second entropy prefactor. The constitutive domain is 275–1325 K. Native source stress projections, completion, signed transport and source lifecycle remain part of the original solver contract.

The historical `emit_floor_frac` field is retained for input identity and does not define the active explicit plasticity floor. Opening/cleavage continues to use its original `ExpFloorBarrier` and `cleave_floor_frac`, including the native clipping rules. A barrier floor is distinct from a toughness floor. Reading these records through a loader that only implements the earlier fractional-floor schema would change their kinetics.

## Exact inputs and implementation

- **anchor34**: [full parameter row](arrhenius_fracture/data/materials/dbtt_positive_floor_20261208/anchor34/parameter_row.json), [executed registry](arrhenius_fracture/data/materials/dbtt_positive_floor_20261208/anchor34/registry.csv), [executed selection](arrhenius_fracture/data/materials/dbtt_positive_floor_20261208/anchor34/selection.json), [completed validation and runtime](arrhenius_fracture/data/materials/dbtt_positive_floor_20261208/anchor34/validation_and_runtime.json).
- **sharp_reference**: [full parameter row](arrhenius_fracture/data/materials/dbtt_positive_floor_20261208/sharp_reference/parameter_row.json), [executed registry](arrhenius_fracture/data/materials/dbtt_positive_floor_20261208/sharp_reference/registry.csv), [executed selection](arrhenius_fracture/data/materials/dbtt_positive_floor_20261208/sharp_reference/selection.json), [completed validation and runtime](arrhenius_fracture/data/materials/dbtt_positive_floor_20261208/sharp_reference/validation_and_runtime.json).

- [Machine-readable registry](dbtt_positive_floor_parameterization_registry.json) and [updated status](arrhenius_fracture/data/materials/dbtt_positive_floor_20261208/UPDATED_STATUS.json).
- [Equations and detailed usage](arrhenius_fracture/data/materials/dbtt_positive_floor_20261208/README.md), [original provenance](arrhenius_fracture/data/materials/dbtt_positive_floor_20261208/PROVENANCE.json), and [exact native plasticity barrier evaluator](arrhenius_fracture/data/materials/dbtt_positive_floor_20261208/native_reference/positive_exp_barriers.py).

Native execution uses the original option keys and the positive-floor backend recorded in each runtime contract. The reference evaluator is included at a data/reference path; catalog publication does not replace a backend or qualify new fatigue/FEM/CZM adapters. Historical validation strings inside the executed rows are preserved; current completion status is recorded separately. Raw trajectories remain in the existing result packages and verified project backup.
