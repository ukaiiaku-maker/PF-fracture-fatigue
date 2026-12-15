# Positive-floor DBTT parameterizations

> **Updated final DBTT pair.** `DBTT_ANCHOR34_R0030` is the stronger-rate-sensitivity result; `DBTT_SHARP_R0030` is the weak-rate-sensitivity result. Both completed the full native 1,000 µm 2D campaigns. See [the updated pair guide](../../../../UPDATED_DBTT_EXP_FLOOR_PARAMETERIZATIONS.md) and [machine-readable release metadata](UPDATED_STATUS.json). The executed parameter values, CSV bytes and selection bytes are preserved.

These are the two exact parameterizations used in the completed native 2-D comparison. Full-precision CSV strings are preserved; the individual registry and selection files are byte-identical to the executed inputs. Catalog aliases identify these records; native launches continue to use the original `option_key` values.

| Catalog alias | Candidate | Native completion | Qualitative response |
| --- | --- | --- | --- |
| `DBTT_ANCHOR34_R0030` | `peierls_v4_0267` | 60 cases to 1000 µm | Broader transition with stronger loading-rate shift |
| `DBTT_SHARP_R0030` | `sharp_v3_local_02_08` | 81 cases to 1000 µm | Sharper transition with weak loading-rate shift |

Both use a **0.03 µm initial/minimum analytical kinetic tip radius**, evolving under the existing blunting law, and a 50 µm / 80-bin moving process zone. The matched primary comparison contains 60 temperature/rate/seed pairs; the sharp reference also retains 21 previously sampled transition conditions. There are three loading-clock factors: 0.01, 1 and 100, all at 0 degrees. The original qualified mesh/operators are retained.

The common-level initiation-temperature shift is approximately 143 K for anchor 34 and 3 K for the sharp reference across four rate decades. The corresponding conservative grid-bracket bounds are [100, 200] K and [-10, 15] K. Thus the few-kelvin sharp-reference shift is an interpolation descriptor and is unresolved against the temperature brackets. These factors are not experimentally calibrated strain rates.

## Files and identity

Each option directory contains `registry.csv`, `selection.json`, `parameter_row.json` and `validation_and_runtime.json`. The latter records current completion evidence separately from immutable historical status strings in the executed inputs. `PROVENANCE.json` records input hashes, backend hashes and validation checks. The root JSON registry embeds complete rows as strings. The root CSV is a convenient combined view; use the separate unchanged input files when checkpoint identity matters.

## Constitutive form

The active barrier version is `positive_exp_family_v2`, with `floor_law=independent_affine`, `stress_law=logistic` and `tail_power=0` for both entries. This is a different search generation from the earlier corrected-joint-search named V2 family.

For emission, Peierls transport and Taylor completion:

```text
kB = 8.617333262145e-5 eV/K
Tref = 481.33 K
G0(T) = Gref + gT * (T - Tref)
F(T)  = floor_Gref - kB * floor_entropy_kB * (T - Tref)
sigma_c(T) = emit_sigc0_GPa * 1e9 *
             [q + (1-q)/(1 + exp((T-transition_K)/transition_width_K))]
DeltaG(sigma,T) = F(T) + [G0(T)-F(T)] *
                 exp(-exp_a * (max(sigma,0)/sigma_c(T))**exp_n)
rate = nu0 * exp(-DeltaG/(kB*T))
```

For emission, `Gref=emit_G00_eV`, `gT=emit_gT_eV_per_K` and `nu0=1e11 /s`. For Peierls and Taylor, the historical `*_H0_eV` field supplies reference free energy at Tref, `gT=-kB * *_activation_entropy_kB`, and the explicit `*_nu0_s` field supplies nu0. Do not apply a second entropy prefactor. The supported constitutive temperature domain is 275–1325 K. The emission reference stress scale is shared by these three plasticity surfaces; their shape and floor parameters remain distinct. The native stress-channel projection, unchanged cleavage law and source lifecycle belong to the original native backend.

`emit_floor_frac` is a retained historical field; the positive-floor branch uses the explicit floor energy/entropy fields above. `cleave_floor_frac` continues to belong to the unchanged cleavage law. The barrier floor is not a floor on toughness or crack resistance.

## Runtime compatibility

These files register the executed parameterizations; they do not change a runtime backend. Native execution requires the `positive_exp_family_v2` derivative implementation used by frozen local commit `0d7263fc2489fe47b58728d4010ed5a17ca31278`, with the source-file hashes in `PROVENANCE.json`. That local commit is not asserted to be an available GitHub ref. The earlier corrected-search `v2_named_parameterizations` loader does not consume this later barrier schema.

In that qualified native backend, supply the selected `registry.csv` and `selection.json` through `ONED_V2_TRANSFER_REGISTRY` and `ONED_V2_TRANSFER_SELECTION`, pass the same registry through `--parameter-registry`, and use the original `option_key` with `scripts/run_oneD_v2_terminal_pf_transfer.py --mode 2d`. Keep the native mechanics, operator selection and launch contract recorded in `validation_and_runtime.json`. These data records do not qualify new fatigue or FEM/CZM adapters.

## Explicit EXP-floor compatibility

These updated records use independent affine floors for emission, Peierls and Taylor, rather than reconstructing their floors from the historical fractional fields. Cleavage keeps the existing fractional EXP-floor law. The [exact native plasticity evaluator](native_reference/positive_exp_barriers.py) is bundled for constitutive/analytical use; runtime requirements are in each `validation_and_runtime.json`.
