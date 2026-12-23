# Extrapolation check of the published reduced vein SEF

Side analysis for the reviewer comment on whether the cubic recruitment terms
(Φc(x) = x³) and the coupling terms keep physically reasonable stress growth
beyond the tested 30 mmHg. It lives outside the main pipeline and is kept on the
`extrapolation-check` branch only (not upstream).

Nothing is refitted. The published fits (manuscript Table S4) are used exactly as
fitted, and a virtual inflation test from 0 to 200 mmHg is run with each sample's
own geometry.

```bash
# from this folder
python3 validate_reproduction.py   # must print REPRODUCTION PASSED
python3 run_inflation.py
python3 plot_results.py
```

Results: `results/SUMMARY.md`, `results/figures/`, `results/inflation/criteria_summary.csv`,
`results/reproduction_check.csv`.

## Where the published fits come from

- **Source:** github.com/msbazzi/Vein-cann-sedf-sensitivity @ `99d947f3f`,
  `pure_nnls_results/ALL_VEINS_v2_8T_plaincubic_tied_d1d2_multistart/best_by_animal`,
  copied to `paper_fits/` (`paper_fits/SOURCE.txt`).
- **Solver:** `scripts/pure_sedf_nnls_refit_per_animal_fung.py` from the same commit,
  copied to `vendor/paper_solver_pure_sedf_nnls_refit_per_animal_fung.py`. Stresses are
  computed with its own functions.
- **Linear coefficients:** `paper_coefficients.csv` (Table S4 as printed).
- **Nonlinear parameters** (recruitment of every family, fiber angles, dispersion, axial
  Fung exponent, stress scales): `paper_nonlinear_parameters.csv`, one row per sample,
  flattened from each `paper_fits/<sample>/selected_nonlinear_parameters.json`.

| Table S4 | Fit folder | Data / geometry |
|---|---|---|
| IVC1, IVC2, IVC3 | IVC_Dodge, IVC_Lexus, Mercedes | IVC Dodge, Lexus, Mercedes |
| jugular1, jugular2, jugular3 | jugular_106, jugular_142, jugular_143 | jugular 106, 142, 143 |
| saphaneous1, saphaneous2, saphaneous3 | saphaneous1, saphaneous4, saphaneous6 | saphenous vein 1, 4, 6 |

`validate_reproduction.py` recomputes every fit at its own data points. It matches the
solver's saved predictions to 0.0 kPa for all nine samples, and the R² values match the
fit metrics.

## The model as fitted, and how it differs from Eq. 24 as written

Ψ = c1(I1−3) + c2(I2−3) + c_d[(I4d1ʳᵉᶜ−1)³ + (I4d2ʳᵉᶜ−1)³] + c_θ(I4θʳᵉᶜ−1)³
  + c_z[exp(w(I4z−1)) − 1] + c_d1d2 I8d1d2 + c_θz Eθ Ez

Things worth correcting or stating in the manuscript:

1. **The coefficients are not in kPa.** The solver multiplies the circumferential design
   columns by θmax and the axial ones by zmax, the largest measured PD and FL stresses
   (`stress_scale`). So σθ = θmax·Σcⱼ∂ⱼ and σz = zmax·Σcⱼ∂ⱼ. The coefficients are
   dimensionless, and the same coefficient implies a different physical stiffness in the
   two directions (θmax ≠ zmax), so the fitted model is not a single energy function.
2. **The I8 term is linear** in the fits, not Φel(I8 − I8⁰) as in Eq. 24.
3. **The axial term has a fitted Fung exponent** w (0.82–6.1), not exp(x) − 1.
4. **The fiber directions are fitted.** The axial family's angle ranges from 76° to 115°,
   and the circumferential family sits near 0°. The diagonals are mirrored (±φ) with
   shared recruitment and dispersion.
5. **Possible typo in Table S4:** jugular1's c_θ is 34,730 in the fit, printed as 35.
6. **The axial family is not recruited** (consistent with Eq. 24). Mercedes alone has
   per-curve recruitment offsets.

Implementation note: the solver's paired-diagonal stress column already contains both
diagonal families. It must be applied once (c_d), not once per diagonal row; applying it
twice reproduces the fits wrongly.

## Inflation test

At fixed λz (each PD protocol: in vivo and ±5%), λθ is swept and the pressure follows from
training's thin-wall equilibrium, P = σθ·h/rᵢ, with the training's incompressible
loaded-geometry reconstruction (h = H/(λθλz), r_mid = R_mid·λθ). Recruitment uses the PD
branch flag and the curve id of the matching protocol, exactly as in the fit. Axial stress
uses the fit's zmax scaling. As a check, the model pressure at the largest tested stretch
comes out at 22–35 mmHg, consistent with the roughly 30 mmHg test limit.

The model can give positive σθ below the unloaded diameter, so P may never reach zero; it
has a minimum at low stretch (inside the tested range). The loading path starts there, and
the criteria are applied to the extrapolated part, from the largest tested λθ up to 200 mmHg:

- pressure increases monotonically with diameter (no peak, which would mean an
  aneurysm-like instability);
- the circumferential tangent stiffness dσθ/dλθ stays positive;
- σθ keeps stiffening (d²σθ/dλθ² ≥ 0);
- axial stress stays tensile;
- reported separately: the sign and size of the coupling-term contributions.

## Caveats

- **This shows how the model behaves when extrapolated, not that it is correct there.**
  There are no measurements above about 30 mmHg.
- **The stress measure is the fitting convention** (2∂Ψ/∂C, with the stress scaling above),
  not the Cauchy stress, so absolute values should not be compared with other studies
  without converting.
- **The jugular wall thickness is recorded as exactly 1 mm** in the source files, which
  looks like a placeholder. Training used it, and the jugular pressures scale directly with it.
- Thin-wall equations are used throughout, as in training and fitting.

## Contents

- `paper_fits/`: the published fits (JSON, coefficients, metrics, saved predictions).
- `paper_coefficients.csv`, `paper_nonlinear_parameters.csv`: all fit parameters in two tables.
- `data/`: copy of `~/VeinCANN/Input_data` (geometry and raw curves).
- `fits/`: each sample's CANN outputs. These are not used by the current scripts and are
  kept for reference (`fits/SOURCES.txt`).
- `vendor/`: the paper solver, plus the earlier SEDF helper and reduced-model scripts for reference.
- `common.py`, `validate_reproduction.py`, `run_inflation.py`, `plot_results.py`: the analysis.
