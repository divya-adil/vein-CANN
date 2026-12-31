# Extrapolation check of the reduced vein SEF (Eq. 24, Cauchy fits)

Side analysis for the reviewer comment on whether the cubic recruitment terms
(Φc(x) = x³) and the coupling terms keep physically reasonable stress growth
beyond the tested 30 mmHg. It lives outside the main pipeline and is kept on the
`extrapolation-check` branch only (not upstream).

Nothing is refitted. The Cauchy-stress Eq. 24 fits of the nine native veins are
used exactly as fitted, and a virtual inflation test up to 200 mmHg is run with
each sample's own geometry.

```bash
# from this folder
python3 validate_reproduction.py   # must print REPRODUCTION PASSED
python3 run_inflation.py
python3 plot_results.py
python3 plot_fits.py               # per-vein-type fit + extrapolation figures
```

Results: `results/SUMMARY.md`, `results/figures/` (supplement figures:
`extrap_fits_{ivc,jugular,saphenous}.pdf`), `results/inflation/criteria_summary.csv`,
`results/reproduction_check.csv`, `results/cauchy_coefficients.csv`.
Supplement text and table: `tables/supplement_virtual_inflation.tex`.

## Where the fits come from

- **Fits:** `~/VeinCANN/Fitted_results/<sample>/.../all/reduced_model_cauchy_eval/eq24/<animal>/k8`,
  run 2026-12-29 with `--stress_mode cauchy`, copied to `cauchy_fits/` (`cauchy_fits/SOURCE.txt`).
- **Solver:** vein-CANN `4. Evaluation/pure_sedf_nnls_refit_per_animal_fung.py`, branch
  `cauchy-stress` @ `db2c0ac` (unchanged since `7f0af24`, before the refits; includes the
  12-point recruitment quadrature fix), copied to `vendor/cauchy_solver_...py`. Stresses are
  computed with its own `cauchy_design`.
- **Tables:** `tables/eq24_cauchy_tables_from_VeinCANN.tex` is a copy of
  `~/VeinCANN/Post_processing/eq24_pubstyle_figures/eq24_cauchy_tables.tex` (coefficients
  and nonlinear parameters for these fits).

| Label | Fit folder | Data / geometry |
|---|---|---|
| IVC I, II, III | IVC_Dodge, IVC_Lexus, Mercedes | IVC Dodge, Lexus, Mercedes |
| Jugular I, II, III | jugular_106, jugular_142, jugular_143 | jugular 106, 142, 143 |
| Saphenous I, II, III | saphaneous1, saphaneous4, saphaneous6 | saphenous vein 1, 4, 6 |

`validate_reproduction.py` recomputes every fit at its own data points. It matches the
saved predictions to 0.0 kPa for all nine samples, and the R² values match the fit metrics.

## The model as fitted

W [kPa] = c1(I1−3) + c2(I2−3) + 2c_d[(I4d1ʳᵉᶜ−1)³ + (I4d2ʳᵉᶜ−1)³] + c_θ(I4θʳᵉᶜ−1)³
  + c_z[exp(b_z(I4z−1)) − 1] + c_d1d2[exp(b_d1d2·I8d1d2) − 1] + c_θz Eθ Ez

with thin-wall Cauchy stresses σa = λa ∂W/∂λa and one energy for both directions
(no per-direction stress scale).

**Note on c_d:** with paired diagonals, the solver puts the paired column (both diagonal
families) on both the d1 and d2 rows with one shared coefficient. The fitted stresses
therefore contain 2c_d, and only this reproduces the saved predictions. The reported c_d
(fit JSON, `eq24_cauchy_tables.tex`) is half the coefficient of Eq. 24 as written,
c_d[(I4d1−1)³ + (I4d2−1)³].

## Inflation test

At fixed λz (each PD protocol: in vivo and ±5%), λθ is swept and the pressure follows from
thin-wall equilibrium, P = σθ·h/rᵢ, with the incompressible loaded geometry
(h = H/(λθλz), r_mid = R_mid·λθ). Recruitment uses the PD branch flag and the protocol's
curve id, as in the fit. The model pressure at the largest tested stretch is 20–32 mmHg
(in vivo λz), consistent with the 30 mmHg test limit.

Criteria on the extrapolated part, from the largest tested λθ up to 200 mmHg:

- pressure increases monotonically with diameter;
- the circumferential tangent stiffness dσθ/dλθ stays positive and increases;
- axial stress stays tensile;
- reported separately: the sign and size of the coupling-term contributions.

`plot_fits.py` also predicts force–length responses at 30/60/100/200 mmHg over each sample's
force–length λz range (λθ solved from thin-wall equilibrium on the FL branch).

## Findings (in vivo λz unless noted)

- All nine samples pass the core criteria under all three axial stretches.
- Tangent stiffness rises 4–14× from 30 to 200 mmHg (43× for saphenous II).
- The cubic terms carry 40–73% of σθ at 30 mmHg and 85–96% at 200 mmHg.
- The coupling terms carry up to 48% of σθ at 30 mmHg (IVC I), falling with pressure in all
  samples except jugular III (about 13% throughout); at most 13% at 200 mmHg.
- The exponential I8 term reduces σz in eight samples (its coefficient is 0 in jugular I).
  σz stays tensile at in vivo λz and ±5% (minimum 3.7 kPa). Below the in vivo axial stretch
  (λz ≤ 1.16) at ≥ 100 mmHg, σz becomes compressive in jugular III and saphenous I, driven
  by the I8 term.

## Caveats

- **This shows how the model behaves when extrapolated, not that it is correct there.**
  There are no measurements above about 30 mmHg.
- **The jugular wall thickness is recorded as exactly 1 mm** in the source files, which
  looks like a placeholder. The jugular pressures scale directly with it.
- Thin-wall equations are used throughout, as in training and fitting.

## Contents

- `cauchy_fits/`: the Cauchy Eq. 24 fits (JSON, coefficients, metrics, saved predictions).
- `data/`: copy of `~/VeinCANN/Input_data` (geometry and raw curves).
- `vendor/`: the Cauchy refit solver, plus earlier helper scripts for reference.
- `common.py`, `validate_reproduction.py`, `run_inflation.py`, `plot_results.py`,
  `plot_fits.py`: the analysis.
- `legacy/`: the earlier analysis inputs for the published Table S4 fits (legacy stress
  scaled by the maximum measured stresses): fits, solver, coefficient tables and
  `make_latex_tables.py`. Its results are in git history (commit `34e80c9` and earlier).
- `fits/`: each sample's CANN outputs, kept for reference (`fits/SOURCES.txt`).
