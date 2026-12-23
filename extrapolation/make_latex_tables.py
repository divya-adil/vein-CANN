"""Write the updated Table S4 (linear coefficients) and the nonlinear-parameter
table as LaTeX, directly from the saved paper fits."""
from pathlib import Path
import json
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "tables"
OUT.mkdir(exist_ok=True)
nl = pd.read_csv(HERE / "paper_nonlinear_parameters.csv")
tab = pd.read_csv(HERE / "paper_coefficients.csv", dtype=str)  # printed values (kept as printed)

# ---------------------------------------------------------------- Table S4
coef_cols = ["c1", "c2", "c_th", "c_d", "c_z", "c_d1d2", "c_thz"]
fix = {("jugular1", "c_th"): "34730.0"}          # printed as 35
def cell(label, col, raw):
    if (label, col) in fix:
        return fix[(label, col)]
    s = str(raw)
    if "e" in s.lower():
        m, e = s.lower().split("e")
        return rf"${m} \times 10^{{{int(e)}}}$"
    return s

rows = []
for _, r in tab.iterrows():
    n = nl.set_index("table_label").loc[r.table_label]
    vals = [cell(r.table_label, c, r[c]) for c in coef_cols]
    vals += [f"{n.theta_max_kPa:.2f}", f"{n.z_max_kPa:.2f}"]
    rows.append(f"{r.table_label:<12} & " + " & ".join(vals) + r" \\")

s4 = r"""\begin{table}[htbp]
\centering
\small
\caption{Final best-fit linear coefficients of the final model. The coefficients
$c_j$ are dimensionless: they multiply stress basis columns that are scaled by
the largest measured circumferential stress $\sigma_{\theta}^{\max}$
(pressure--diameter data) and the largest measured axial stress
$\sigma_{z}^{\max}$ (force--length data) of each sample, i.e.\
$\sigma_{\theta} = \sigma_{\theta}^{\max}\sum_j c_j\,2\,\partial\Psi_j/\partial C_{\theta\theta}$ and
$\sigma_{z} = \sigma_{z}^{\max}\sum_j c_j\,2\,\partial\Psi_j/\partial C_{zz}$.
$c_d$ is shared by the two diagonal families $d_1$ and $d_2$. The corresponding
nonlinear parameters are listed in Table~\ref{tab:plaincubic_tied_d1d2_nonlinear}.}
\label{tab:plaincubic_tied_d1d2_parameters}
\begin{tabular}{lrrrrrrrrr}
\hline
Sample & $c_1$ & $c_2$ & $c_{\theta}$ & $c_d$ & $c_z$ & $c_{d1d2}$ & $c_{\theta z}$ & $\sigma_{\theta}^{\max}$ [kPa] & $\sigma_{z}^{\max}$ [kPa] \\
\hline
""" + "\n".join(rows) + r"""
\hline
\end{tabular}
\end{table}
"""
(OUT / "table_S4_linear_coefficients.tex").write_text(s4)

# ---------------------------------------------------- nonlinear parameters
def phi_pair(a):
    a = abs(a)
    if a > 90:                       # fibre direction is defined modulo 180 deg
        a = 180 - a
    return rf"$\pm${a:.1f}"

ra = []
for _, n in nl.iterrows():
    ra.append(" & ".join([
        f"{n.table_label:<12}",
        phi_pair(n.phi_d1_deg) + (r"$^{a}$" if abs(n.phi_d1_deg) > 90 else ""),
        f"{n.kappa_d1:.3f}",
        f"{n.phi_theta_smc_deg:.1f}",
        f"{n.phi_z_el_deg:.1f}",
        f"{n.exp_coeff_I4z_el:.2f}",
    ]) + r" \\")

rb = []
for _, n in nl.iterrows():
    for fam, sym in (("d1", r"$d_1, d_2$"), ("theta", r"$\theta$")):
        logn = n[f"{fam}_dist_type"] == "lognormal"
        p1 = n[f"{fam}_logn_mu"] if logn else n[f"{fam}_alpha"]
        p2 = n[f"{fam}_logn_sigma"] if logn else n[f"{fam}_beta"]
        mark = r"$^{b}$" if logn else ""
        rb.append(" & ".join([
            f"{n.table_label if fam == 'd1' else '':<12}",
            sym,
            f"{n[f'{fam}_lambda_lb']:.4f}",
            f"{n[f'{fam}_lambda_ub']:.4f}",
            f"{p1:.2f}{mark}",
            f"{p2:.2f}{mark}",
            f"{1e3 * n[f'{fam}_tau']:.2f}",
        ]) + r" \\")
    if n.table_label != nl.table_label.iloc[-1]:
        rb.append(r"\hline")

m = nl.set_index("table_label").loc["IVC3"]
s5 = r"""\begin{table}[htbp]
\centering
\small
\caption{Nonlinear parameters of the final model, fixed during the NNLS fit of
the linear coefficients in Table~\ref{tab:plaincubic_tied_d1d2_parameters}.
(a) Fiber structure: fiber angles are measured from the circumferential
direction; the diagonal families are mirrored ($\varphi_{d2} = -\varphi_{d1}$)
and share the dispersion $\kappa_d$; the circumferential ($\theta$) and axial ($z$)
families have no dispersion; $b_z$ is the exponent of the axial term
$c_z[\exp(b_z(I_{4z}-1))-1]$, which is not recruited.
(b) Fiber recruitment: the slack stretch of each family follows a beta
distribution with shape parameters $\alpha,\beta$ on
$[\lambda_{\mathrm{lb}},\lambda_{\mathrm{ub}}]$, and the fiber activation
$(\lambda/\lambda_s - 1)_+$ is smoothed with a softplus of width $\tau$;
the two diagonal families share one set of recruitment parameters.}
\label{tab:plaincubic_tied_d1d2_nonlinear}
\begin{tabular}{lrrrrr}
\multicolumn{6}{l}{(a) Fiber structure} \\
\hline
Sample & $\varphi_{d}$ [$^\circ$] & $\kappa_d$ [-] & $\varphi_{\theta}$ [$^\circ$] & $\varphi_{z}$ [$^\circ$] & $b_z$ [-] \\
\hline
""" + "\n".join(ra) + r"""
\hline
\end{tabular}

\vspace{1em}
\begin{tabular}{llrrrrr}
\multicolumn{7}{l}{(b) Fiber recruitment} \\
\hline
Sample & Family & $\lambda_{\mathrm{lb}}$ [-] & $\lambda_{\mathrm{ub}}$ [-] & $\alpha$ [-] & $\beta$ [-] & $\tau$ [$10^{-3}$] \\
\hline
""" + "\n".join(rb) + r"""
\hline
\end{tabular}

\vspace{0.5em}
\parbox{0.9\linewidth}{\footnotesize
$^{a}$ Fitted as $\pm130^\circ$, which is the same fiber direction as $\pm50^\circ$.\\
$^{b}$ IVC3 uses a lognormal distribution for $\lambda_s-\lambda_{\mathrm{lb}}$,
truncated at $\lambda_{\mathrm{ub}}$; the columns give its log-mean $\mu$
and log-standard deviation $\sigma$ instead of $\alpha,\beta$. For IVC3 the lower bound is also
scaled by $\lambda_z^{\mathrm{ref}}/\lambda_z$ (pressure--diameter tests) or
$\lambda_\theta^{\mathrm{ref}}/\lambda_\theta$ (force--length tests), with
$\lambda_\theta^{\mathrm{ref}} = """ + f"{m.d1_ref_lambda_theta:.3f}" + r"""$ and
$\lambda_z^{\mathrm{ref}} = """ + f"{m.d1_ref_lambda_z:.3f}" + r"""$, and shifted by small per-test offsets
(provided in the supplementary data).}
\end{table}
"""
(OUT / "table_S5_nonlinear_parameters.tex").write_text(s5)
print("wrote", *sorted(p.name for p in OUT.glob("*.tex")))
