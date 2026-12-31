#!/usr/bin/env python3
"""Figures and summary table for the Eq. 24 extrapolation check.

Writes to results/figures/ and results/SUMMARY.md.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "vein-cann-mpl"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import DATA, MMHG_TO_KPA, PAPER_FITS, RESULTS, SPECIMENS, TERM_GROUPS, TERM_LABELS, load_data, load_fit

TERMS = list(TERM_GROUPS)

FIG = RESULTS / "figures"
INF = RESULTS / "inflation"
VEIN_COLORS = {"Jugular": "#1f77b4", "IVC": "#d62728", "Saphenous": "#2ca02c"}
TERM_COLORS = ["#9e9e9e", "#cfcfcf", "#e6550d", "#fdae6b", "#3182bd", "#756bb1", "#bcbddc"]
PROTOCOL_STYLE = {"invivo": "-", "invivo-5%": ":", "invivo+5%": "--"}

plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "font.family": "serif", "mathtext.fontset": "cm"})


def raw_pd_csv(name: str) -> Path | None:
    patterns = {
        "jugular_106": "Jugular_vein/jugular_106/106_pd100.csv",
        "jugular_142": "Jugular_vein/jugular_142/142_pd100.csv",
        "jugular_143": "Jugular_vein/jugular_143/143_pd100.csv",
        "IVC_Dodge": "Inferior_vena_cava/IVC_Dodge/Dodge_pd100.csv",
        "IVC_Lexus": "Inferior_vena_cava/IVC_Lexus/Lexus_pd100.csv",
        "Mercedes": "Inferior_vena_cava/IVC_Mercedes_raw/Mercedes_pd100.csv",
        "saphaneous1": "Saphenous_vein/saphaneous1/saphaneous1_pd100.csv",
        "saphaneous4": "Saphenous_vein/saphaneous4/saphaneous4_pd100.csv",
        "saphaneous6": "Saphenous_vein/saphaneous6/saphaneous6_pd100.csv",
    }
    p = DATA / patterns[name]
    return p if p.exists() else None


def grid(title):
    fig, axes = plt.subplots(3, 3, figsize=(11, 9.5), constrained_layout=True)
    fig.suptitle(title)
    return fig, axes.ravel()


def first_visible(axes):
    return next((a for a in axes if a.get_visible()), axes[0])


def load_path(name, protocol="invivo"):
    p = INF / f"{name}__{protocol}.csv"
    return pd.read_csv(p) if p.exists() else None


def fig_pressure_diameter(summary):
    fig, axes = grid("Virtual inflation of the published fits (in vivo axial stretch)")
    for ax, name in zip(axes, SPECIMENS):
        _tl, vein, _wb, label = SPECIMENS[name]
        path = load_path(name)
        if path is None:
            ax.set_visible(False); continue
        row = summary[(summary.specimen == name) & (summary.protocol == "invivo")].iloc[0]
        ax.axhspan(0, row.P_model_at_data_max_mmHg, color="0.92", zorder=0, label="tested range")
        raw = raw_pd_csv(name)
        if raw is not None:
            d = pd.read_csv(raw)
            ax.plot(d["od_mm"], d["pressure_kPa"] / MMHG_TO_KPA, "k.", ms=2, alpha=0.5, label="data (measured OD)")
        ax.plot(path["outer_diameter_mm"], path["pressure_mmHg"], color=VEIN_COLORS[vein], lw=2, label="published fit, extrapolated")
        for pr in (100, 140):
            ax.axhline(pr, color="0.6", lw=0.6, ls="--")
        ax.set_title(f"{label}  ({'pass' if row.physically_reasonable else 'FAIL'})")
        ax.set_xlabel("outer diameter [mm]"); ax.set_ylabel("pressure [mmHg]")
        ax.set_ylim(0, 205)
    first_visible(axes).legend(fontsize=7, loc="upper left")
    fig.savefig(FIG / "pressure_diameter.png", dpi=200); fig.savefig(FIG / "pressure_diameter.pdf"); plt.close(fig)


def fig_stress(summary, comp):
    key = "sigma_theta_kPa" if comp == "theta" else "sigma_z_kPa"
    ylabel = r"$\sigma_\theta$ [kPa]" if comp == "theta" else r"$\sigma_z$ [kPa]"
    fig, axes = grid(f"{ylabel} vs circumferential stretch, extrapolated to 200 mmHg")
    for ax, name in zip(axes, SPECIMENS):
        _tl, vein, _wb, label = SPECIMENS[name]
        row = summary[(summary.specimen == name) & (summary.protocol == "invivo")]
        if row.empty:
            ax.set_visible(False); continue
        ax.axvspan(0, row.iloc[0].lambda_theta_at_data_max, color="0.92", zorder=0)
        if comp == "theta":
            d = load_data(name); d = d[d.branch == "PD"]
            ax.plot(d.lambda_theta, d.sigma_exp_kPa, "k.", ms=2, alpha=0.4, label="PD data")
        for prot, ls in PROTOCOL_STYLE.items():
            path = load_path(name, prot)
            if path is not None:
                ax.plot(path.lambda_theta, path[key], color=VEIN_COLORS[vein], ls=ls, lw=1.6, label=f"model, {prot}")
        lo = row.iloc[0].lambda_theta_at_P_min
        ax.set_xlim(lo - 0.05, None)
        ax.set_title(label); ax.set_xlabel(r"$\lambda_\theta$"); ax.set_ylabel(ylabel)
    first_visible(axes).legend(fontsize=7)
    fig.savefig(FIG / f"stress_{comp}.png", dpi=200); fig.savefig(FIG / f"stress_{comp}.pdf"); plt.close(fig)


def fig_terms(summary):
    fig, axes = grid(r"Contribution of each term to $\sigma_\theta$ (in vivo axial stretch)")
    for ax, name in zip(axes, SPECIMENS):
        _tl, _v, _wb, label = SPECIMENS[name]
        path = load_path(name)
        if path is None:
            ax.set_visible(False); continue
        row = summary[(summary.specimen == name) & (summary.protocol == "invivo")].iloc[0]
        x = path.pressure_mmHg.to_numpy()
        ys = [path[f"sigma_theta__{t}"].to_numpy() for t in TERMS]
        pos = [np.clip(y, 0, None) for y in ys]
        neg = [np.clip(y, None, 0) for y in ys]
        ax.stackplot(x, *pos, colors=TERM_COLORS, labels=[TERM_LABELS[t] for t in TERMS])
        ax.stackplot(x, *neg, colors=TERM_COLORS)
        ax.plot(x, path.sigma_theta_kPa, "k", lw=1)
        ax.axvline(row.P_model_at_data_max_mmHg, color="k", lw=0.8, ls="--")
        ax.set_xlim(0, 200)
        ax.set_title(label); ax.set_xlabel("pressure [mmHg]"); ax.set_ylabel(r"$\sigma_\theta$ [kPa]")
    handles, labels = first_visible(axes).get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=8, bbox_to_anchor=(0.5, -0.07))
    fig.savefig(FIG / "term_contributions.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG / "term_contributions.pdf", bbox_inches="tight"); plt.close(fig)


def fig_tangent(summary):
    fig, ax = plt.subplots(figsize=(6.5, 4.5), constrained_layout=True)
    for name in SPECIMENS:
        _tl, vein, _wb, label = SPECIMENS[name]
        path = load_path(name)
        if path is None:
            continue
        row = summary[(summary.specimen == name) & (summary.protocol == "invivo")].iloc[0]
        ext = path[path.lambda_theta >= row.lambda_theta_at_data_max]
        ax.semilogy(ext.pressure_mmHg, ext.tangent_dsigma_theta_dlambda_kPa, color=VEIN_COLORS[vein], lw=1.4, label=label)
    ax.set_xlabel("pressure [mmHg]"); ax.set_ylabel(r"$d\sigma_\theta/d\lambda_\theta$ [kPa]")
    ax.set_title("Circumferential tangent stiffness beyond the tested range")
    ax.legend(fontsize=7, ncol=3)
    fig.savefig(FIG / "tangent_stiffness.png", dpi=200); fig.savefig(FIG / "tangent_stiffness.pdf"); plt.close(fig)


def fig_fits():
    fig, axes = plt.subplots(3, 6, figsize=(17, 8.5), constrained_layout=True)
    fig.suptitle("Cauchy Eq. 24 fits, reproduced (left: PD, right: FL)")
    for k, name in enumerate(SPECIMENS):
        _tl, vein, _wb, label = SPECIMENS[name]
        fp = PAPER_FITS / name / "predictions.csv"
        state_p = None
        ax_pd, ax_fl = axes[k // 3, 2 * (k % 3)], axes[k // 3, 2 * (k % 3) + 1]
        if not fp.exists():
            ax_pd.set_visible(False); ax_fl.set_visible(False); continue
        d = pd.read_csv(fp)
        r2 = pd.read_csv(PAPER_FITS / name / "pure_nnls_metrics.csv").iloc[0]
        for ax, br, x in ((ax_pd, "PD", "lambda_theta"), (ax_fl, "FL", "lambda_z")):
            sub = d[d.branch == br]
            for cid, g in sub.groupby("curve_id"):
                g = g.sort_values(x)
                ax.plot(g[x], g.sigma_exp_kPa, "k.", ms=1.5, alpha=0.4)
                ax.plot(g[x], g.sigma_pred_kPa, color=VEIN_COLORS[vein], lw=1.2)
            ax.set_xlabel(r"$\lambda_\theta$" if br == "PD" else r"$\lambda_z$")
        ax_pd.set_ylabel(r"$\sigma_\theta$ [kPa]"); ax_fl.set_ylabel(r"$\sigma_z$ [kPa]")
        ax_pd.set_title(f"{label}  $R^2_\\theta$={r2['R2_theta']:.2f}", fontsize=9)
        ax_fl.set_title(f"$R^2_z$={r2['R2_z']:.2f}", fontsize=9)
    fig.savefig(FIG / "fit_quality.png", dpi=200); fig.savefig(FIG / "fit_quality.pdf"); plt.close(fig)


def to_markdown(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


def coefficient_table() -> pd.DataFrame:
    rows = []
    for name, (label, *_r) in SPECIMENS.items():
        fit = load_fit(name)
        c = dict(zip(fit["names"], fit["coef"]))
        rows.append({"table_label": label, "specimen": name, "c1": c.get("c1", 0.0), "c2": c.get("c2", 0.0),
                     "c_th": c.get("c_th", 0.0), "c_d": c.get("c_d (d1)", 0.0), "c_z": c.get("c_z", 0.0),
                     "c_d1d2": c.get("c_d1d2", 0.0), "c_thz": c.get("c_thz", 0.0)})
    out = pd.DataFrame(rows)
    num = out.columns[2:]
    out[num] = out[num].map(lambda v: float(f"{v:.4g}"))
    return out


def write_summary(summary):
    rows = []
    for name in SPECIMENS:
        sub = summary[summary.specimen == name]
        if sub.empty:
            continue
        r = sub[sub.protocol == "invivo"].iloc[0]
        m = pd.read_csv(PAPER_FITS / name / "pure_nnls_metrics.csv").iloc[0]
        rows.append({
            "Sample": SPECIMENS[name][3],
            "R² (θ / z)": f"{m['R2_theta']:.2f} / {m['R2_z']:.2f}",
            "P at data limit [mmHg]": f"{r.P_model_at_data_max_mmHg:.0f}",
            "λθ: data limit → 100 → 200 mmHg": f"{r.lambda_theta_at_data_max:.2f} → {r.lambda_theta_at_100mmHg:.2f} → {r.lambda_theta_at_200mmHg:.2f}",
            "OD [mm]: unloaded / 100 / 200 mmHg": f"{r.OD0_mm:.1f} / {r.OD_mm_at_100mmHg:.1f} / {r.OD_mm_at_200mmHg:.1f}",
            "Tangent 200 / 30 mmHg": f"{r.tangent_kPa_at_200mmHg / r.tangent_kPa_at_30mmHg:.1f}×",
            "Cubic share of σθ (30 → 200 mmHg)": f"{100 * r.cubic_share_theta_at_30mmHg:.0f}% → {100 * r.cubic_share_theta_at_200mmHg:.0f}%",
            "Coupling share of σθ at 200 mmHg": f"{100 * r.coupling_share_theta_at_200mmHg:.0f}%",
            "Most negative coupling share of σz": f"{100 * min(r.min_coupling_share_of_sigma_z, 0):.0f}%",
            "Core criteria (all 3 protocols)": "pass" if sub.physically_reasonable.all() else "FAIL",
        })
    coef = coefficient_table()
    coef.to_csv(RESULTS / "cauchy_coefficients.csv", index=False)
    md = ["# Extrapolation check of the Cauchy Eq. 24 fits: summary", "",
          "Generated by `plot_results.py`. In vivo axial stretch unless noted. Core criteria (monotonic pressure,",
          "positive and increasing circumferential stiffness, tensile axial stress) are evaluated for all three PD",
          "protocols (in vivo and ±5%) from the largest tested λθ up to 200 mmHg.", "",
          to_markdown(pd.DataFrame(rows)), "",
          "## Coefficients used [kPa] (from each fit's JSON; nonlinear parameters in cauchy_fits/*/selected_nonlinear_parameters.json)", "",
          "c_d is the reported coefficient. The fitted stress applies it to both diagonal rows, so the",
          "effective Eq. 24 coefficient of c_d [(I4d1-1)^3 + (I4d2-1)^3] is 2 c_d (see common.term_columns).", "",
          to_markdown(coef), ""]
    (RESULTS / "SUMMARY.md").write_text("\n".join(md))


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(INF / "criteria_summary.csv")
    fig_fits()
    fig_pressure_diameter(summary)
    fig_stress(summary, "theta")
    fig_stress(summary, "z")
    fig_terms(summary)
    fig_tangent(summary)
    write_summary(summary)
    print(f"wrote figures to {FIG} and {RESULTS / 'SUMMARY.md'}")


if __name__ == "__main__":
    main()
