"""Fits and extrapolation of the published model, one figure per vein type.

Rows: samples.
Left: sigma_theta vs lambda_theta for the three pressure-diameter protocols.
    Dots: data. Dashed: model over the tested range (the fit). Dotted: the same
    model continued to 200 mmHg (thin-wall inflation at the protocol's axial
    stretch). Shaded: tested range. Open circle: 200 mmHg.
Right: sigma_z vs lambda_z.
    Dots + dashed: the four force-length tests (<= 30 mmHg) and the fit, i.e. the
    model at the measured stretches with a light running median.
    Dotted blue: model force-length responses at a prescribed pressure (30 mmHg,
    the highest tested pressure, and 60, 100, 200 mmHg); at each lambda_z,
    lambda_theta is solved so that the thin-wall pressure equals the target.
Stress axes are logarithmic so the tested range stays readable next to the
extrapolated stresses; they start at Y_FLOOR, so the few data points below it
(saphenous 2, axial) are not shown.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from common import (DATA, MMHG_TO_KPA, RESULTS, SPECIMENS, load_data, load_fit, loaded_geometry,
                    model_stresses, reference_geometry, fl_curve_csv, pd_curve_role)

FIG = RESULTS / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 10, "font.family": "serif", "mathtext.fontset": "cm"})

DATA_GREYS = ["#2b2b2b", "#5e5e5e", "#9a9a9a", "#c4c4c4"]
MODEL_REDS = ["#7f0000", "#c62828", "#ef6c4d", "#f4a582"]
PRED_BLUES = ["#c6dbef", "#6baed6", "#2171b5", "#08306b"]
PD_ORDER = [("invivo-5%", "95% in-vivo stretch"), ("invivo", "in-vivo stretch"), ("invivo+5%", "105% in-vivo stretch")]
PRED_PRESSURES = (30.0, 60.0, 100.0, 200.0)   # 30 mmHg = model at the highest tested pressure
Y_FLOOR = 0.5   # kPa; log axes start here
P_MAX = 200.0
LT_GRID = np.linspace(0.5, 4.0, 3500)
VEINS = ("IVC", "Jugular", "Saphenous")


def row_label(table_label: str) -> str:
    for key, nice in (("IVC", "IVC"), ("jugular", "Jugular vein"), ("saphaneous", "Saphenous vein")):
        if table_label.startswith(key):
            return f"{nice} {table_label[len(key):]}"
    return table_label


def fl_pressure_mmHg(name: str, curve_id: str) -> float:
    path = fl_curve_csv(name, curve_id)
    if path is None:
        return float("nan")
    return float(pd.read_csv(path)["pressure_kPa"].median()) / MMHG_TO_KPA


def pressure_labels(pressures):
    ints = [f"{int(round(p))}" for p in pressures]
    if len(set(ints)) < len(ints):
        ints = [f"{p:.1f}" for p in pressures]
    return [f"{t} mmHg" for t in ints]


def inflation(fit, geom, lam_z, branch, curve_id):
    """Model along the lambda_theta grid at fixed lambda_z: (lt, P [mmHg], sigma_theta, sigma_z)."""
    lt = LT_GRID
    lz = np.full_like(lt, lam_z)
    st, sz = model_stresses(fit, lt, lz, np.full_like(lt, branch), np.full(lt.shape, curve_id))
    st, sz = st.sum(axis=1), sz.sum(axis=1)
    h, ri, _ = loaded_geometry(lt, lz, geom)
    return lt, st * h / ri / MMHG_TO_KPA, st, sz


def crossing(lt, p, level):
    """lambda_theta where P first reaches `level` on the loading branch (after the P minimum)."""
    i0 = int(np.nanargmin(p))
    idx = np.where(p[i0:] >= level)[0]
    if idx.size == 0:
        return np.nan
    i = i0 + idx[0]
    return float(np.interp(level, [p[i - 1], p[i]], [lt[i - 1], lt[i]]))


def finish_log_axis(ax):
    """Log stress axis from Y_FLOOR, with headroom at the top for the legend."""
    ax.set_yscale("log")
    top = max(np.nanmax(l.get_ydata()) for l in ax.get_lines() if len(l.get_ydata()))
    for c in ax.collections:
        off = c.get_offsets()
        if len(off):
            top = max(top, np.nanmax(np.asarray(off)[:, 1]))
    ax.set_ylim(Y_FLOOR, top * 12)


def left_panel(ax, fit, geom, pd_data):
    data_max = pd_data["lambda_theta"].max()
    ax.axvspan(pd_data["lambda_theta"].min() - 1.0, data_max, color="0.93", zorder=0)
    x_hi = data_max
    for k, (suffix, _text) in enumerate(PD_ORDER):
        grp = pd_data[pd_data["curve_id"].map(pd_curve_role) == suffix]
        if grp.empty:
            continue
        cid = grp["curve_id"].iloc[0]
        ax.scatter(grp["lambda_theta"], grp["sigma_exp_kPa"], s=10, color=DATA_GREYS[k], alpha=0.9, zorder=2)
        lt, p, st, _ = inflation(fit, geom, float(grp["lambda_z"].median()), 0.0, cid)
        lo, hi = grp["lambda_theta"].min(), grp["lambda_theta"].max()
        l200 = crossing(lt, p, P_MAX)
        fitted = (lt >= lo) & (lt <= hi)
        extrap = (lt >= hi) & (lt <= l200)
        ax.plot(lt[fitted], st[fitted], "--", color=MODEL_REDS[k], lw=2, zorder=3)
        ax.plot(lt[extrap], st[extrap], ":", color=MODEL_REDS[k], lw=2, zorder=3)
        ax.plot(l200, np.interp(l200, lt, st), "o", mfc="white", mec=MODEL_REDS[k], ms=5, zorder=4)
        x_hi = max(x_hi, l200)
    ax.set_xlim(pd_data["lambda_theta"].min() - 0.03, x_hi + 0.05)
    finish_log_axis(ax)


def right_panel(ax, name, fit, geom, fl_data):
    fl_ids = sorted(fl_data["curve_id"].unique(), key=lambda c: fl_pressure_mmHg(name, c))
    labels = pressure_labels([fl_pressure_mmHg(name, c) for c in fl_ids])
    for k, cid in enumerate(fl_ids):
        g = fl_data[fl_data["curve_id"] == cid].sort_values("lambda_z")
        ax.scatter(g["lambda_z"], g["sigma_exp_kPa"], s=10, color=DATA_GREYS[k], alpha=0.9, zorder=2)
        win = max(5, len(g) // 25)
        sz = g["sigma_pred_kPa"].rolling(win, center=True, min_periods=1).median()
        ax.plot(g["lambda_z"], sz, "--", color=MODEL_REDS[k], lw=2, zorder=3, label=labels[k])

    # Predicted force-length responses above the tested pressures. Recruitment uses
    # the FL branch and the highest-pressure test's curve id (offsets: IVC3 only).
    lz_grid = np.linspace(fl_data["lambda_z"].min(), fl_data["lambda_z"].max(), 40)
    ref_cid = fl_ids[-1]
    pred = {P: [] for P in PRED_PRESSURES}
    for lz in lz_grid:
        lt, p, _, sz = inflation(fit, geom, lz, 1.0, ref_cid)
        for P in PRED_PRESSURES:
            l = crossing(lt, p, P)
            pred[P].append(np.interp(l, lt, sz) if np.isfinite(l) else np.nan)
    for j, P in enumerate(PRED_PRESSURES):
        text = f"{int(P)} mmHg (model, tested limit)" if P <= 30 else f"{int(P)} mmHg (extrapolated)"
        ax.plot(lz_grid, pred[P], ":", color=PRED_BLUES[j], lw=2, zorder=3, label=text)
    finish_log_axis(ax)


def figure_for(vein: str):
    names = [n for n in SPECIMENS if SPECIMENS[n][1] == vein]
    fig, axes = plt.subplots(len(names), 2, figsize=(10, 3.2 * len(names)), squeeze=False)
    for row, name in enumerate(names):
        fit = load_fit(name)
        geom = reference_geometry(name)
        data = load_data(name).drop_duplicates(subset=["curve_id", "lambda_theta", "lambda_z", "sigma_exp_kPa"])
        ax_t, ax_z = axes[row]
        left_panel(ax_t, fit, geom, data[data["branch"] == "PD"])
        right_panel(ax_z, name, fit, geom, data[data["branch"] == "FL"])
        ax_t.set_ylabel(r"$\sigma_\theta$ [kPa]")
        ax_z.set_ylabel(r"$\sigma_z$ [kPa]")
        ax_z.legend(fontsize=6.5, loc="upper left", frameon=False, ncol=2)
        ax_t.annotate(row_label(SPECIMENS[name][0]), xy=(-0.2, 0.5), xycoords="axes fraction", rotation=90,
                      ha="center", va="center", fontweight="bold", fontsize=11)

    handles = [Line2D([], [], ls="--", lw=2, color=c, label=t) for c, (_s, t) in zip(MODEL_REDS, PD_ORDER)]
    handles += [Line2D([], [], ls=":", lw=2, color="0.3", label="extrapolated to 200 mmHg"),
                Line2D([], [], ls="", marker="o", mfc="white", mec="0.3", label="200 mmHg"),
                Patch(facecolor="0.93", edgecolor="0.6", label="tested range")]
    axes[0, 0].legend(handles=handles, fontsize=6.5, loc="upper left", frameon=False)
    axes[-1, 0].set_xlabel(r"$\lambda_\theta$ [-]")
    axes[-1, 1].set_xlabel(r"$\lambda_z$ [-]")
    fig.tight_layout()
    stem = f"extrap_fits_{vein.lower()}"
    fig.savefig(FIG / f"{stem}.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    return stem


if __name__ == "__main__":
    for vein in VEINS:
        print("wrote", figure_for(vein))
