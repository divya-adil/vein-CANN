#!/usr/bin/env python3
"""Fit one reduced SEDF/NNLS model to one animal sample (step 1 of 2).

Runs the LHS + local-polish parameter search
(reduced_sedf_common.fit_reduced_sedf_nnls) for a single (--sample,
--version) pair, plots the experimental data against the fitted reduced
model only, and writes the winning params/coefficients/selected terms to
a fit-state JSON that plot_reduced_vs_benchmarks.py consumes in step 2.

Example:
    python fit_reduced_model.py --sample Vein4 --version v5
"""

from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "vein-cann-matplotlib-cache"),
)

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MaxNLocator  # noqa: F401  (kept for parity with apply_axis_style callers)

from plot_quadratic_exp_fung_discovered_pubstyles import FIGURE_CONFIGS, curve_sort_key, validate_input
from reduced_sedf_common import (
    REDUCED_MODEL_STYLE,
    add_lhs_search_args,
    apply_axis_style,
    fit_reduced_sedf_nnls,
    fit_state_to_dict,
    import_sedf_module,
    load_reduced_terms_for_version,
    predict_fit_on_smooth,
)

plt.rcParams.update(
    {
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "axes.unicode_minus": False,
        "font.size": 18,
        "axes.labelsize": 24,
        "axes.titlesize": 20,
        "xtick.labelsize": 18,
        "ytick.labelsize": 18,
        "legend.fontsize": 12,
        "figure.titlesize": 20,
    }
)


def select_config(sample: str):
    key = re.sub(r"[^A-Za-z0-9]+", "", sample).lower()
    for config in FIGURE_CONFIGS:
        if config.key == key:
            return config
    valid = ", ".join(config.label for config in FIGURE_CONFIGS)
    raise ValueError(f"Unknown sample {sample!r}. Valid samples: {valid}")


def plot_fit_only(df: pd.DataFrame, config, version: str, r2_overall: float, out_dir: Path) -> tuple[Path, Path]:
    fig, (ax_pd, ax_fl) = plt.subplots(1, 2, figsize=(12, 5))
    for ax, branch, x_col, y_label in (
        (ax_pd, "PD", "lambda_theta", r"$\sigma_{\theta}$ [kPa]"),
        (ax_fl, "FL", "lambda_z", r"$\sigma_{z}$ [kPa]"),
    ):
        branch_df = df[df["branch"].str.upper() == branch]
        curve_ids = sorted(branch_df["curve_id"].dropna().astype(str).unique(), key=lambda cid: curve_sort_key(cid, branch))
        labelled = {"data": False, "reduced": False}
        for curve_id in curve_ids:
            curve_df = branch_df[branch_df["curve_id"].astype(str) == curve_id]
            data = curve_df[curve_df["row_type"] == "data"].dropna(subset=[x_col, "sigma_exp_kPa"]).sort_values(x_col)
            smooth = curve_df[curve_df["row_type"] == "model_smooth"].dropna(subset=[x_col, "sigma_reduced_kPa"]).sort_values(x_col)
            if not data.empty:
                ax.plot(
                    data[x_col], data["sigma_exp_kPa"],
                    linestyle="None", marker="o", markersize=4.5,
                    markerfacecolor="black", markeredgecolor="black",
                    alpha=0.85, label="Experimental data" if not labelled["data"] else "_nolegend_",
                    zorder=2,
                )
                labelled["data"] = True
            if not smooth.empty:
                ax.plot(
                    smooth[x_col], smooth["sigma_reduced_kPa"],
                    color=REDUCED_MODEL_STYLE["color"], linestyle=REDUCED_MODEL_STYLE["linestyle"],
                    linewidth=REDUCED_MODEL_STYLE["linewidth"],
                    label=f"Reduced {version}" if not labelled["reduced"] else "_nolegend_",
                    zorder=3,
                )
                labelled["reduced"] = True
        ax.set_xlabel(r"$\lambda_{\theta}$" if branch == "PD" else r"$\lambda_{z}$")
        ax.set_ylabel(y_label)
        apply_axis_style(ax)

    handles, labels = ax_pd.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=12, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(rf"{config.label}   SEDF/NNLS {version} (fit only) $R^{{2}}_{{overall}}={float(r2_overall):.3f}$", y=0.98)
    plt.tight_layout(rect=(0.0, 0.08, 1.0, 0.94))

    png_path = out_dir / f"{config.file_stem}_reduced_{version}_fit_only.png"
    pdf_path = out_dir / f"{config.file_stem}_reduced_{version}_fit_only.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return png_path, pdf_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", required=True, help="Sample to fit, for example: Vein4.")
    parser.add_argument("--version", required=True, choices=["v4", "v5", "v6"], help="Reduced model version to fit.")
    add_lhs_search_args(parser)
    parser.add_argument("--quick", action="store_true", help="Fast preview: lhs_samples=4, refine_top_k=1.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.quick:
        args.lhs_samples = 4
        args.refine_top_k = 1
        args.refine_maxiter = 20

    config = select_config(args.sample)
    df = pd.read_csv(config.csv_path)
    df["branch"] = df["branch"].astype(str)
    validate_input(df, config.csv_path)
    folder = config.csv_path.parent
    out_dir = folder / "reduced_model_fit"
    out_dir.mkdir(parents=True, exist_ok=True)

    sedf = import_sedf_module(args.sedf_script)
    terms = load_reduced_terms_for_version(sedf, args.version)

    print(f"Fitting {config.label} / reduced {args.version} ...")
    fit = fit_reduced_sedf_nnls(sedf, df, folder, terms, args, args.version)
    print(f"  weighted_RMSE={fit['score']:.4g}  R2_overall={fit['metrics']['R2_overall']:.4f}  winner={fit['trial']['lhs_candidate']}")

    state_path = out_dir / f"{args.version}_fit_state.json"
    with state_path.open("w", encoding="utf-8") as handle:
        json.dump(fit_state_to_dict(fit), handle, indent=2)
    print(f"  wrote {state_path}")

    evaluated = predict_fit_on_smooth(sedf, df, fit)
    png_path, pdf_path = plot_fit_only(evaluated, config, args.version, fit["metrics"]["R2_overall"], out_dir)
    print(f"  wrote {png_path}")
    print(f"  wrote {pdf_path}")


if __name__ == "__main__":
    main()
