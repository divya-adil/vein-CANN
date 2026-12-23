#!/usr/bin/env python3
"""Check that the published fits are reproduced exactly before extrapolating.

For every specimen, recompute the model stress at the fit's own data points
and compare with the solver's saved predictions (predictions.csv), and the
coefficients with Table S4 (paper_coefficients.csv).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from common import PAPER_FITS, RESULTS, SPECIMENS, group_terms, load_data, load_fit, model_stresses


def main():
    table = pd.read_csv(PAPER_FITS.parent / "paper_coefficients.csv").set_index("table_label")
    rows = []
    for name, (label, *_rest) in SPECIMENS.items():
        fit = load_fit(name)
        df = load_data(name)
        is_pd = (df["branch"] == "PD").to_numpy()
        st, sz = model_stresses(fit, df["lambda_theta"], df["lambda_z"], np.where(is_pd, 0.0, 1.0), df["curve_id"])
        pred = np.where(is_pd, st.sum(axis=1), sz.sum(axis=1))
        saved = df["sigma_pred_kPa"].to_numpy()
        y = df["sigma_exp_kPa"].to_numpy()

        def r2(a, b):
            return 1 - np.sum((a - b) ** 2) / np.sum((a - a.mean()) ** 2)

        coef = dict(zip(fit["names"], fit["coef"]))
        coef["c_d"] = coef.pop("c_d (d1)")
        coef.pop("c_d (d2)")
        table_row = table.loc[label]
        rel = {k: abs(coef[k] - table_row[k]) / max(abs(coef[k]), 1e-12) for k in coef}
        worst = max(rel, key=rel.get)
        rows.append({
            "specimen": name, "table_label": label,
            "max_abs_diff_vs_saved_kPa": float(np.max(np.abs(pred - saved))),
            "R2_theta": r2(y[is_pd], pred[is_pd]), "R2_z": r2(y[~is_pd], pred[~is_pd]),
            "theta_max_kPa": fit["theta_max"], "z_max_kPa": fit["z_max"],
            "worst_table_mismatch_term": worst, "worst_table_rel_diff": rel[worst],
            "fit_value": coef[worst], "table_value": table_row[worst],
        })
    out = pd.DataFrame(rows)
    RESULTS.mkdir(parents=True, exist_ok=True)
    out.to_csv(RESULTS / "reproduction_check.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.round(6).to_string(index=False))
    ok = (out["max_abs_diff_vs_saved_kPa"] < 1e-6).all()
    print("\nREPRODUCTION", "PASSED" if ok else "FAILED")


if __name__ == "__main__":
    main()
