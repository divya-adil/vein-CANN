#!/usr/bin/env python3
"""Check that the Cauchy Eq. 24 fits are reproduced exactly before extrapolating.

For every specimen, recompute the model stress at the fit's own data points and
compare with the refit's saved predictions (predictions.csv) and its saved R²
(pure_nnls_metrics.csv).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from common import PAPER_FITS, RESULTS, SPECIMENS, load_data, load_fit, model_stresses


def r2(a, b):
    return 1 - np.sum((a - b) ** 2) / np.sum((a - a.mean()) ** 2)


def main():
    rows = []
    for name, (label, *_rest) in SPECIMENS.items():
        fit = load_fit(name)
        df = load_data(name)
        saved_metrics = pd.read_csv(PAPER_FITS / name / "pure_nnls_metrics.csv").iloc[0]
        is_pd = (df["branch"] == "PD").to_numpy()
        st, sz = model_stresses(fit, df["lambda_theta"], df["lambda_z"], np.where(is_pd, 0.0, 1.0), df["curve_id"])
        pred = np.where(is_pd, st.sum(axis=1), sz.sum(axis=1))
        saved = df["sigma_pred_kPa"].to_numpy()
        y = df["sigma_exp_kPa"].to_numpy()
        rows.append({
            "specimen": name, "table_label": label,
            "max_abs_diff_vs_saved_kPa": float(np.max(np.abs(pred - saved))),
            "R2_theta": r2(y[is_pd], pred[is_pd]), "R2_theta_saved": float(saved_metrics["R2_theta"]),
            "R2_z": r2(y[~is_pd], pred[~is_pd]), "R2_z_saved": float(saved_metrics["R2_z"]),
            "stress_mode": "cauchy" if fit["theta_max"] == fit["z_max"] == 1.0 else "scaled",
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
