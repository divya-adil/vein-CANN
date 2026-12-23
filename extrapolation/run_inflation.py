#!/usr/bin/env python3
"""Virtual inflation test of the published reduced-model fits, 0 to 200 mmHg.

For each specimen and each pressure-diameter protocol (in vivo axial stretch
and +-5%), lambda_z is held at that protocol's value and lambda_theta is swept.
Equilibrium uses the same thin-wall relation as training and fitting,

    sigma_theta_model(lambda_theta, lambda_z) = P * r_i / h,

so P = sigma_theta * h / r_i, with h and r_i from the training's incompressible
loaded-geometry reconstruction. Recruitment uses the PD branch flag and the
curve id of the matching PD protocol, exactly as in the published fit.

Outputs (results/inflation/):
    <specimen>__<protocol>.csv   full curves, per-term stresses, tangent
    criteria_summary.csv         one row per specimen x protocol
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from common import (COUPLING_GROUPS, CUBIC_GROUPS, MMHG_TO_KPA, RESULTS, SPECIMENS, TERM_GROUPS, group_terms,
                    load_data, load_fit, loaded_geometry, model_stresses, pd_curve_role, reference_geometry)

warnings.filterwarnings("ignore", category=RuntimeWarning)  # softplus overflow far beyond recruitment is benign

P_MAX_MMHG = 200.0
REPORT_PRESSURES = (30.0, 60.0, 100.0, 140.0, 200.0)


def sweep(fit, curve_id, lam_z, geom, lam_lo=0.5, lam_hi=4.0, n=7000):
    lt = np.linspace(lam_lo, lam_hi, n)
    lz = np.full_like(lt, lam_z)
    st, sz = model_stresses(fit, lt, lz, np.zeros_like(lt), np.full(lt.shape, curve_id))
    gt, gz = group_terms(fit, st), group_terms(fit, sz)
    sig_t, sig_z = st.sum(axis=1), sz.sum(axis=1)
    h, ir, outer = loaded_geometry(lt, lz, geom)
    p_kpa = sig_t * h / ir
    out = pd.DataFrame({
        "lambda_theta": lt, "lambda_z": lz, "pressure_kPa": p_kpa, "pressure_mmHg": p_kpa / MMHG_TO_KPA,
        "outer_diameter_mm": 2.0 * outer, "inner_radius_mm": ir, "thickness_mm": h,
        "sigma_theta_kPa": sig_t, "sigma_z_kPa": sig_z,
        "axial_force_vessel_mN": sig_z * np.pi * (outer ** 2 - ir ** 2),
    })
    out["axial_force_transducer_mN"] = out["axial_force_vessel_mN"] - np.pi * ir ** 2 * p_kpa
    out["tangent_dsigma_theta_dlambda_kPa"] = np.gradient(sig_t, lt)
    out["curvature_d2sigma_theta_dlambda2_kPa"] = np.gradient(out["tangent_dsigma_theta_dlambda_kPa"], lt)
    out["dP_dlambda_kPa"] = np.gradient(p_kpa, lt)
    for g in TERM_GROUPS:
        out[f"sigma_theta__{g}"] = gt[g]
        out[f"sigma_z__{g}"] = gz[g]
    return out


def first_crossing(x, y, level):
    idx = np.where(y >= level)[0]
    if idx.size == 0:
        return np.nan
    i = idx[0]
    if i == 0:
        return float(x[0])
    return float(np.interp(level, [y[i - 1], y[i]], [x[i - 1], x[i]]))


def analyse(curve: pd.DataFrame, lam_data_max: float):
    """Evaluate the criteria on the extrapolated part of the loading path.

    The model can give positive sigma_theta below the unloaded diameter, so
    P = sigma_theta * h / r_i may never reach zero: it falls to a minimum at low
    stretch (inside the tested range) and then rises. The loading path starts
    at that minimum and ends at 200 mmHg; the criteria are applied from the
    largest tested lambda_theta upward (the extrapolated part)."""
    p = curve["pressure_mmHg"].to_numpy()
    lt = curve["lambda_theta"].to_numpy()
    within = lt <= lam_data_max
    start = int(np.argmin(np.where(within, p, np.inf))) if within.any() else int(np.argmin(p))
    lam200 = first_crossing(lt[start:], p[start:], P_MAX_MMHG)
    end = np.searchsorted(lt, lam200) + 1 if np.isfinite(lam200) else len(lt)
    path = curve.iloc[start:end].reset_index(drop=True)
    pp = path["pressure_mmHg"].to_numpy()
    beyond = path[path["lambda_theta"] >= lam_data_max]
    pb = beyond["pressure_mmHg"].to_numpy()
    coup_z = beyond[[f"sigma_z__{g}" for g in COUPLING_GROUPS]].sum(axis=1)

    row = {
        "reaches_200mmHg": bool(np.isfinite(lam200)),
        "P_min_mmHg": float(p[start]),
        "lambda_theta_at_P_min": float(lt[start]),
        "lambda_theta_at_data_max": lam_data_max,
        "P_model_at_data_max_mmHg": float(np.interp(lam_data_max, path["lambda_theta"], pp)) if len(path) else np.nan,
        "lambda_theta_at_200mmHg": lam200,
        "monotonic_pressure": bool(np.all(np.diff(pb) > 0)) if len(pb) > 1 else np.nan,
        "positive_tangent": bool((beyond["tangent_dsigma_theta_dlambda_kPa"] > 0).all()),
        "stiffening_beyond_data": bool((beyond["curvature_d2sigma_theta_dlambda2_kPa"] >= -1e-9).all()) if len(beyond) else np.nan,
        "sigma_z_positive": bool((beyond["sigma_z_kPa"] > 0).all()),
        "min_coupling_contribution_theta_kPa": float(beyond[[f"sigma_theta__{g}" for g in COUPLING_GROUPS]].min().min()),
        "min_coupling_contribution_z_kPa": float(beyond[[f"sigma_z__{g}" for g in COUPLING_GROUPS]].min().min()),
        "min_coupling_share_of_sigma_z": float((coup_z / beyond["sigma_z_kPa"]).min()) if len(beyond) else np.nan,
    }
    for pr in REPORT_PRESSURES:
        lam = first_crossing(path["lambda_theta"].to_numpy(), pp, pr)
        row[f"lambda_theta_at_{int(pr)}mmHg"] = lam
        if np.isfinite(lam):
            at = {c: float(np.interp(lam, path["lambda_theta"], path[c])) for c in path.columns}
            row[f"OD_mm_at_{int(pr)}mmHg"] = at["outer_diameter_mm"]
            row[f"sigma_theta_kPa_at_{int(pr)}mmHg"] = at["sigma_theta_kPa"]
            row[f"sigma_z_kPa_at_{int(pr)}mmHg"] = at["sigma_z_kPa"]
            row[f"tangent_kPa_at_{int(pr)}mmHg"] = at["tangent_dsigma_theta_dlambda_kPa"]
            tot = at["sigma_theta_kPa"] if at["sigma_theta_kPa"] != 0 else np.nan
            row[f"cubic_share_theta_at_{int(pr)}mmHg"] = sum(at[f"sigma_theta__{g}"] for g in CUBIC_GROUPS) / tot
            row[f"coupling_share_theta_at_{int(pr)}mmHg"] = sum(at[f"sigma_theta__{g}"] for g in COUPLING_GROUPS) / tot
    row["physically_reasonable"] = bool(
        row["reaches_200mmHg"] and row["monotonic_pressure"] is True and row["positive_tangent"]
        and row["stiffening_beyond_data"] is True and row["sigma_z_positive"]
    )
    row["coupling_terms_nonnegative"] = bool(
        row["min_coupling_contribution_theta_kPa"] >= 0 and row["min_coupling_contribution_z_kPa"] >= 0
    )
    return path, row


def main():
    out_dir = RESULTS / "inflation"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, (label, vein, _wb, _plot) in SPECIMENS.items():
        fit = load_fit(name)
        geom = reference_geometry(name)
        data = load_data(name)
        pd_data = data[data["branch"] == "PD"]
        for curve_id, grp in pd_data.groupby("curve_id"):
            role = pd_curve_role(curve_id)
            if role is None:
                continue
            lam_z = float(grp["lambda_z"].median())
            curve = sweep(fit, curve_id, lam_z, geom)
            path, row = analyse(curve, float(grp["lambda_theta"].max()))
            path.to_csv(out_dir / f"{name}__{role}.csv", index=False)
            rows.append({"specimen": name, "table_label": label, "vein": vein, "protocol": role, "curve_id": curve_id,
                         "lambda_z": lam_z, "H_mm": geom["H_mm"], "OD0_mm": geom["OD_mm"], **row})
            print(f"{label:12s} {role:10s} reasonable={row['physically_reasonable']!s:5s} "
                  f"Pdata={row['P_model_at_data_max_mmHg']:6.1f} lam@200={row['lambda_theta_at_200mmHg']:.3f} "
                  f"mono={row['monotonic_pressure']} tan+={row['positive_tangent']} "
                  f"stiff={row['stiffening_beyond_data']} sz+={row['sigma_z_positive']} "
                  f"coup>=0={row['coupling_terms_nonnegative']}")
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "criteria_summary.csv", index=False)
    print(f"wrote {out_dir / 'criteria_summary.csv'}")


if __name__ == "__main__":
    main()
