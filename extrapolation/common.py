"""Shared pieces for the extrapolation check of the published reduced vein SEF.

The published fits (manuscript Table S4) come from
github.com/msbazzi/Vein-cann-sedf-sensitivity, folder
pure_nnls_results/ALL_VEINS_v2_8T_plaincubic_tied_d1d2_multistart/best_by_animal
(copied to paper_fits/). They were produced by
scripts/pure_sedf_nnls_refit_per_animal_fung.py (copied to vendor/). Stresses
here are computed with that script's own functions, mirroring its design step
(`_eval_candidate`) exactly, so the coefficients and nonlinear parameters are
used as fitted. `validate_reproduction.py` checks this against the saved
predictions.

As fitted, the model is

    Psi = c1 (I1-3) + c2 (I2-3)
        + c_d [ (I4d1^rec - 1)^3 + (I4d2^rec - 1)^3 ]        diagonal pair, tied
        + c_th (I4th^rec - 1)^3                              circumferential ("smc")
        + c_z  [exp(w2 (I4z - 1)) - 1]                       axial ("el"), not recruited
        + c_d1d2 I8d1d2                                      LINEAR in I8
        + c_thz E_th E_z

and model stresses are sigma_theta = theta_max * sum_j c_j A_theta_j and
sigma_z = z_max * sum_j c_j A_z_j, where theta_max / z_max are the largest
measured PD / FL stresses (`stress_scale` in each fit's JSON).
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
PAPER_FITS = ROOT / "paper_fits"
RESULTS = ROOT / "results"
SOLVER_PATH = ROOT / "vendor" / "paper_solver_pure_sedf_nnls_refit_per_animal_fung.py"

MMHG_TO_KPA = 0.133322

# paper fit folder -> (Table S4 label, vein type, unloading workbook under data/, plot label)
SPECIMENS = {
    "IVC_Dodge": ("IVC1", "IVC", "Inferior_vena_cava/unloading_data_Dodge.xlsx", "IVC1 (Dodge)"),
    "IVC_Lexus": ("IVC2", "IVC", "Inferior_vena_cava/unloading_data_Lexus.xlsx", "IVC2 (Lexus)"),
    "Mercedes": ("IVC3", "IVC", "Inferior_vena_cava/unloading_data_Mercedes.xlsx", "IVC3 (Mercedes)"),
    "jugular_106": ("jugular1", "Jugular", "Jugular_vein/JV_VG_106_19Jun20_unloading_data.xlsx", "jugular1 (106)"),
    "jugular_142": ("jugular2", "Jugular", "Jugular_vein/JV_VG_Stanford_142_unloading_data.xlsx", "jugular2 (142)"),
    "jugular_143": ("jugular3", "Jugular", "Jugular_vein/JV_VG_Stanford_143_unloading_data.xlsx", "jugular3 (143)"),
    "saphaneous1": ("saphaneous1", "Saphenous", "Saphenous_vein/unloading_data_vein1.xlsx", "saphenous1 (vein 1)"),
    "saphaneous4": ("saphaneous2", "Saphenous", "Saphenous_vein/unloading_data_vein4.xlsx", "saphenous2 (vein 4)"),
    "saphaneous6": ("saphaneous3", "Saphenous", "Saphenous_vein/unloading_data_vein6.xlsx", "saphenous3 (vein 6)"),
}

# term_key -> short name used in outputs (Table S4 column names)
TERM_NAMES = {
    "invariant | I1 | Linear": "c1",
    "invariant | I2 | Linear": "c2",
    "invariant | I4smc | Cubic": "c_th",
    "invariant | I4f | Cubic": "c_d (d1)",
    "invariant | I4s | Cubic": "c_d (d2)",
    "invariant | I4el | Exp linear": "c_z",
    "invariant | I8fs | Linear": "c_d1d2",
    "strain | strain | E_θ·E_z": "c_thz",
}
# Grouping for contributions: the two diagonal columns are one term (c_d).
TERM_GROUPS = {
    "c1": ["c1"], "c2": ["c2"], "c_d": ["c_d (d1)", "c_d (d2)"], "c_th": ["c_th"],
    "c_z": ["c_z"], "c_d1d2": ["c_d1d2"], "c_thz": ["c_thz"],
}
TERM_LABELS = {
    "c1": r"$c_1(I_1-3)$",
    "c2": r"$c_2(I_2-3)$",
    "c_d": r"$c_d$: diagonal, cubic (recruited)",
    "c_th": r"$c_\theta$: circumferential, cubic (recruited)",
    "c_z": r"$c_z$: axial, exponential",
    "c_d1d2": r"$c_{d1d2}$: fiber coupling $I_8$",
    "c_thz": r"$c_{\theta z}$: direction coupling $E_\theta E_z$",
}
CUBIC_GROUPS = ("c_d", "c_th")
COUPLING_GROUPS = ("c_d1d2", "c_thz")


def import_solver():
    spec = importlib.util.spec_from_file_location("paper_solver", SOLVER_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SOLVER = import_solver()


# ---------------------------------------------------------------------------
# Paper fits
# ---------------------------------------------------------------------------
def params_from_dict(d: dict):
    """Inverse of the solver's animal_params_to_dict (it has no loader)."""
    p = object.__new__(SOLVER.AnimalParams)
    p.recruit = {fam: {k: (float("nan") if v is None else v) for k, v in vals.items()}
                 for fam, vals in d["recruit"].items()}
    for k in ("kappa_f", "kappa_s", "phi_f", "phi_s", "phi_el", "phi_smc"):
        setattr(p, k, float(d[k]))
    offsets = d.get("curve_offsets")
    p.curve_offsets = pd.DataFrame(offsets) if offsets else None
    p._curve_offset_map = ({(str(r["family"]), str(r["curve_id"])): float(r["delta_lb"])
                            for r in offsets} if offsets else {})
    p.exp_coeff = {k: float(v) for k, v in d["exp_coeff"].items()}
    return p


def load_fit(name: str) -> dict:
    folder = PAPER_FITS / name
    state = json.loads((folder / "selected_nonlinear_parameters.json").read_text())
    selected = pd.DataFrame(state["selected_terms"])
    coef_by_key = {c["term_key"]: float(c["coefficient"]) for c in state["coefficients"]}
    coef = np.array([coef_by_key[k] for k in selected["term_key"]])
    params = params_from_dict(state["animal_params"])
    return {
        "name": name,
        "selected": selected,
        "coef": coef,
        "params": params,
        "no_recruit": set(state.get("no_recruit_families") or []),
        "pair_diagonal": bool(state.get("pair_diagonal_families", False)),
        "theta_max": float(state["stress_scale"]["theta_max"]),
        "z_max": float(state["stress_scale"]["z_max"]),
        "names": [TERM_NAMES[k] for k in selected["term_key"]],
    }


def load_data(name: str) -> pd.DataFrame:
    """The exact data points the paper fit used (from its predictions.csv)."""
    df = pd.read_csv(PAPER_FITS / name / "predictions.csv")
    df["branch"] = df["branch"].astype(str).str.upper()
    df["curve_id"] = df["curve_id"].astype(str)
    return df


def term_columns(fit: dict, lam_theta, lam_z, branch_flag, curve_ids):
    """Unscaled stress columns (N x n_terms) for sigma_theta and sigma_z, computed
    exactly as the paper solver's _eval_candidate does. branch_flag 0 = PD."""
    S = SOLVER
    lt = np.asarray(lam_theta, dtype=np.float64)
    lz = np.asarray(lam_z, dtype=np.float64)
    bf = np.asarray(branch_flag, dtype=np.float64)
    cids = np.asarray(curve_ids).astype(str)
    params = fit["params"].clone()
    if fit["pair_diagonal"]:
        S.enforce_paired_diagonal_families(params)

    kin = S.kinematics(lt, lz)
    rfi = S.raw_fiber_invariants(lt, lz, params)
    rec = {}
    for raw_key, fam, inv_key in (("I4f_raw", "f", "I4f"), ("I4s_raw", "s", "I4s"),
                                  ("I4el_raw", "el", "I4el"), ("I4smc_raw", "smc", "I4smc")):
        if fam in fit["no_recruit"]:
            rec[inv_key] = rfi[raw_key]
        else:
            rec[inv_key] = S.recruited_invariant(rfi[raw_key], params, fam, lt, lz, bf, cids)

    n = lt.size
    A_t = np.zeros((n, len(fit["selected"])))
    A_z = np.zeros((n, len(fit["selected"])))
    for j, row in fit["selected"].iterrows():
        inv_j = str(row["inv"])
        w2 = float(params.exp_coeff.get(inv_j, 1.0)) if str(row["group"]).lower() == "invariant" else 1.0
        inv_for_stress = "I4diag_pair" if fit["pair_diagonal"] and inv_j in S.I4_DIAGONAL_PAIR else inv_j
        # The solver evaluates PD rows from the first block and FL rows from the
        # second; passing the same points twice gives both components here.
        col_t, col_z = S.stress_column_for_term(
            row["group"], inv_for_stress, row["term"], float(row["scale"]),
            kin, rfi, rec, kin, rfi, rec, derivative_mode="analytic", w2=w2,
        )
        A_t[:, j] = col_t
        A_z[:, j] = col_z
    # The I4diag_pair column already contains BOTH diagonal families, and the two
    # rows share one coefficient, so keep it on the d1 row only (c_d applied once,
    # as in Eq. 24 and in the solver's saved predictions).
    if fit["pair_diagonal"]:
        pair_rows = [j for j, inv in enumerate(fit["selected"]["inv"]) if inv in S.I4_DIAGONAL_PAIR]
        for j in pair_rows[1:]:
            A_t[:, j] = 0.0
            A_z[:, j] = 0.0
    return A_t, A_z


def model_stresses(fit: dict, lam_theta, lam_z, branch_flag, curve_ids):
    """Per-term stress contributions in kPa, with the fit's stress_scale applied."""
    A_t, A_z = term_columns(fit, lam_theta, lam_z, branch_flag, curve_ids)
    sig_t_terms = A_t * fit["coef"] * fit["theta_max"]
    sig_z_terms = A_z * fit["coef"] * fit["z_max"]
    return sig_t_terms, sig_z_terms


def group_terms(fit: dict, terms: np.ndarray) -> dict:
    out = {}
    for g, members in TERM_GROUPS.items():
        idx = [fit["names"].index(m) for m in members if m in fit["names"]]
        out[g] = terms[:, idx].sum(axis=1) if idx else np.zeros(terms.shape[0])
    return out


# ---------------------------------------------------------------------------
# Geometry (identical to training's obj6 reconstruction)
# ---------------------------------------------------------------------------
def _as_mm(value: float) -> float:
    value = float(value)
    return value * 1e-3 if value > 20.0 else value


def reference_geometry(name: str) -> dict:
    pd_sheet = pd.read_excel(DATA / SPECIMENS[name][2], sheet_name="PD")
    od = _as_mm(pd_sheet["OD"].iloc[0])
    h = _as_mm(pd_sheet["H"].iloc[0])
    length = _as_mm(pd_sheet["L"].iloc[0])
    ir = 0.5 * (od - 2.0 * h)
    return {"OD_mm": od, "H_mm": h, "L_mm": length, "IR_mm": ir, "R_mid_mm": ir + 0.5 * h}


def loaded_geometry(lam_theta, lam_z, geom: dict):
    lam_theta = np.asarray(lam_theta, dtype=np.float64)
    lam_z = np.asarray(lam_z, dtype=np.float64)
    h = geom["H_mm"] / (lam_theta * lam_z)
    r_mid = geom["R_mid_mm"] * lam_theta
    return h, r_mid - 0.5 * h, r_mid + 0.5 * h


def pd_curve_role(curve_id: str) -> str | None:
    cid = curve_id.lower()
    if cid.endswith("pd100") or cid == "invivo":
        return "invivo"
    if cid.endswith("pd95") or cid == "invivo-5%":
        return "invivo-5%"
    if cid.endswith("pd105") or cid == "invivo+5%":
        return "invivo+5%"
    return None
