#!/usr/bin/env python3
"""Shared helpers for the split reduced-model SEDF/NNLS workflow.

Used by both halves of the split:
  * fit_reduced_model.py            - LHS + local-polish parameter search
                                       for one (sample, reduced-model version)
                                       pair; writes a fit-state JSON.
  * plot_reduced_vs_benchmarks.py   - loads a fit-state JSON and plots the
                                       reduced model against the quadratic
                                       exponential / quadratic Fung
                                       benchmarks and experimental data.

This module holds only the pieces both scripts need: importing the pure
SEDF NNLS helper script, building the per-term design matrix, running the
LHS + polish search, and evaluating a frozen fit on a smooth grid.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
REDUCED_MODEL_DIR = REPO_ROOT / "Fitted_results" / "Reduced model"
DEFAULT_SEDF_SCRIPT = Path(
    "/Users/divya/Vein-cann-sedf-sensitivity/ellipticity_check/"
    "Multi_parameter_elliptic_selection/pure_sedf_nnls_refit_per_animal_fung_i4coupling.py"
)

REDUCED_VERSIONS = ("v4", "v5", "v6")

REDUCED_MODEL_STYLE = {"color": "#D62728", "linestyle": "-", "linewidth": 3.0}


def import_sedf_module(script_path: Path):
    script_path = Path(script_path).expanduser().resolve()
    if not script_path.exists():
        raise FileNotFoundError(f"Missing SEDF NNLS helper script: {script_path}")
    spec = importlib.util.spec_from_file_location("sedf_nnls_refit_helper", script_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import SEDF helper script: {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    original_curve_offset = module.AnimalParams.curve_offset

    def cached_curve_offset(self, family: str, curve_id_str: str) -> float:
        if self.curve_offsets is None or self.curve_offsets.empty:
            return 0.0
        if not hasattr(self, "_curve_offset_map"):
            if {"curve_id", "family", "delta_lb"}.issubset(self.curve_offsets.columns):
                self._curve_offset_map = {
                    (str(row["curve_id"]), str(row["family"])): float(row["delta_lb"])
                    for _, row in self.curve_offsets.iterrows()
                }
            else:
                self._curve_offset_map = None
        if self._curve_offset_map is None:
            return original_curve_offset(self, family, curve_id_str)
        return float(self._curve_offset_map.get((str(curve_id_str), str(family)), 0.0))

    module.AnimalParams.curve_offset = cached_curve_offset
    return module


def load_reduced_terms_for_version(sedf, version: str) -> pd.DataFrame:
    if version not in REDUCED_VERSIONS:
        raise ValueError(f"Unknown reduced model version {version!r}; expected one of {REDUCED_VERSIONS}")
    path = REDUCED_MODEL_DIR / f"proposed_vein_equation_terms_{version}.csv"
    ranked = pd.read_csv(path).reset_index(drop=True)
    for col in ("original_group", "original_inv", "original_term"):
        ranked[col] = ""
    ranked["replaced_mixed_strain_with_i4coupling"] = False
    ranked, _ = sedf.replace_mixed_strain_term_with_i4coupling(ranked)
    return ranked


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")


def data_blocks(df: pd.DataFrame) -> dict:
    pd_data = df[(df["row_type"] == "data") & (df["branch"].str.upper() == "PD")].dropna(
        subset=["lambda_theta", "lambda_z", "sigma_exp_kPa"]
    )
    fl_data = df[(df["row_type"] == "data") & (df["branch"].str.upper() == "FL")].dropna(
        subset=["lambda_theta", "lambda_z", "sigma_exp_kPa"]
    )
    return {
        "pd": {
            "lt": pd_data["lambda_theta"].to_numpy(dtype=np.float64),
            "lz": pd_data["lambda_z"].to_numpy(dtype=np.float64),
            "stress": pd_data["sigma_exp_kPa"].to_numpy(dtype=np.float64),
            "curve_id": pd_data["curve_id"].astype(str).to_numpy(),
        },
        "fl": {
            "lt": fl_data["lambda_theta"].to_numpy(dtype=np.float64),
            "lz": fl_data["lambda_z"].to_numpy(dtype=np.float64),
            "stress": fl_data["sigma_exp_kPa"].to_numpy(dtype=np.float64),
            "curve_id": fl_data["curve_id"].astype(str).to_numpy(),
        },
    }


def prepare_selected_terms(sedf, terms: pd.DataFrame, blocks: dict) -> pd.DataFrame:
    selected = terms.copy().reset_index(drop=True)
    kin_pd = sedf.kinematics(blocks["pd"]["lt"], blocks["pd"]["lz"])
    kin_fl = sedf.kinematics(blocks["fl"]["lt"], blocks["fl"]["lz"])
    scales = sedf.compute_strain_basis_scales(
        np.concatenate([kin_pd["E_theta"], kin_fl["E_theta"]]),
        np.concatenate([kin_pd["E_z"], kin_fl["E_z"]]),
    )
    selected["scale"] = [sedf.get_strain_scale(row, scales) for _, row in selected.iterrows()]
    if "term_key" not in selected.columns:
        selected["term_key"] = selected["group"].astype(str) + " | " + selected["inv"].astype(str) + " | " + selected["term"].astype(str)
    return selected


def build_design_for_blocks(sedf, selected: pd.DataFrame, params, blocks: dict, theta_max: float, z_max: float):
    pd_block = blocks["pd"]
    fl_block = blocks["fl"]
    n_pd = len(pd_block["lt"])
    n_fl = len(fl_block["lt"])
    kin_pd = sedf.kinematics(pd_block["lt"], pd_block["lz"])
    kin_fl = sedf.kinematics(fl_block["lt"], fl_block["lz"])
    rfi_pd = sedf.raw_fiber_invariants(pd_block["lt"], pd_block["lz"], params)
    rfi_fl = sedf.raw_fiber_invariants(fl_block["lt"], fl_block["lz"], params)
    branch_pd = np.zeros(n_pd, dtype=np.float64)
    branch_fl = np.ones(n_fl, dtype=np.float64)

    recruited_pd = {}
    recruited_fl = {}
    for raw_key, fam, inv_key in (
        ("I4f_raw", "f", "I4f"),
        ("I4s_raw", "s", "I4s"),
        ("I4el_raw", "el", "I4el"),
        ("I4smc_raw", "smc", "I4smc"),
    ):
        recruited_pd[inv_key] = sedf.recruited_invariant(
            rfi_pd[raw_key], params, fam,
            pd_block["lt"], pd_block["lz"], branch_pd, pd_block["curve_id"],
        )
        recruited_fl[inv_key] = sedf.recruited_invariant(
            rfi_fl[raw_key], params, fam,
            fl_block["lt"], fl_block["lz"], branch_fl, fl_block["curve_id"],
        )

    A_pd = np.zeros((n_pd, len(selected)), dtype=np.float64)
    A_fl = np.zeros((n_fl, len(selected)), dtype=np.float64)
    for j, row in selected.iterrows():
        w2_j = 1.0
        if str(row["group"]).lower() == "invariant":
            w2_j = float(params.exp_coeff.get(str(row["inv"]), 1.0))
        col_pd, col_fl = sedf.stress_column_for_term(
            row["group"], row["inv"], row["term"], float(row["scale"]),
            kin_pd, rfi_pd, recruited_pd,
            kin_fl, rfi_fl, recruited_fl,
            derivative_mode="analytic",
            w2=w2_j,
        )
        A_pd[:, j] = col_pd
        A_fl[:, j] = col_fl
    A_pd *= theta_max
    A_fl *= z_max
    return A_pd, A_fl


def candidate_params(sedf, base_params, selected: pd.DataFrame, args, version: str):
    active_exp_invs = sorted({
        str(row["inv"]) for _, row in selected.iterrows()
        if str(row["group"]).lower() == "invariant"
        and str(row["term"]).lower().startswith("exp")
    })
    return sedf.make_lhs_param_candidates(
        base_params,
        n_samples=max(1, int(args.lhs_samples)),
        seed=int(args.lhs_seed + {"v4": 0, "v5": 1000, "v6": 2000}[version]),
        recruitment_frac=args.lhs_recruitment_frac,
        shape_frac=args.lhs_shape_frac,
        tau_frac=args.lhs_tau_frac,
        angle_deg=args.lhs_angle_deg,
        kappa_delta=args.lhs_kappa_delta,
        sweep_exp_coeff=bool(args.sweep_exp_coeff and active_exp_invs),
        exp_coeff_lo=args.exp_coeff_lo,
        exp_coeff_hi=args.exp_coeff_hi,
        exp_coeff_invariants=active_exp_invs,
        fiber_frac_multiplier=args.fiber_frac_multiplier,
    )


def build_param_specs_for_args(sedf, base_params, selected: pd.DataFrame, args):
    active_exp_invs = sorted({
        str(row["inv"]) for _, row in selected.iterrows()
        if str(row["group"]).lower() == "invariant"
        and str(row["term"]).lower().startswith("exp")
    })
    return sedf.build_param_specs(
        base_params,
        recruitment_frac=args.lhs_recruitment_frac,
        shape_frac=args.lhs_shape_frac,
        tau_frac=args.lhs_tau_frac,
        angle_deg=args.lhs_angle_deg,
        kappa_delta=args.lhs_kappa_delta,
        sweep_exp_coeff=bool(args.sweep_exp_coeff and active_exp_invs),
        exp_coeff_lo=args.exp_coeff_lo,
        exp_coeff_hi=args.exp_coeff_hi,
        exp_coeff_invariants=active_exp_invs,
        fiber_frac_multiplier=args.fiber_frac_multiplier,
    )


def resolve_circ_weight(sedf, folder: Path, fallback: float) -> float:
    hp = sedf.parse_metrics(folder / "metrics.txt")
    return float(hp.get("circ_weight", fallback))


def fit_reduced_sedf_nnls(sedf, df: pd.DataFrame, folder: Path, terms: pd.DataFrame, args, version: str) -> dict:
    """Run the LHS + local-polish parameter search for one reduced model.

    Returns a dict with the winning params/coef/selected terms plus fit
    metrics and the full trial log (LHS candidates + polish attempts).
    """
    blocks = data_blocks(df)
    selected = prepare_selected_terms(sedf, terms, blocks)
    hp = sedf.parse_metrics(folder / "metrics.txt")
    base_params = sedf.load_animal_params(folder, hp)
    circ_weight = float(hp.get("circ_weight", args.circ_weight))
    theta_max = float(np.max(np.abs(blocks["pd"]["stress"]))) if len(blocks["pd"]["stress"]) else 1.0
    z_max = float(np.max(np.abs(blocks["fl"]["stress"]))) if len(blocks["fl"]["stress"]) else 1.0

    y = np.concatenate([blocks["pd"]["stress"], blocks["fl"]["stress"]])
    sw = np.concatenate([
        np.full(len(blocks["pd"]["stress"]), circ_weight, dtype=np.float64),
        np.ones(len(blocks["fl"]["stress"]), dtype=np.float64),
    ])
    n_pd = len(blocks["pd"]["stress"])

    def evaluate(params) -> dict:
        A_pd, A_fl = build_design_for_blocks(sedf, selected, params, blocks, theta_max, z_max)
        A = np.vstack([A_pd, A_fl])
        coef, col_norm, success = sedf.weighted_nnls(A, y, sw, normalize_columns=True)
        yhat = A @ coef
        fm = sedf.fit_metrics(
            blocks["pd"]["stress"], yhat[:n_pd],
            blocks["fl"]["stress"], yhat[n_pd:],
            sw[:n_pd], sw[n_pd:],
            n_params=len(selected),
        )
        return {"coef": coef, "col_norm": col_norm, "success": success, "fm": fm}

    best = None
    trial_rows = []
    cand_params_by_id = {}
    for cand_id, cand_kind, params, lhs_values in candidate_params(sedf, base_params, selected, args, version):
        cand_params_by_id[cand_id] = params
        try:
            result = evaluate(params)
            fm = result["fm"]
            score = float(fm["weighted_RMSE"])
            record = {
                "model": version,
                "lhs_candidate": cand_id,
                "lhs_kind": cand_kind,
                "weighted_RMSE": score,
                "R2_theta": fm["R2_theta"],
                "R2_z": fm["R2_z"],
                "R2_overall": fm["R2_overall"],
                "success": result["success"],
            }
            trial_rows.append(record)
            if best is None or score < best["score"]:
                best = {
                    "score": score,
                    "params": params,
                    "coef": result["coef"],
                    "col_norm": result["col_norm"],
                    "selected": selected,
                    "theta_max": theta_max,
                    "z_max": z_max,
                    "metrics": fm,
                    "trial": record,
                }
        except Exception as exc:
            trial_rows.append({
                "model": version,
                "lhs_candidate": cand_id,
                "lhs_kind": cand_kind,
                "weighted_RMSE": np.inf,
                "error": str(exc),
                "success": False,
            })
    if best is None:
        raise RuntimeError(f"No valid SEDF/NNLS fit for {version}")

    # Local scipy polish on top of the best LHS candidates (mirrors the
    # reference script's --refine_top_k stage). Without this, the search
    # needs a very large --lhs-samples to approach a good fit.
    refine_top_k = int(getattr(args, "refine_top_k", 0) or 0)
    if refine_top_k > 0:
        specs = build_param_specs_for_args(sedf, base_params, selected, args)

        def objective(params) -> float:
            try:
                val = float(evaluate(params)["fm"]["weighted_RMSE"])
            except Exception:
                return float("inf")
            return val if math.isfinite(val) else float("inf")

        seed_rows = sorted(
            (r for r in trial_rows if math.isfinite(r.get("weighted_RMSE", float("inf")))),
            key=lambda r: r["weighted_RMSE"],
        )[:refine_top_k]
        for row in seed_rows:
            seed_params = cand_params_by_id.get(row["lhs_candidate"])
            if seed_params is None:
                continue
            polished_params, polished_score, _info = sedf.refine_params_local(
                seed_params, specs, objective,
                method=str(getattr(args, "refine_method", "L-BFGS-B")),
                maxiter=int(getattr(args, "refine_maxiter", 100)),
            )
            trial_rows.append({
                "model": version,
                "lhs_candidate": f"polished_{row['lhs_candidate']}",
                "lhs_kind": "polished",
                "weighted_RMSE": polished_score,
                "success": math.isfinite(polished_score),
            })
            if math.isfinite(polished_score) and polished_score < best["score"]:
                result = evaluate(polished_params)
                fm = result["fm"]
                best = {
                    "score": polished_score,
                    "params": polished_params,
                    "coef": result["coef"],
                    "col_norm": result["col_norm"],
                    "selected": selected,
                    "theta_max": theta_max,
                    "z_max": z_max,
                    "metrics": fm,
                    "trial": {
                        "model": version,
                        "lhs_candidate": f"polished_{row['lhs_candidate']}",
                        "lhs_kind": "polished",
                        "weighted_RMSE": polished_score,
                        "R2_theta": fm["R2_theta"],
                        "R2_z": fm["R2_z"],
                        "R2_overall": fm["R2_overall"],
                        "success": result["success"],
                    },
                }

    best["trials"] = pd.DataFrame(trial_rows)
    return best


def fit_state_to_dict(fit: dict) -> dict:
    """Serialize a fit_reduced_sedf_nnls() winner to the JSON shape consumed
    by plot_reduced_vs_benchmarks.py."""
    return {
        "coef": fit["coef"].tolist(),
        "params": fit["params"].to_dict(),
        "theta_max": fit["theta_max"],
        "z_max": fit["z_max"],
        "selected_terms": fit["selected"].to_dict(orient="records"),
    }


def fit_from_state_dict(sedf, state: dict) -> dict:
    """Reconstruct the pieces needed to evaluate a frozen fit (params, coef,
    selected terms, theta_max/z_max) from a saved fit-state JSON dict."""
    return {
        "params": sedf.AnimalParams.from_dict(state["params"]),
        "coef": np.asarray(state["coef"], dtype=np.float64),
        "selected": pd.DataFrame(state["selected_terms"]),
        "theta_max": float(state["theta_max"]),
        "z_max": float(state["z_max"]),
    }


def evaluate_fit_metrics(sedf, df: pd.DataFrame, fit: dict, circ_weight: float) -> dict:
    """Recompute PD/FL fit metrics for a frozen (params, coef) fit against
    the sample's own experimental data."""
    blocks = data_blocks(df)
    A_pd, A_fl = build_design_for_blocks(sedf, fit["selected"], fit["params"], blocks, fit["theta_max"], fit["z_max"])
    yhat_pd = A_pd @ fit["coef"]
    yhat_fl = A_fl @ fit["coef"]
    sw_pd = np.full(len(blocks["pd"]["stress"]), circ_weight, dtype=np.float64)
    sw_fl = np.ones(len(blocks["fl"]["stress"]), dtype=np.float64)
    return sedf.fit_metrics(
        blocks["pd"]["stress"], yhat_pd,
        blocks["fl"]["stress"], yhat_fl,
        sw_pd, sw_fl,
        n_params=len(fit["selected"]),
    )


def predict_fit_on_smooth(sedf, df: pd.DataFrame, fit: dict, column: str = "sigma_reduced_kPa") -> pd.DataFrame:
    """Evaluate a frozen fit on the sample's saved smooth (model_smooth) grid
    and return a copy of df with the prediction column filled in."""
    out = df.copy()
    out[column] = np.nan
    for branch in ("PD", "FL"):
        rows = (out["row_type"] == "model_smooth") & (out["branch"].str.upper() == branch)
        if not rows.any():
            continue
        smooth_block = {
            "lt": out.loc[rows, "lambda_theta"].to_numpy(dtype=np.float64),
            "lz": out.loc[rows, "lambda_z"].to_numpy(dtype=np.float64),
            "stress": np.zeros(int(rows.sum()), dtype=np.float64),
            "curve_id": out.loc[rows, "curve_id"].astype(str).to_numpy(),
        }
        empty_block = {
            "lt": np.array([], dtype=np.float64),
            "lz": np.array([], dtype=np.float64),
            "stress": np.array([], dtype=np.float64),
            "curve_id": np.array([], dtype=str),
        }
        blocks = {"pd": smooth_block, "fl": empty_block} if branch == "PD" else {"pd": empty_block, "fl": smooth_block}
        A_pd, A_fl = build_design_for_blocks(sedf, fit["selected"], fit["params"], blocks, fit["theta_max"], fit["z_max"])
        pred = A_pd @ fit["coef"] if branch == "PD" else A_fl @ fit["coef"]
        out.loc[rows, column] = pred
    return out


def apply_axis_style(ax) -> None:
    from matplotlib.ticker import MaxNLocator

    ax.xaxis.set_major_locator(MaxNLocator(3))
    ax.yaxis.set_major_locator(MaxNLocator(3))
    ax.tick_params(axis="both", width=1.2, length=5)
    for spine in ax.spines.values():
        spine.set_linewidth(1.2)
    ax.grid(False)


def add_lhs_search_args(parser) -> None:
    """CLI flags shared by fit_reduced_model.py for the LHS + polish search."""
    parser.add_argument("--sedf-script", type=Path, default=DEFAULT_SEDF_SCRIPT, help="Path to the pure SEDF NNLS helper script.")
    parser.add_argument("--lhs-samples", type=int, default=64, help="LHS candidates, including baseline.")
    parser.add_argument("--lhs-seed", type=int, default=12345)
    parser.add_argument("--lhs-recruitment-frac", type=float, default=0.20)
    parser.add_argument("--lhs-shape-frac", type=float, default=0.50)
    parser.add_argument("--lhs-tau-frac", type=float, default=0.50)
    parser.add_argument("--lhs-angle-deg", type=float, default=15.0)
    parser.add_argument("--lhs-kappa-delta", type=float, default=0.05)
    parser.add_argument("--fiber-frac-multiplier", type=float, default=1.0)
    parser.add_argument("--sweep-exp-coeff", action="store_true", default=True)
    parser.add_argument("--no-sweep-exp-coeff", dest="sweep_exp_coeff", action="store_false")
    parser.add_argument("--exp-coeff-lo", type=float, default=0.3)
    parser.add_argument("--exp-coeff-hi", type=float, default=5.0)
    parser.add_argument("--circ-weight", type=float, default=1.0, help="Fallback PD weight if metrics.txt has none.")
    parser.add_argument("--refine-top-k", type=int, default=5, help="Run scipy local polish on the top-K LHS candidates (0 disables).")
    parser.add_argument("--refine-method", type=str, default="L-BFGS-B", choices=["L-BFGS-B", "Nelder-Mead", "Powell", "TNC"])
    parser.add_argument("--refine-maxiter", type=int, default=100, help="Max iterations per scipy polish call.")
