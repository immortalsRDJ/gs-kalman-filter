"""End-to-end driver for the empirical pipeline.

Run:  python -m src.run_all
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data_loader import build_panel
from .estimation import (
    DeepParams, calibrate_sigma_eps2_from_vanilla, calibrate_sigma_z2_to_match_var,
    fit_one_state_gs, fit_two_state_gs, fit_vanilla, latent_state_unconditional_variance,
)
from .kalman import kf_gs_one_state, kf_gs_two_state, kf_vanilla, rts_smoother
from .plots import (
    fig1_price, fig2_vhat, fig3_Rt, fig4_Kt, fig5_fit, fig6_noiseshare,
)
from .tables import write_modelcomp, write_recession_validation

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"


def main(rebuild: bool = False) -> None:
    panel = build_panel(rebuild=rebuild)
    panel = panel.dropna(subset=["p", "q"]).copy()
    print(f"Panel: {panel.shape[0]} rows from {panel.index.min().date()} to {panel.index.max().date()}")

    p_demean = (panel["p"] - panel["p"].mean()).values
    q = panel["q"].values

    var_p = float(np.var(p_demean, ddof=1))
    fit_v = fit_vanilla(p_demean)
    sigma_v2_van = latent_state_unconditional_variance(
        fit_v.theta["rho_v"], fit_v.theta["sigma_xi2"]
    )
    sigma_eps2 = calibrate_sigma_eps2_from_vanilla(
        fit_v.theta["rho_v"], fit_v.theta["sigma_xi2"]
    )
    print(
        f"Vanilla state variance = {sigma_v2_van:.4f}; "
        f"set sigma_eps^2 = sigma_eta^2 = {sigma_eps2:.4f}; var(p) = {var_p:.4f}"
    )

    deep = DeepParams(
        lam=0.5,
        sigma_eps2=sigma_eps2,
        sigma_eta2=sigma_eps2,
        Rf=float(panel["Rf"].dropna().mean()),
        gamma=2.0,
        sigma_v2_floor=var_p,  # GS always uses sigma_v^2 >= var(p)
    )

    deep.sigma_z2 = calibrate_sigma_z2_to_match_var(
        p_demean,
        deep,
        rho_v=fit_v.theta["rho_v"],
        sigma_xi2=fit_v.theta["sigma_xi2"],
        target_R=fit_v.theta["R"],
    )
    deep.sigma_z0_2 = deep.sigma_z2
    print(
        f"Calibrated sigma_z^2 = sigma_z0^2 = {deep.sigma_z2:.4f} "
        f"to match vanilla R = {fit_v.theta['R']:.4f}; Rf = {deep.Rf:.6f}"
    )

    fit_g1 = fit_one_state_gs(p_demean, deep)
    fit_g2 = fit_two_state_gs(p_demean, q, deep)
    print(f"Vanilla:  loglik={fit_v.loglik:.2f}  AIC={fit_v.aic:.2f}  theta={fit_v.theta}")
    print(f"GS 1-st:  loglik={fit_g1.loglik:.2f}  AIC={fit_g1.aic:.2f}  theta={fit_g1.theta}")
    print(f"GS 2-st:  loglik={fit_g2.loglik:.2f}  AIC={fit_g2.aic:.2f}  theta={fit_g2.theta}")

    out_v = kf_vanilla(p_demean, fit_v.theta["rho_v"], fit_v.theta["sigma_xi2"], fit_v.theta["R"])
    out_g1 = kf_gs_one_state(p_demean, fit_g1.theta["rho_v"], fit_g1.theta["sigma_xi2"], deep)
    out_g2 = kf_gs_two_state(p_demean, q, fit_g2.theta, deep)

    v_smooth_g1, _ = rts_smoother(out_g1, fit_g1.theta["rho_v"])

    p_bar = float(panel["p"].mean())
    p_van = out_v.v_filt + p_bar
    p_g1 = out_g1.alpha_v_t * out_g1.v_filt + p_bar
    p_g2 = out_g2.alpha_v_t * out_g2.v_filt + p_bar
    v_smooth_g1_p = out_g1.alpha_v_t * v_smooth_g1 + p_bar

    fig1_price(panel)
    fig2_vhat(panel, v_smooth_g1_p)
    fig3_Rt(panel, fit_v.theta["R"], out_g1.R_t, out_g2.R_t)
    fig4_Kt(panel, out_v.K, out_g1.K, out_g2.K)
    fig5_fit(panel, p_van, p_g1, p_g2)
    fig6_noiseshare(panel, out_g2.n_filt)

    rows = [
        {"spec": "Vanilla Kalman (constant $R$, estimated)",
         "n_params": fit_v.n_params, "loglik": fit_v.loglik, "aic": fit_v.aic, "bic": fit_v.bic},
        {"spec": "One-state GS-Kalman (constant $\\sigma_z^2$)",
         "n_params": fit_g1.n_params, "loglik": fit_g1.loglik, "aic": fit_g1.aic, "bic": fit_g1.bic},
        {"spec": "Two-state GS-Kalman ($n_t$ drives $\\sigma_{z,t}^2$)",
         "n_params": fit_g2.n_params, "loglik": fit_g2.loglik, "aic": fit_g2.aic, "bic": fit_g2.bic},
    ]
    write_modelcomp(rows)
    write_recession_validation(panel, out_g2.n_filt, out_g2.R_t, out_g2.K)

    estimates = {
        "vanilla": fit_v.theta | {"loglik": fit_v.loglik, "aic": fit_v.aic, "bic": fit_v.bic},
        "gs_one_state": fit_g1.theta | {"loglik": fit_g1.loglik, "aic": fit_g1.aic, "bic": fit_g1.bic},
        "gs_two_state": fit_g2.theta | {"loglik": fit_g2.loglik, "aic": fit_g2.aic, "bic": fit_g2.bic},
        "deep_params": deep.__dict__,
    }
    (OUT / "estimates.json").write_text(json.dumps(estimates, indent=2, default=float))
    print(f"Wrote {OUT / 'estimates.json'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true",
                    help="Force re-download of data sources.")
    args = ap.parse_args()
    main(rebuild=args.rebuild)
