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
    DeepParams, calibrate_sigma_eps2_from_vanilla,
    fit_proxy_gs, fit_regime_gs, fit_vanilla,
    latent_state_unconditional_variance,
)
from .kalman import kf_gs_proxy, kf_gs_regime, kf_vanilla, rts_smoother
from .plots import (
    fig1_price, fig2_vhat, fig3_Rt, fig4_Kt, fig5_fit, fig6_proxy_intensity,
    fig7_lambda_sensitivity,
)
from .tables import write_modelcomp, write_recession_validation

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"


def main(rebuild: bool = False) -> None:
    panel = build_panel(rebuild=rebuild)
    panel = panel.dropna(subset=["p", "q", "USREC"]).copy()
    print(f"Panel: {panel.shape[0]} rows from {panel.index.min().date()} to {panel.index.max().date()}")

    p_demean = (panel["p"] - panel["p"].mean()).values
    q = panel["q"].values
    D = panel["USREC"].fillna(0).astype(int).values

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
    print(f"Rf = {deep.Rf:.6f} (no sigma_z calibration to vanilla R)")

    fit_r = fit_regime_gs(p_demean, D, deep)
    fit_p = fit_proxy_gs(p_demean, q, deep)
    print(f"Vanilla:    loglik={fit_v.loglik:.2f}  AIC={fit_v.aic:.2f}  theta={fit_v.theta}")
    print(f"Regime GS:  loglik={fit_r.loglik:.2f}  AIC={fit_r.aic:.2f}  theta={fit_r.theta}")
    print(f"Proxy  GS:  loglik={fit_p.loglik:.2f}  AIC={fit_p.aic:.2f}  theta={fit_p.theta}")

    out_v = kf_vanilla(p_demean, fit_v.theta["rho_v"], fit_v.theta["sigma_xi2"], fit_v.theta["R"])
    out_r = kf_gs_regime(p_demean, D, fit_r.theta, deep)
    out_p = kf_gs_proxy(p_demean, q, fit_p.theta, deep)

    v_smooth_v, _ = rts_smoother(out_v, fit_v.theta["rho_v"])

    p_bar = float(panel["p"].mean())
    p_van = out_v.v_filt + p_bar
    p_reg = out_r.alpha_v_t * out_r.v_filt + p_bar
    p_pro = out_p.alpha_v_t * out_p.v_filt + p_bar
    v_smooth_v_p = v_smooth_v + p_bar

    fig1_price(panel)
    fig2_vhat(panel, v_smooth_v_p, fit_v.theta["R"])
    fig3_Rt(panel, fit_v.theta["R"], out_r.R_t, out_p.R_t)
    fig4_Kt(panel, out_v.K, out_r.K, out_p.K)
    fig5_fit(panel, p_van, p_reg, p_pro)
    fig6_proxy_intensity(panel, fit_p.theta["c"])

    print("\nLambda sensitivity (proxy GS-Kalman):")
    lam_grid = [0.3, 0.5, 0.7]
    sens_results = []
    sens_summary = []
    for lam in lam_grid:
        deep_lam = DeepParams(
            lam=lam, sigma_eps2=sigma_eps2, sigma_eta2=sigma_eps2,
            Rf=deep.Rf, gamma=2.0, sigma_v2_floor=var_p,
        )
        fit_pl = fit_proxy_gs(p_demean, q, deep_lam)
        out_pl = kf_gs_proxy(p_demean, q, fit_pl.theta, deep_lam)
        sens_results.append({"lam": lam, "R_t": out_pl.R_t, "K_t": out_pl.K})
        sens_summary.append({
            "lam": lam,
            "rho_v": fit_pl.theta["rho_v"],
            "sigma_xi2": fit_pl.theta["sigma_xi2"],
            "sigma_z0_2": fit_pl.theta["sigma_z0_2"],
            "c": fit_pl.theta["c"],
            "loglik": fit_pl.loglik,
            "mean_R": float(np.mean(out_pl.R_t)),
            "mean_K": float(np.mean(out_pl.K)),
        })
        print(f"  lam={lam:.2f}: rho={fit_pl.theta['rho_v']:.3f}  "
              f"sigma_z0_2={fit_pl.theta['sigma_z0_2']:.2f}  "
              f"c={fit_pl.theta['c']:+.3f}  "
              f"mean(R)={np.mean(out_pl.R_t):.4f}  mean(K)={np.mean(out_pl.K):.4f}  "
              f"loglik={fit_pl.loglik:.2f}")
    fig7_lambda_sensitivity(panel, sens_results)

    rows = [
        {"spec": "Vanilla Kalman (constant $R$, diagnostic)",
         "n_params": fit_v.n_params, "loglik": fit_v.loglik, "aic": fit_v.aic, "bic": fit_v.bic},
        {"spec": "Regime GS-Kalman ($\\sigma_{z,t}^2$ via NBER $D_t$)",
         "n_params": fit_r.n_params, "loglik": fit_r.loglik, "aic": fit_r.aic, "bic": fit_r.bic},
        {"spec": "Proxy GS-Kalman ($\\sigma_{z,t}^2=\\sigma_{z0}^2 e^{c q_t}$)",
         "n_params": fit_p.n_params, "loglik": fit_p.loglik, "aic": fit_p.aic, "bic": fit_p.bic},
    ]
    write_modelcomp(rows)
    write_recession_validation(panel, out_r.R_t, out_r.K, out_p.R_t, out_p.K)

    estimates = {
        "vanilla": fit_v.theta | {"loglik": fit_v.loglik, "aic": fit_v.aic, "bic": fit_v.bic},
        "regime_gs": fit_r.theta | {"loglik": fit_r.loglik, "aic": fit_r.aic, "bic": fit_r.bic},
        "proxy_gs":  fit_p.theta | {"loglik": fit_p.loglik, "aic": fit_p.aic, "bic": fit_p.bic},
        "deep_params": deep.__dict__,
        "lambda_sensitivity": sens_summary,
    }
    (OUT / "estimates.json").write_text(json.dumps(estimates, indent=2, default=float))
    print(f"Wrote {OUT / 'estimates.json'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true",
                    help="Force re-download of data sources.")
    args = ap.parse_args()
    main(rebuild=args.rebuild)
