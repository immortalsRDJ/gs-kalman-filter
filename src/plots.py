"""Six figures called out in the project plan section 7.

Each function takes the panel and the relevant filter outputs and writes a
PDF to output/figures/.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIGDIR = ROOT / "output" / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)


def _shade_recessions(ax, dates: pd.DatetimeIndex, usrec: np.ndarray):
    in_rec = False
    start = None
    for t, flag in zip(dates, usrec):
        if flag and not in_rec:
            start = t; in_rec = True
        elif not flag and in_rec:
            ax.axvspan(start, t, color="gray", alpha=0.2, lw=0)
            in_rec = False
    if in_rec:
        ax.axvspan(start, dates[-1], color="gray", alpha=0.2, lw=0)


def _setup(ax, title: str, ylabel: str):
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)


def fig1_price(panel: pd.DataFrame, path: Path = FIGDIR / "fig1_price.pdf"):
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.plot(panel.index, panel["p"], color="black", lw=0.9)
    _shade_recessions(ax, panel.index, panel["USREC"].fillna(0).values.astype(bool))
    title = (f"Log S&P 500 price-dividend ratio "
             f"({panel.index.min().year}-{panel.index.max().year})")
    _setup(ax, title, "log P/D")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig2_vhat(panel: pd.DataFrame, v_smooth_van_p: np.ndarray, R_van: float,
              path: Path = FIGDIR / "fig2_vhat.pdf"):
    """Vanilla diagnostic: smoothed v_t basically tracks p_t one-for-one."""
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.plot(panel.index, panel["p"], color="lightgray", lw=0.8, label="observed $p_t$")
    ax.plot(panel.index, v_smooth_van_p, color="black", lw=1.0, ls="--",
            label=fr"vanilla $\hat v_{{t|T}}$ ($\hat R={R_van:.3g}$)")
    _shade_recessions(ax, panel.index, panel["USREC"].fillna(0).values.astype(bool))
    ax.legend(loc="best", fontsize=8)
    _setup(ax, "Vanilla diagnostic: smoothed $\\hat v_{t|T}$ vs. observed log P/D", "log P/D")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig3_Rt(panel: pd.DataFrame, R_van: float, R_reg: np.ndarray, R_pro: np.ndarray,
            path: Path = FIGDIR / "fig3_Rt.pdf"):
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.axhline(R_van, color="black", ls="--", lw=1.0, label=f"vanilla $R={R_van:.3g}$")
    ax.plot(panel.index, R_reg, color="C0", lw=1.0, label="regime GS $R_t^{GS}$")
    ax.plot(panel.index, R_pro, color="C3", lw=1.0, label="proxy GS $R_t^{GS}$")
    ax.set_yscale("log")
    _shade_recessions(ax, panel.index, panel["USREC"].fillna(0).values.astype(bool))
    ax.legend(loc="best", fontsize=8)
    _setup(ax, "Implied measurement-noise variance across models", r"$R_t$ (log scale)")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig4_Kt(panel: pd.DataFrame, K_van: np.ndarray, K_reg: np.ndarray, K_pro: np.ndarray,
            path: Path = FIGDIR / "fig4_Kt.pdf"):
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.plot(panel.index, K_van, color="black", lw=0.9, label="vanilla")
    ax.plot(panel.index, K_reg, color="C0", lw=0.9, label="regime GS")
    ax.plot(panel.index, K_pro, color="C3", lw=0.9, label="proxy GS")
    _shade_recessions(ax, panel.index, panel["USREC"].fillna(0).values.astype(bool))
    ax.legend(loc="best", fontsize=8)
    _setup(ax, "Kalman gain $K_t$ across specifications", r"$K_t$")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig5_fit(panel: pd.DataFrame,
             p_van: np.ndarray, p_reg: np.ndarray, p_pro: np.ndarray,
             path: Path = FIGDIR / "fig5_fit.pdf"):
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.plot(panel.index, panel["p"], color="lightgray", lw=0.8, label="observed $p_t$")
    ax.plot(panel.index, p_van, color="black", lw=0.9, ls=":", label="vanilla fit")
    ax.plot(panel.index, p_reg, color="C0", lw=0.9, label="regime GS fit")
    ax.plot(panel.index, p_pro, color="C3", lw=0.9, label="proxy GS fit")
    _shade_recessions(ax, panel.index, panel["USREC"].fillna(0).values.astype(bool))
    ax.legend(loc="best", fontsize=8)
    _setup(ax, "Model-implied vs. observed log P/D", "log P/D")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig7_lambda_sensitivity(panel: pd.DataFrame, results: list,
                            path: Path = FIGDIR / "fig7_lambda_sensitivity.pdf"):
    """Two-panel sensitivity plot: R_t^GS and K_t across lambda values.

    `results` is a list of dicts with keys: lam, R_t, K_t.
    """
    fig, (ax_R, ax_K) = plt.subplots(2, 1, figsize=(8, 5.6), sharex=True)
    palette = ["C0", "C2", "C3"]
    for color, r in zip(palette, results):
        lab = fr"$\lambda={r['lam']:.2f}$"
        ax_R.plot(panel.index, r["R_t"], color=color, lw=0.9, label=lab)
        ax_K.plot(panel.index, r["K_t"], color=color, lw=0.9, label=lab)
    for ax in (ax_R, ax_K):
        _shade_recessions(ax, panel.index, panel["USREC"].fillna(0).values.astype(bool))
        ax.legend(loc="best", fontsize=8)
        ax.grid(alpha=0.3)
    ax_R.set_yscale("log")
    ax_R.set_ylabel(r"$R_t^{GS}$ (log scale)")
    ax_K.set_ylabel(r"$K_t$")
    ax_R.set_title(r"Proxy GS-Kalman: $R_t^{GS}$ across $\lambda \in \{0.3,0.5,0.7\}$")
    ax_K.set_title(r"Proxy GS-Kalman: $K_t$ across $\lambda$")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)




def fig6_proxy_intensity(panel: pd.DataFrame, c_hat: float,
                         path: Path = FIGDIR / "fig6_proxy_intensity.pdf"):
    """Proxy model's implied log noise-trader intensity, c_hat * q_t.

    This is the structural analog of a filtered noise-intensity state but
    pinned down by observed turnover.
    """
    intensity = c_hat * panel["q"].values
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.plot(panel.index, intensity, color="C3", lw=1.0,
            label=fr"$\hat c \cdot q_t$ ($\hat c={c_hat:.3f}$)")
    ax.axhline(0.0, color="black", lw=0.5, alpha=0.5)
    _shade_recessions(ax, panel.index, panel["USREC"].fillna(0).values.astype(bool))
    ax.legend(loc="best", fontsize=8)
    _setup(ax,
           "Proxy GS-Kalman: implied log noise-trader intensity $\\hat c \\cdot q_t$",
           r"$\hat c \cdot q_t$")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
