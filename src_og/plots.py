"""All six figures called out in main.tex section 7.

Each function takes the panel and the relevant filter outputs and writes a
PDF to output/figures/ (paths matching the \\placeholdergraphic{} calls).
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


def fig2_vhat(panel: pd.DataFrame, v_smooth_p_units: np.ndarray,
              path: Path = FIGDIR / "fig2_vhat.pdf"):
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.plot(panel.index, panel["p"], color="lightgray", lw=0.8, label="observed $p_t$")
    ax.plot(panel.index, v_smooth_p_units, color="C0", lw=1.1,
            label=r"$\alpha_{v,t}\hat v_{t|T}$ (1-state GS, smoothed)")
    _shade_recessions(ax, panel.index, panel["USREC"].fillna(0).values.astype(bool))
    ax.legend(loc="best", fontsize=8)
    _setup(ax, "Smoothed latent fundamental (in $p_t$ units) vs. observed log P/D", "log P/D")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig3_Rt(panel: pd.DataFrame, R_van: float, R_gs1: np.ndarray, R_gs2: np.ndarray,
            path: Path = FIGDIR / "fig3_Rt.pdf"):
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.axhline(R_van, color="black", ls="--", lw=1.0, label=f"vanilla $R={R_van:.3f}$")
    ax.plot(panel.index, R_gs1, color="C0", lw=1.0, label="1-state GS $R_t^{GS}$")
    ax.plot(panel.index, R_gs2, color="C3", lw=1.0, label="2-state GS $R_t^{GS}(n_t)$")
    ax.set_yscale("log")
    _shade_recessions(ax, panel.index, panel["USREC"].fillna(0).values.astype(bool))
    ax.legend(loc="best", fontsize=8)
    _setup(ax, "Implied measurement-noise variance across models", r"$R_t$ (log scale)")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig4_Kt(panel: pd.DataFrame, K_van: np.ndarray, K_gs1: np.ndarray, K_gs2: np.ndarray,
            path: Path = FIGDIR / "fig4_Kt.pdf"):
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.plot(panel.index, K_van, color="black", lw=0.9, label="vanilla")
    ax.plot(panel.index, K_gs1, color="C0", lw=0.9, label="1-state GS")
    ax.plot(panel.index, K_gs2, color="C3", lw=0.9, label="2-state GS")
    _shade_recessions(ax, panel.index, panel["USREC"].fillna(0).values.astype(bool))
    ax.legend(loc="best", fontsize=8)
    _setup(ax, "Kalman gain $K_t$ across specifications", r"$K_t$")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig5_fit(panel: pd.DataFrame,
             p_van: np.ndarray, p_gs1: np.ndarray, p_gs2: np.ndarray,
             path: Path = FIGDIR / "fig5_fit.pdf"):
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.plot(panel.index, panel["p"], color="lightgray", lw=0.8, label="observed $p_t$")
    ax.plot(panel.index, p_van, color="black", lw=0.9, ls=":", label="vanilla fit")
    ax.plot(panel.index, p_gs1, color="C0", lw=0.9, label="1-state GS fit")
    ax.plot(panel.index, p_gs2, color="C3", lw=0.9, label="2-state GS fit")
    _shade_recessions(ax, panel.index, panel["USREC"].fillna(0).values.astype(bool))
    ax.legend(loc="best", fontsize=8)
    _setup(ax, "Model-implied vs. observed log P/D", "log P/D")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig6_noiseshare(panel: pd.DataFrame, n_filt: np.ndarray,
                    path: Path = FIGDIR / "fig6_noiseshare.pdf"):
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.plot(panel.index, n_filt, color="C3", lw=1.0, label=r"filtered $\hat n_{t|t}$")
    ax.axhline(0, color="black", lw=0.5, alpha=0.5)
    _shade_recessions(ax, panel.index, panel["USREC"].fillna(0).values.astype(bool))
    ax.legend(loc="best", fontsize=8)
    _setup(ax, "Filtered latent noise-trading intensity (2-state GS)", r"$\hat n_{t|t}$")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
