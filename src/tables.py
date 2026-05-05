"""LaTeX tables for the writeup."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TBLDIR = ROOT / "output" / "tables"
TBLDIR.mkdir(parents=True, exist_ok=True)


def write_modelcomp(rows: list[dict],
                    path: Path = TBLDIR / "tab_modelcomp.tex") -> None:
    """rows: list of dicts with keys {spec, n_params, loglik, aic, bic}."""
    df = pd.DataFrame(rows)
    df = df.rename(columns={"spec": "Specification", "n_params": "\\# params",
                            "loglik": "$\\log L$", "aic": "AIC", "bic": "BIC"})
    tex = df.to_latex(index=False, escape=False, float_format="%.2f",
                      column_format="l" + "c" * (len(df.columns) - 1))
    path.write_text(tex)


def write_recession_validation(panel: pd.DataFrame,
                               R_reg: np.ndarray, K_reg: np.ndarray,
                               R_pro: np.ndarray, K_pro: np.ndarray,
                               path: Path = TBLDIR / "tab_recession_validation.tex") -> None:
    """Compare R_t and K_t in NBER recessions vs expansions for both GS specs.

    Expected pattern: R_recession > R_expansion, K_recession < K_expansion.
    """
    rec = panel["USREC"].fillna(0).values.astype(bool)
    rows = []
    for stat_name, series in [
        ("Regime GS: average $R_t^{GS}$", R_reg),
        ("Regime GS: average $K_t$",       K_reg),
        ("Proxy GS: average $R_t^{GS}$",  R_pro),
        ("Proxy GS: average $K_t$",        K_pro),
    ]:
        rows.append({
            "Statistic": stat_name,
            "Recessions": float(np.nanmean(series[rec])),
            "Expansions": float(np.nanmean(series[~rec])),
        })
    df = pd.DataFrame(rows)
    tex = df.to_latex(index=False, escape=False, float_format="%.4f",
                      column_format="lcc")
    path.write_text(tex)
