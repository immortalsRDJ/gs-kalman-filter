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


def write_recession_validation(panel: pd.DataFrame, n_filt: np.ndarray,
                               R_gs2: np.ndarray, K_gs2: np.ndarray,
                               path: Path = TBLDIR / "tab_recession_validation.tex") -> None:
    rec = panel["USREC"].fillna(0).values.astype(bool)
    rows = []
    for stat_name, series in [("Average filtered $n_t$", n_filt),
                              ("Average GS-implied $R_t$", R_gs2),
                              ("Average Kalman gain $K_t$", K_gs2)]:
        rows.append({
            "Statistic": stat_name,
            "Recessions": float(np.nanmean(series[rec])),
            "Expansions": float(np.nanmean(series[~rec])),
        })
    df = pd.DataFrame(rows)
    tex = df.to_latex(index=False, escape=False, float_format="%.4f",
                      column_format="lcc")
    path.write_text(tex)
