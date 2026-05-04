"""Build the monthly panel for the GS-Kalman project from local files only.

Uses the local Shiller cache for price/dividend data and the local CRSP NYSE
turnover parquet for the noise-activity proxy. Legacy macro columns from the
previous processed panel are reused where available so the report pipeline can
still populate the validation tables and recession shading without network
access.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
SHILLER_CACHE = RAW / "ie_data.xls"
TURNOVER_CACHE = RAW / "crsp_nyse_turnover_1950-01_to_2024-12.parquet"
LEGACY_PANEL = PROCESSED / "monthly_panel_1985-01_to_2023-06.parquet"

START = "1955-01-01"
END = "2023-06-30"


def _panel_path() -> Path:
    s = pd.Timestamp(START).strftime("%Y-%m")
    e = pd.Timestamp(END).strftime("%Y-%m")
    return PROCESSED / f"monthly_panel_{s}_to_{e}.parquet"


PANEL_PATH = _panel_path()

PRE_1985_RECESSIONS = [
    ("1957-08-31", "1958-04-30"),
    ("1960-04-30", "1961-02-28"),
    ("1969-12-31", "1970-11-30"),
    ("1973-11-30", "1975-03-31"),
    ("1980-01-31", "1980-07-31"),
    ("1981-07-31", "1982-11-30"),
]


def load_shiller() -> pd.DataFrame:
    """Returns monthly DataFrame with columns: price, dividend, cpi, real_div, p, dp, f."""
    if not SHILLER_CACHE.exists():
        raise FileNotFoundError(f"Missing local Shiller cache: {SHILLER_CACHE}")
    path = SHILLER_CACHE
    raw = pd.read_excel(path, sheet_name="Data", skiprows=7, engine="xlrd")
    # Shiller's "Date" column is a float like 1950.01 meaning Jan 1950.
    df = raw.rename(columns=str.strip)
    df = df[df["Date"].notna()].copy()

    def to_month_end(x: float) -> pd.Timestamp:
        year = int(x)
        # 1950.01 -> Jan; 1950.10 -> Oct; 1950.1 also -> Oct (Shiller uses .1 = Oct).
        frac = round((x - year) * 100)
        month = max(1, min(12, int(frac)))
        return pd.Timestamp(year=year, month=month, day=1) + pd.offsets.MonthEnd(0)

    df["date"] = df["Date"].astype(float).apply(to_month_end)
    df = df.set_index("date").sort_index()
    df = df.rename(columns={"P": "price", "D": "dividend", "CPI": "cpi"})
    for col in ("price", "dividend", "cpi"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["price", "dividend", "cpi"])
    cpi_base = df["cpi"].iloc[-1]
    df["real_div"] = df["dividend"] * cpi_base / df["cpi"]
    df["p"] = np.log(df["price"] / df["dividend"])
    df["dp"] = -df["p"]
    df["f"] = np.log(df["real_div"]).diff(12)
    out = df[["price", "dividend", "cpi", "real_div", "p", "dp", "f"]]
    return out.loc[START:END]


def load_turnover() -> pd.DataFrame:
    if not TURNOVER_CACHE.exists():
        raise FileNotFoundError(f"Missing local turnover parquet: {TURNOVER_CACHE}")
    df = pd.read_parquet(TURNOVER_CACHE).sort_index()
    df.index = pd.to_datetime(df.index) + pd.offsets.MonthEnd(0)
    keep = [
        "volume", "shares", "n_stocks", "turnover", "log_turnover",
        "trend", "turnover_trend", "q_t", "q",
    ]
    out = df[keep].copy()
    return out.loc[START:END]


def load_legacy_macro() -> pd.DataFrame:
    if not LEGACY_PANEL.exists():
        raise FileNotFoundError(f"Missing legacy processed panel: {LEGACY_PANEL}")
    legacy = pd.read_parquet(LEGACY_PANEL).sort_index()
    keep = [c for c in ("Rf", "USREC", "VIX") if c in legacy.columns]
    return legacy[keep]


def _build_local_usrec(index: pd.DatetimeIndex) -> pd.Series:
    usrec = pd.Series(0.0, index=index, name="USREC")
    for start, end in PRE_1985_RECESSIONS:
        mask = (usrec.index >= pd.Timestamp(start)) & (usrec.index <= pd.Timestamp(end))
        usrec.loc[mask] = 1.0
    return usrec


def build_panel(rebuild: bool = False) -> pd.DataFrame:
    if PANEL_PATH.exists() and not rebuild:
        return pd.read_parquet(PANEL_PATH)
    PROCESSED.mkdir(parents=True, exist_ok=True)

    shiller = load_shiller()
    turnover = load_turnover()
    legacy_macro = load_legacy_macro()

    panel = shiller.join(turnover, how="inner")
    panel = panel.join(legacy_macro, how="left")

    rf_fallback = float(legacy_macro["Rf"].dropna().mean())
    panel["Rf"] = panel["Rf"].fillna(rf_fallback)

    local_usrec = _build_local_usrec(panel.index)
    if "USREC" in legacy_macro.columns:
        panel["USREC"] = panel["USREC"].combine_first(local_usrec)
    else:
        panel["USREC"] = local_usrec

    if "VIX" not in panel.columns:
        panel["VIX"] = np.nan

    panel = panel.loc[START:END]
    panel["q"] = panel["q"] - panel["q"].mean(skipna=True)
    panel = panel.dropna(subset=["price", "dividend", "p", "dp", "Rf", "volume", "q"])
    panel.index.name = "date"
    panel = panel[[
        "price", "dividend", "p", "dp", "f", "Rf", "USREC", "VIX",
        "volume", "shares", "n_stocks", "turnover", "log_turnover",
        "trend", "turnover_trend", "q_t", "q",
    ]]
    panel.to_parquet(PANEL_PATH)
    panel.to_csv(PROCESSED / "panel_monthly.csv")
    return panel


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()
    df = build_panel(rebuild=args.rebuild)
    print(f"Panel: {df.shape[0]} rows from {df.index.min().date()} to {df.index.max().date()}")
    print(df.tail())
    print("\nMissingness:")
    print(df.isna().mean().round(3))
