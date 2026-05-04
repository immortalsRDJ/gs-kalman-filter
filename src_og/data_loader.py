"""Build the monthly panel for the GS-Kalman project.

Pulls Shiller's ie_data.xls, FRED series (TB3MS, USREC, VIXCLS), and
S&P 500 monthly volume from Yahoo Finance, aligns everything to month-end
over 1950:01-2024:12, and writes data/processed/monthly_panel.parquet.
"""
from __future__ import annotations

import io
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
SHILLER_URL = "http://www.econ.yale.edu/~shiller/data/ie_data.xls"
SHILLER_CACHE = RAW / "ie_data.xls"

START = "1985-01-01"
END = "2023-06-30"


def _panel_path() -> Path:
    s = pd.Timestamp(START).strftime("%Y-%m")
    e = pd.Timestamp(END).strftime("%Y-%m")
    return PROCESSED / f"monthly_panel_{s}_to_{e}.parquet"


PANEL_PATH = _panel_path()


def _fetch_shiller(force: bool = False, stale_days: int = 30) -> Path:
    RAW.mkdir(parents=True, exist_ok=True)
    if SHILLER_CACHE.exists() and not force:
        age_days = (time.time() - SHILLER_CACHE.stat().st_mtime) / 86400
        if age_days < stale_days:
            return SHILLER_CACHE
    r = requests.get(SHILLER_URL, timeout=60)
    r.raise_for_status()
    SHILLER_CACHE.write_bytes(r.content)
    return SHILLER_CACHE


def load_shiller() -> pd.DataFrame:
    """Returns monthly DataFrame with columns: price, dividend, cpi, real_div, p, dp, f."""
    path = _fetch_shiller()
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


def load_fred() -> pd.DataFrame:
    from pandas_datareader import data as pdr

    series = ["TB3MS", "USREC", "VIXCLS"]
    frames = []
    for s in series:
        df = pdr.DataReader(s, "fred", START, END)
        frames.append(df)
    out = pd.concat(frames, axis=1)
    out.index = out.index + pd.offsets.MonthEnd(0)
    out = out.groupby(out.index).last()
    out = out.rename(columns={"TB3MS": "Rf_pct", "USREC": "USREC", "VIXCLS": "VIX"})
    return out


def load_sp500_volume() -> pd.Series:
    import yfinance as yf

    df = yf.download(
        "^GSPC",
        start=START,
        end=END,
        interval="1mo",
        auto_adjust=False,
        progress=False,
    )
    if df.empty:
        raise RuntimeError("yfinance returned empty for ^GSPC")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    vol = df["Volume"].copy()
    vol.index = vol.index + pd.offsets.MonthEnd(0)
    vol = vol.groupby(vol.index).last()
    vol.name = "volume"
    return vol


def build_panel(rebuild: bool = False) -> pd.DataFrame:
    if PANEL_PATH.exists() and not rebuild:
        return pd.read_parquet(PANEL_PATH)
    PROCESSED.mkdir(parents=True, exist_ok=True)

    shiller = load_shiller()
    fred = load_fred()
    vol = load_sp500_volume()

    panel = shiller.join(fred, how="left").join(vol, how="left")

    panel["Rf"] = (1.0 + panel["Rf_pct"] / 100.0) ** (1 / 12)
    panel["q"] = np.log(panel["volume"].replace(0, np.nan))
    panel["q"] = panel["q"] - panel["q"].mean(skipna=True)

    panel = panel.loc[START:END]
    panel = panel.dropna(subset=["p", "dp", "f", "Rf", "USREC", "volume", "q"])
    panel.index.name = "date"
    panel = panel[["price", "dividend", "p", "dp", "f", "Rf", "USREC", "VIX", "volume", "q"]]
    panel.to_parquet(PANEL_PATH)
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
