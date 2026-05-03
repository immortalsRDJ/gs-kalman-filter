from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "comparison" / "outputs"
PANEL_PATH = ROOT / "data" / "processed" / "panel_monthly.csv"


def load_yahoo_proxy() -> pd.DataFrame:
    sp = yf.download(
        "^GSPC",
        start="1980-01-01",
        interval="1mo",
        auto_adjust=False,
        progress=False,
    )
    if sp.empty:
        raise RuntimeError("Yahoo Finance returned no data for ^GSPC")
    if isinstance(sp.columns, pd.MultiIndex):
        sp.columns = sp.columns.get_level_values(0)

    sp = sp[["Volume"]].copy()
    sp.index = pd.to_datetime(sp.index) + pd.offsets.MonthEnd(0)
    sp = sp.groupby(sp.index).last()
    sp = sp[sp["Volume"] > 0].copy()

    sp["log_vol"] = np.log(sp["Volume"])
    sp["trend"] = sp["log_vol"].shift(1).rolling(60).mean()
    sp["q_t_yahoo"] = sp["log_vol"] - sp["trend"]
    sp = sp.dropna(subset=["q_t_yahoo"])
    sp.index.name = "date"
    return sp


def load_crsp_proxy() -> pd.DataFrame:
    crsp = pd.read_csv(PANEL_PATH, parse_dates=["date"]).set_index("date")
    if "q_t" not in crsp.columns:
        raise ValueError(f"{PANEL_PATH} must contain q_t")
    return crsp[["q_t"]].copy()


def write_outputs(df: pd.DataFrame, corr: float, std_ratio: float) -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    df.to_csv(OUT / "qt_crsp_vs_yahoo.csv")

    with (OUT / "comparison_summary.txt").open("w") as f:
        f.write(f"Correlation: {corr:.4f}\n")
        f.write(f"Std ratio: {std_ratio:.4f}\n")
        f.write(f"Observations: {len(df)}\n")
        if corr > 0.8:
            f.write("Conclusion: CRSP replacement is strongly supported.\n")
        elif corr >= 0.5:
            f.write("Conclusion: proxies are partially consistent; explain differences.\n")
        else:
            f.write("Conclusion: investigate proxy construction before replacing.\n")

    plt.figure(figsize=(10, 5))
    plt.plot(df.index, df["q_t"], label="CRSP", lw=1.0)
    plt.plot(df.index, df["q_t_yahoo"], label="Yahoo", lw=0.9, alpha=0.8)
    plt.axhline(0.0, color="black", lw=0.6, alpha=0.5)
    plt.legend()
    plt.title("CRSP vs Yahoo q_t")
    plt.ylabel("detrended log proxy")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT / "qt_comparison_overlay.pdf")
    plt.close()

    plt.figure(figsize=(5.5, 5.0))
    plt.scatter(df["q_t_yahoo"], df["q_t"], alpha=0.5)
    plt.xlabel("Yahoo q_t")
    plt.ylabel("CRSP q_t")
    plt.title("Scatter: CRSP vs Yahoo")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT / "qt_scatter.pdf")
    plt.close()


def main() -> None:
    sp = load_yahoo_proxy()
    crsp = load_crsp_proxy()
    df = crsp.join(sp[["q_t_yahoo"]], how="inner")
    if df.empty:
        raise RuntimeError("No overlapping observations between CRSP and Yahoo proxies")

    corr = float(df["q_t"].corr(df["q_t_yahoo"]))
    std_ratio = float(df["q_t"].std() / df["q_t_yahoo"].std())

    print("Correlation:", corr)
    print("Std ratio:", std_ratio)
    print("Observations:", len(df))

    write_outputs(df, corr, std_ratio)


if __name__ == "__main__":
    main()
