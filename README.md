# GS-Kalman Filter

This project combines the Grossman–Stiglitz (GS) model with a Kalman filter to recover latent fundamentals from asset prices.

## Run it

```bash
pip install -r requirements.txt
python -m src.run_all          # builds the panel, fits all three filters, writes output/
```

## Layout

```
src/            data_loader, gs_solver, kalman, estimation, plots, tables, run_all
data/raw/       cached data downloads
data/processed/ monthly panel data
output/figures/ fig1..fig6 (PDF)
output/tables/  tab_modelcomp, tab_recession_validation (.tex)
report/         main.tex, references.bib
```

## Data

Sample 1985:01–2023:06, monthly, T=462. Auto-fetched on first run.

| series | source |
|---|---|
| log P/D, real dividend growth | Shiller `ie_data.xls` |
| 3-month T-bill, NBER recessions, VIX | FRED (`TB3MS`, `USREC`, `VIXCLS`) |
| S&P 500 monthly volume | Yahoo Finance `^GSPC` |

