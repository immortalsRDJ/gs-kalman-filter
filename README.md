# GS-Kalman Filter

This project combines the Grossman–Stiglitz (GS) model with a Kalman filter to recover latent fundamentals from asset prices.

## Run it

```bash
pip install -r requirements.txt
python -m src.run_all --rebuild  # rebuilds the local-only panel, fits all three filters, writes output/
```

## Layout

```
src/            data_loader, gs_solver, kalman, estimation, plots, tables, run_all
data/raw/       local Shiller cache + CRSP turnover parquet
data/processed/ monthly panel data
output/figures/ fig1..fig6 (PDF)
output/tables/  tab_modelcomp, tab_recession_validation (.tex)
report/         main.tex, references.bib
src_og/         source/write-up snapshot from the pre-turnover/pre-recalibration approach
```

## Data

Sample 1955:01–2023:06, monthly, T=822. Built from local files only.

| series | source |
|---|---|
| log P/D, real dividend growth | Shiller `ie_data.xls` |
| detrended NYSE turnover (`q_t`) | `crsp_nyse_turnover_1950-01_to_2024-12.parquet` |
| 3-month T-bill, NBER recessions, VIX | legacy processed panel cache |

## Calibration notes

`src_og/` preserves the previous implementation and write-up used before
changing `q_t` from volume to turnover and before revising the calibrations
of `sigma_eps`, `sigma_eta`, and `sigma_z`.

Current calibration changes:

1. `sigma_eps^2` is calibrated from the vanilla Kalman model's unconditional
   latent-state variance:
   `sigma_eps^2 = sigma_xi,van^2 / (1 - rho_v,van^2)`.
   The private signal variance is kept equal to it:
   `sigma_eta^2 = sigma_eps^2`.
2. The vanilla Kalman model weakly identifies measurement noise. In the
   current run, the estimated `R` hits its lower bound, so the vanilla model
   assigns almost all price variation to the latent state rather than to
   observation noise.
3. Calibrating `sigma_z^2` to match this very small vanilla `R` makes
   `R_t^GS` very small. The filtered series then closely tracks observed
   `p_t`. Because high Kalman gains push `P_{t|t-1}` far below the
   `sigma_v2_floor`, the GS solver receives the same prior variance each
   period; this removes price-driven updating in the GS measurement mapping.
