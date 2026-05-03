# CRSP Data Files

This branch includes the CRSP-based data used for the full CRSP report in
`report_crsp/GS_Kalman_CRSP_version.pdf`.

## What Is New In This Branch

| file | description |
|---|---|
| `data/raw/crsp_turnover.csv` | Monthly CRSP NYSE aggregate turnover and detrended `q_t`, aligned to 1985-01 through 2023-06. |
| `data/raw/crsp_nyse_turnover_1950-01_to_2024-12.parquet` | Cached aggregate CRSP NYSE turnover series before final sample alignment. This is an aggregate monthly series, not security-level CRSP raw data. |
| `data/processed/panel_monthly.csv` | Human-readable full estimation panel with CRSP `q_t`. |
| `data/processed/monthly_panel_1985-01_to_2023-06.parquet` | Main processed panel used by the model on this branch, updated to include CRSP turnover columns and CRSP `q_t`. |

## Construction

The CRSP proxy is constructed from WRDS/CRSP monthly stock data:

- Source table: `crsp.msf`
- Name/share-code table: `crsp.msenames`
- Exchange filter: NYSE only (`exchcd == 1`)
- Share-code filter: common stocks only (`shrcd in {10, 11}`)
- Unit conversion:
  - `vol * 100` = shares traded
  - `shrout * 1000` = shares outstanding
- Aggregate turnover:

```text
TURN_t = sum_i(volume_i,t) / sum_i(shares_i,t)
```

- Final noise proxy:

```text
q_t = log(TURN_t) - trailing 60-month mean of log(TURN), excluding current month
```

## Important Note

The default `main` branch still shows the original Yahoo-based project state.
These CRSP data files are included on the `cjh-crsp-full-report` branch so the
CRSP report can be reviewed without changing `main`.
