# GS-Kalman Filter

A Kalman filter with Grossman–Stiglitz (GS) measurement noise, used to back out a latent fundamental from the S&P 500 price–dividend ratio.

## Run

```bash
pip install -r requirements.txt
python -m src.run_all  
```

## Repo layout

```
src/             data_loader, gs_solver, kalman, estimation, plots, tables, run_all
data/raw/        Shiller ie_data.xls, CRSP NYSE turnover parquet
data/processed/  built monthly panel (parquet + csv)
output/          figures/, tables/, estimates.json
report/          main.tex, references.bib, main.pdf
```

## Models

Three nested Kalman specifications, all with state
`v_{t+1} = rho_v * v_t + xi_t`:

| Model | Measurement noise | Free params |
|---|---|---|
| **Vanilla** (diagnostic) | constant `R` | `rho_v, sigma_xi^2, R` |
| **Regime GS** | `sigma_z,t^2` switches on NBER `D_t` | `rho_v, sigma_xi^2, sigma_z_L^2, sigma_z_H^2` |
| **Proxy GS** | `sigma_z,t^2 = sigma_z0^2 exp(c * q_t)`, `q_t` = demeaned log NYSE turnover | `rho_v, sigma_xi^2, sigma_z0^2, c` |


