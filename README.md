# GS-Kalman Filter

Combines the static Grossman–Stiglitz (GS) noisy rational-expectations
equilibrium with a Kalman filter to recover a latent fundamental from the
S&P 500 log price–dividend ratio.

## Run

```bash
pip install -r requirements.txt
python -m src.run_all          # use --rebuild to refresh data/processed/
```

Outputs land in `output/figures/` (six PDFs), `output/tables/` (two LaTeX
tables), and `output/estimates.json`.

## Models

Three nested Kalman specifications, each with state
`v_{t+1} = rho_v * v_t + xi_t`:

| Model | Measurement noise | Free parameters |
|---|---|---|
| **Vanilla** (diagnostic) | constant `R` | `rho_v, sigma_xi^2, R` |
| **Regime GS** | `sigma_z,t^2 = sigma_z_L^2(1-D_t) + sigma_z_H^2 D_t`, `D_t` = NBER recession | `rho_v, sigma_xi^2, sigma_z_L^2, sigma_z_H^2` |
| **Proxy GS** | `sigma_z,t^2 = sigma_z0^2 exp(c * q_t)`, `q_t` = demeaned log NYSE turnover | `rho_v, sigma_xi^2, sigma_z0^2, c` |

GS deep parameters (`gamma=2`, `lambda=0.5`, `R_f`, `sigma_eps^2`,
`sigma_eta^2`) are calibrated, not estimated. The GS specs share a
per-period fixed-point solve in `src/gs_solver.py` that maps
`(sigma_v^2, sigma_z,t^2)` to `(alpha_v_t, alpha_z_t, R_t^GS)`. The
log-likelihood for `p_t` includes the change-of-variables Jacobian
`-sum_t log(alpha_v_t)`; without it the optimizer diverges.

## Layout

```
src/             data_loader, gs_solver, kalman, estimation, plots, tables, run_all
data/raw/        Shiller ie_data.xls, CRSP NYSE turnover parquet
data/processed/  built monthly panel (parquet + csv)
output/          figures/, tables/, estimates.json
report/          main.tex, references.bib
src_og/          earlier vanilla / one-state / two-state implementation, kept for reference
```

## Data

Monthly U.S. data, 1955:01–2023:06, T=822.

| series | source |
|---|---|
| `p_t` log P/D, real dividend growth | Shiller `ie_data.xls` |
| `q_t` demeaned log NYSE turnover | `data/raw/crsp_nyse_turnover_1950-01_to_2024-12.parquet` |
| `R_f` 3-mo T-bill, NBER recession dummy | legacy processed panel cache |

## Notes

- Vanilla `R` hits its lower bound on this near-unit-root price series; the
  vanilla model is reported as a diagnostic, not as a structural anchor for
  `sigma_z`.
- The regime and proxy GS specifications avoid that lower-bound degeneracy
  by exporting time variation in noise-trader variance to observed data
  (`D_t`, `q_t`) rather than estimating it from prices alone.
