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

## Calibration and identification issues

This branch is a working diagnostic branch. It records several issues found
while extending the sample and revising the calibration. `src_og/` preserves
the previous implementation and write-up used before changing `q_t` from
volume to turnover and before revising the calibrations of `sigma_eps`,
`sigma_eta`, and `sigma_z`.

### 1. Calibration of `sigma_eps` and `sigma_eta`

The current code calibrates `sigma_eps^2` from the vanilla Kalman model's
unconditional latent-state variance:

```text
sigma_eps^2 = sigma_xi,van^2 / (1 - rho_v,van^2).
```

The private signal variance is kept equal to it:

```text
sigma_eta^2 = sigma_eps^2.
```

This replaced the failed attempt to calibrate `sigma_eps^2` from the AR(1)
residual variance of real dividend growth. That dividend-growth residual
variance was in a different scale from the log price-dividend ratio used by
the GS solver. Feeding it directly into the GS fixed point made the solver
fail to find an equilibrium for the relevant `sigma_z^2` grid. The Kalman
code then fell into its emergency fallback, setting `R_t = 1e6` and
`alpha_v = 1`, which made the filtered state almost flat and the Kalman gain
nearly zero.

The current vanilla-state calibration fixes that unit mismatch, but it creates
a second issue because it inherits the vanilla model's weak identification of
measurement noise.

### 2. Weak identification of vanilla `R`

The vanilla Kalman benchmark estimates

```text
p_t = v_t + u_t,     u_t ~ N(0, R),
v_{t+1} = rho_v v_t + xi_t.
```

On this highly persistent price-dividend series, the likelihood pushes `R`
to its imposed lower bound. In the current run:

```text
Var(p) = 0.15838958
R lower bound = 1e-3 * Var(p) = 0.00015839
R_hat = 0.00015839
```

Relaxing the lower bound pushes `R` even closer to zero. This means the
vanilla estimate of `R` is boundary-driven rather than economically
identified. The vanilla filter assigns almost all price variation to the
latent state and very little to observation noise.

For this reason, vanilla `R` should be treated as a diagnostic, not as the
preferred structural anchor for the GS noise-trader variance.

### 3. Consequence of anchoring `sigma_z` to vanilla `R`

The current code calibrates `sigma_z^2` so that the average GS-implied
measurement variance matches the vanilla Kalman `R`. Since vanilla `R` is
tiny, this forces `R_t^GS` to be tiny as well.

That has three mechanical consequences:

1. The Kalman gain becomes very high, so the filtered state puts heavy weight
   on the current observed `p_t`.
2. The filtered series in the fit figure closely tracks observed `p_t`.
   This is especially visible because the figure plots filtered in-sample
   reconstructions, not one-step-ahead predictions.
3. The posterior variance collapses quickly, so the next-period predicted
   variance `P_{t|t-1}` is far below `sigma_v2_floor = Var(p)` in every
   period.

The GS solver currently receives

```text
sigma_v2_used = max(P_{t|t-1}, sigma_v2_floor).
```

Because `P_{t|t-1}` is always below the floor, the GS solver receives the
same `sigma_v2_used = Var(p)` every period. In the one-state GS model,
`sigma_z^2` is also constant, so the GS mapping returns the same
`alpha_v`, `alpha_z`, and `R_t^GS` every month. Price still updates the
filtered latent state, but price does not update the GS price-informativeness
mapping.

In the two-state GS model, `R_t^GS` can move only through

```text
sigma_{z,t}^2 = sigma_{z,0}^2 exp(n_t).
```

The current implementation filters `n_t` from `q_t` alone in a two-step
procedure. Therefore prices do not move `n_t`, and price-driven updating of
the GS measurement mapping is still absent. Any time variation in `R_t^GS`
comes only from the turnover proxy `q_t`.

### 4. Why the old method is preferable

The previous method in `src_og/` did not anchor GS measurement noise to the
vanilla Kalman `R`. Instead, it set

```text
sigma_eps^2 = sigma_eta^2 = Var(p)
```

and chose `sigma_z^2` so that the GS-implied observation variance was close
to the empirical scale of the observed price signal:

```text
sigma_z_hat^2 = argmin |log R^GS(sigma_z^2) - log Var(p)|.
```

This is better interpreted as a target signal-to-noise or Kalman-gain
calibration, not merely as matching `R^GS` to `Var(p)`. The economic
interpretation is:

```text
Calibrate the GS noise-trader variance so that the price signal contains a
nontrivial amount of measurement noise relative to the unconditional variation
in observed p_t.
```

If `P_{t|t-1}` is roughly on the scale of `Var(p)`, then setting
`R_t^GS` on the same scale gives a Kalman gain around one half:

```text
K_t = P_{t|t-1} / (P_{t|t-1} + R_t) ~= 0.5.
```

This avoids the tiny-`R` trap and prevents the filtered state from
mechanically copying `p_t`.

### 5. Preferred next calibration hierarchy

For the one-state GS model, use the old method's spirit: calibrate
`sigma_z^2` to deliver a non-degenerate signal-to-noise ratio. The cleanest
version is to target a median Kalman gain:

```text
median_t K_t^GS = K_bar,
```

with a baseline such as `K_bar = 0.5` and robustness checks such as
`K_bar in {0.3, 0.5, 0.7}`.

For the two-state GS model, use the one-state `sigma_z_hat^2` as the
baseline anchor. The simpler option fixes

```text
sigma_z0^2 = sigma_z_hat^2.
```

The more flexible option estimates

```text
sigma_z0^2 in [0.5 * sigma_z_hat^2, 5.0 * sigma_z_hat^2].
```

The bounded-estimation option is acceptable if the write-up states clearly
that the two-state baseline remains tied to the one-state calibration and
that `E[n_t] = 0` is imposed so the level of `n_t` and `sigma_z0^2` are
separately identified.
