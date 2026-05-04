# Original Source and Write-up Snapshot

This folder stores the original code and write-up used before the current
edits. It reflects the previous approach before changing the noise proxy
`q_t` from volume to turnover and before revising the calibrations of
`sigma_eps`, `sigma_eta`, and `sigma_z`.

Use this folder as the reference implementation for the earlier calibration
logic. The current project code may differ in data construction, calibration,
and output generation.

## Previous Calibration Logic

The old method is better than the current vanilla-`R` anchoring, but it
should be interpreted carefully. It is not best described as simply matching
`R^GS` to `Var(p)`. A better interpretation is that it targets a
non-degenerate signal-to-noise ratio, or equivalently a non-degenerate Kalman
gain.

## One-state GS

The previous one-state method set

```text
sigma_eps^2 = sigma_eta^2 = Var(p)
```

and then chose `sigma_z^2` so that the GS-implied observation variance was
close to the empirical scale of the observed price signal:

```text
sigma_z_hat^2 = argmin |log R^GS(sigma_z^2) - log Var(p)|.
```

This avoids anchoring the GS model to the vanilla Kalman estimate of `R`. In
the current results, the vanilla `R` is pushed to its lower bound, so it is
not economically meaningful as a structural noise target. Anchoring
`sigma_z^2` to that tiny value makes the filters over-trust `p_t`.

The preferred interpretation is:

```text
Calibrate the GS noise-trader variance so that the price signal contains a
nontrivial amount of measurement noise relative to the unconditional variation
in observed p_t.
```

This prevents the filtered state from mechanically copying `p_t`.

## Relation to Kalman Gain

Matching `R^GS` to `Var(p)` is a scale normalization. It is close in spirit to
choosing a target Kalman gain. If

```text
P_{t|t-1} ~= Var(p)
```

then setting

```text
R_t^GS ~= Var(p)
```

implies approximately

```text
K_t = P_{t|t-1} / (P_{t|t-1} + R_t) ~= 1/2.
```

An even clearer calibration would target

```text
median_t K_t^GS = K_bar,
```

with a baseline such as `K_bar = 0.5` and robustness checks such as
`K_bar in {0.3, 0.5, 0.7}`.

## Two-state GS

The previous two-state method used the one-state `sigma_z_hat^2` as the
baseline anchor. It then estimated `sigma_z0^2` within bounded multiples of
that anchor:

```text
sigma_z0^2 in [0.5 * sigma_z_hat^2, 5.0 * sigma_z_hat^2].
```

Time variation then came from

```text
sigma_{z,t}^2 = sigma_z0^2 * exp(n_t).
```

This is a useful compromise. The one-state calibration fixes the scale, while
the two-state model retains flexibility through `sigma_z0^2` and the latent
state `n_t`.

The normalization

```text
E[n_t] = 0
```

is essential. Without it, the level of `n_t` and the baseline
`sigma_z0^2` are not separately identified.

## Preferred Hierarchy

For the one-state GS model, calibrate `sigma_z^2` to deliver a non-degenerate
amount of measurement noise relative to the scale of `p_t`. This can be done
using either the old `R^GS ~= Var(p)` normalization or, more transparently, a
target median Kalman gain.

For the two-state GS model, use the one-state `sigma_z_hat^2` as the baseline
anchor. The simpler option fixes

```text
sigma_z0^2 = sigma_z_hat^2.
```

The more flexible option estimates

```text
sigma_z0^2 in [0.5 * sigma_z_hat^2, 5.0 * sigma_z_hat^2].
```

The bounded-estimation option is appropriate when the write-up is explicit
that the two-state baseline is tied to the one-state calibration.

## What to Avoid

Do not use the vanilla MLE estimate of `R` as the anchor for `sigma_z^2`.
In the current empirical run, vanilla `R` is boundary-driven and not
economically identified. Using it as the GS anchor makes all filters
over-trust `p_t`, drives the filtered series close to the observed price
series, and removes price-driven updating from the GS measurement mapping
once the `sigma_v2_floor` binds.
