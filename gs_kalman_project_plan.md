# Project Plan: GS-Kalman Filtering with Diagnostic, Regime-Based, and Proxy-Based Noise

## 1. Core Research Question

The project studies how to decompose observed stock-price variation into two components:

\[
p_t = \text{fundamental component} + \text{non-fundamental noise component}.
\]

The observed object is the monthly log S&P 500 price-dividend ratio:

\[
p_t = \log(P_t/D_t).
\]

The latent object of interest is the persistent fundamental state:

\[
v_t.
\]

The main goal is to recover a filtered path of \(v_t\) while allowing the price signal to be imperfectly informative because of noise trading.

The Grossman-Stiglitz model provides the economic structure for measurement noise. Instead of treating price noise as a purely statistical residual, the GS-Kalman framework interprets it as the outcome of noise-trader demand interacting with informed trading and equilibrium price formation.

## 2. Main Modeling Strategy

The revised paper should use the following three-model structure:

1. Vanilla Kalman diagnostic
2. Regime-based GS-Kalman
3. Proxy-based GS-Kalman using volume

The key change from the earlier writeup is that the vanilla Kalman estimate of \(R\) should not be used as the calibration target for GS noise. In the data, the vanilla estimate \(\widehat R_{\mathrm{van}}\) hits its lower bound, so it should be interpreted as a diagnostic result rather than as a reliable structural scale.

## 3. Model 1: Vanilla Kalman Diagnostic

### Purpose

The vanilla Kalman model is a reduced-form benchmark. Its role is not to deliver the main decomposition, but to show why a purely statistical constant-\(R\) filter is weakly identified in this setting.

### Model

The latent fundamental follows an AR(1):

\[
v_{t+1} = \rho_v v_t + \xi_{t+1},
\qquad
\xi_{t+1} \sim \mathcal N(0,\sigma_\xi^2).
\]

The observed price signal is:

\[
y_t = v_t + u_t,
\qquad
u_t \sim \mathcal N(0,R).
\]

Here:

\[
y_t = p_t - \bar p.
\]

The estimated parameter vector is:

\[
\theta^V = (\rho_v,\sigma_\xi^2,R).
\]

### Estimation

Estimate the model by maximum likelihood using the Kalman filter.

For each candidate parameter vector, compute the prediction error:

\[
\nu_t = y_t - \hat v_{t|t-1},
\]

and the prediction error variance:

\[
S_t = P_{t|t-1} + R.
\]

The log-likelihood is:

\[
\log L(\theta)
=
-\frac{1}{2}
\sum_{t=1}^T
\left[
\log(2\pi S_t)
+
\frac{\nu_t^2}{S_t}
\right].
\]

### Expected Result

The estimated measurement variance satisfies:

\[
\widehat R_{\mathrm{van}} \approx 0
\]

or hits its lower bound.

This means the vanilla model mechanically treats the highly persistent price-dividend ratio as almost fully revealing about the latent state:

\[
\hat v_t \approx y_t.
\]

### Interpretation

This is not a successful variance decomposition. Instead, it is a diagnostic finding:

The constant-\(R\) statistical Kalman filter cannot separately identify a persistent fundamental state and measurement noise from the log price-dividend ratio alone.

This motivates adding economic structure to the measurement equation.

## 4. Model 2: Regime-Based GS-Kalman

### Purpose

The regime-based GS-Kalman model introduces time variation in price informativeness using a simple observed regime indicator. This is a tractable way to avoid estimating a different noise variance in every period.

The central idea is:

Normal periods and high-noise periods have different noise-trader demand variances.

### Regime Definition

Let \(D_t\) be an observed high-noise indicator:

\[
D_t =
\begin{cases}
1, & \text{high-noise regime}, \\
0, & \text{normal regime}.
\end{cases}
\]

Possible choices for \(D_t\):

1. NBER recession dummy
2. VIX threshold, for example \(D_t = \mathbbm{1}\{VIX_t > 25\}\)
3. High-volume dummy, for example \(D_t = \mathbbm{1}\{q_t > q_{75}\}\)

### GS Noise-Trader Variance

Instead of constant \(\sigma_z^2\), specify:

\[
\sigma_{z,t}^2
=
\sigma_{z,L}^2(1-D_t)
+
\sigma_{z,H}^2D_t,
\qquad
\sigma_{z,H}^2 \geq \sigma_{z,L}^2.
\]

Normal periods have low noise-trader variance:

\[
\sigma_{z,t}^2 = \sigma_{z,L}^2.
\]

High-noise periods have high noise-trader variance:

\[
\sigma_{z,t}^2 = \sigma_{z,H}^2.
\]

### GS Measurement Equation

The static GS equilibrium gives:

\[
p_t = \alpha_{0,t} + \alpha_{v,t}v_t + \alpha_{z,t}z_t.
\]

After rescaling:

\[
y_t =
\frac{p_t-\alpha_{0,t}}{\alpha_{v,t}}
=
v_t + \frac{\alpha_{z,t}}{\alpha_{v,t}}z_t.
\]

Therefore, the GS-implied measurement variance is:

\[
R_t^{GS}
=
\left(\frac{\alpha_{z,t}}{\alpha_{v,t}}\right)^2
\sigma_{z,t}^2.
\]

Under the regime specification:

\[
R_t^{GS}
=
\left(\frac{\alpha_{z,t}}{\alpha_{v,t}}\right)^2
\left[
\sigma_{z,L}^2(1-D_t)
+
\sigma_{z,H}^2D_t
\right].
\]

### Kalman Filter

The state equation remains:

\[
v_{t+1} = \rho_v v_t + \xi_{t+1}.
\]

The measurement equation is:

\[
y_t = v_t + u_t,
\qquad
u_t \sim \mathcal N(0,R_t^{GS}).
\]

The Kalman gain is:

\[
K_t =
\frac{P_{t|t-1}}
{P_{t|t-1}+R_t^{GS}}.
\]

In high-noise regimes, \(R_t^{GS}\) should be larger, so \(K_t\) should be smaller. That means the filter trusts the price signal less during crisis or high-noise periods.

### Parameters to Estimate

A basic parameter vector is:

\[
\theta^{Regime}
=
(\rho_v,\sigma_\xi^2,\sigma_{z,L}^2,\sigma_{z,H}^2).
\]

Deep GS parameters are calibrated:

\[
\gamma,\lambda,R_f,\sigma_\varepsilon^2,\sigma_\eta^2.
\]

### Main Advantage

This model imposes enough structure to estimate time-varying noise from the data. Instead of estimating one variance for every month, it estimates only two noise levels:

\[
\sigma_{z,L}^2,\quad \sigma_{z,H}^2.
\]

This directly addresses the identification concern.

## 5. Model 3: Proxy-Based GS-Kalman Using Volume

### Purpose

The proxy-based model uses observed trading volume to discipline time variation in noise-trader variance. This is closer to the economic interpretation that periods of high trading activity may correspond to stronger noise-trading intensity.

### Data

Use demeaned log S&P 500 monthly trading volume:

\[
q_t = \log(\text{Volume}_t) - \overline{\log(\text{Volume})}.
\]

### Noise-Trader Variance Specification

A simple specification is:

\[
\sigma_{z,t}^2
=
\sigma_{z,0}^2 \exp(c q_t).
\]

Here:

\[
q_t
\]

pins down the time variation, and

\[
c
\]

is the scaling factor estimated from the data.

If \(c>0\), then higher trading volume implies higher noise-trader variance.

### GS-Implied Measurement Variance

The GS-implied measurement variance becomes:

\[
R_t^{GS}
=
\left(\frac{\alpha_{z,t}}{\alpha_{v,t}}\right)^2
\sigma_{z,0}^2 \exp(cq_t).
\]

### Kalman Filter

The state equation is:

\[
v_{t+1}=\rho_v v_t+\xi_{t+1}.
\]

The measurement equation is:

\[
y_t=v_t+u_t,
\qquad
u_t\sim \mathcal N(0,R_t^{GS}).
\]

The Kalman gain is:

\[
K_t
=
\frac{P_{t|t-1}}
{P_{t|t-1}+R_t^{GS}}.
\]

When volume is high, the model predicts larger noise-trader variance, larger measurement noise, and a lower Kalman gain.

### Parameters to Estimate

One possible parameter vector is:

\[
\theta^{Proxy}
=
(\rho_v,\sigma_\xi^2,\sigma_{z,0}^2,c).
\]

Alternatively, if \(\sigma_{z,0}^2\) is normalized, estimate:

\[
\theta^{Proxy}
=
(\rho_v,\sigma_\xi^2,c).
\]

### Main Advantage

This model uses observed data to pin down the time variation in noise intensity. The model does not need to infer an unrestricted sequence of \(\sigma_{z,t}^2\) from prices alone.

The professor's suggested logic is:

Use the proxy to determine the time variation, and estimate only the scaling factor.

## 6. Calibration Choices

### Deep GS Parameters

The following parameters can remain calibrated:

\[
\gamma = 2,
\qquad
\lambda = 0.5,
\qquad
R_f = \text{sample mean of the 3-month T-bill gross return}.
\]

Sensitivity can be reported over:

\[
\lambda \in \{0.25,0.5,0.75\}.
\]

### Payoff Shock Variance

The payoff is:

\[
\tilde f_t = v_t + \varepsilon_t,
\qquad
\varepsilon_t \sim \mathcal N(0,\sigma_\varepsilon^2).
\]

A defensible choice is to back out \(\sigma_\varepsilon^2\) from the residual variance of an AR(1) model for real dividend growth \(f_t\).

### Private Signal Noise

The private signal is:

\[
s_{i,t}=v_t+\eta_{i,t},
\qquad
\eta_{i,t}\sim \mathcal N(0,\sigma_\eta^2).
\]

As a baseline, set:

\[
\sigma_\eta^2=\sigma_\varepsilon^2.
\]

This imposes a private-signal-to-fundamental-noise ratio of one.

### Important Change

Do not calibrate \(\sigma_z^2\) by matching:

\[
\bar R^{GS} \approx \widehat R_{\mathrm{van}}.
\]

Because \(\widehat R_{\mathrm{van}}\) hits its lower bound, it is not a reliable structural scale.

## 7. Results to Report

### Figure 1: Observed Price

Plot:

\[
p_t = \log(P_t/D_t)
\]

with NBER recession shading.

Purpose: show the main object being filtered.

### Figure 2: Vanilla Diagnostic

Plot vanilla filtered \(\hat v_t\) against \(y_t\).

Purpose: show that vanilla \(R\) is tiny and \(\hat v_t\) mechanically tracks price.

### Figure 3: Regime-Based Measurement Variance

Plot:

\[
R_t^{GS}
\]

under the regime-based model.

Purpose: show higher measurement noise during high-noise periods.

### Figure 4: Proxy-Based Measurement Variance

Plot:

\[
R_t^{GS}
=
\left(\frac{\alpha_{z,t}}{\alpha_{v,t}}\right)^2
\sigma_{z,0}^2 \exp(cq_t).
\]

Purpose: show how volume-driven noise varies over time.

### Figure 5: Kalman Gain Across Models

Plot:

\[
K_t
\]

for vanilla, regime-based GS-Kalman, and proxy-based GS-Kalman.

Purpose: show that GS-based models make the filter trust price less during noisy periods.

### Figure 6: Filtered Fundamental Across Models

Plot smoothed \(\hat v_{t|T}\) from:

1. Vanilla Kalman
2. Regime-based GS-Kalman
3. Proxy-based GS-Kalman

Purpose: show how different measurement-noise structures affect the recovered latent fundamental.

### Table 1: Model Comparison

Report:

\[
\log L,\quad AIC,\quad BIC.
\]

Models:

1. Vanilla Kalman
2. Regime-based GS-Kalman
3. Proxy-based GS-Kalman

### Table 2: Recession / High-Noise Validation

Compare averages across normal and high-noise periods:

\[
\overline{R_t^{GS}},
\qquad
\overline{K_t},
\qquad
\overline{\hat v_t}.
\]

Expected pattern:

\[
\overline{R_t^{GS}}_{\text{high-noise}}
>
\overline{R_t^{GS}}_{\text{normal}},
\]

and

\[
\overline{K_t}_{\text{high-noise}}
<
\overline{K_t}_{\text{normal}}.
\]

## 8. Paper Narrative

The final narrative should be:

A purely statistical Kalman filter is not sufficient in this application. Because the log price-dividend ratio is highly persistent, the vanilla model drives the estimated measurement variance to its lower bound and makes the filtered state mechanically track prices.

We therefore use the GS model to discipline the measurement equation. The regime-based model imposes a simple high-noise versus normal-time structure on noise-trader variance. The proxy-based model goes further by using trading volume to pin down time variation in noise-trading intensity. Both specifications preserve the GS idea that prices are informative but not fully revealing.

## 9. Key Takeaway

The main contribution is not that the paper estimates a fully dynamic GS equilibrium. It does not.

The contribution is a tractable bridge:

\[
\text{static GS equilibrium}
\quad \Longrightarrow \quad
\text{Kalman measurement equation}
\quad \Longrightarrow \quad
\text{filtered latent fundamental}.
\]

The revised identification strategy avoids relying on the boundary-driven vanilla \(R\), and instead disciplines noise-trader variance through observed regimes or trading-volume variation.
