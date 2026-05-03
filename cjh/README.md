# CRSP-Based Noise Proxy Integration (CJH Contribution)

## Overview

This module replaces the original Yahoo Finance volume proxy with a
WRDS/CRSP-based NYSE aggregate turnover measure, and adds a full audit layer
to validate its statistical and economic properties.

The goal is to construct a noise-activity proxy consistent with the
Grossman-Stiglitz framework, where noise trading variance maps directly into
the measurement equation of the Kalman filter.

---

## Data Construction

### Source

- WRDS / CRSP `crsp.msf`
- Joined with `crsp.msenames` for share codes

### Filtering

- Exchange: NYSE (`exchcd == 1`)
- Security type: common stocks (`shrcd in {10, 11}`)

### Unit Conversion

- `vol * 100` -> shares traded
- `shrout * 1000` -> shares outstanding

### Aggregate Turnover

```text
TURN_t = sum_i volume_{i,t} / sum_i shares_{i,t}
```

### Final Proxy

```text
q_t = log(TURN_t) - 60-month trailing mean excluding the current month
```

---

## Audit and Validation

### 1. Centering

- Original mean: 0.0944
- Centered mean: ~0.0000

### 2. Turnover Level

- Mean: 0.130
- Max: 0.452
- Status: within expected economic range

### 3. External Validation

- Correlation with VIX: 0.51
- Recession mean: 0.398
- Expansion mean: 0.069

### 4. Proxy Consistency

- CRSP vs Yahoo correlation: 0.906

---

## Key Result

The CRSP-based proxy:

- Preserves correlation with the legacy volume proxy
- Improves economic interpretability
- Aligns strongly with market stress through VIX and recessions
- Provides a structurally consistent input to the GS-Kalman framework

---

## Interpretation for GS Model

In the GS-Kalman framework:

- `q_t` proxies latent noise-trading intensity
- Noise variance affects price informativeness
- Measurement noise `R_t` becomes economically interpretable

This replaces an ad-hoc proxy with a structurally grounded one.

---

## Outputs

See:

- `audit_results/qt_centered.pdf`
- `audit_results/qt_comparison.pdf`
- `audit_results/summary.txt`
- `audit_summary.pdf`

---

## Conclusion

This contribution upgrades the empirical credibility of the model by linking
observed trading activity to the GS-implied noise structure. The pipeline is
reproducible, auditable, and fully separated from the main estimation code.
