# Proxy Comparison: CRSP vs Yahoo

This module compares the CRSP-based turnover proxy with the original Yahoo
volume proxy.

Key points:

- Same detrending method: 60-month trailing mean excluding the current month
- Same sample alignment after joining with the CRSP panel
- Direct comparability between the structurally grounded CRSP proxy and the
  legacy Yahoo volume proxy

## Run

```bash
python -B comparison/run_comparison.py
```

## Outputs

- `CRSP_vs_Yahoo_summary.pdf`
- `outputs/qt_crsp_vs_yahoo.csv`
- `outputs/qt_comparison_overlay.pdf`
- `outputs/qt_scatter.pdf`
- `outputs/comparison_summary.txt`

## Latest Result

- Correlation: 0.9059
- Std ratio: 0.8421
- Overlapping observations: 402
- Conclusion: CRSP replacement is strongly supported.

## Interpretation Rule

- `corr > 0.8`: CRSP replacement is strongly supported.
- `0.5 <= corr <= 0.8`: partially consistent; explain differences.
- `corr < 0.5`: investigate before replacing.
