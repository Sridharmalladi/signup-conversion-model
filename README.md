<div align="center">

# Signup Conversion Model

**An honest test of funnel prediction under leakage and time shift.**

</div>

This project predicts which online shopping sessions will not convert, then tests whether that score is useful for deciding who to contact. It uses the UCI Online Shoppers dataset (12,330 sessions).

## What changed the score

| Evaluation | ROC-AUC |
| --- | ---: |
| Random split, all features | 0.931 |
| Remove leaky `PageValues` feature | 0.775 |
| Time-based holdout | 0.676 |

The time-based result is the more realistic estimate. `PageValues` is derived from purchase behavior, so it would not be available at the point when an intervention is chosen.

## Main finding

A propensity score ranks likely non-converters, but does not show who an intervention can change. Because 84.4% of sessions do not convert, targeting the highest-risk group gives only 1.19× lift over random selection. The targeting simulations are illustrative; actual treatment effect requires a randomized experiment.

## Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/eda.py
python src/pipeline.py
python src/business.py
```

On macOS, XGBoost may require OpenMP: `brew install libomp`. Outputs are written to `artifacts/`.

## Limits

The dataset is small, and the final test period covers only two months. Dollar amounts in the intervention simulations are assumptions, not measured outcomes.
