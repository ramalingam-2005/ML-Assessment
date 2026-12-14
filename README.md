# Freight Rate Prediction Challenge

Predicts the posted rate of 12,000 unlabeled loads (Nov-Dec 2025) from 48,000 labeled loads (Jan-Oct 2025).

**Model:** LightGBM on `log(posted_rate)` + an explicit linear time trend (back-fitted), trained after removing ~1.4% extreme label outliers.
**Validation:** time-ordered rolling-origin folds (train on the past, test on the following 1-2 months). The unlabeled
loads are strictly later than the labeled ones, so random K-fold would leak the future and overstate accuracy.

Headline result (train Jan-Aug, test Sep-Oct, non-outlier loads): median abs. error **1.45%**, MAE **$42**,
vs 4.0% / $99 for a plain LightGBM. Full write-up: `Freight_Rate_Report.docx`.

## Setup

Python 3.10+ is recommended.

```bash
python -m venv .venv && source .venv/bin/activate     # optional
python -m pip install -r requirements.txt
```

## Run

```bash
python run.py all          # validation (about 3 min) + final fit and predictions (about 30 s)
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
python eda.py              # optional: EDA facts and figures used in the report
```

Or run the steps separately:

| Command | What it does | Writes |
|---|---|---|
| `python run.py validate` | Rolling-origin validation of 5 models (baselines, plain LightGBM, final model) | `outputs/cv_results.csv`, `outputs/cv_summary.md` |
| `python run.py predict` | Fits the final model on all labeled data, predicts the 12,000 validation loads and the 31 December chart rows | `validation_predictions.csv`, `data/december_chart_inputs.csv` (predicted_rate filled in), `outputs/model_info.json` |
| `python score.py ...` | Provided scorer: validates both files and draws the December chart | `scorer_results/candidate_december.png` |

All data is read from `data/` (`train_test.csv`, `validation.csv`, `validation_predictions_template.csv`, `december_chart_inputs.csv`).
The runs are seeded and deterministic.

## Repository layout

```
run.py                  CLI: validate / predict
eda.py                  data-quality facts + report figures
src/pipeline.py         cleaning, features, outlier flagging, TrendGBM model, metrics
score.py                provided scorer (unchanged)
data/                   inputs (december_chart_inputs.csv has predicted_rate filled in after `predict`)
outputs/                cv results, model info, EDA facts, figures
validation_predictions.csv   final submission file (load_id,predicted_rate)
Freight_Rate_Report.docx     report: approach, split, data quality, December chart
```

## Approach in brief

1. **Cleaning** (`src/pipeline.py: prepare`): negative weights to absolute value; missing weight imputed with the
   median for the equipment type; missing `market_index` filled with that day's median across other loads (it is a market-wide daily
   signal); missing-value flags kept as features.
2. **No city names** as features: 8 validation cities never appear in training. Coordinates, coordinate deltas, distance and
   haversine distance carry the geography.
3. **Label outliers** (about 4x too high / 0.25x too low rate per mile) are flagged out-of-fold with a robust residual rule and dropped from training only.
4. **Time drift:** rates drift up about 0.4-0.5% per 30 days beyond what the features explain. Trees cannot extrapolate, so
   the model is `log(rate) = GBM(features) + trend(day)`, fitted by back-fitting with the trend estimated on the most recent 150 days.
5. **December chart rows** have no `market_index`/`quote_signal`; the real daily averages of those signals from the December
   validation loads are used, and city coordinates come from the data.

## Notes and limitations

- Hyperparameters and the trend window were chosen on the same time folds that are reported, so true error on Nov-Dec may be somewhat higher.
- The trend is extrapolated roughly two months ahead; a change in drift would bias predictions by about 1% per two months.
- RMSE on all rows is about $630 for every model because unpredictable outlier labels dominate it; use the non-outlier or median metrics to compare models.
