"""Command line entry point.

    python run.py validate   # time-ordered validation, writes outputs/cv_*.csv + outputs/cv_summary.md
    python run.py predict    # fits on all labeled data, writes validation_predictions.csv and
                             # fills data/december_chart_inputs.csv
    python run.py all        # both
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).parent / "src"))
import pipeline as pl  # noqa: E402

ROOT = Path(__file__).parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

# Rolling-origin folds: train on everything BEFORE `start`, evaluate on [start, end).
FOLDS = [
    ("2025-08-01", "2025-09-01", "Aug"),
    ("2025-09-01", "2025-10-01", "Sep"),
    ("2025-10-01", "2025-11-01", "Oct"),
    ("2025-09-01", "2025-11-01", "Sep-Oct (2-month horizon, mimics Nov-Dec)"),
]


# ----------------------------------------------------------------------------- baselines
def baseline_median_rpm(trn, hold):
    med = (trn["posted_rate"] / trn["distance"]).groupby(trn["equip"]).median()
    return hold["distance"] * hold["equip"].map(med)


def baseline_ridge(trn, hold):
    def design(d):
        x = pd.DataFrame({"log_dist": d.log_dist, "weight": d.weight / 1e4,
                          "market_index": d.market_index, "quote_signal": d.quote_signal})
        for k in (1, 2):
            x[f"eq{k}"] = (d.equip == k).astype(float)
        return x
    model = Ridge(alpha=1.0).fit(design(trn), trn["lr"])
    return np.exp(model.predict(design(hold)))


# ----------------------------------------------------------------------------- validate
def validate():
    train, _ = pl.load_data(DATA)
    train = pl.prepare(train)
    rows = []
    for start, end, label in FOLDS:
        trn = train[train.date < start]
        hold = train[(train.date >= start) & (train.date < end)]
        outlier = pl.flag_outliers(trn)            # flags use training rows only
        trn_clean = trn.loc[~outlier]
        print(f"[{label}] train={len(trn):,} (dropped {outlier.sum()} outliers)  holdout={len(hold):,}", flush=True)

        preds = {
            "1. median rate/mile by equipment": baseline_median_rpm(trn_clean, hold),
            "2. ridge on log features": baseline_ridge(trn_clean, hold),
            "3. LightGBM, raw (no cleaning, no trend)": np.exp(
                pl.fit_lgb(trn[pl.FEATURES], trn["lr"]).predict(hold[pl.FEATURES])),
            "4. LightGBM + outlier removal": np.exp(
                pl.fit_lgb(trn_clean[pl.FEATURES], trn_clean["lr"]).predict(hold[pl.FEATURES])),
            "5. FINAL: LightGBM + outlier removal + linear trend": pl.TrendGBM(drop_outliers=False)
                .fit(trn_clean).predict(hold),
        }
        clean = pl.is_clean_label(hold)
        for name, p in preds.items():
            p = np.asarray(p, float)
            rows.append(dict(fold=label, model=name, subset="all rows", **pl.metrics(hold.posted_rate, p)))
            rows.append(dict(fold=label, model=name, subset="non-outlier rows",
                             **pl.metrics(hold.posted_rate[clean], p[clean])))
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "cv_results.csv", index=False)

    cols = ["MAE", "RMSE", "MAPE", "MedAPE", "Bias_pct"]
    lines = []
    for label in [f[2] for f in FOLDS]:
        for subset in ("non-outlier rows", "all rows"):
            t = res[(res.fold == label) & (res.subset == subset)].set_index("model")[cols].round(2)
            lines.append(f"### {label} - {subset}\n\n{t.to_markdown()}\n")
    (OUT / "cv_summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


# ----------------------------------------------------------------------------- predict
def december_frame(train_raw, valid_raw, dec_raw):
    """Build model inputs for the fixed December chart rows.

    The chart rows only carry pickup/delivery/distance/equipment/weight/date. Coordinates come from the
    city table (coordinates are constant per city); market_index and quote_signal are the market-wide
    daily averages of the real December validation loads for that date (they are the only per-day
    market information available, and only the date varies in the chart).
    """
    allr = pd.concat([train_raw, valid_raw])
    city = pd.concat([
        allr[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["city", "lat", "lon"], axis=1),
        allr[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["city", "lat", "lon"], axis=1),
    ]).drop_duplicates("city").set_index("city")
    d = dec_raw.copy()
    d["date"] = pd.to_datetime(d["date"])
    for side in ("pickup", "delivery"):
        d[f"{side}_lat"] = d[side].map(city["lat"])
        d[f"{side}_lon"] = d[side].map(city["lon"])
    daily = valid_raw.assign(date=pd.to_datetime(valid_raw["date"])).groupby("date")[["market_index", "quote_signal"]].mean()
    d["market_index"] = d["date"].map(daily["market_index"])
    d["quote_signal"] = d["date"].map(daily["quote_signal"])
    assert d[["pickup_lat", "market_index", "quote_signal"]].notna().all().all(), "missing december inputs"
    return pl.prepare(d)


def predict():
    train_raw, valid_raw = pl.load_data(DATA)
    train = pl.prepare(train_raw)
    model = pl.TrendGBM().fit(train)
    print(f"trained on {model.n_train_:,} rows "
          f"({int(model.outlier_mask_.sum())} outliers dropped); trend/day = {model.trend_[0]:.6f}", flush=True)

    valid = pl.prepare(valid_raw)
    pred = model.predict(valid)
    template = pd.read_csv(DATA / "validation_predictions_template.csv")
    out = template[["load_id"]].merge(pd.DataFrame({"load_id": valid.load_id, "predicted_rate": np.round(pred, 2)}),
                                      on="load_id", how="left")
    assert len(out) == 12_000 and out.predicted_rate.notna().all() and (out.predicted_rate > 0).all()
    out.to_csv(ROOT / "validation_predictions.csv", index=False)

    dec_raw = pd.read_csv(DATA / "december_chart_inputs.csv")
    dec = december_frame(train_raw, valid_raw, dec_raw)
    dec_raw["predicted_rate"] = np.round(model.predict(dec), 2)
    dec_raw.to_csv(DATA / "december_chart_inputs.csv", index=False)

    imp = pd.Series(model.gbm_.feature_importance("gain"), index=pl.FEATURES)
    info = dict(n_train=int(model.n_train_), n_outliers_dropped=int(model.outlier_mask_.sum()),
                trend_slope_per_day=float(model.trend_[0]), trend_intercept=float(model.trend_[1]),
                trend_pct_per_30_days=float(100 * (np.exp(30 * model.trend_[0]) - 1)),
                feature_gain_share=(imp / imp.sum()).round(4).sort_values(ascending=False).to_dict(),
                pred_summary=out.predicted_rate.describe().round(2).to_dict(),
                december_min=float(dec_raw.predicted_rate.min()), december_max=float(dec_raw.predicted_rate.max()))
    (OUT / "model_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["validate", "predict", "all"])
    cmd = ap.parse_args().command
    if cmd in ("validate", "all"):
        validate()
    if cmd in ("predict", "all"):
        predict()
