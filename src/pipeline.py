"""Freight rate prediction pipeline.

Model: LightGBM on log(posted_rate) + an explicit linear time trend (back-fitted).

Why this design (see README / report for evidence):
  * Validation loads are Nov-Dec 2025, strictly after the Jan-Oct training window,
    so everything is validated with time-ordered splits, never random ones.
  * Rates drift upward over time in a way market_index does not explain. Trees cannot
    extrapolate, so the drift is modelled explicitly with a linear trend on the most
    recent days of training data and the trees learn only the time-free structure.
  * ~1.5% of training labels are extreme outliers (rate per mile ~4x too high / ~0.2x
    too low). They are detected out-of-fold and excluded from training.
  * 8 cities in validation never appear in training, so city names are never used as
    features; coordinates / distance carry the geography instead.
"""
from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

T0 = pd.Timestamp("2025-01-01")
EQUIPMENT_CODES = {"Dry Van": 0, "Flatbed": 1, "Reefer": 2}

FEATURES = [
    "distance", "log_dist", "hav", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
    "dlat", "dlon", "equip", "weight", "market_index", "quote_signal", "dow", "dom",
    "w_missing", "mi_missing",
]

LGB_PARAMS = dict(
    objective="regression", learning_rate=0.03, num_leaves=15, min_data_in_leaf=40,
    feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
    verbose=-1, seed=7, num_threads=2,
)
N_ROUNDS = 600
TREND_WINDOW_DAYS = 150     # linear trend is fitted on the most recent N days of training data
BACKFIT_ITERS = 3
OUTLIER_MAD_MULT = 5.0      # |OOF log-residual| > 5 robust sigmas => label outlier


# ----------------------------------------------------------------------------- data
def load_data(data_dir: Path):
    train = pd.read_csv(data_dir / "train_test.csv", parse_dates=["date"])
    valid = pd.read_csv(data_dir / "validation.csv", parse_dates=["date"])
    return train, valid


def haversine_miles(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 3958.8 * 2 * np.arcsin(np.sqrt(a))


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Clean + engineer features. Uses only the frame's own feature columns (never labels)."""
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"])
    # weight: ~0.6% of rows are negative (sign error; magnitudes look like real weights) -> abs()
    d["weight"] = d["weight"].abs()
    d["w_missing"] = d["weight"].isna().astype(int)
    d["weight"] = d["weight"].fillna(d.groupby("equipment")["weight"].transform("median"))
    # market_index: ~0.8% missing. It is a market-wide daily signal (within-day sd ~0.025),
    # so impute with that day's median across the other loads of the same frame.
    d["mi_missing"] = d["market_index"].isna().astype(int)
    d["market_index"] = d["market_index"].fillna(d.groupby("date")["market_index"].transform("median"))
    d["market_index"] = d["market_index"].fillna(d["market_index"].median())

    d["log_dist"] = np.log(d["distance"])
    d["hav"] = haversine_miles(d.pickup_lat, d.pickup_lon, d.delivery_lat, d.delivery_lon)
    d["dlat"] = d.delivery_lat - d.pickup_lat
    d["dlon"] = d.delivery_lon - d.pickup_lon
    d["equip"] = d["equipment"].map(EQUIPMENT_CODES)
    d["dow"] = d["date"].dt.dayofweek
    d["dom"] = d["date"].dt.day
    d["t"] = (d["date"] - T0).dt.days
    if "posted_rate" in d:
        d["lr"] = np.log(d["posted_rate"])
    return d


# ----------------------------------------------------------------------------- model
def fit_lgb(X, y, rounds=N_ROUNDS, **overrides):
    params = {**LGB_PARAMS, **overrides}
    return lgb.train(params, lgb.Dataset(X, y), rounds)


def flag_outliers(df: pd.DataFrame, n_splits: int = 4, seed: int = 0) -> np.ndarray:
    """Out-of-fold, label-based outlier flag (training data only)."""
    fold = np.random.RandomState(seed).randint(0, n_splits, len(df))
    resid = np.zeros(len(df))
    for k in range(n_splits):
        tr, te = fold != k, fold == k
        m = fit_lgb(df.loc[tr, FEATURES], df.loc[tr, "lr"], rounds=250,
                    objective="huber", alpha=0.3, learning_rate=0.06)
        resid[te] = df.loc[te, "lr"].values - m.predict(df.loc[te, FEATURES])
    sigma = 1.4826 * np.median(np.abs(resid - np.median(resid)))
    return np.abs(resid) > OUTLIER_MAD_MULT * sigma


class TrendGBM:
    """log(rate) = GBM(features) + linear_trend(t); fitted by back-fitting."""

    def __init__(self, window_days=TREND_WINDOW_DAYS, iters=BACKFIT_ITERS, drop_outliers=True):
        self.window_days, self.iters, self.drop_outliers = window_days, iters, drop_outliers

    def fit(self, df: pd.DataFrame):
        d = df
        if self.drop_outliers:
            self.outlier_mask_ = flag_outliers(d)
            d = d.loc[~self.outlier_mask_]
        y, t = d["lr"].values, d["t"].values
        recent = t >= t.max() - self.window_days
        coef = np.zeros(2)
        for _ in range(self.iters):
            gbm = fit_lgb(d[FEATURES], y - np.polyval(coef, t))
            resid = y - gbm.predict(d[FEATURES])
            coef = np.polyfit(t[recent], resid[recent], 1)
        self.gbm_ = fit_lgb(d[FEATURES], y - np.polyval(coef, t))
        self.trend_ = coef
        self.n_train_ = len(d)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.exp(self.gbm_.predict(df[FEATURES]) + np.polyval(self.trend_, df["t"].values))


# ----------------------------------------------------------------------------- metrics
def metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = y_pred - y_true
    ape = np.abs(err) / y_true
    return dict(MAE=np.abs(err).mean(), RMSE=np.sqrt((err ** 2).mean()),
                MAPE=100 * ape.mean(), MedAPE=100 * np.median(ape), Bias_pct=100 * np.mean(err / y_true))


def is_clean_label(df: pd.DataFrame) -> np.ndarray:
    """Reporting-only rule (uses labels): plausible rate-per-mile band, independent of any model."""
    rpm = df["posted_rate"] / df["distance"]
    return ((rpm >= 1.3) & (rpm <= 3.6)).values
