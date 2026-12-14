"""Exploratory analysis: prints the key numbers quoted in the report and saves figures to outputs/figures/.

    python eda.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "src"))
import pipeline as pl  # noqa: E402

ROOT = Path(__file__).parent
FIG = ROOT / "outputs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
TEAL, GREY, RED = "#064A56", "#8A9BA0", "#C0392B"

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#E3EAEC", "figure.dpi": 150})


def main():
    train_raw, valid_raw = pl.load_data(ROOT / "data")
    facts = {}

    # ---- data-quality facts -------------------------------------------------
    facts["rows"] = dict(train=len(train_raw), validation=len(valid_raw))
    facts["date_range"] = dict(train=[str(train_raw.date.min().date()), str(train_raw.date.max().date())],
                               validation=[str(valid_raw.date.min().date()), str(valid_raw.date.max().date())])
    facts["missing"] = dict(
        train_weight=int(train_raw.weight.isna().sum()), train_market_index=int(train_raw.market_index.isna().sum()),
        val_weight=int(valid_raw.weight.isna().sum()), val_market_index=int(valid_raw.market_index.isna().sum()))
    facts["negative_weight"] = dict(train=int((train_raw.weight < 0).sum()), validation=int((valid_raw.weight < 0).sum()))
    facts["weight_clipped_at_47500"] = dict(train=int((train_raw.weight.abs() >= 47500).sum()))
    facts["distance_floor_70"] = dict(train=int((train_raw.distance <= 70).sum()))
    new_cities = (set(valid_raw.pickup) | set(valid_raw.delivery)) - (set(train_raw.pickup) | set(train_raw.delivery))
    facts["cities_only_in_validation"] = sorted(new_cities)
    facts["market_index_mean"] = dict(train=float(train_raw.market_index.mean()), validation=float(valid_raw.market_index.mean()))
    facts["duplicates"] = dict(train_ids=int(train_raw.load_id.duplicated().sum()), val_ids=int(valid_raw.load_id.duplicated().sum()))

    train = pl.prepare(train_raw)
    train["rpm"] = train.posted_rate / train.distance
    facts["rate_per_mile_quantiles"] = train.rpm.quantile([.005, .01, .5, .99, .995]).round(3).to_dict()
    facts["rpm_below_1.3"] = int((train.rpm < 1.3).sum())
    facts["rpm_above_3.6"] = int((train.rpm > 3.6).sum())
    facts["corr_rate_distance"] = float(train[["posted_rate", "distance"]].corr().iloc[0, 1])
    facts["median_rpm_by_equipment"] = train.groupby("equipment").rpm.median().round(3).to_dict()

    # ---- fig 1: timeline + split -------------------------------------------
    allr = pd.concat([train_raw.assign(s="train"), valid_raw.assign(s="validation")])
    allr["month"] = allr.date.dt.to_period("M").dt.to_timestamp()
    mi = allr.groupby("month").market_index.mean()
    rpm = train[train.rpm.between(1.3, 3.6)].assign(month=lambda d: d.date.dt.to_period("M").dt.to_timestamp()).groupby("month").rpm.median()
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.6))
    ax[0].plot(rpm.index, rpm.values, color=TEAL, marker="o")
    ax[0].axvspan(pd.Timestamp("2025-11-01"), pd.Timestamp("2025-12-31"), color=GREY, alpha=0.25)
    ax[0].set_title("Median rate per mile (train, non-outlier)", loc="left", fontweight="bold")
    ax[0].set_ylabel("$ / mile"); ax[0].tick_params(axis="x", rotation=30)
    ax[1].plot(mi.index, mi.values, color=TEAL, marker="o")
    ax[1].axvspan(pd.Timestamp("2025-11-01"), pd.Timestamp("2025-12-31"), color=GREY, alpha=0.25, label="validation period")
    ax[1].set_title("Mean market_index by month", loc="left", fontweight="bold")
    ax[1].legend(frameon=False, loc="upper right"); ax[1].tick_params(axis="x", rotation=30)
    fig.tight_layout(); fig.savefig(FIG / "fig1_timeline.png"); plt.close(fig)

    # ---- fig 2: rate-per-mile distribution (outliers) ------------------------
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    bins = np.linspace(0, 14.5, 146)
    ax.hist(train.rpm, bins=bins, color=TEAL)
    ax.set_yscale("log"); ax.axvline(1.3, color=RED, ls="--"); ax.axvline(3.6, color=RED, ls="--")
    ax.set_xlabel("posted_rate / distance  ($ per mile)"); ax.set_ylabel("loads (log scale)")
    ax.set_title("Label outliers: ~1.4% of rows sit far outside the normal band", loc="left", fontweight="bold", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "fig2_outliers.png"); plt.close(fig)

    # ---- fig 3: drift the trees cannot see -----------------------------------
    clean = train[~pl.flag_outliers(train)].reset_index(drop=True)
    fold = np.random.RandomState(1).randint(0, 4, len(clean)); oof = np.zeros(len(clean))
    for k in range(4):
        m = pl.fit_lgb(clean.loc[fold != k, pl.FEATURES], clean.loc[fold != k, "lr"], rounds=250, learning_rate=0.06)
        oof[fold == k] = m.predict(clean.loc[fold == k, pl.FEATURES])
    clean["res"] = clean.lr - oof
    daily = clean.groupby("date").res.mean()
    t = (daily.index - pl.T0).days.values
    slope, icpt = np.polyfit(t, daily.values, 1)
    facts["time_drift"] = dict(slope_per_day=float(slope), pct_per_30_days=float(100 * (np.exp(30 * slope) - 1)),
                               r2_of_daily_residual_vs_time=float(np.corrcoef(t, daily.values)[0, 1] ** 2))
    fig, ax = plt.subplots(figsize=(6.8, 3.4))
    ax.scatter(daily.index, 100 * daily.values, s=6, color=TEAL, alpha=0.7, label="daily mean residual")
    ax.plot(daily.index, 100 * (slope * t + icpt), color=RED, label="linear trend")
    ax.set_ylabel("% error of time-free model"); ax.legend(frameon=False)
    ax.set_title("Unexplained upward drift in rates over time", loc="left", fontweight="bold")
    fig.tight_layout(); fig.savefig(FIG / "fig3_drift.png"); plt.close(fig)

    # ---- fig 4: model comparison from cv_results.csv ---------------------------
    cv = pd.read_csv(ROOT / "outputs" / "cv_results.csv")
    lab = [l for l in cv.fold.unique() if l.startswith("Sep-Oct")][0]
    sub = cv[(cv.fold == lab) & (cv.subset == "non-outlier rows")].set_index("model")
    short = {m: m.split(". ")[0] + ". " + {"1": "Median $/mile", "2": "Ridge (logs)", "3": "LightGBM raw",
                                           "4": "LightGBM + cleaning", "5": "FINAL (+ trend)"}[m.split(". ")[0]] for m in sub.index}
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.4))
    for a, col, ttl in [(ax[0], "MAE", "MAE ($)"), (ax[1], "MedAPE", "Median abs % error")]:
        colors = [TEAL if m.startswith("5") else GREY for m in sub.index]
        a.barh([short[m] for m in sub.index][::-1], sub[col].values[::-1], color=colors[::-1])
        a.set_title(ttl, loc="left", fontweight="bold"); a.grid(axis="y", visible=False)
        for i, v in enumerate(sub[col].values[::-1]):
            a.text(v, i, f" {v:.1f}", va="center", fontsize=9)
    fig.suptitle("Holdout Sep-Oct 2025 (train on Jan-Aug), non-outlier loads", x=0.01, ha="left", fontweight="bold", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "fig4_models.png"); plt.close(fig)

    # ---- fig 5: split diagram -------------------------------------------------
    fig, ax = plt.subplots(figsize=(10.5, 2.6)); ax.grid(False)
    months = pd.date_range("2025-01-01", "2026-01-01", freq="MS")
    def bar(y, s, e, c, txt=None):
        ax.barh(y, (pd.Timestamp(e) - pd.Timestamp(s)).days, left=pd.Timestamp(s), color=c, height=0.6)
        if txt: ax.text(pd.Timestamp(s) + (pd.Timestamp(e) - pd.Timestamp(s)) / 2, y, txt, ha="center", va="center", color="white", fontsize=8)
    for y, (s, e, name) in enumerate([("2025-08-01", "2025-09-01", "Fold A"), ("2025-09-01", "2025-10-01", "Fold B"),
                                       ("2025-10-01", "2025-11-01", "Fold C"), ("2025-09-01", "2025-11-01", "Fold D (2 mo)")][::-1]):
        bar(y, "2025-01-01", s, TEAL, "train" if y == 0 or True else None); bar(y, s, e, RED, "hold-out")
    bar(4, "2025-01-01", "2025-11-01", TEAL, "train on all labeled data")
    bar(4, "2025-11-01", "2026-01-01", GREY, "validation.csv: no labels")
    ax.set_yticks(range(5)); ax.set_yticklabels(["Fold D (2 mo)", "Fold C", "Fold B", "Fold A", "Final test"][::-1][::-1])
    ax.set_yticks([0, 1, 2, 3, 4]); ax.set_yticklabels(["Fold D (2 mo)", "Fold C", "Fold B", "Fold A", "Final"])
    ax.set_xlim(pd.Timestamp("2025-01-01"), pd.Timestamp("2026-01-01"))
    ax.set_title("Rolling-origin (time-ordered) validation", loc="left", fontweight="bold")
    fig.tight_layout(); fig.savefig(FIG / "fig5_split.png"); plt.close(fig)

    (ROOT / "outputs" / "eda_facts.json").write_text(json.dumps(facts, indent=2, default=str))
    print(json.dumps(facts, indent=2, default=str))


if __name__ == "__main__":
    main()
