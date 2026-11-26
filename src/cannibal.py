"""Exploration: how much of the fall in capacity prices is left after the usual drivers? Data up to 30 Apr 2026.
Monthly log price per product and area on area effects, calendar month, day-ahead level and spread, demand, and one
effect per quarter. The quarter effects are what's left: the path to set against battery MW.
Writes results/explore/cannibal_quarters.csv and cannibal_fit.csv
    python src/cannibal.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "results" / "explore"
LAST = pd.Timestamp("2026-04-30")


def day_ahead():
    """nordic day-ahead per day: mean level and mean daily spread over DK1, DK2, NO2, SE3, SE4"""
    a = pd.read_csv(RAW / "Elspotprices.csv.gz")
    b = pd.read_csv(RAW / "DayAheadPrices.csv.gz")
    x = pd.concat([pd.DataFrame({"t": pd.to_datetime(a.HourUTC, utc=True), "area": a.PriceArea, "p": a.SpotPriceEUR}),
                   pd.DataFrame({"t": pd.to_datetime(b.TimeUTC, utc=True), "area": b.PriceArea, "p": b.DayAheadPriceEUR})])
    x = x[x.area.isin(["DK1", "DK2", "NO2", "SE3", "SE4"])]
    x["t"] = x.t.dt.floor("h")
    x = x.groupby(["t", "area"]).p.mean().reset_index()
    x["date"] = x.t.dt.tz_convert("Europe/Copenhagen").dt.tz_localize(None).dt.normalize()
    d = x.groupby(["date", "area"]).p.agg(["mean", lambda s: s.max() - s.min()])
    d.columns = ["level", "spread"]
    return d.groupby("date").mean()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    p = pd.read_csv(ROOT / "data" / "panel.csv.gz", parse_dates=["date"])
    p = p[(p.date <= LAST) & p.price.notna()]
    p = p[~p["product"].isin(["FCR-N", "FCR-D up", "FCR-D down"]) | (p.area == "SE3")]   # one nordic price
    da = day_ahead()
    p = p.join(da, on="date")
    p["month"] = p.date.dt.to_period("M")
    m = p.groupby(["product", "area", "month"]).agg(price=("price", "mean"), demand=("demand", "mean"),
                                                   level=("level", "mean"), spread=("spread", "mean")).reset_index()
    m = m[m.price > 0].dropna(subset=["price", "level", "spread"])
    rows_q, rows_f = [], []
    for prod, g in m.groupby("product"):
        g = g.copy()
        y = np.log(g.price.to_numpy())
        q = g.month.dt.asfreq("Q").astype(str)
        Xs = [np.log(g.level.clip(lower=1)), np.log(g.spread.clip(lower=1))]   # demand only from aug 2025, left out
        X = [np.ones(len(g))] + [v.to_numpy() for v in Xs]
        names = ["const", "log day-ahead level", "log day-ahead spread"]
        for a in sorted(g.area.unique())[1:]:
            X.append((g.area == a).to_numpy(float)); names.append(f"area {a}")
        if g.area.nunique() > 1:   # one series has too few months for both calendar months and quarters
            for k in range(2, 13):
                X.append((g.month.dt.month == k).to_numpy(float)); names.append(f"month {k}")
        qs = sorted(q.unique())
        for k in qs[1:]:
            X.append((q == k).to_numpy(float)); names.append(f"quarter {k}")
        X = np.column_stack(X)
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        r2 = 1 - ((y - X @ beta) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        b = dict(zip(names, beta))
        for k in qs:
            rows_q.append({"product": prod, "quarter": k, "effect": b.get(f"quarter {k}", 0.0),
                           "share of first quarter": np.exp(b.get(f"quarter {k}", 0.0))})
        rows_f.append({"product": prod, "months x areas": len(g), "areas": g.area.nunique(), "r2": r2,
                       **{n: b[n] for n in names[1:3]}})
    qd, fd = pd.DataFrame(rows_q), pd.DataFrame(rows_f)
    qd.round(3).to_csv(OUT / "cannibal_quarters.csv", index=False)
    fd.round(3).to_csv(OUT / "cannibal_fit.csv", index=False)
    print(fd.round(2).to_string(index=False))
    print(qd.pivot(index="quarter", columns="product", values="share of first quarter").round(2).to_string())


if __name__ == "__main__":
    main()
