"""Can we forecast cannibalisation? Monthly FCR prices against battery MW in Sweden, and a months-ahead forecast test.
Battery MW: Svenska kraftnat's prequalified energy storage per product (sources/svk_prequalified.csv), the Nordic
TSOs' year-end points before 2024 (sources/battery_mw.csv).
    python src/cannibal_fc.py        results/cannibal/monthly.csv, forecasts.csv, scores.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from inputs import day_ahead  # noqa: E402
from stats import dm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "results" / "cannibal"
FCR = {"FCR-N": "FCR-N", "FCR-D up": "FCR-D upp", "FCR-D down": "FCR-D ned"}
MARGINAL = pd.Timestamp("2024-02-01")   # svk pay-as-bid to marginal price: the test starts here
LAG = 30                                # days before a prequalification snapshot is public
H = (1, 3, 6)


def points():
    """battery MW per product and date, storage only (no hybrids)"""
    a = pd.read_csv(ROOT / "sources" / "battery_mw.csv", parse_dates=["date"])
    a = a[(a.country == "SE") & (a.date < "2023-06-30")]
    a = a.assign(product=a.measure.str.replace("battery prequalified ", ""))[["date", "product", "mw"]]
    b = pd.read_csv(ROOT / "sources" / "svk_prequalified.csv", parse_dates=["date"])
    b = b[b.kind == "storage"][["date", "product", "mw"]]
    return pd.concat([a, b]).sort_values(["product", "date"])


def path(pts, product, months, as_of=None):
    """monthly battery MW, log-linear between points; after the last known point, the last segment's growth"""
    p = pts[pts["product"] == product]
    if as_of is not None:
        p = p[p.date <= as_of - pd.Timedelta(days=LAG)]
    t = (p.date - pd.Timestamp("2020-01-01")).dt.days.to_numpy(float)
    y = np.log(p.mw.clip(lower=1).to_numpy(float))
    tm = (months + pd.Timedelta(days=14) - pd.Timestamp("2020-01-01")).days.to_numpy(float)   # mid-month
    out = np.interp(tm, t, y)
    g = (y[-1] - y[-2]) / (t[-1] - t[-2])
    out = np.where(tm > t[-1], y[-1] + g * (tm - t[-1]), out)
    return pd.Series(np.exp(out), index=months)


def monthly():
    f = pd.read_csv(RAW / "FcrNdDK2.csv.gz")
    f = f[f.PriceArea == "SE3"]
    f["month"] = pd.to_datetime(f.HourDK).dt.to_period("M").dt.to_timestamp()
    e = f[(f.AuctionType == "D-1 early") & (f.PriceTotalEUR > 0)]
    tot = f[f.AuctionType == "Total"]
    da = day_ahead()["nordic"]
    sp = (da.max(axis=1) - da.min(axis=1))
    sp = sp.groupby(sp.index.to_period("M").to_timestamp()).mean()
    lv = da.mean(axis=1)
    lv = lv.groupby(lv.index.to_period("M").to_timestamp()).mean()
    pts = points()
    rows = []
    for k, name in FCR.items():
        p = e[e.ProductName == name].groupby("month").PriceTotalEUR.mean()
        q = tot[tot.ProductName == name].groupby("month").PurchasedVolumeTotal.mean()
        m = p.index
        rows.append(pd.DataFrame({"product": k, "month": m, "price": p.to_numpy(), "bought mw": q.reindex(m).to_numpy(),
                                  "battery mw": path(pts, k, m).to_numpy(), "da spread": sp.reindex(m).to_numpy(),
                                  "da level": lv.reindex(m).to_numpy()}))
    x = pd.concat(rows, ignore_index=True)
    x = x[x.month < pd.Timestamp.now().to_period("M").to_timestamp()]   # whole months only
    x["battery / bought"] = x["battery mw"] / x["bought mw"]
    return x


def fit_predict(Xf, yf, xt):
    b = np.linalg.lstsq(Xf, yf, rcond=None)[0]
    return xt @ b, b


def test(x):
    pts = points()
    rows = []
    for k, g in x.groupby("product"):
        g = g.set_index("month").sort_index()
        g = g[g.index >= MARGINAL]
        lp, ls = np.log(g.price), np.log(g["da spread"])
        months = g.index
        for h in H:
            for i in range(12, len(months) - h):   # at least a year of the new pricing before the first forecast
                t, tgt = months[i], months[i + h]
                fit = [(months[j], months[j + h]) for j in range(0, i - h + 1)]
                if len(fit) < 6:
                    continue
                dy = np.array([lp[b] - lp[a] for a, b in fit])
                dsp = np.array([ls[b] - ls[a] for a, b in fit])
                real = lp[tgt] - lp[t]
                out = {"product": k, "h": h, "origin": t, "target": tgt, "real": real, "no change": 0.0,
                       "drift": dy.mean()}
                for tag, as_of in (("given battery MW", None), ("battery MW guessed", t)):
                    B = np.log(path(pts, k, months, as_of))
                    db = np.array([B[b] - B[a] for a, b in fit])
                    Xf = np.column_stack([np.ones(len(fit)), db, dsp])
                    xb = B[tgt] - B[t]
                    s = ls[tgt] - ls[t] if as_of is None else 0.0   # spread: real change, or none if guessed
                    out[f"battery, {tag}"], bb = fit_predict(Xf, dy, np.array([1, xb, s]))
                    out[f"no battery, {tag}"], _ = fit_predict(Xf[:, [0, 2]], dy, np.array([1, s]))
                    out[f"elasticity, {tag}"] = bb[1]
                rows.append(out)
    return pd.DataFrame(rows)


def scores(F):
    models = ["no change", "drift", "no battery, given battery MW", "battery, given battery MW",
              "no battery, battery MW guessed", "battery, battery MW guessed"]
    res = []
    for h, g in F.groupby("h"):
        e2 = {m: (g[m] - g.real) ** 2 for m in models}
        by_origin = {m: e2[m].groupby(g.origin).mean() for m in models}   # 3 products pooled per origin
        for m in models:
            r = {"h": h, "model": m, "forecasts": len(g), "rmse (log)": np.sqrt(e2[m].mean())}
            for base in ("no change", "drift"):
                s, p, n = dm(by_origin[m].to_numpy(), by_origin[base].to_numpy(), lags=max(h - 1, 1))
                r[f"p better than {base}"] = p if m != base else np.nan
            res.append(r)
    return pd.DataFrame(res)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    x = monthly()
    x.drop(columns=["da spread", "da level"]).round(4).to_csv(OUT / "monthly.csv", index=False)   # no exchange prices
    F = test(x)
    F.round(4).to_csv(OUT / "forecasts.csv", index=False)
    S = scores(F)
    S.round(4).to_csv(OUT / "scores.csv", index=False)
    print(x[x["product"] == "FCR-D up"].round(2).to_string(index=False))
    print(S.round(3).to_string(index=False))
    print(F.groupby("h")[["elasticity, given battery MW", "elasticity, battery MW guessed"]].describe().round(2).T)


if __name__ == "__main__":
    main()
