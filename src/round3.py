"""Round 3 (RULES.md): offered volumes. R3-Q1 LEAR vs LEAR-S on the Finnish FCR hourly market, R3-Q2 prices on the
offer ratio (Finland with a test, Sweden fit only). Writes results/round3/*.csv
    python src/round3.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).parent))
from batteries import RULES  # noqa: E402
from explore import crps  # noqa: E402
from inputs import day_ahead  # noqa: E402
from models import Lear, LearX, mix_q, n1, n3  # noqa: E402
from stats import dm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "results" / "round3"
FI = {"FCR-N": (317, 316, 285), "FCR-D up": (318, 315, 286), "FCR-D down": (283, 281, 282)}
T0, T1, FIT_END = pd.Timestamp("2026-05-01"), pd.Timestamp("2026-11-25"), pd.Timestamp("2026-04-30")
FITS = [pd.Timestamp("2026-05-01"), pd.Timestamp("2026-07-01"), pd.Timestamp("2026-10-01")]


def fingrid(i):
    d = pd.read_csv(RAW / f"fingrid_{i}.csv.gz", usecols=["startTime", "value"])
    t = pd.to_datetime(d.startTime, utc=True).dt.floor("h").dt.tz_convert("Europe/Copenhagen")
    x = pd.DataFrame({"date": t.dt.tz_localize(None).dt.normalize(), "hour": t.dt.hour, "v": d.value})
    w = x.groupby(["date", "hour"]).v.mean().unstack().reindex(columns=range(24))
    return w.reindex(pd.date_range(w.index.min(), w.index.max()))


def finland(product):
    pi, vi, bi = FI[product]
    P, V, B = fingrid(pi), fingrid(vi), fingrid(bi)
    idx = P.index.intersection(V.index).intersection(B.index)
    P, V, B = P.loc[idx], V.loc[idx], B.loc[idx]
    P = P.mask(V <= 0)   # nothing bought: not a price
    ratio = np.log((B / V.where(V > 0)).clip(lower=.1))
    E = pd.DataFrame({**{f"bids {h}": np.arcsinh(B[h]) for h in range(24)},
                      **{f"bought {h}": np.arcsinh(V[h]) for h in range(24)},
                      **{f"ratio {h}": ratio[h] for h in range(24)}}, index=idx)
    return P, V, B, E


def r3_q1():
    rows, per = [], []
    for product in FI:
        P, V, B, E = finland(product)
        Dm = pd.DataFrame(np.nan, index=P.index, columns=range(24))   # bought volume for D is not known ahead
        models = {"LEAR": Lear(), "LEAR-S": LearX(E)}
        for d in pd.date_range(T0, T1):
            if d in FITS:
                for m in models.values():
                    m.fit(P, Dm, d)
            real = P.loc[d].to_numpy()
            f = {"yesterday": n1(P, Dm, d), "7-day mean": n3(P, Dm, d)}
            q = {}
            for k, m in models.items():
                f[k] = m.predict(P, Dm, d)
                q[k] = mix_q(m.dist)
            for k in ("yesterday", "7-day mean"):   # quantiles from the last 28 days' asinh errors, as round 1
                fn = n1 if k == "yesterday" else n3
                e = np.concatenate([np.arcsinh(P.loc[t].to_numpy()) - np.arcsinh(fn(P, Dm, t))
                                    for t in pd.date_range(d - pd.Timedelta(days=28), d - pd.Timedelta(days=1))])
                e = e[np.isfinite(e)]
                q[k] = np.sinh(np.arcsinh(f[k])[:, None] + np.quantile(e, np.round(np.arange(.05, .96, .05), 2))[None, :])
            ok = np.isfinite(real) & np.all([np.isfinite(f[k]) for k in f], 0) & np.all([np.isfinite(q[k]).all(1) for k in q], 0)
            if not ok.any():
                continue
            for k in f:
                rows.append({"product": product, "date": d, "model": k,
                             "mse": np.mean((f[k][ok] - real[ok]) ** 2), "crps": crps(q[k][ok], real[ok]).mean()})
        print(product, "done", flush=True)
    L = pd.DataFrame(rows)
    L.to_csv(OUT / "r3_q1_daily.csv", index=False)
    res = []
    for loss in ("crps", "mse"):
        w = L.pivot_table(index=["product", "date"], columns="model", values=loss)
        w = w.div(w.groupby(level=0)["yesterday"].transform("mean"), axis=0).groupby(level=1).mean()
        for a, b in [("LEAR-S", "LEAR"), ("LEAR", "yesterday")]:
            s, p, n = dm(w[a].to_numpy(), w[b].to_numpy())
            res.append({"question": "R3-Q1" if a == "LEAR-S" else "reported", "a": a, "b": b, "loss": loss,
                        "days": n, "a / b": w[a].mean() / w[b].mean(), "dm stat": s, "p (a better)": p})
        for product, g in L.groupby("product"):
            x = g.pivot(index="date", columns="model", values=loss)
            s, p, n = dm(x["LEAR-S"].to_numpy(), x["LEAR"].to_numpy())
            per.append({"product": product, "loss": loss, "LEAR-S / LEAR": x["LEAR-S"].mean() / x["LEAR"].mean(),
                        "LEAR / yesterday": x["LEAR"].mean() / x["yesterday"].mean(), "dm stat": s, "p (LEAR-S better)": p})
    pd.DataFrame(res).round(4).to_csv(OUT / "r3_q1.csv", index=False)
    pd.DataFrame(per).round(4).to_csv(OUT / "r3_q1_per_product.csv", index=False)
    return pd.DataFrame(res), pd.DataFrame(per)


def controls(days, da):
    X = pd.DataFrame(index=days)
    X["const"] = 1.0
    X["log da level"] = np.log(da["nordic"].mean(axis=1).reindex(days).clip(lower=1))
    X["log da spread"] = np.log((da["nordic"].max(axis=1) - da["nordic"].min(axis=1)).reindex(days).clip(lower=1))
    for k in range(1, 7):
        X[f"weekday {k}"] = (days.dayofweek == k).astype(float)
    for k in range(2, 13):
        X[f"month {k}"] = (days.month == k).astype(float)
    for nm, date, which in RULES:
        if which == "all" or "FCR-N" in which:
            X[nm] = (days >= pd.Timestamp(date)).astype(float)
    return X


def regress(y, ratio, da, fit_end, test=None):
    days = y.index.intersection(ratio.index)
    X = controls(days, da)
    X["log offer ratio"] = ratio.reindex(days)
    ok = X.notna().all(axis=1) & y.reindex(days).notna()
    X, yy = X[ok], y.reindex(days)[ok]
    fit = X.index <= fit_end
    X = X.loc[:, X[fit].std() > 0].assign(const=1.0)
    m = sm.OLS(yy[fit], X[fit]).fit(cov_type="HAC", cov_kwds={"maxlags": 7})
    out = {"fit days": int(fit.sum()), "ratio coef": m.params["log offer ratio"], "nw se": m.bse["log offer ratio"],
           "nw p": m.pvalues["log offer ratio"], "r2": m.rsquared}
    if test is not None:
        t = (X.index >= test[0]) & (X.index <= test[1])
        m0 = sm.OLS(yy[fit], X[fit].drop(columns="log offer ratio")).fit()
        e1 = yy[t] - m.predict(X[t])
        e0 = yy[t] - m0.predict(X[t].drop(columns="log offer ratio"))
        s, p, n = dm(e1.to_numpy() ** 2, e0.to_numpy() ** 2)
        out.update({"test days": n, "rmse with": np.sqrt((e1 ** 2).mean()), "rmse without": np.sqrt((e0 ** 2).mean()),
                    "dm stat": s, "p (with better)": p})
    return out


def r3_q2():
    da = day_ahead()
    rows = []
    for product in FI:
        P, V, B, _ = finland(product)
        y = np.log(P.mean(axis=1).where(P.mean(axis=1) > 0))
        ratio = np.log(B.mean(axis=1) / V.mean(axis=1).where(V.mean(axis=1) > 0))
        rows.append({"market": "Finland", "product": product, **regress(y, ratio, da, FIT_END, (T0, T1))})
    s = pd.read_csv(RAW / "supply" / "svk_fcr_offers.csv", parse_dates=["start_time_utc"])
    s = s[s.auction_round == "fcrAuction1"]
    s["product"] = s.reserve_product.map({"FCRN": "FCR-N", "FCRD": "FCR-D"}) + \
        s.reserve_direction.map({"symmetric": "", "up": " up", "down": " down"})
    s["time"] = s.start_time_utc.dt.tz_localize("UTC")
    f = pd.read_csv(RAW / "FcrNdDK2.csv.gz")
    f = f[(f.AuctionType == "D-1 early") & (f.PriceArea == "SE3")]
    f["time"] = pd.to_datetime(f.HourUTC, utc=True)
    f["product"] = f.ProductName.map({"FCR-N": "FCR-N", "FCR-D upp": "FCR-D up", "FCR-D ned": "FCR-D down"})
    m = s.merge(f, on=["time", "product"])
    m["date"] = m.time.dt.tz_convert("Europe/Copenhagen").dt.tz_localize(None).dt.normalize()
    for product, g in m.groupby("product"):
        d = g.groupby("date").agg(price=("PriceTotalEUR", "mean"), offered=("volume", "mean"),
                                  bought=("PurchasedVolumeTotal", "mean"))
        d = d[(d.price > 0) & (d.bought > 0)]
        rows.append({"market": "Sweden (fit only, offers end 14 Apr 2026)", "product": product,
                     **regress(np.log(d.price), np.log(d.offered / d.bought), da, pd.Timestamp("2026-04-14"))})
    r = pd.DataFrame(rows)
    r.round(4).to_csv(OUT / "r3_q2.csv", index=False)
    return r


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    q1, per = r3_q1()
    print(q1.round(3).to_string(index=False)); print(per.round(3).to_string(index=False))
    print(r3_q2().round(3).to_string(index=False))


if __name__ == "__main__":
    main()
