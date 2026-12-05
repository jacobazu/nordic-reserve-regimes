"""The price falls: weekly prices of 33 reserve series from 2023, one break per series (when it fell, how far, how
fast), every drop of 40% or more (did it last, and could that be told when it started), offered volumes around the
Swedish and Finnish FCR falls, and the batteries approved in Sweden around its falls. TSO data only.
Writes results/cliffs/*.csv. Runs on GitHub (falls.yml); CLIFFS_END is the last Sunday used.
    python src/cliffs.py
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
RAW, SRC, OUT = ROOT / "data" / "raw", ROOT / "sources", ROOT / "results" / "cliffs"
W0, W1 = pd.Timestamp("2023-01-02"), pd.Timestamp(os.environ.get("CLIFFS_END", "2026-11-22"))   # first monday, last sunday
MARGINAL = pd.Timestamp("2024-02-05")   # swedish fcr from the first full week of marginal pricing
SIDE = 13          # weeks on each side of a break, at least
CLEAR = 0.25       # a break that explains at least this much of the weekly variation
DROP = np.log(.6)  # a drop: the 4-week mean 40% under the median of the 26 weeks before
SE_FCR = {"FCR-N": "FCR-N", "FCR-D upp": "FCR-D up", "FCR-D ned": "FCR-D down"}
FI_FCR = {"FCR-N": (317, 316, 285), "FCR-D up": (318, 315, 286), "FCR-D down": (283, 281, 282)}   # price, bought, bids
AFRR_UP = ["DK1", "DK2", "FI", "NO1", "NO2", "NO3", "NO4", "NO5", "SE1", "SE2", "SE3", "SE4"]
AFRR_DOWN = AFRR_UP   # dk1 and dk2 near 0 by now: that is the fall
FI_PRICE = {"UpPriceEUR": 52, "DownPriceEUR": 51}   # fingrid's own afrr capacity prices for FI


def fingrid(i):
    """a fingrid dataset as days x 24 (danish time), as in round3.py"""
    d = pd.read_csv(RAW / f"fingrid_{i}.csv.gz", usecols=["startTime", "value"])
    t = pd.to_datetime(d.startTime, utc=True).dt.floor("h").dt.tz_convert("Europe/Copenhagen")
    x = pd.DataFrame({"date": t.dt.tz_localize(None).dt.normalize(), "hour": t.dt.hour, "v": d.value})
    w = x.groupby(["date", "hour"]).v.mean().unstack().reindex(columns=range(24))
    return w.reindex(pd.date_range(w.index.min(), w.index.max()))


def afrr_check():
    """energinet's FI aFRR prices against fingrid's own, month by month. energinet's jul 2025 - jan 2026 changed on
    2-3 dec 2026 and stopped agreeing (and its volumes bought went to 5-9 times the need)"""
    d = pd.read_csv(RAW / "AfrrReservesNordic.csv.gz")
    fi = d[d.PriceArea == "FI"]
    fi = fi.set_index(pd.to_datetime(fi.TimeUTC, utc=True))
    lo, hi = pd.Timestamp(W0, tz="UTC"), pd.Timestamp(W1, tz="UTC") + pd.Timedelta(days=1)
    rows = []
    for col, i in FI_PRICE.items():
        f = pd.read_csv(RAW / f"fingrid_{i}.csv.gz", usecols=["startTime", "value"])
        f = f.groupby(pd.to_datetime(f.startTime, utc=True)).value.mean()
        j = pd.concat([fi[col], f], axis=1, join="inner").dropna()
        j = j[(j.index >= lo) & (j.index < hi)]
        ok = (j.iloc[:, 0] - j.iloc[:, 1]).abs() <= .011
        for m, g in ok.groupby(j.index.tz_convert(None).to_period("M")):
            rows.append({"price": col, "month": str(m), "hours": len(g), "agree": g.mean()})
    return pd.DataFrame(rows)


def weekly(s):
    """hourly values (danish time) to weekly means, weeks ending sunday"""
    s = s.sort_index()
    return s[(s.index >= W0) & (s.index < W1 + pd.Timedelta(days=1))].resample("W-SUN").mean()


def hourly(frame):
    """days x 24 frame to an hourly series"""
    s = frame.stack()
    s.index = pd.DatetimeIndex([d + pd.Timedelta(hours=h) for d, h in s.index])
    return s


def load():
    """weekly prices, and offered and bought MW for the six fcr series"""
    P, offered, bought = {}, {}, {}
    f = pd.read_csv(RAW / "FcrNdDK2.csv.gz")
    f = f[(f.AuctionType == "D-1 early") & (f.PriceArea == "SE3")]
    f.index = pd.to_datetime(f.HourDK)
    f = f[f.index >= MARGINAL]
    o = pd.read_csv(RAW / "supply" / "svk_fcr_offers.csv", parse_dates=["start_time_sweden"])
    o = o[o.auction_round == "fcrAuction1"]
    o["product"] = o.reserve_product.map({"FCRN": "FCR-N", "FCRD": "FCR-D"}) + \
        o.reserve_direction.map({"symmetric": "", "up": " up", "down": " down"})
    for k, p in SE_FCR.items():
        g = f[f.ProductName == k]
        P[f"{p} SE"] = weekly(g.PriceTotalEUR)
        bought[f"{p} SE"] = weekly(g.PurchasedVolumeTotal)
        x = o[o["product"] == p].set_index("start_time_sweden").volume   # swedish time = danish time
        offered[f"{p} SE"] = weekly(x[x.index >= MARGINAL])
    for p, (pi, vi, bi) in FI_FCR.items():
        pr, v, b = fingrid(pi), fingrid(vi), fingrid(bi)
        pr = pr.mask(v.reindex_like(pr) <= 0)   # nothing bought: not a price
        P[f"{p} FI"] = weekly(hourly(pr))
        bought[f"{p} FI"] = weekly(hourly(v))
        offered[f"{p} FI"] = weekly(hourly(b))
    d = pd.read_csv(RAW / "FcrDK1.csv.gz")
    P["FCR DK1"] = weekly(d.set_index(pd.to_datetime(d.HourDK)).FCRdk_EUR)
    for fn, tag, sides in [("AfrrReservesNordic.csv.gz", "aFRR", {"up": AFRR_UP, "down": AFRR_DOWN}),
                           ("mFRRCapacityMarket.csv.gz", "mFRR", {"up": ["DK1", "DK2"]})]:
        d = pd.read_csv(RAW / fn)
        d.index = pd.to_datetime(d.TimeDK)
        for side, areas in sides.items():
            for a in areas:
                P[f"{tag} {side} {a}"] = weekly(d[d.PriceArea == a][f"{side.capitalize()}PriceEUR"])
    return pd.DataFrame(P), pd.DataFrame(offered), pd.DataFrame(bought)


def group(s):
    if s.startswith("FCR-"):
        return "FCR " + s.split()[-1]
    return s if s == "FCR DK1" else " ".join(s.split()[:2])


def falls(Y):
    """one downward break in the mean of the log weekly price, least squares, at least 13 weeks on each side"""
    rows = []
    for c in Y:
        y = Y[c].dropna()
        v = y.to_numpy()
        best = None
        for k in range(SIDE, len(v) - SIDE):
            a, b = v[:k], v[k:]
            sse = ((a - a.mean()) ** 2).sum() + ((b - b.mean()) ** 2).sum()
            if b.mean() < a.mean() and (best is None or sse < best[0]):
                best = (sse, k)
        r = {"series": c, "group": group(c), "first week": y.index[0].date()}
        if best is None:
            rows.append({**r, "clear": False})
            continue
        sse, k = best
        before, after = np.median(v[max(0, k - 26):k]), np.median(v[k:k + 26])
        half = (before + after) / 2
        start = max([i for i in range(k) if v[i] >= before], default=k)   # last week at the old level
        below = np.flatnonzero(v[k:] < half)
        r2 = 1 - sse / ((v - v.mean()) ** 2).sum()
        rows.append({**r, "break": y.index[k].date(), "r2": r2, "clear": r2 >= CLEAR,
                     "before": np.exp(before), "after": np.exp(after), "now": np.exp(np.median(v[-26:])),
                     "fall": 1 - np.exp(after - before), "fall to now": 1 - np.exp(np.median(v[-26:]) - before),
                     "weeks to halfway": (k + below[0] - start) if len(below) else np.nan})
    return pd.DataFrame(rows)


def drops(Y):
    """every drop of 40% or more, at most one per series in 26 weeks: what was known when it was spotted, the price 4
    and 8 weeks on, and whether it was still there 13-26 weeks on"""
    base = Y.shift(4).rolling(26, min_periods=20).median()   # the 26 weeks before the last 4
    m4 = Y.rolling(4).mean()
    gap = m4 - base
    rows = []
    for c in Y:
        y, last, k = Y[c], None, 0
        for i in range(30, len(y) - 26):
            if gap[c].iloc[i] < DROP and (last is None or i - last >= 26):
                last = i
                pre = base[c].iloc[i]
                rows.append({"series": c, "group": group(c), "spotted": y.index[i].date(),
                             "depth": np.exp(gap[c].iloc[i]), "fall in 4 weeks": np.exp(y.iloc[i] - y.iloc[i - 4]),
                             "new low": bool(m4[c].iloc[i] < m4[c].iloc[:i - 3].min()), "earlier drops": k,
                             "others dropping": (gap.iloc[i].drop(c) < DROP).mean(),
                             "4 weeks on": np.exp(m4[c].iloc[i + 4] - pre), "8 weeks on": np.exp(m4[c].iloc[i + 8] - pre),
                             "later": np.exp(y.iloc[i + 13:i + 27].mean() - pre)})
                k += 1
    D = pd.DataFrame(rows)
    D["stayed"] = D.later < np.exp(DROP)
    return D


def auc(x, y):
    """chance that a drop that stayed has a higher x than one that came back (0.5: no help)"""
    r = pd.Series(x).rank().to_numpy()
    n1, n0 = y.sum(), (~y).sum()
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def tell(D):
    """how well each thing known when a drop is spotted sorts the drops that lasted from the ones that came back, all of
    them in one logit tested on months it did not see, and the price 4 and 8 weeks on"""
    y = D.stayed.to_numpy(bool)
    known = pd.DataFrame({"depth": -np.log(D.depth), "fall in 4 weeks": -np.log(D["fall in 4 weeks"]),
                          "new low": D["new low"].astype(float), "earlier drops": D["earlier drops"].astype(float),
                          "others dropping": D["others dropping"]})
    rows = [{"input": k, "auc": auc(v.to_numpy(), y)} for k, v in known.items()]
    X = sm.add_constant(pd.concat([known, pd.get_dummies(D.group, drop_first=True, dtype=float)], axis=1))
    month = pd.to_datetime(D.spotted).dt.to_period("M")
    p, p0 = np.full(len(D), np.nan), np.full(len(D), np.nan)
    for m in month.unique():   # drops in one month move together, so the whole month is left out
        te = (month == m).to_numpy()
        p[te] = sm.Logit(y[~te].astype(float), X[~te]).fit(disp=0, method="bfgs", maxiter=2000).predict(X[te])
        p0[te] = y[~te].mean()
    rows.append({"input": "all, one model", "auc": auc(p, y), "brier": np.mean((y - p) ** 2),
                 "brier same chance": np.mean((y - p0) ** 2), "same chance": y.mean()})
    for w in ("4 weeks on", "8 weeks on"):
        rows.append({"input": w, "auc": auc(-np.log(D[w]).to_numpy(), y)})
    return pd.DataFrame(rows)


def offers(F, O, B):
    """offered over bought MW, 26 weeks before and after each fcr break"""
    rows = []
    for _, r in F[F.series.isin(O.columns)].iterrows():
        t = pd.Timestamp(r["break"])
        x = (O[r.series] / B[r.series]).dropna()
        a, b = x[(x.index < t) & (x.index >= t - pd.Timedelta(weeks=26))], x[(x.index >= t) & (x.index < t + pd.Timedelta(weeks=26))]
        rows.append({"series": r.series, "break": r["break"], "before": a.mean(), "after": b.mean(), "weeks after": len(b)})
    return pd.DataFrame(rows)


def battery_cover(F, B):
    """swedish fcr: approved battery MW at the last point before the break and the first after, over MW bought"""
    a = pd.read_csv(SRC / "svk_prequalified.csv", parse_dates=["date"])
    a = a[a.kind == "storage"][["date", "product", "mw"]]
    rows = []
    for _, r in F[F.group == "FCR SE"].iterrows():
        p, t = r.series[:-3], pd.Timestamp(r["break"])
        x = a[a["product"] == p].sort_values("date")
        lo, hi = x[x.date <= t].iloc[-1], x[x.date > t].iloc[0]
        bought = B[r.series][B.index < t].tail(26).mean()
        rows.append({"series": r.series, "break": r["break"], "bought": bought, "date before": lo.date.date(),
                     "mw before": lo.mw, "date after": hi.date.date(), "mw after": hi.mw,
                     "cover before": lo.mw / bought, "cover after": hi.mw / bought})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    C = afrr_check()
    C.round(4).to_csv(OUT / "afrr_check.csv", index=False)
    bad = sorted(C[C.agree < .9].month.unique())
    if bad:
        raise SystemExit(f"energinet's aFRR prices for FI disagree with fingrid's in {', '.join(bad)}: not run")
    Y, O, B = load()
    assert Y.shape[1] == 33, Y.shape
    Y.round(4).to_csv(OUT / "weekly.csv", index_label="week")
    B.round(1).to_csv(OUT / "bought.csv", index_label="week")   # fcr MW bought, for tipping.py
    L = np.log(Y.clip(lower=.1))   # below 0.1 EUR set to 0.1
    F = falls(L)
    D = drops(L)
    outs = {"falls": F, "drops": D, "tell": tell(D), "offers": offers(F, O, B),
            "battery_cover": battery_cover(F, B)}
    pd.set_option("display.width", 250)
    for k, v in outs.items():
        v.round(4).to_csv(OUT / f"{k}.csv", index=False)
        print(k); print(v.round(3).to_string(index=False) if k != "drops" else f"{len(v)} drops, {v.stayed.sum()} stayed")


if __name__ == "__main__":
    main()
