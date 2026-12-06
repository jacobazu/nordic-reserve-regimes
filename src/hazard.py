"""Can a fall be predicted? The market-month table: each market's first fall (monthly rule), its wave and flags, and
what was known at the end of each month (prices, early-warning signs, price over what a battery gives up, battery
share of MW bought). Reads results/cliffs, results/tipping and sources, writes results/hazard. Runs after tipping.py.
    python src/hazard.py
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

sys.path.insert(0, str(Path(__file__).parent))
from tipping import region, zone  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CL, TP, SRC, OUT = ROOT / "results" / "cliffs", ROOT / "results" / "tipping", ROOT / "sources", ROOT / "results" / "hazard"
RAW = ROOT / "data" / "raw"
MARGINAL = pd.Timestamp("2024-02-05")   # first full week of marginal prices for swedish fcr, as cliffs.py
SE_FCR = {"FCR-N": "FCR-N", "FCR-D upp": "FCR-D up", "FCR-D ned": "FCR-D down"}
END = pd.Timestamp(os.environ.get("CLIFFS_END", "2026-11-22"))
LAST = END.to_period("M") - int(END != END + pd.offsets.MonthEnd(0))   # last full month
HALF, STAY, AHEAD = .5, .6, 6     # a fall: price at most half the reference, the next 6 months at most 0.6 of it
REF_MIN, REF_MAX = 4, 12          # months in the reference
WAVE = 3                          # falls within 3 months, same region and family: one wave
NEW, RULE = 6, 2                  # flags: first 6 months of a market, 2 months around a rule change
LAG = 3                           # registers (britain, germany) taken as public 3 months on
NORDIC = {"Sweden", "Finland", "Norway", "Denmark"}
DROP = {"mFRR up SE", "mFRR down SE"}   # sums of the four zones


def family(s):
    return "GB dynamic" if s.endswith(" GB") else s.split()[0].split("-")[0]


def se_fcr_before():
    """swedish fcr from jan 2022 to the switch to marginal prices (pay-as-bid), the same energinet series cliffs.py uses after it"""
    f = pd.read_csv(RAW / "FcrNdDK2.csv.gz")
    f = f[(f.AuctionType == "D-1 early") & (f.PriceArea == "SE3")]
    f.index = pd.to_datetime(f.HourDK)
    f = f[f.index < MARGINAL]
    P, Q = {}, {}
    for k, p in SE_FCR.items():
        g = f[f.ProductName == k]
        w = g.assign(pq=g.PriceTotalEUR * g.PurchasedVolumeTotal).resample("W-SUN").agg({"pq": "sum", "PurchasedVolumeTotal": ["sum", "mean"]})
        P[f"{p} SE"] = w[("pq", "sum")] / w[("PurchasedVolumeTotal", "sum")]
        Q[f"{p} SE"] = w[("PurchasedVolumeTotal", "mean")]
    return pd.DataFrame(P), pd.DataFrame(Q)


def load():
    W = pd.concat([pd.read_csv(CL / "weekly.csv", index_col=0, parse_dates=True),
                   pd.read_csv(TP / "weekly.csv", index_col=0, parse_dates=True)], axis=1, sort=True)
    V = pd.concat([pd.read_csv(CL / "bought.csv", index_col=0, parse_dates=True),
                   pd.read_csv(TP / "bought.csv", index_col=0, parse_dates=True)], axis=1, sort=True)
    W, V = W.loc[:, ~W.columns.duplicated()].drop(columns=list(DROP)), V.loc[:, ~V.columns.duplicated()]
    Pb, Qb = se_fcr_before()
    W, V = W.combine_first(Pb), V.combine_first(Qb)   # only weeks cliffs.py does not have
    W = W[W.index <= END]
    G = pd.read_csv(TP / "give_up.csv", index_col=0, parse_dates=True)
    return W, V, G


def monthly(p, q):
    """volume-weighted where volumes are given"""
    x = pd.DataFrame({"p": p, "q": q.reindex(p.index) if q is not None else 1.0}).dropna(subset=["p"])
    x["q"] = x.q.fillna(x.q.mean() if x.q.notna().any() else 1.0)
    x["m"] = x.index.to_period("M")
    g = x.assign(pq=x.p * x.q).groupby("m")
    return (g.pq.sum() / g.q.sum()).clip(lower=.1)


def falls_of(m):
    """every fall: p_t <= 0.5 R_t and mean(p_t+1..t+6) <= 0.6 R_t, R_t the median of up to 12 months before since the
    market (re)entered; after a fall the reference starts again the month after it. also the months at risk"""
    m = m[m.index <= LAST]
    found, risk, start, k = [], [], 0, REF_MIN
    while k < len(m) - AHEAD:
        R = m.iloc[max(start, k - REF_MAX):k].median()
        if m.iloc[k] <= HALF * R and m.iloc[k + 1:k + 1 + AHEAD].mean() <= STAY * R:
            found.append((m.index[k], R, m.iloc[k]))
            start = k + 1
            k = start + REF_MIN
        else:
            risk.append(k)
            k += 1
    risk += list(range(max(k, start + REF_MIN), len(m)))   # at risk, outcome not known yet
    return found, risk


# battery counts: (date counted, date first public, MW)

def counts():
    v = pd.read_csv(SRC / "battery_vintages.csv", parse_dates=["counted", "first seen"])
    out = {}
    for (c, p), g in v.groupby(["country", "product"]):
        out[(c, p)] = pd.DataFrame({"counted": g.counted, "seen": g["first seen"], "mw": g.mw}).sort_values("counted")
    for name, f, shift in (("GB", "britain_batteries.csv", 0), ("DE", "germany_batteries.csv", -1)):
        x = pd.read_csv(TP / f, parse_dates=["month"])
        at = x.month + pd.offsets.MonthEnd(0) if shift == 0 else x.month   # britain: fleet at month end; germany: on the 1st
        out[(name, "fleet")] = pd.DataFrame({"counted": at, "seen": at + pd.DateOffset(months=LAG), "mw": x.mw})
    return out


def which(s):
    a = s.split()
    if s.endswith(" GB"):
        return ("GB", "fleet")
    if s == "FCR DE":
        return ("DE", "fleet")
    if a[-1] in ("SE", "FI") and a[0].startswith("FCR-"):
        return (a[-1], " ".join(a[:-1]))
    if a[0] == "mFRR" and a[-1].startswith("SE"):
        return ("SE", f"mFRR {a[1]}")
    return None


def latest(c, e, by):
    x = c[c[by] <= e]
    return x.mw.iloc[-1] if len(x) else np.nan


def bought(s, V, e):
    if s.endswith(" GB"):
        cols = [c for c in V if c.endswith(" GB")]
    elif s.startswith("mFRR") and s.split()[-1].startswith("SE"):
        cols = [f"mFRR {s.split()[1]} SE"]
    else:
        cols = [s]
    w = V[cols][(V.index <= e) & (V.index > e - pd.Timedelta(weeks=13))]
    t = w.mean().sum(min_count=1)
    return t if t > 0 else np.nan


# early-warning signs from the weekly log price

def warning(lp):
    v = lp.rolling(26, min_periods=13).var()
    a = lp.rolling(26, min_periods=13).apply(lambda x: pd.Series(x).autocorr(1), raw=True)

    def trend(s):
        return s.rolling(26, min_periods=13).apply(lambda x: kendalltau(np.arange(len(x)), x, nan_policy="omit")[0], raw=True)
    return v, trend(v), trend(a)


def rules():
    r = pd.read_csv(SRC / "rule_changes.csv", parse_dates=["date"])
    return [(d.to_period("M"), p) for d, p in zip(r.date, r.products)]


def ruled(s, t, R):
    if region(s) not in NORDIC:
        return False
    for m, p in R:
        hit = p == "all" or s.startswith(p) or any(s.startswith(k) for k in p.split() if k != "FCR")
        if hit and abs((t - m).n) <= RULE:
            return True
    return False


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    W, V, G = load()
    C, R = counts(), rules()
    BP = pd.read_csv(TP / "falls.csv", parse_dates=["break"]).drop_duplicates("series").set_index("series")
    rows, falls = [], []
    for s in W:
        p = W[s].dropna()
        if len(p) < 13:
            continue
        q = V[s] if s in V else None
        m = monthly(p, q)
        found, risk = falls_of(m)
        first = m.index[0]
        reg, fam = region(s), family(s)
        b = BP.loc[s] if s in BP.index and bool(BP.loc[s, "clear"]) else None
        Ts = [T for T, _, _ in found]
        for j, (T, ref, pt) in enumerate(found, 1):
            falls.append({"series": s, "region": reg, "family": fam, "first month": str(first), "fall": j, "fell": str(T),
                          "reference": ref, "price then": pt, "new market": (T - first).n < NEW, "rule change": ruled(s, T, R),
                          "break": str(b["break"].to_period("M")) if b is not None else "",
                          "is the break": b is not None and abs((T - b["break"].to_period("M")).n) <= 2})
        if not found:
            falls.append({"series": s, "region": reg, "family": fam, "first month": str(first), "fall": 0, "fell": "",
                          "break": str(b["break"].to_period("M")) if b is not None else "", "is the break": False})

        lp = np.log(p.clip(lower=.1))
        var, vtrend, atrend = warning(lp)
        z = zone(s)
        g = G[z].dropna() if z in G else pd.Series(dtype=float)
        key = which(s)
        lab = LAST - AHEAD   # last month whose own fall label is known
        for k in risk:
            t = m.index[k]
            ys = {}
            for h in (3, 6, 12):
                if any(t < T <= t + h for T in Ts):
                    ys[f"y{h}"] = 1
                elif t + h <= lab:
                    ys[f"y{h}"] = 0
                else:
                    ys[f"y{h}"] = np.nan
            if all(pd.isna(v) for v in ys.values()):
                continue
            e = t.to_timestamp(how="end").normalize()
            back = m.iloc[max(0, k - 11):k + 1]
            r = {"series": s, "region": reg, "family": fam, "month": str(t), "price": m.iloc[k],
                 "change 3m": np.log(m.iloc[k] / m.iloc[k - 3]) if k >= 3 else np.nan,
                 "from 12m high": np.log(m.iloc[k] / back.max()),
                 "variance": var[var.index <= e].iloc[-1] if (var.index <= e).any() else np.nan,
                 "variance trend": vtrend[vtrend.index <= e].iloc[-1] if (vtrend.index <= e).any() else np.nan,
                 "autocorrelation trend": atrend[atrend.index <= e].iloc[-1] if (atrend.index <= e).any() else np.nan}
            pw, gw = p[(p.index <= e) & (p.index > e - pd.Timedelta(weeks=13))], g[(g.index <= e) & (g.index > e - pd.Timedelta(weeks=13))]
            r["headroom"] = np.log(max(pw.mean(), .1) / gw.mean()) if len(pw) and len(gw) and gw.mean() > 0 else np.nan
            if key in C:
                qb = bought(s, V, e)
                for by, name in (("seen", "share"), ("counted", "share counted")):
                    r[name] = latest(C[key], e, by) / qb
                    e12 = e - pd.DateOffset(months=12)
                    r[name + " 12m ago"] = latest(C[key], e12, by) / bought(s, V, e12)
            rows.append(r | ys)

    F = pd.DataFrame(falls)
    X = pd.DataFrame(rows)
    for c in ("share", "share counted"):
        X[f"log {c}"] = np.log(X[c].clip(lower=.01))
        X[f"{c} growth"] = X[f"log {c}"] - np.log(X[f"{c} 12m ago"].clip(lower=.01))

    # waves: same region and family, starting within 3 months of the last fall in the wave
    F["wave"] = ""
    for (reg, fam), g in F[F.fell != ""].groupby(["region", "family"]):
        g = g.assign(t=g.fell.map(lambda x: pd.Period(x, "M"))).sort_values("t")
        k, last = 0, None
        for i, t in zip(g.index, g.t):
            if last is None or (t - last).n > WAVE:
                k += 1
                start = t
            F.loc[i, "wave"] = f"{reg} {fam} {start}"
            last = t
    # each row: its group (left out together) and the wave of the fall that follows within 6 months
    X["group"] = X.region + " " + X.family
    nxt = F[F.fell != ""].assign(t=lambda d: d.fell.map(lambda x: pd.Period(x, "M")))
    X["wave"] = [next((w for t2, w in zip(g.t, g.wave) if pd.Period(mo, "M") < t2 <= pd.Period(mo, "M") + AHEAD), "")
                 for (se, mo), g in ((r, nxt[nxt.series == r[0]]) for r in zip(X.series, X.month))]

    F.round(4).to_csv(OUT / "falls.csv", index=False)
    X.round(4).to_csv(OUT / "rows.csv", index=False)

    pd.set_option("display.width", 220)
    fell = F[F.fell != ""]
    lab = X[X.y6.notna()]
    print(f"{F.series.nunique()} markets, {len(fell)} falls by the rule in {fell.wave.nunique()} waves "
          f"({fell.series.nunique()} markets fell at least once); {len(X)} months at risk, {len(lab)} labelled for 6 months")
    bp = F[F["break"] != ""].drop_duplicates("series")
    hit = F[F["is the break"].astype(bool)].series.nunique()
    print(f"Bai-Perron clear falls matched by a fall within 2 months: {hit} of {len(bp)}")
    print(f"flagged: new market {int(fell['new market'].sum())}, rule change {int(fell['rule change'].sum())}")
    print(fell.groupby(["region", "family"]).agg(falls=("series", "size"), waves=("wave", "nunique")).to_string())
    w = lab[lab.share.notna()]
    ev = w[w.y6 == 1]
    print(f"with a battery share: {w.series.nunique()} markets, {len(w)} labelled months, falls ahead in "
          f"{ev.wave.nunique()} waves: {sorted(ev.wave.unique())}")
    print(w.groupby("series").agg(first=("month", "min"), last=("month", "max"), months=("month", "size"),
                                  months_y1=("y6", "sum"), share_first=("share", "first"),
                                  share_last=("share", "last")).round(2).to_string())

if __name__ == "__main__":
    main()
