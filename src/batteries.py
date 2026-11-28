"""Do batteries explain where capacity prices went? Daily log price per product (areas averaged) on day-ahead level
and spread, weekday, calendar month and market rule changes, with and without log battery MW. Fit up to 30 Apr 2026,
then forecast the test days with real battery MW (a forecast given batteries, not of them). Battery MW: Swedish
batteries prequalified for FCR-D up, sources/battery_mw.csv (tso year-end points, straight lines, flat after).
    python src/batteries.py [explore|test]
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from inputs import day_ahead  # noqa: E402
from stats import dm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIT_END = pd.Timestamp("2026-04-30")
WINDOWS = {"explore": ("2025-11-01", "2026-04-30"), "test": ("2026-05-01", "2026-11-25"),
           "test_nla": ("2026-05-01", "2026-11-25")}
# in explore the last six months are held out of the fit, to try the method without touching the test window

NORDIC_AFRR = ["DK2", "FI", "NO1", "NO2", "NO3", "NO4", "NO5", "SE1", "SE2", "SE3", "SE4"]   # dk1 joined late
PRODUCTS = {"FCR-N": ["SE3"], "FCR-D up": ["SE3"], "FCR-D down": ["SE3"], "aFRR up": NORDIC_AFRR,
            "aFRR down": NORDIC_AFRR, "mFRR up": ["DK1", "DK2"], "FCR": ["DK1"]}
FCR = ["FCR-N", "FCR-D up", "FCR-D down"]
AFRR = ["aFRR up", "aFRR down"]
# market rule changes (step from the date), sources in sources/rule_changes.csv
RULES = [("15-min imbalance", "2023-05-22", "all"), ("mfrr eam, afrr all hours", "2025-03-03", "all"),
         ("15-min day-ahead", "2025-10-01", "all"), ("new fcr requirements", "2023-09-01", FCR),
         ("svk fcr marginal price", "2024-02-01", FCR), ("picasso dk2", "2024-10-18", AFRR),
         ("picasso fi", "2025-03-28", AFRR), ("nordic mfrr cm", "2024-11-19", ["mFRR up"]),
         ("dk1 own lfc area", "2022-09-07", ["FCR"])]
MW = ("SE", "battery prequalified FCR-D up")   # tso year-end points, flat after the last one
CUT = {"FCR-D up": "2026-08-31"}   # static fcr-d up cap from sep 2026, not in the fit: also shown without it


def battery_mw(days):
    s = pd.read_csv(ROOT / "sources" / "battery_mw.csv", parse_dates=["date"])
    x = s[(s.country == MW[0]) & (s.measure == MW[1])].groupby("date").mw.mean().sort_index()
    x = x.reindex(x.index.union(days)).interpolate("time").ffill().bfill()
    return x.reindex(days)


def daily(panel, product, areas):
    x = panel[(panel["product"] == product) & panel.area.isin(areas) & (panel.price > 0)]
    d = x.groupby(["area", "date"]).price.mean().unstack(0)
    return np.log(d).mean(axis=1)   # mean over areas of log daily price


def design(days, product, da, mw):
    X = pd.DataFrame(index=days)
    X["const"] = 1.0
    n = da["nordic"].shift(1, freq="D") if os.environ.get("NO_LOOKAHEAD") else da["nordic"]   # d-1: known before the auction
    X["log da level"] = np.log(n.mean(axis=1).reindex(days).clip(lower=1))
    X["log da spread"] = np.log((n.max(axis=1) - n.min(axis=1)).reindex(days).clip(lower=1))
    for k in range(1, 7):
        X[f"weekday {k}"] = (days.dayofweek == k).astype(float)
    for k in range(2, 13):
        X[f"month {k}"] = (days.month == k).astype(float)
    for name, date, which in RULES:
        if which == "all" or product in which:
            X[name] = (days >= pd.Timestamp(date)).astype(float)
    X["log battery mw"] = np.log(mw.reindex(days).to_numpy())
    return X


def main():
    window = sys.argv[1] if len(sys.argv) > 1 else "explore"
    t0, t1 = map(pd.Timestamp, WINDOWS[window])
    fit_end = t0 - pd.Timedelta(days=1)
    out = ROOT / "results" / window
    out.mkdir(parents=True, exist_ok=True)
    panel = pd.read_csv(ROOT / "data" / "panel.csv.gz", parse_dates=["date"])
    da = day_ahead()
    rows, days_out = [], []
    for product, areas in PRODUCTS.items():
        y = daily(panel, product, areas)
        days = y.index[y.notna()]
        X = design(pd.DatetimeIndex(days), product, da, battery_mw(pd.DatetimeIndex(days)))
        ok = X.notna().all(axis=1) & y.reindex(days).notna().to_numpy()
        X, yy = X[ok], y.reindex(days)[ok.to_numpy()]
        fit = X.index <= fit_end
        test = (X.index >= t0) & (X.index <= t1)
        X = X.loc[:, X[fit].std() > 0].assign(const=1.0)   # rule steps not yet seen in the fit drop out
        res = {}
        for name, cols in [("with batteries", list(X.columns)),
                           ("without batteries", [c for c in X.columns if c != "log battery mw"])]:
            A = X[cols].to_numpy()
            b, *_ = np.linalg.lstsq(A[fit], yy[fit].to_numpy(), rcond=None)
            e = yy[test].to_numpy() - A[test] @ b
            res[name] = e
            if name == "with batteries":
                beta = b[cols.index("log battery mw")]
            days_out += [{"product": product, "date": d, "model": name, "error": v} for d, v in zip(X.index[test], e)]
        cuts = [(product, np.ones(int(test.sum()), bool))]
        if product in CUT:
            cuts.append((f"{product} (to {CUT[product]})", X.index[test] <= pd.Timestamp(CUT[product])))
        for label, keep in cuts:
            ew, eo = res["with batteries"][keep], res["without batteries"][keep]
            s, p, n = dm(ew ** 2, eo ** 2)
            rows.append({"product": label, "fit days": int(fit.sum()), "test days": n,
                         "battery effect (log price per log mw)": beta,
                         "rmse with": np.sqrt(np.mean(ew ** 2)), "rmse without": np.sqrt(np.mean(eo ** 2)),
                         "dm stat": s, "p (with better)": p})
    r = pd.DataFrame(rows)
    r.round(4).to_csv(out / "batteries.csv", index=False)
    pd.DataFrame(days_out).to_csv(out / "batteries_days.csv.gz", index=False)
    print(r.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
