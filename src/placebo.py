"""Placebo for the battery effect (Q7), run after the fact on 1 Dec 2026: the same regression with a straight line in
place of battery MW, and two flat guesses. If a line does as well, the battery term only follows time.
    NO_LOOKAHEAD=1 python src/placebo.py        results/placebo/scores.csv, corr.csv
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("NO_LOOKAHEAD", "1")
sys.path.insert(0, str(Path(__file__).parent))
from batteries import PRODUCTS, ROOT, WINDOWS, battery_mw, daily, design  # noqa: E402
from inputs import day_ahead  # noqa: E402
from stats import dm  # noqa: E402

OUT = ROOT / "results" / "placebo"


def main():
    t0, t1 = map(pd.Timestamp, WINDOWS["test_nla"])
    panel, da = pd.read_csv(ROOT / "data" / "panel.csv.gz", parse_dates=["date"]), day_ahead()
    rows, corr = [], []
    for product in ("FCR-N", "FCR-D up", "FCR-D down"):
        y = daily(panel, product, PRODUCTS[product])
        days = pd.DatetimeIndex(y.index[y.notna()])
        X = design(days, product, da, battery_mw(days)).dropna()
        yy = y.reindex(X.index)
        fit, test = X.index < t0, (X.index >= t0) & (X.index <= t1)
        X = X.loc[:, X[fit].std() > 0].assign(const=1.0)
        base = X.drop(columns="log battery mw").to_numpy()
        year = (X.index - X.index[0]).days.to_numpy() / 365.25
        flat = np.minimum(year, year[X.index <= "2025-12-31"].max())   # battery mw is flat from then too
        terms = {"no battery": [], "battery MW": [X["log battery mw"].to_numpy()], "straight line": [year],
                 "line, flat from 2026": [flat]}
        err = {}
        for k, add in terms.items():
            A = np.column_stack([base] + add)
            b = np.linalg.lstsq(A[fit], yy[fit].to_numpy(), rcond=None)[0]
            err[k] = yy[test].to_numpy() - A[test] @ b
        for k, n in (("mean of the last 28 days", 28), ("mean of the last year", 365)):
            err[k] = yy[test].to_numpy() - yy[fit].iloc[-n:].mean()
        for k, e in err.items():
            p = np.nan if k == "battery MW" else dm(err["battery MW"] ** 2, e ** 2)[1]
            rows.append({"product": product, "model": k, "days": int(test.sum()), "rmse (log)": np.sqrt(np.mean(e ** 2)),
                         "p battery better": p})
        corr.append({"product": product, "corr of log battery MW and a line": np.corrcoef(X["log battery mw"][fit], year[fit])[0, 1]})
    OUT.mkdir(parents=True, exist_ok=True)
    r = pd.DataFrame(rows).round(4)
    r.to_csv(OUT / "scores.csv", index=False)
    pd.DataFrame(corr).round(4).to_csv(OUT / "corr.csv", index=False)
    print(r.to_string(index=False)); print(pd.DataFrame(corr).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
