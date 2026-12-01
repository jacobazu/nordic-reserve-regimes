"""The live test scored once, on 1 Jun 2027 (RULES.md, live sections). Same questions and scaling as rounds 1 and 2.
Forecasts from forecasts/live, real prices from data/panel.csv.gz. Writes results/live/
    START=2026-11-01 END=2027-06-01 python src/download.py --fresh --live && python src/panel.py
    python src/live_eval.py
    R2_DIR=all_nla python src/live_eval.py scores     the same scores for a merged backtest
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("R2_DIR", "live")   # round2_eval works in this folder of results/
sys.path.insert(0, str(Path(__file__).parent))
import battery  # noqa: E402
import gate  # noqa: E402
import round2_eval as E  # noqa: E402
from evaluate import GROUPS  # noqa: E402
from explore import SERIES  # noqa: E402
from models import QS, series  # noqa: E402
from stats import dm, holm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LIVE, OUT = ROOT / "forecasts" / "live", E.OUT
FIRST, LAST = map(pd.Timestamp, os.environ.get("LIVE_DAYS", "2026-11-30 2027-05-31").split())
JUDGE = pd.Timestamp("2027-06-01")
FCR = ["FCR-N", "FCR-D up", "FCR-D down"]   # their auction closes 00:30 on D-1


def saved():
    """days that count, and which of them were saved before the fcr-n/d auction"""
    s = pd.read_csv(LIVE / "saved.csv", parse_dates=["day"]).set_index("day")
    return s[(s.index >= FIRST) & (s.index <= LAST)]


def grid(x, col, days):
    return x.pivot(index="date", columns="hour", values=col).reindex(index=days, columns=range(24)).to_numpy(float)


def merge():
    """live files to the form round 2 is scored in: one file per series, a column per model"""
    OUT.mkdir(parents=True, exist_ok=True)
    s = saved()
    X = pd.concat([pd.read_csv(LIVE / f"{d:%Y-%m-%d}.csv.gz", parse_dates=["date"]) for d in s.index], ignore_index=True)
    panel = pd.read_csv(ROOT / "data" / "panel.csv.gz", parse_dates=["time", "date"])
    days = pd.date_range(FIRST, LAST)   # a missed day stays as a gap
    for product, area in SERIES:
        n = E.name(product, area)
        ok = s.index[s["before fcr"].astype(bool)] if product in FCR else s.index
        x = X[(X.series == n) & X.date.isin(ok)]
        P, _ = series(panel, product, area)
        real = P.reindex(days).to_numpy(float)
        y = np.arcsinh(np.clip(real, 0, None))
        out = pd.DataFrame({"date": np.repeat(days, 24), "hour": np.tile(np.arange(24), len(days)), "real": real.ravel()})
        Q = {}
        for m in E.R1 + E.CANDIDATES + E.CHECKS:
            r = x[x.model == m]
            if r.empty:
                continue
            q = np.stack([grid(r, f"q{t}", days) for t in QS], 2)
            if m in E.R1:
                M = grid(r, "mean", days)
            elif np.isfinite(q).any():   # its own quantiles, the johnson su network's too
                M = q.mean(2)
            else:                        # a point model: its own live errors over the last 28 days
                M, q = E.from_points(grid(r, "z", days), y)
            out[m], Q[m] = M.ravel(), q.reshape(-1, len(QS))
        have = [m for m in E.ALL_AVG if m in out]
        for label, ms in [("all models", have), ("all models, no jsu", [m for m in have if m != "PyTorch distribution"])]:
            out[label] = out[ms].mean(axis=1, skipna=False)
            Q[label] = np.mean([Q[m] for m in ms], 0)
        out.to_csv(OUT / f"forecasts_{n}.csv.gz", index=False)
        np.savez_compressed(OUT / f"quantiles_{n}.npz", **Q)
    print(len(s), "saved days,", int(s["before fcr"].astype(bool).sum()), "before the fcr-n/d auction", flush=True)


def round1(L, tag):
    """Q1-Q6 of round 1, asked as there"""
    mfrr = [s for s in SERIES if s[0] == "mFRR up"]
    ask = [("Q1", "LEAR", "yesterday", "mse", None), ("Q1", "LEAR", "yesterday", "crps", None),
           ("Q2", "regime 3", "LEAR", "crps", None), ("Q2", "LEAR + regime", "LEAR", "crps", None),
           ("Q3", "regime 3", "LEAR", "crps", mfrr), ("Q4", "LEAR-X", "LEAR", "crps", None),
           ("Q4", "LEAR-X", "LEAR", "mse", None), ("Q5", "combination", "LEAR", "crps", None),
           ("Q5", "combination", "LEAR", "mse", None)]
    q = []
    for name, a, b, loss, ser in ask:
        w = E.pooled(L, loss, ser)
        st, p, n = dm(w[a].to_numpy(), w[b].to_numpy())
        q.append({"question": name, "a": a, "b": b, "loss": loss, "days": n, "a / b": w[a].mean() / w[b].mean(),
                  "dm stat": st, "p (a better)": p})
    w = money()
    st, p, n = dm(-w["LEAR"].to_numpy(), -w["yesterday"].to_numpy())
    q.append({"question": "Q6", "a": "LEAR", "b": "yesterday", "loss": "battery eur", "days": n,
              "a / b": w["LEAR"].mean() / w["yesterday"].mean(), "dm stat": st, "p (a better)": p})
    q = pd.DataFrame(q)
    q["p holm"] = q.groupby(["question", "loss"])["p (a better)"].transform(holm)
    q.round(4).to_csv(OUT / f"questions_round1{tag}.csv", index=False)
    return q


def money():
    """battery euros a day over perfect foresight's mean, averaged over the areas"""
    b = pd.read_csv(OUT / "battery_days.csv.gz", parse_dates=["date"])
    w = b[b.model != "TabPFN"].pivot_table(index=["area", "date"], columns="model", values="eur").dropna()
    return w.div(w.groupby(level=0)["perfect foresight"].transform("mean"), axis=0).groupby(level=1).mean()


def bands():
    """how often the real price falls in the 50% and 90% range: per series, then the median per group"""
    rows = []
    for product, area in SERIES:
        n = E.name(product, area)
        df = pd.read_csv(OUT / f"forecasts_{n}.csv.gz")
        Q = {m: q for m, q in np.load(OUT / f"quantiles_{n}.npz").items() if np.isfinite(q).any()}
        y = df.real.to_numpy()
        ok = np.isfinite(y) & np.all([np.isfinite(q).all(1) for m, q in Q.items() if m not in E.NOT_DAILY], 0)
        g = next(k for k, v in GROUPS.items() if product in v)
        rows += [{"group": g, "model": m, "in 90% band": np.mean((q[ok][:, 0] <= y[ok]) & (y[ok] <= q[ok][:, -1])),
                  "in 50% band": np.mean((q[ok][:, 4] <= y[ok]) & (y[ok] <= q[ok][:, 14]))}
                 for m, q in Q.items() if m not in E.NOT_DAILY]
    pd.DataFrame(rows).groupby(["group", "model"]).median().round(3).reset_index().to_csv(OUT / "bands_drop.csv", index=False)


def scores():
    sys.argv = ["", OUT.name]
    battery.main()
    sys.argv = ["", "score"]
    E.main()
    have = set(pd.read_csv(OUT / "scores_drop.csv").model)
    L = E.losses([m for m in E.R1 + E.CANDIDATES + ["all models"] + E.CHECKS if m in have])
    drop = (L["product"] == E.DROP[0]) & (L.area == E.DROP[1])
    print(round1(L[~drop], "_drop").round(3).to_string(index=False))
    round1(L, "")
    w = money()
    rows = []
    for m in w.columns.drop("LEAR"):
        st, p, n = dm(-w[m].to_numpy(), -w["LEAR"].to_numpy())
        rows.append({"model": m, "days": n, "share of perfect foresight": w[m].mean(), "vs LEAR": w[m].mean() / w["LEAR"].mean(),
                     "p (earns more than LEAR)": p})
    pd.DataFrame(rows).round(4).to_csv(OUT / "battery_vs_lear.csv", index=False)
    bands()


def main():
    if "scores" in sys.argv:
        return scores()
    if gate.now_dk() < JUDGE and "LIVE_TEST" not in os.environ:
        return print("locked until", JUDGE.date())
    if (OUT / "questions_round1.csv").exists() and "LIVE_TEST" not in os.environ:
        return print("already judged")
    merge()
    scores()


if __name__ == "__main__":
    main()
