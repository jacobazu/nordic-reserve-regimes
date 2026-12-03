"""Round 2 (RULES.md): raw outputs to forecasts and quantiles, merged with round 1, then the round 2 questions.
    python src/round2_eval.py merge      results/round2/forecasts_*.csv.gz, quantiles_*.npz (git-ignored)
    python src/round2_eval.py score      results/round2/scores.csv, questions.csv, per_series.csv, mcs.csv, tabpfn.csv
    python src/round2_eval.py days       results/round2/days.csv.gz, the combination and the real price, for the page
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from evaluate import GROUPS  # noqa: E402
from explore import SERIES, crps  # noqa: E402
from models import QS  # noqa: E402
from stats import dm, holm, mcs  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / os.environ.get("R2_DIR", "round2")
R1_DIR = ROOT / "results" / os.environ.get("R1_DIR", "test")
SCORE, END = pd.Timestamp("2026-05-01"), pd.Timestamp("2026-11-25")
R1 = ["yesterday", "last week", "7-day mean", "LEAR", "LEAR-X", "two-part", "regime", "regime tvtp", "regime 3",
      "LEAR + regime", "combination"]
CANDIDATES = ["BMT-X", "XGBoost-X", "R network", "PyTorch network", "PyTorch warm start", "PyTorch distribution",
              "Chronos-2", "TabPFN"]
CHECKS = ["Chronos-2 prices only", "Timestral", "all models, no jsu"]
ALL_AVG = ["LEAR", "LEAR-X", "regime", "regime tvtp", "regime 3", "LEAR + regime", "BMT-X", "XGBoost-X",
           "R network", "PyTorch network", "PyTorch warm start", "PyTorch distribution", "Chronos-2"]
NOT_DAILY = ["TabPFN"]   # every 7th day only
DROP = ("aFRR down", "DK1")


def name(p, a):
    return f"{p.replace(' ', '_')}_{a}"


def from_points(z, y):
    """z, y: days x 24 asinh. quantiles and mean from the model's own errors over the 28 days before each day"""
    n = len(z)
    Q, M = np.full((n, 24, len(QS)), np.nan), np.full((n, 24), np.nan)
    e = y - z
    for i in range(n):
        past = e[max(0, i - 28):i].ravel()
        past = past[np.isfinite(past)]
        if len(past) < 24 * 7 or not np.isfinite(z[i]).all():
            continue
        Q[i] = np.sinh(z[i][:, None] + np.quantile(past, QS)[None, :])
        M[i] = np.sinh(z[i][:, None] + past[None, :]).mean(1)
    return M, Q


def merge():
    for product, area in SERIES:
        s = name(product, area)
        des = pd.read_csv(OUT / "design" / f"{s}.csv.gz", parse_dates=["date"]).set_index("date")
        y_all = des[[f"y_h{h}" for h in range(24)]]
        r1 = pd.read_csv(R1_DIR / f"forecasts_{s}.csv.gz", parse_dates=["date"])
        q1 = dict(np.load(R1_DIR / f"quantiles_{s}.npz"))
        days = pd.DatetimeIndex(sorted(r1.date.unique()))
        out = r1[["date", "hour", "real"] + R1].copy()
        Q = {m: q1[m] for m in R1 if m in q1}
        for m in CANDIDATES + CHECKS:
            f = OUT / "raw" / m / f"{s}.csv.gz"
            if not f.exists():
                print("missing", m, s); continue
            r = pd.read_csv(f, parse_dates=["date"]).set_index("date").sort_index()
            if "q0.05_0" not in r:   # point model in asinh. until 1 dec 2026 the johnson su network came here too (RULES.md)
                z = r[[f"z{h}" for h in range(24)]]
                ix = z.index
                M, Qm = from_points(z.to_numpy(), y_all.reindex(ix).to_numpy())
                M, Qm = pd.DataFrame(M, index=ix).reindex(days).to_numpy(), \
                    np.stack([pd.DataFrame(Qm[:, :, k], index=ix).reindex(days).to_numpy() for k in range(len(QS))], 2)
            else:           # quantiles in prices
                Qm = np.stack([r[[f"q{t}_{h}" for h in range(24)]].reindex(days).to_numpy() for t in QS], 2)
                M = Qm.mean(2)
            out[m] = M.ravel()
            Q[m] = Qm.reshape(-1, len(QS))
        have = [m for m in ALL_AVG if m in out]
        out["all models"] = out[have].mean(1, skipna=False)
        Q["all models"] = np.mean([Q[m] for m in have], 0)
        h2 = [m for m in have if m != "PyTorch distribution"]   # check after the run, RULES.md
        out["all models, no jsu"] = out[h2].mean(1, skipna=False)
        Q["all models, no jsu"] = np.mean([Q[m] for m in h2], 0)
        out.to_csv(OUT / f"forecasts_{s}.csv.gz", index=False)
        np.savez_compressed(OUT / f"quantiles_{s}.npz", **Q)
    print("merged")


def days():
    """every day and hour: the combination's mean and ranges, yesterday's price and the real one"""
    out = []
    for product, area in SERIES:
        s = name(product, area)
        x = pd.read_csv(OUT / f"forecasts_{s}.csv.gz", usecols=["date", "hour", "real", "yesterday", "combination"])
        Q = np.load(OUT / f"quantiles_{s}.npz")["combination"]
        x = x.rename(columns={"combination": "mean"})
        for t in (0.05, 0.25, 0.75, 0.95):
            x[f"q{t}"] = Q[:, int(np.flatnonzero(np.isclose(QS, t))[0])]
        out.append(x.assign(series=s))
    x = pd.concat(out)
    x[["series", "date", "hour", "real", "yesterday", "mean", "q0.05", "q0.25", "q0.75", "q0.95"]].round(2).to_csv(
        OUT / "days.csv.gz", index=False)
    print("days", len(x))


def losses(models):
    rows = []
    for product, area in SERIES:
        s = name(product, area)
        df = pd.read_csv(OUT / f"forecasts_{s}.csv.gz", parse_dates=["date"])
        Q = dict(np.load(OUT / f"quantiles_{s}.npz"))
        ms = [m for m in models if m in df]
        qm = [m for m in ms if m in Q and np.isfinite(Q[m]).any()]
        ok = (df.real.notna() & df[ms].notna().all(axis=1)).to_numpy().copy()
        ok &= np.all([np.isfinite(Q[m]).all(1) for m in qm], 0)
        y = df.real.to_numpy()
        for m in ms:
            x = pd.DataFrame({"date": df.date[ok], "mse": (df[m][ok] - df.real[ok]) ** 2,
                              "crps": crps(Q[m][ok], y[ok]) if m in qm else np.nan})
            rows.append(x.groupby("date").mean().reset_index().assign(product=product, area=area, model=m))
    return pd.concat(rows, ignore_index=True)


def pooled(L, loss, series=None):
    x = L if series is None else L[L.set_index(["product", "area"]).index.isin(series)]
    w = x.pivot_table(index=["product", "area", "date"], columns="model", values=loss)
    w = w.div(w.groupby(level=[0, 1])["yesterday"].transform("mean"), axis=0)
    return w.groupby(level=2).mean()


def questions(L, tag):
    q = []
    for loss in ("crps", "mse"):
        w = pooled(L, loss)
        for a, b in [(c, "LEAR") for c in CANDIDATES if c in w] + [("all models", "combination")] + \
                    [(c, "combination" if c.startswith("all") else "LEAR") for c in CHECKS if c in w]:
            s, p, n = dm(w[a].to_numpy(), w[b].to_numpy())
            q.append({"question": "R2-Q2" if a == "all models" else ("check" if a in CHECKS else "R2-Q1"),
                      "a": a, "b": b, "loss": loss, "days": n, "a / b": w[a].mean() / w[b].mean(),
                      "dm stat": s, "p (a better)": p})
    Q = pd.DataFrame(q)
    m = Q.question == "R2-Q1"
    Q.loc[m, "p holm"] = Q[m].groupby("loss")["p (a better)"].transform(holm)
    Q.round(4).to_csv(OUT / f"questions{tag}.csv", index=False)
    return Q


def main():
    what = sys.argv[1]
    if what == "merge":
        return merge()
    if what == "days":
        return days()
    daily = [m for m in R1 + CANDIDATES + ["all models"] if m not in NOT_DAILY]
    L = losses(daily + CHECKS)
    Ld = L[~((L["product"] == DROP[0]) & (L.area == DROP[1]))]
    Qd, Ql = questions(Ld, "_drop"), questions(L, "")
    # per series vs LEAR, holm over the 30 (29) series
    per = []
    have = set(L.model)
    for a in [c for c in CANDIDATES if c not in NOT_DAILY and c in have] + ["all models"]:
        for loss in ("crps", "mse"):
            ps, wins = [], 0
            for _, g in Ld.groupby(["product", "area"]):
                w = g.pivot(index="date", columns="model", values=loss)
                ps.append(dm(w[a].to_numpy(), w["LEAR"].to_numpy())[1]); wins += w[a].mean() < w["LEAR"].mean()
            per.append({"a": a, "b": "LEAR", "loss": loss, "series": len(ps), "a lower": wins,
                        "a better (holm 5%)": int((holm(ps) < .05).sum()),
                        "LEAR better (holm 5%)": int((holm(1 - np.array(ps)) < .05).sum())})
    pd.DataFrame(per).to_csv(OUT / "per_series_drop.csv", index=False)
    # model confidence set per group, all daily models except the checks
    mrows = []
    for g, prods in GROUPS.items():
        ser = [s for s in SERIES if s[0] in prods and s != DROP]
        for loss in ("crps", "mse"):
            w = pooled(Ld[Ld.model.isin(daily)], loss, ser)
            w = w[[c for c in w.columns if w[c].notna().any()]].dropna()
            keep, pv = mcs(w.to_numpy())
            mrows += [{"group": g, "loss": loss, "model": m, "mean vs yesterday": w[m].mean(), "in set": i in keep,
                       "mcs p": pv[i]} for i, m in enumerate(w.columns)]
    pd.DataFrame(mrows).round(4).to_csv(OUT / "mcs_drop.csv", index=False)
    # tabpfn on its own days (every 7th) against LEAR on the same days
    # plain scores per series
    sc = Ld.groupby(["product", "area", "model"])[["mse", "crps"]].mean().reset_index()
    sc["rmse"] = np.sqrt(sc.mse)
    sc.round(4).to_csv(OUT / "scores_drop.csv", index=False)
    if "TabPFN" not in pd.read_csv(OUT / f"forecasts_{name(*SERIES[0])}.csv.gz", nrows=0).columns:   # not in the daily list
        print(Qd.round(3).to_string(index=False)); print(pd.DataFrame(per).to_string(index=False)); return
    Lt = losses(["yesterday", "LEAR", "TabPFN", "all models", "combination"])
    Lt = Lt[~((Lt["product"] == DROP[0]) & (Lt.area == DROP[1]))]
    t = []
    for loss in ("crps", "mse"):
        w = pooled(Lt, loss)
        s, p, n = dm(w["TabPFN"].to_numpy(), w["LEAR"].to_numpy(), lags=1)
        t.append({"a": "TabPFN", "b": "LEAR", "loss": loss, "days": n, "a / b": w["TabPFN"].mean() / w["LEAR"].mean(),
                  "dm stat": s, "p (a better)": p})
    pd.DataFrame(t).round(4).to_csv(OUT / "tabpfn_drop.csv", index=False)
    pd.set_option("display.width", 200)
    print(Qd.round(3).to_string(index=False))
    print(pd.DataFrame(per).to_string(index=False))
    print(pd.DataFrame(t).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
