"""The questions in RULES.md, answered from the saved forecasts of one window.
Daily loss per series = mean over the hours of squared error (MSE) or CRPS. Pooled: each series' daily loss divided
by "yesterday"'s mean loss on that series, then averaged over series per day, so areas that move together count
once per day. Writes results/<window>/questions.csv, mcs.csv, bands.csv
    python src/evaluate.py [explore|test] [drop]   (drop: without aFRR down DK1, see RULES.md 27 Nov 2026 section)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from explore import SERIES, crps  # noqa: E402
from stats import dm, holm, mcs  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {"aFRR": ["aFRR up", "aFRR down"], "mFRR": ["mFRR up"], "FCR-N/D": ["FCR-N", "FCR-D up", "FCR-D down"],
          "FCR DK1": ["FCR"]}


def losses(window):
    """long table: product, area, date, model, mse, crps (only hours every model has)"""
    out = ROOT / "results" / window
    rows = []
    for product, area in SERIES:
        name = f"{product.replace(' ', '_')}_{area}"
        df = pd.read_csv(out / f"forecasts_{name}.csv.gz", parse_dates=["date"])
        Q = dict(np.load(out / f"quantiles_{name}.npz"))
        models = [c for c in df.columns if c not in ("date", "hour", "real") and not c.startswith("spike chance")]
        qm = [m for m in models if m in Q and np.isfinite(Q[m]).any()]
        ok = (df.real.notna() & df[models].notna().all(1)).to_numpy().copy()
        ok &= np.all([np.isfinite(Q[m]).all(1) for m in qm], 0)
        y = df.real.to_numpy()
        for m in models:
            x = pd.DataFrame({"date": df.date[ok], "mse": (df[m][ok] - df.real[ok]) ** 2,
                              "crps": crps(Q[m][ok], y[ok]) if m in qm else np.nan})
            x = x.groupby("date").mean().reset_index()
            rows.append(x.assign(product=product, area=area, model=m))
    return pd.concat(rows, ignore_index=True)


def pooled(L, loss, series=None):
    """days x models, each series scaled by yesterday's mean loss, then the mean over series"""
    x = L if series is None else L[L.set_index(["product", "area"]).index.isin(series)]
    w = x.pivot_table(index=["product", "area", "date"], columns="model", values=loss)
    w = w.div(w.groupby(level=[0, 1])["yesterday"].transform("mean"), axis=0)
    return w.groupby(level=2).mean()


def main():
    window = sys.argv[1] if len(sys.argv) > 1 else "explore"
    drop = "drop" in sys.argv[2:]
    out = ROOT / "results" / window
    L = losses(window)
    if drop:   # price near 0 and mostly the same as the day before: yesterday's loss ~0 breaks the scaling
        L = L[~((L["product"] == "aFRR down") & (L.area == "DK1"))]
    allser = None
    mfrr = [s for s in SERIES if s[0] == "mFRR up"]
    tag = "_drop" if drop else ""
    q = []

    def ask(name, a, b, loss, series=None):
        w = pooled(L, loss, series)
        s, p, n = dm(w[a].to_numpy(), w[b].to_numpy())
        q.append({"question": name, "a": a, "b": b, "loss": loss, "days": n,
                  "a / b": w[a].mean() / w[b].mean(), "dm stat": s, "p (a better)": p})

    ask("Q1 benchmark beats naive", "LEAR", "yesterday", "mse", allser)
    ask("Q1 benchmark beats naive", "LEAR", "yesterday", "crps", allser)
    ask("Q2 regime beats benchmark", "regime 3", "LEAR", "crps", allser)
    ask("Q2 regime beats benchmark", "LEAR + regime", "LEAR", "crps", allser)
    ask("Q2 (point, reported)", "regime 3", "LEAR", "mse", allser)
    ask("Q2 (point, reported)", "LEAR + regime", "LEAR", "mse", allser)
    ask("Q3 regime on mFRR (seen in exploration)", "regime 3", "LEAR", "crps", mfrr)
    ask("Q4 outside inputs help", "LEAR-X", "LEAR", "crps", allser)
    ask("Q4 outside inputs help", "LEAR-X", "LEAR", "mse", allser)
    ask("Q5 combination beats benchmark", "combination", "LEAR", "crps", allser)
    ask("Q5 combination beats benchmark", "combination", "LEAR", "mse", allser)
    # Q6: battery euros, each area's day over perfect foresight's mean there, then the mean over areas per day
    b = pd.read_csv(out / "battery_days.csv.gz", parse_dates=["date"])
    w = b.pivot_table(index=["area", "date"], columns="model", values="eur").dropna()
    w = w.div(w.groupby(level=0)["perfect foresight"].transform("mean"), axis=0).groupby(level=1).mean()
    s, p, n = dm(-w["LEAR"].to_numpy(), -w["yesterday"].to_numpy())
    q.append({"question": "Q6 benchmark earns more", "a": "LEAR", "b": "yesterday", "loss": "battery eur",
              "days": n, "a / b": w["LEAR"].mean() / w["yesterday"].mean(), "dm stat": s, "p (a better)": p})
    Q = pd.DataFrame(q)
    Q["p holm (within question and loss)"] = Q.groupby(["question", "loss"])["p (a better)"].transform(holm)

    # per series: how many of the 30 does a beat b on (dm 5%, holm over the 30)
    per = []
    for a, b in [("LEAR", "yesterday"), ("regime 3", "LEAR"), ("LEAR + regime", "LEAR"), ("LEAR-X", "LEAR"),
                 ("combination", "LEAR")]:
        for loss in ("mse", "crps"):
            ps, wins = [], 0
            for (pr, ar), g in L.groupby(["product", "area"]):
                w = g.pivot(index="date", columns="model", values=loss)
                s, p, n = dm(w[a].to_numpy(), w[b].to_numpy())
                ps.append(p); wins += w[a].mean() < w[b].mean()
            h = holm(ps)
            per.append({"a": a, "b": b, "loss": loss, "series": len(ps), "a lower": wins,
                        "a better at 5% (holm)": int((h < .05).sum()), "b better at 5% (holm)":
                        int((holm(1 - np.array(ps)) < .05).sum())})
    P = pd.DataFrame(per)

    # model confidence set per group, pooled crps and mse, 10%
    m_rows = []
    for g, prods in GROUPS.items():
        ser = [s for s in SERIES if s[0] in prods]
        for loss in ("crps", "mse"):
            w = pooled(L, loss, ser)
            w = w[[c for c in w.columns if w[c].notna().any()]].dropna()
            keep, pv = mcs(w.to_numpy())
            for i, m in enumerate(w.columns):
                m_rows.append({"group": g, "loss": loss, "model": m, "mean vs yesterday": w[m].mean(),
                               "in set": i in keep, "mcs p": pv[i]})
    M = pd.DataFrame(m_rows)

    sc = pd.read_csv(out / "scores.csv")
    sc["group"] = sc["product"].map({p: g for g, ps in GROUPS.items() for p in ps})
    B = sc.groupby(["group", "model"])[["in 90% band", "in 50% band"]].median().reset_index()

    Q.round(4).to_csv(out / f"questions{tag}.csv", index=False)
    P.to_csv(out / f"per_series{tag}.csv", index=False)
    M.round(4).to_csv(out / f"mcs{tag}.csv", index=False)
    B.round(3).to_csv(out / f"bands{tag}.csv", index=False)
    pd.set_option("display.width", 200)
    print(Q.round(3).to_string(index=False)); print(P.to_string(index=False))
    print(M[M["in set"]].round(3).to_string(index=False))
    print(B.pivot(index="model", columns="group", values="in 90% band").round(2).to_string())


if __name__ == "__main__":
    main()
