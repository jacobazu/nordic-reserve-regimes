"""Exploration run: every model on every series, target days up to 30 Apr 2026 only (the test window stays unseen).
Models refit every quarter, forecasts every day. Writes results/explore/forecasts_<product>_<area>.csv.gz, the
quantiles (5% to 95%) next to them as quantiles_<product>_<area>.npz, and results/explore/scores.csv
    python src/explore.py [workers]
"""
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from models import QS, Lear, LearRegime, Regime, Regime3, TwoPart, mix_q, n1, n2, n3, series  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "explore"
LAST = pd.Timestamp("2026-04-30")
FIRST = pd.Timestamp("2024-01-01")
SERIES = ([("aFRR up", a) for a in ["DK1", "DK2", "FI", "NO1", "NO2", "NO3", "NO4", "NO5", "SE1", "SE2", "SE3", "SE4"]]
          + [("aFRR down", a) for a in ["DK1", "DK2", "FI", "NO1", "NO2", "NO3", "NO4", "NO5", "SE1", "SE2", "SE3", "SE4"]]
          + [("mFRR up", "DK1"), ("mFRR up", "DK2"), ("FCR-N", "SE3"), ("FCR-D up", "SE3"), ("FCR-D down", "SE3"),
             ("FCR", "DK1")])


NAIVE = {"yesterday": n1, "last week": n2, "7-day mean": n3}


def naive_q(fn, P, Dm, d, f):
    """quantiles of a naive forecast: its asinh errors over the last 28 days, all hours together"""
    A = np.arcsinh(P)
    e = np.concatenate([A.loc[t].to_numpy() - np.arcsinh(fn(P, Dm, t))
                        for t in pd.date_range(d - pd.Timedelta(days=28), d - pd.Timedelta(days=1))])
    e = e[np.isfinite(e)]
    if len(e) < 50:
        return np.full((24, len(QS)), np.nan)
    return np.sinh(np.arcsinh(f)[:, None] + np.quantile(e, QS)[None, :])


def run(job):
    product, area = job
    t0 = time.time()
    panel = pd.read_csv(ROOT / "data" / "panel.csv.gz", parse_dates=["time", "date"])
    P, Dm = series(panel, product, area)
    first = max(FIRST, P.index[0] + pd.Timedelta(days=400))
    days = pd.date_range(first, min(LAST, P.index[-1]))
    fitted = {"LEAR": Lear(), "two-part": TwoPart(), "regime": Regime(), "regime tvtp": Regime(tvtp=True),
              "regime 3": Regime3(), "LEAR + regime": LearRegime()}
    rows, quant, last_fit = [], {}, None
    for d in days:
        if last_fit is None or (d.month in (1, 4, 7, 10) and d.day == 1):
            ok = {}
            for k, m in fitted.items():
                try:
                    m.fit(P, Dm, d); ok[k] = True
                except Exception as e:   # a failed fit gives no forecast this quarter, said in the log
                    print(f"{product} {area} {k} fit {d.date()} failed: {e}", flush=True); ok[k] = False
            last_fit = d
        real = P.loc[d].to_numpy()
        f, q = {}, {}
        for k, fn in NAIVE.items():
            f[k] = fn(P, Dm, d)
            q[k] = naive_q(fn, P, Dm, d, f[k])
        for k, m in fitted.items():
            f[k], q[k] = np.full(24, np.nan), np.full((24, len(QS)), np.nan)
            if not ok[k]:
                continue
            try:
                f[k] = m.predict(P, Dm, d)
                if hasattr(m, "dist"):
                    q[k] = mix_q(m.dist)
            except Exception as e:
                print(f"{product} {area} {k} forecast {d.date()} failed: {e}", flush=True)
        for k, v in q.items():
            quant.setdefault(k, []).append(v)
        sp = {k: fitted[k].spike_chance if ok[k] and hasattr(fitted[k], "spike_chance") else np.full(24, np.nan)
              for k in ("regime tvtp", "regime 3", "LEAR + regime")}
        for h in range(24):
            rows.append({"date": d, "hour": h, "real": real[h],
                         **{f"spike chance {k}": v[h] for k, v in sp.items()},
                         **{k: v[h] for k, v in f.items()}})
    df = pd.DataFrame(rows)
    name = f"{product.replace(' ', '_')}_{area}"
    df.to_csv(OUT / f"forecasts_{name}.csv.gz", index=False)
    np.savez_compressed(OUT / f"quantiles_{name}.npz", **{k: np.vstack(v) for k, v in quant.items()})
    print(f"{product} {area}: {len(days)} days, {time.time() - t0:.0f}s", flush=True)
    return product, area, df


def crps(Q, y):
    """twice the mean pinball loss over the quantiles, close to the crps"""
    u = y[:, None] - Q
    return 2 * np.mean(np.maximum(QS * u, (QS - 1) * u), 1)


def scores(product, area, df):
    name = f"{product.replace(' ', '_')}_{area}"
    Q = dict(np.load(OUT / f"quantiles_{name}.npz"))
    models = [c for c in df.columns if c not in ("date", "hour", "real") and not c.startswith("spike chance")]
    ok = df.real.notna() & df[models].notna().all(1)                       # same hours for every model
    qm = [m for m in models if m in Q and np.isfinite(Q[m]).any()]
    okq = ok & np.all([np.isfinite(Q[m]).all(1) for m in qm], 0)
    x, y = df[ok], df.real.to_numpy()
    out = []
    for m in models:
        e = x[m] - x["real"]
        c = crps(Q[m][okq], y[okq]).mean() if m in qm else np.nan
        out.append({"product": product, "area": area, "model": m, "days": x.date.nunique(),
                    "rmse": np.sqrt(np.mean(e ** 2)), "mae": np.mean(np.abs(e)), "bias": np.mean(e), "crps": c})
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    with Pool(workers) as pool:
        res = pool.map(run, SERIES, chunksize=1)
    s = pd.DataFrame([r for p, a, df in res for r in scores(p, a, df)])
    s = s.reset_index(drop=True)
    s.to_csv(OUT / "scores.csv", index=False)
    base = s[s.model == "yesterday"].set_index(["product", "area"])["rmse"].to_dict()
    s["rmse vs yesterday"] = [r / base[(p, a)] for r, p, a in zip(s.rmse, s["product"], s.area)]
    cb = s[s.model == "yesterday"].set_index(["product", "area"])["crps"].to_dict()
    s["crps vs yesterday"] = [c / cb[(p, a)] for c, p, a in zip(s.crps, s["product"], s.area)]
    s.to_csv(OUT / "scores.csv", index=False)
    for v in ("rmse vs yesterday", "crps vs yesterday"):
        print(v)
        print(s.pivot_table(index=["product", "area"], columns="model", values=v).round(2).to_string())


if __name__ == "__main__":
    main()
