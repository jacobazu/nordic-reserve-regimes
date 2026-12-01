"""Every model on every series. Window "explore": target days 2024 to 30 Apr 2026. Window "test": 1 May to 25 Nov
2026, run once under RULES.md. Models refit every quarter, forecasts every day. Writes results/explore/forecasts_<product>_<area>.csv.gz, the
quantiles (5% to 95%) next to them as quantiles_<product>_<area>.npz, and results/explore/scores.csv
    python src/explore.py [workers] [explore|test] [model ...]   (models given: only those, added to the files)
"""
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from inputs import day_ahead, extra  # noqa: E402
from models import QS, Lear, LearRegime, LearX, Regime, Regime3, TwoPart, mix_q, n1, n2, n3, series  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
WINDOWS = {"explore": ("2024-01-01", "2026-04-30"), "test": ("2026-05-01", "2026-11-25"),
           "test_nla": ("2026-05-01", "2026-11-25"),   # test with NO_LOOKAHEAD=1
           "all_nla_r1": ("2026-05-01", "2026-11-25")}   # the same on github, with every other model (backtest.yml)
COMBINE = ["LEAR", "regime 3", "7-day mean"]   # simple average, quantiles averaged too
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
    product, area, window, only = job
    out = ROOT / "results" / window
    first, last = map(pd.Timestamp, WINDOWS[window])
    t0 = time.time()
    panel = pd.read_csv(ROOT / "data" / "panel.csv.gz", parse_dates=["time", "date"])
    P, Dm = series(panel, product, area)
    first = max(first, P.index[0] + pd.Timedelta(days=400))
    days = pd.date_range(first, min(last, P.index[-1]))
    fitted = {"LEAR": Lear(), "two-part": TwoPart(), "regime": Regime(), "regime tvtp": Regime(tvtp=True),
              "regime 3": Regime3(), "LEAR + regime": LearRegime(),
              "LEAR-X": LearX(extra(panel, product, area, day_ahead()))}
    naive = NAIVE
    if only:
        fitted, naive = {k: v for k, v in fitted.items() if k in only}, {}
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
        for k, fn in naive.items():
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
              for k in ("regime tvtp", "regime 3", "LEAR + regime") if k in fitted}
        for h in range(24):
            rows.append({"date": d, "hour": h, "real": real[h],
                         **{f"spike chance {k}": v[h] for k, v in sp.items()},
                         **{k: v[h] for k, v in f.items()}})
    df = pd.DataFrame(rows)
    Q = {k: np.vstack(v) for k, v in quant.items()}
    name = f"{product.replace(' ', '_')}_{area}"
    if only:   # add to what is there
        old = pd.read_csv(out / f"forecasts_{name}.csv.gz", parse_dates=["date"])
        assert (old.date.to_numpy() == df.date.to_numpy()).all() and (old.hour.to_numpy() == df.hour.to_numpy()).all()
        for c in df.columns.drop(["date", "hour", "real"]):
            old[c] = df[c].to_numpy()
        df, Q = old, {**dict(np.load(out / f"quantiles_{name}.npz")), **Q}
    df, Q = combine(df, Q)
    df.to_csv(out / f"forecasts_{name}.csv.gz", index=False)
    np.savez_compressed(out / f"quantiles_{name}.npz", **Q)
    print(f"{product} {area}: {len(days)} days, {time.time() - t0:.0f}s", flush=True)
    return product, area, window


def combine(df, Q):
    if all(m in df for m in COMBINE):
        df["combination"] = df[COMBINE].mean(1)
        Q["combination"] = np.mean([Q[m] for m in COMBINE], 0)
    return df, Q


def crps(Q, y):
    """twice the mean pinball loss over the quantiles, close to the crps"""
    u = y[:, None] - Q
    return 2 * np.mean(np.maximum(QS * u, (QS - 1) * u), 1)


def scores(product, area, window):
    name = f"{product.replace(' ', '_')}_{area}"
    out = ROOT / "results" / window
    df = pd.read_csv(out / f"forecasts_{name}.csv.gz", parse_dates=["date"])
    Q = dict(np.load(out / f"quantiles_{name}.npz"))
    models = [c for c in df.columns if c not in ("date", "hour", "real") and not c.startswith("spike chance")]
    ok = df.real.notna() & df[models].notna().all(1)                       # same hours for every model
    qm = [m for m in models if m in Q and np.isfinite(Q[m]).any()]
    okq = ok & np.all([np.isfinite(Q[m]).all(1) for m in qm], 0)
    x, y = df[ok], df.real.to_numpy()
    res = []
    for m in models:
        e = x[m] - x["real"]
        c = crps(Q[m][okq], y[okq]).mean() if m in qm else np.nan
        q, yy = (Q[m][okq], y[okq]) if m in qm else (np.full((1, len(QS)), np.nan), np.full(1, np.nan))
        res.append({"product": product, "area": area, "model": m, "days": x.date.nunique(),
                    "rmse": np.sqrt(np.mean(e ** 2)), "mae": np.mean(np.abs(e)), "bias": np.mean(e), "crps": c,
                    "in 90% band": np.mean((q[:, 0] <= yy) & (yy <= q[:, -1])) if m in qm else np.nan,
                    "in 50% band": np.mean((q[:, 4] <= yy) & (yy <= q[:, 14])) if m in qm else np.nan})
    return res


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    window = sys.argv[2] if len(sys.argv) > 2 else "explore"
    only = sys.argv[3:]
    OUT = ROOT / "results" / window
    OUT.mkdir(parents=True, exist_ok=True)
    with Pool(workers) as pool:
        res = pool.map(run, [(p, a, window, only) for p, a in SERIES], chunksize=1)
    s = pd.DataFrame([r for p, a, w in res for r in scores(p, a, w)])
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
