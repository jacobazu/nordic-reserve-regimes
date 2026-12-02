"""Round 2 (RULES.md): every model from the DK1 model comparison on the 30 reserve series. Python part.
    python src/round2.py export              inputs as LEAR-X per series, for r/round2.R
    python src/round2.py nets [series ...]   the three pytorch networks (bakeoff settings)
    python src/round2.py chronos             chronos-2, with inputs and prices only
    python src/round2.py tabpfn [series ...] tabpfn v2
    python src/round2.py timestral [series ...]  timestral (a check, not a candidate)
    python src/round2.py post                quantiles and means, merged with round 1 into results/round2
Raw outputs in results/round2/raw/<model>/<product>_<area>.csv.gz (git-ignored)
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from explore import SERIES  # noqa: E402
from inputs import day_ahead, extra  # noqa: E402
from models import QS, Lear, LearX, series  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / ("round2_smoke" if os.environ.get("R2_SMOKE") else os.environ.get("R2_DIR", "round2"))
RAW = OUT / "raw"
START, SCORE, END = pd.Timestamp("2026-04-03"), pd.Timestamp("2026-05-01"), pd.Timestamp("2026-11-25")
FITS = [START, pd.Timestamp("2026-05-01"), pd.Timestamp("2026-07-01"), pd.Timestamp("2026-10-01")]
if os.environ.get("R2_SMOKE"):   # a few exploration days to see that it runs, results/round2_smoke
    START = END = pd.Timestamp(os.environ["R2_SMOKE"]); FITS = [START]
WINDOW = 365
BAKEOFF = ROOT.parent / "dk1-price-forecasting" / "bakeoff"
TABPFN_ROWS = int(os.environ.get("TABPFN_DAYS", 28))   # RULES.md: 28 days, every 7th day (too slow otherwise)


def name(product, area):
    return f"{product.replace(' ', '_')}_{area}"


def design(panel, da, product, area):
    """days x inputs (as LEAR-X, named) and days x 24 asinh prices. row d holds what is known for day d at 07:15 on d-1"""
    P, Dm = series(panel, product, area)
    m = LearX(extra(panel, product, area, da))
    A = np.arcsinh(P.ffill())
    days = [d for d in P.index if d - pd.Timedelta(days=8) >= P.index[0]]
    X = m.features(A, Dm, days)
    cols = ([f"d{k}_h{h}" for k in (1, 2, 7) for h in range(24)] + [f"wd_{i}" for i in range(7)]
            + [f"dem_h{h}" for h in range(24)] + list(m.E.columns))
    cols = [c.replace("da ", "da_h").replace("da_hspread", "da_spread").replace("others ", "oth_h") for c in cols]
    X = pd.DataFrame(X, index=pd.DatetimeIndex(days), columns=cols)
    Y = pd.DataFrame(np.arcsinh(P.clip(lower=0)).loc[days].to_numpy(), index=X.index, columns=[f"y_h{h}" for h in range(24)])
    return X, Y, P


def fit_day(d):
    """the fit date in force for forecast day d"""
    return max(f for f in FITS if f <= d)


def export():
    panel = pd.read_csv(ROOT / "data" / "panel.csv.gz", parse_dates=["time", "date"])
    da = day_ahead()
    (OUT / "design").mkdir(parents=True, exist_ok=True)
    for product, area in SERIES:
        X, Y, _ = design(panel, da, product, area)
        X.join(Y).to_csv(OUT / "design" / f"{name(product, area)}.csv.gz",
                                                                        index_label="date")
    print("exported", len(SERIES), "series")


def windowed(X, Y, d):
    tr = X.loc[d - pd.Timedelta(days=WINDOW):d - pd.Timedelta(days=1)]
    yt = Y.loc[tr.index]
    ok = yt.notna().all(axis=1)
    tr, yt = tr[ok], yt[ok]
    mu = tr.mean()
    return tr.fillna(mu).fillna(0), yt, mu


def save(model, product, area, rows):
    (RAW / model).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RAW / model / f"{name(product, area)}.csv.gz", index=False)


# pytorch networks: the bakeoff's own code and frozen settings

def nets(only):
    sys.path.insert(0, str(BAKEOFF))
    import torch
    from nn import TAUS, Candidate
    torch.set_num_threads(int(os.environ.get("THREADS", 4)))
    panel = pd.read_csv(ROOT / "data" / "panel.csv.gz", parse_dates=["time", "date"])
    da = day_ahead()
    cfgs = {k: json.loads((BAKEOFF / f"chosen_{k}.json").read_text()) for k in ("mlp", "skip", "jsu")}
    label = {"mlp": "PyTorch network", "skip": "PyTorch warm start", "jsu": "PyTorch distribution"}
    for product, area in SERIES:
        if only and name(product, area) not in only:
            continue
        X, Y, _ = design(panel, da, product, area)
        for kind, cfg in cfgs.items():
            f = RAW / label[kind] / f"{name(product, area)}.csv.gz"
            if f.exists():
                continue
            cand, rows, last = Candidate(kind, cfg), [], None
            for d in pd.date_range(START, END):
                if d not in X.index:
                    continue
                refit = fit_day(d) != last
                if kind == "mlp" and not refit:   # the plain network is only trained on the fit days
                    z, q = pred_only(cand, X, Y, d, torch, TAUS)
                else:
                    if refit and kind != "mlp":
                        cand.nets = None   # full training on a fit day, daily updates in between
                    Xtr, yt, mu = windowed(X, Y, d)
                    z, q = cand.day(Xtr.to_numpy(), yt.to_numpy(), X.loc[[d]].fillna(mu).fillna(0).to_numpy(), seed=d.dayofyear)
                    cand.mu_sd = (Xtr.to_numpy(), mu)
                last = fit_day(d)
                r = {"date": d, **{f"z{h}": z[h] for h in range(24)}}
                if q is not None:
                    r.update({f"q{t}_{h}": np.sinh(q[i, h]) for i, t in enumerate(TAUS) for h in range(24)})   # to prices
                rows.append(r)
            save(label[kind], product, area, rows)
            print(product, area, label[kind], len(rows), flush=True)


def pred_only(cand, X, Y, d, torch, TAUS):
    from nn import scale
    Xtr, mu = cand.mu_sd
    _, x = scale(Xtr, X.loc[[d]].fillna(mu).fillna(0).to_numpy())
    with torch.no_grad():
        return torch.stack([n(x) for n in cand.nets]).mean(0)[0].numpy(), None


# pretrained models

def hourly_frames(panel, da):
    """long hourly table per series: price (asinh), demand, weekday, hour, past-only day-ahead and other areas"""
    out = {}
    for product, area in SERIES:
        X, Y, P = design(panel, da, product, area)
        idx = X.index
        H = pd.DataFrame({"date": np.repeat(idx, 24), "hour": np.tile(np.arange(24), len(idx))})
        H["price"] = Y.to_numpy().ravel()
        H["demand"] = X[[f"dem_h{h}" for h in range(24)]].to_numpy().ravel()
        H["dow"] = np.repeat(idx.dayofweek, 24)
        # rows of d hold d-1's day-ahead and other areas: shift back one day so each hour carries its own day
        da_cols = [f"da_h{h}" for h in range(24)]
        H["da"] = X[da_cols].shift(-1).to_numpy().ravel()
        oth = [f"oth_h{h}" for h in range(24)]
        H["others"] = X[oth].shift(-1).to_numpy().ravel() if oth[0] in X else 0.0
        H["timestamp"] = H.date + pd.to_timedelta(H.hour, unit="h")
        H["item_id"] = name(product, area)
        out[(product, area)] = H
    return out


def chronos():
    from chronos import Chronos2Pipeline
    pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cpu")
    panel = pd.read_csv(ROOT / "data" / "panel.csv.gz", parse_dates=["time", "date"])
    Hs = hourly_frames(panel, day_ahead())
    for label, plain in [("Chronos-2", False), ("Chronos-2 prices only", True)]:
        if all((RAW / label / f"{name(*k)}.csv.gz").exists() for k in Hs):   # done before
            continue
        rows = {k: [] for k in Hs}
        fut_cols = [] if plain else ["demand", "dow", "hour"]
        past_cols = [] if plain else ["da", "others"]
        for d in pd.date_range(START, END):
            past, fut = [], []
            for k, H in Hs.items():
                p = H[(H.date < d) & (H.date >= d - pd.Timedelta(days=84))].copy()
                ft = H[H.date == d][["item_id", "timestamp"] + fut_cols].copy()
                if len(ft) < 24 or len(p) < 24 * 28:
                    continue
                p["price"] = p.price.ffill().bfill()
                p[past_cols + fut_cols] = p[past_cols + fut_cols].ffill().fillna(0)
                ft[fut_cols] = ft[fut_cols].ffill().fillna(0)
                past.append(p[["item_id", "timestamp", "price"] + fut_cols + past_cols]); fut.append(ft)
            pr = pipe.predict_df(pd.concat(past), future_df=None if plain else pd.concat(fut), target="price", prediction_length=24,
                                 quantile_levels=list(QS))
            for k in Hs:
                x = pr[pr.item_id == name(*k)]
                if len(x) != 24:
                    continue
                r = {"date": d, **{f"q{t}_{h}": np.sinh(x[str(t)].iloc[h]) for t in QS for h in range(24)}}
                rows[k].append(r)
            print(label, d.date(), flush=True)
        for k, r in rows.items():
            save(label, *k, r)


def tabpfn(only):
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion
    panel = pd.read_csv(ROOT / "data" / "panel.csv.gz", parse_dates=["time", "date"])
    da = day_ahead()
    for product, area in SERIES:
        if only and name(product, area) not in only:
            continue
        if (RAW / "TabPFN" / f"{name(product, area)}.csv.gz").exists():
            continue
        X, Y, _ = design(panel, da, product, area)
        long = []
        for h in range(24):
            c = {"hour": h, "dow": X.index.dayofweek, "p_d1": X[f"d1_h{h}"], "p_d2": X[f"d2_h{h}"],
                 "p_d7": X[f"d7_h{h}"], "dem": X[f"dem_h{h}"], "da": X[f"da_h{h}"], "da_spread": X["da_spread"],
                 "y": Y[f"y_h{h}"]}
            if f"oth_h{h}" in X:
                c["oth"] = X[f"oth_h{h}"]
            long.append(pd.DataFrame(c, index=X.index))
        L = pd.concat(long).sort_index()
        cols = [c for c in L.columns if c != "y"]
        rows = []
        for d in pd.date_range(START, END, freq="7D"):
            tr = L.loc[d - pd.Timedelta(days=TABPFN_ROWS):d - pd.Timedelta(days=1)].dropna(subset=["y"])
            te = L.loc[[d]].sort_values("hour") if d in L.index else None
            if te is None or len(te) < 24:
                continue
            m = TabPFNRegressor.create_default_for_version(ModelVersion.V2, ignore_pretraining_limits=True)
            m.fit(tr[cols].fillna(tr[cols].mean()).to_numpy(float), tr.y.to_numpy(float))
            q = m.predict(te[cols].fillna(tr[cols].mean()).to_numpy(float), output_type="quantiles", quantiles=list(QS))
            q = np.array(q)   # quantiles x 24
            rows.append({"date": d, **{f"q{t}_{h}": np.sinh(q[i, h]) for i, t in enumerate(QS) for h in range(24)}})
        save("TabPFN", product, area, rows)
        print(product, area, "TabPFN", len(rows), flush=True)


def timestral(only=()):
    from timestral import TimestralForecaster
    model = TimestralForecaster.from_pretrained("mistralai/Timestral-209M")
    panel = pd.read_csv(ROOT / "data" / "panel.csv.gz", parse_dates=["time", "date"])
    for k, H in hourly_frames(panel, day_ahead()).items():
        if only and name(*k) not in only:
            continue
        rows = []
        for d in pd.date_range(START, END):
            p = H[(H.date < d) & (H.date >= d - pd.Timedelta(days=84))]
            both = H[(H.date <= d) & (H.date >= d - pd.Timedelta(days=84))]
            if (H.date == d).sum() < 24 or len(p) < 24 * 28:
                continue
            y = p.price.ffill().bfill().to_numpy(float)
            fc = model.forecast(y[None, None], prediction_length=24,
                                past_covariates=p[["da", "others"]].ffill().fillna(0).to_numpy(float).T[None],
                                known_covariates=both[["demand"]].ffill().fillna(0).to_numpy(float).T[None],
                                categorical_known_covariates=both[["dow", "hour"]].to_numpy(float).T[None])
            lv = [round(x, 2) for x in fc.quantile_levels]
            qs = fc.quantiles[0, 0].numpy()
            rows.append({"date": d, **{f"q{t}_{h}": np.sinh(qs[h, lv.index(t)]) for t in QS if t in lv for h in range(24)}})
        save("Timestral", *k, rows)
        print(k, "Timestral", len(rows), flush=True)


if __name__ == "__main__":
    if sys.platform == "win32":   # keep the pc awake while this runs
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    what = sys.argv[1]
    only = sys.argv[2:]
    {"export": export, "chronos": chronos}.get(what, lambda: None)()
    if what == "timestral":
        timestral(only)
    if what == "nets":
        nets(only)
    if what == "tabpfn":
        tabpfn(only)
