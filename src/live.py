"""Live test (RULES.md, live section): every model's forecast for day D, made on D-1 before the auctions.
    python src/live.py data                     the last ~14 months of raw data and the panel
    python src/live.py export D                 inputs per series up to D-1, for r/live.R and the python models
    python src/live.py py D GROUP               round 1 models and the pytorch networks for one group of series
    python src/live.py pre D                    chronos-2, timestral and (on its days) tabpfn
    python src/live.py fitday D | names D GROUP   for the workflow and r/live.R
    python src/live.py collect D                every model's rows into forecasts/live/D.csv.gz
Fitted models live in state/ (git-ignored, kept in the github cache). Rows for D in live/rows/ (git-ignored).
"""
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import models as M  # noqa: E402
import round2 as R2  # noqa: E402
from explore import COMBINE, NAIVE, SERIES, naive_q  # noqa: E402
from inputs import day_ahead, extra  # noqa: E402
from models import QS, Lear, LearRegime, LearX, Regime, Regime3, TwoPart, mix_q  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BASE = Path(os.environ.get("LIVE_DRY", ROOT))   # a dry run writes somewhere else
STATE, ROWS, OUT = BASE / "state", BASE / "live" / "rows", BASE / "forecasts" / "live"
FIRST = pd.Timestamp(os.environ.get("LIVE_FIRST", "2026-11-30"))   # first live target day (changed only in a dry run)
TABPFN_GRID = pd.Timestamp("2026-04-03")
GROUPS = 6


def fit_day(D):
    """the fit in force for D: the first live day, then 1 jan, 1 apr, 1 jul, 1 oct"""
    q = pd.Timestamp(D.year, 3 * ((D.month - 1) // 3) + 1, 1)
    return max(FIRST, q) if D >= FIRST else D


def group(n):
    return [s for i, s in enumerate(SERIES) if i % GROUPS == n]


# what is known on D-1: nothing dated D or later. demand for D: D-1's if D's is not out (it never is at 03:00)

_series = M.series


def live_series(panel, product, area):
    P, Dm = _series(panel, product, area)
    idx = pd.date_range(P.index[0], D_ - pd.Timedelta(days=1))
    P, Dm = P.reindex(idx), Dm.reindex(idx)
    P.loc[D_], Dm.loc[D_] = np.nan, Dm.loc[D_ - pd.Timedelta(days=1)].to_numpy()
    return P, Dm


def load(D):
    global D_
    D_ = D
    panel = pd.read_csv(ROOT / "data" / "panel.csv.gz", parse_dates=["time", "date"])
    panel = panel[panel.date < D]
    da = {k: v[v.index < D] for k, v in day_ahead().items()}
    R2.series = live_series   # round2.design builds its inputs from this
    return panel, da


def save_rows(model, s, D, mean=None, z=None, q=None):
    r = pd.DataFrame({"date": D, "hour": range(24)})
    if mean is not None:
        r["mean"] = mean
    if z is not None:
        r["z"] = z
    if q is not None:
        for i, t in enumerate(QS):
            r[f"q{t}"] = q[:, i]
    (ROWS / model).mkdir(parents=True, exist_ok=True)
    r.to_csv(ROWS / model / f"{s}.csv", index=False)


def state(kind, s):
    f = STATE / kind / f"{s}.pkl"
    return pickle.loads(f.read_bytes()) if f.exists() else None


def keep(kind, s, obj):
    (STATE / kind).mkdir(parents=True, exist_ok=True)
    (STATE / kind / f"{s}.pkl").write_bytes(pickle.dumps(obj))


def data():
    start = (pd.Timestamp.now(tz="Europe/Copenhagen").normalize() - pd.Timedelta(days=430)).strftime("%Y-%m-%d")
    env = {**os.environ, "START": start}
    subprocess.run([sys.executable, str(ROOT / "src" / "download.py"), "--fresh"], check=True, env=env)
    subprocess.run([sys.executable, str(ROOT / "src" / "panel.py")], check=True)


def export(D):
    panel, da = load(D)
    d = BASE / "live" / "design"
    d.mkdir(parents=True, exist_ok=True)
    for product, area in SERIES:
        X, Y, _ = R2.design(panel, da, product, area)
        X.join(Y).to_csv(d / f"{R2.name(product, area)}.csv.gz", index_label="date")
    # how much of D was out at run time (expected: none)
    print("rows dated D or later in the raw panel:", int((pd.read_csv(ROOT / "data" / "panel.csv.gz").date >= str(D.date())).sum()))


def round1(panel, da, product, area, D):
    s = R2.name(product, area)
    P, Dm = live_series(panel, product, area)
    fd = fit_day(D)
    st = state("round1", s)
    if st is None or st["fit"] != fd:
        fitted = {"LEAR": Lear(), "two-part": TwoPart(), "regime": Regime(), "regime tvtp": Regime(tvtp=True),
                  "regime 3": Regime3(), "LEAR + regime": LearRegime(),
                  "LEAR-X": LearX(extra(panel, product, area, da))}
        ok = {}
        for k, m in fitted.items():
            try:
                m.fit(P, Dm, fd); ok[k] = True
            except Exception as e:
                print(s, k, "fit failed:", e, flush=True); ok[k] = False
        st = {"fit": fd, "models": fitted, "ok": ok}
        keep("round1", s, st)
        print(s, "round 1 fit", fd.date(), flush=True)
    else:   # lear-x keeps its inputs from the fit day: give it today's
        st["models"]["LEAR-X"].E = extra(panel, product, area, da)
    f, q = {}, {}
    for k, fn in NAIVE.items():
        f[k] = fn(P, Dm, D)
        q[k] = naive_q(fn, P, Dm, D, f[k])
    for k, m in st["models"].items():
        f[k], q[k] = np.full(24, np.nan), np.full((24, len(QS)), np.nan)
        if not st["ok"][k]:
            continue
        try:
            f[k] = m.predict(P, Dm, D)
            if hasattr(m, "dist"):
                q[k] = mix_q(m.dist)
        except Exception as e:
            print(s, k, "forecast failed:", e, flush=True)
    f["combination"] = np.mean([f[m] for m in COMBINE], 0)
    q["combination"] = np.mean([q[m] for m in COMBINE], 0)
    for k in f:
        save_rows(k, s, D, mean=f[k], q=None if k == "two-part" else q[k])


def nets(panel, da, product, area, D):
    sys.path.insert(0, str(R2.BAKEOFF))
    import torch
    from nn import TAUS, Candidate
    s = R2.name(product, area)
    X, Y, _ = R2.design(panel, da, product, area)
    fd = fit_day(D)
    for kind in ("mlp", "skip", "jsu"):
        label = {"mlp": "PyTorch network", "skip": "PyTorch warm start", "jsu": "PyTorch distribution"}[kind]
        cfg = json.loads((R2.BAKEOFF / f"chosen_{kind}.json").read_text())
        st = state(kind, s)
        if st is None or st["fit"] != fd or st["last"] >= D:
            st = {"fit": fd, "last": None, "cand": Candidate(kind, cfg)}
        cand = st["cand"]
        start = fd if st["last"] is None else st["last"] + pd.Timedelta(days=1)
        for d in pd.date_range(start, D):   # replays the daily updates if the state was lost
            if d not in X.index:
                continue
            if kind == "mlp" and d != fd:
                z, q = R2.pred_only(cand, X, Y, d, torch, TAUS)
            else:
                Xtr, yt, mu = R2.windowed(X, Y, d)
                z, q = cand.day(Xtr.to_numpy(), yt.to_numpy(), X.loc[[d]].fillna(mu).fillna(0).to_numpy(), seed=d.dayofyear)
                cand.mu_sd = (Xtr.to_numpy(), mu)
            st["last"] = d
        keep(kind, s, st)
        save_rows(label, s, D, z=z, q=None if q is None else np.sinh(q).T)
        print(s, label, "from", start.date(), flush=True)


def pre(D):
    panel, da = load(D)
    Hs = R2.hourly_frames(panel, da)
    from chronos import Chronos2Pipeline
    pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cpu")
    for label, plain in [("Chronos-2", False), ("Chronos-2 prices only", True)]:
        fut_cols = [] if plain else ["demand", "dow", "hour"]
        past_cols = [] if plain else ["da", "others"]
        past, fut = [], []
        for k, H in Hs.items():
            p = H[(H.date < D) & (H.date >= D - pd.Timedelta(days=84))].copy()
            ft = H[H.date == D][["item_id", "timestamp"] + fut_cols].copy()
            p["price"] = p.price.ffill().bfill()
            p[past_cols + fut_cols] = p[past_cols + fut_cols].ffill().fillna(0)
            ft[fut_cols] = ft[fut_cols].ffill().fillna(0)
            past.append(p[["item_id", "timestamp", "price"] + fut_cols + past_cols]); fut.append(ft)
        pr = pipe.predict_df(pd.concat(past), future_df=None if plain else pd.concat(fut), target="price",
                             prediction_length=24, quantile_levels=list(QS))
        for k in Hs:
            x = pr[pr.item_id == R2.name(*k)]
            save_rows(label, R2.name(*k), D, q=np.sinh(np.column_stack([x[str(t)].to_numpy() for t in QS])))
        print(label, "done", flush=True)
    from timestral import TimestralForecaster
    model = TimestralForecaster.from_pretrained("mistralai/Timestral-209M")
    for k, H in Hs.items():
        p = H[(H.date < D) & (H.date >= D - pd.Timedelta(days=84))]
        both = H[(H.date <= D) & (H.date >= D - pd.Timedelta(days=84))]
        fc = model.forecast(p.price.ffill().bfill().to_numpy(float)[None, None], prediction_length=24,
                            past_covariates=p[["da", "others"]].ffill().fillna(0).to_numpy(float).T[None],
                            known_covariates=both[["demand"]].ffill().fillna(0).to_numpy(float).T[None],
                            categorical_known_covariates=both[["dow", "hour"]].to_numpy(float).T[None])
        lv = [round(x, 2) for x in fc.quantile_levels]
        qs = fc.quantiles[0, 0].numpy()
        save_rows("Timestral", R2.name(*k), D, q=np.sinh(np.column_stack([qs[:, lv.index(t)] for t in QS])))
    print("Timestral done", flush=True)
    if (D - TABPFN_GRID).days % 7:
        return
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion
    for product, area in SERIES:
        X, Y, _ = R2.design(panel, da, product, area)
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
        tr = L.loc[D - pd.Timedelta(days=R2.TABPFN_ROWS):D - pd.Timedelta(days=1)].dropna(subset=["y"])
        te = L.loc[[D]].sort_values("hour")
        m = TabPFNRegressor.create_default_for_version(ModelVersion.V2, ignore_pretraining_limits=True)
        m.fit(tr[cols].fillna(tr[cols].mean()).to_numpy(float), tr.y.to_numpy(float))
        q = np.array(m.predict(te[cols].fillna(tr[cols].mean()).to_numpy(float), output_type="quantiles",
                               quantiles=list(QS)))
        save_rows("TabPFN", R2.name(product, area), D, q=np.sinh(q).T)
        print(product, area, "TabPFN", flush=True)


def collect(D):
    out = []
    for f in sorted(ROWS.glob("*/*.csv")):
        r = pd.read_csv(f)
        r.insert(0, "series", f.stem)
        r.insert(0, "model", f.parent.name)
        out.append(r)
    x = pd.concat(out, ignore_index=True)
    x = x[pd.to_datetime(x.date) == D]
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"{D.date()}.csv.gz"
    if f.exists():
        raise SystemExit(f"{f.name} is already saved and is never changed")
    x.to_csv(f, index=False)
    n = x.groupby("model").series.nunique()
    print(n.to_string())
    print(f"{len(n)} models, saved {f.name}")


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "data":
        data(); sys.exit()
    D = pd.Timestamp(sys.argv[2])
    if what == "fitday":   # for r/live.R
        print(fit_day(D).date())
    elif what == "names":
        print(" ".join(R2.name(*x) for x in group(int(sys.argv[3]))))
    elif what == "export":
        export(D)
    elif what == "py":
        panel, da = load(D)
        for product, area in group(int(sys.argv[3])):
            round1(panel, da, product, area, D)
            nets(panel, da, product, area, D)
    elif what == "pre":
        pre(D)
    elif what == "collect":
        collect(D)
