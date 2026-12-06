"""Can a fall be predicted? Discrete-time hazard models on the market-month table from hazard.py: the chance a fall
starts in the next 6 months, fitted with Firth's penalty and scored only on markets (or months) left out of the fit.
Also a bootstrap over groups of markets, placebos, lead times, false alarms, reliability and each market's chance now.
Reads and writes results/hazard. Runs after hazard.py.
    python src/hazard_fit.py
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "hazard"
Y = "y6"
SEED = 6122026
BOOT, PLACEBOS = 2000, int(os.environ.get("PLACEBOS", 1000))
LINE = 2          # a warning: chance at least twice the base rate
GAP = 12          # forward in time: a row's outcome is known 12 months on
MIN_WAVES = 3     # forward in time: fit once the past holds falls from 3 waves

PRICES = ["change 3m", "from 12m high", "log variance"]
WARN = ["variance trend", "autocorrelation trend"]
MODELS = {"M0 base rate": [], "M1 prices": PRICES, "M2 early warning": WARN, "M3 headroom": ["headroom"],
          "M4 batteries": ["log share"], "M5 batteries and headroom": ["log share", "headroom"],
          "M4 batteries, date counted": ["log share counted"], "M5 batteries and headroom, date counted": ["log share counted", "headroom"],
          "M4 placebo: a line in time": ["time"]}
SINGLE = {f"one input: {c}": [c] for c in PRICES + WARN}
ALL = ["M0 base rate", "M1 prices", "M2 early warning", "M3 headroom"] + list(SINGLE)
BATT = list(MODELS)


def firth(X, y, it=50):
    """logit with Firth's penalty (Jeffreys prior), so few falls and separation give finite estimates"""
    X = np.column_stack([np.ones(len(y)), X])
    b = np.zeros(X.shape[1])
    for _ in range(it):
        p = 1 / (1 + np.exp(-X @ b))
        w = p * (1 - p)
        I = X.T @ (X * w[:, None])
        Ii = np.linalg.pinv(I)
        h = np.einsum("ij,jk,ik->i", X * np.sqrt(w)[:, None], Ii, X * np.sqrt(w)[:, None])
        step = Ii @ (X.T @ (y - p + h * (.5 - p)))
        b += step
        if np.max(np.abs(step)) < 1e-8:
            break
    return b


def fit_predict(tr, te, cols):
    if not cols:
        r = (tr[Y].sum() + .5) / (len(tr) + 1)
        return np.full(len(te), r)
    m, s = tr[cols].mean(), tr[cols].std().replace(0, 1)
    b = firth(((tr[cols] - m) / s).to_numpy(), tr[Y].to_numpy())
    z = np.column_stack([np.ones(len(te)), ((te[cols] - m) / s).to_numpy()]) @ b
    return 1 / (1 + np.exp(-z))


def held_out(d, cols, by):
    p = pd.Series(np.nan, index=d.index)
    for g in d[by].unique():
        te = d[by] == g
        p[te] = fit_predict(d[~te], d[te], cols)
    return p


def forward(d, cols):
    """fit on rows whose outcome was known by then, from the first month the past holds falls in 3 waves"""
    p = pd.Series(np.nan, index=d.index)
    t = d.month.map(lambda x: pd.Period(x, "M"))
    for m in sorted(t.unique()):
        tr = d[t <= m - GAP]
        if tr[tr[Y] == 1].wave.nunique() < MIN_WAVES or tr[Y].nunique() < 2:
            continue
        te = t == m
        p[te] = fit_predict(tr, d[te], cols)
    return p


def score(p, y):
    ok = p.notna()
    p, y = p[ok].clip(1e-4, 1 - 1e-4), y[ok]
    ls = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    return {"rows": int(ok.sum()), "falls ahead": int(y.sum()), "log score": ls, "brier": np.mean((p - y) ** 2),
            "auc": roc_auc_score(y, p) if y.nunique() == 2 else np.nan}


def ls_rows(p, y):
    p = p.clip(1e-4, 1 - 1e-4)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def boot(d, P, a, b, by, rng):
    """log score of b minus a, bootstrapping whole groups"""
    diff = (ls_rows(P[b], d[Y]) - ls_rows(P[a], d[Y]))
    g = d[by].to_numpy()
    groups = np.unique(g)
    sums = pd.Series(diff.to_numpy()).groupby(g).sum()
    ns = pd.Series(1, index=d.index).groupby(g).sum()
    out = []
    for _ in range(BOOT):
        k = rng.choice(groups, len(groups))
        out.append(sums[k].sum() / ns[k].sum())
    return diff.mean(), np.quantile(out, .05), np.quantile(out, .95)


def lead(d, p, line):
    """for each fall ahead: months before it that the chance first passed the line; false alarms per market-year"""
    rows = []
    x = d.assign(p=p, t=d.month.map(lambda m: pd.Period(m, "M")))
    for w, g in x[x[Y] == 1].groupby(["series", "wave"]):
        fell = g.t.max() + 1   # the last row before a fall is the month before it
        spell = x[(x.series == w[0]) & (x.t < fell) & (x.t >= fell - 24)]
        hit = spell[spell.p >= line]
        rows.append({"series": w[0], "wave": w[1], "months ahead": int((fell - hit.t.min()).n) if len(hit) else 0})
    quiet = x[x[Y] == 0]
    alarms = (quiet.p >= line).sum() / (len(quiet) / 12)
    return pd.DataFrame(rows), alarms


def corp(p, y):
    ok = p.notna()
    iso = IsotonicRegression(out_of_bounds="clip").fit(p[ok], y[ok])
    q = np.linspace(0, p[ok].max(), 21)
    return pd.DataFrame({"chance": q, "share that fell": iso.predict(q)})


def answer(skill_m0, beats_m1, lo, placebo_p=None, beats_line=None):
    if skill_m0 <= 0:
        return "no warning"
    strong = beats_m1 and lo > 0 and (placebo_p is None or placebo_p < .05) and (beats_line is None or beats_line)
    return "warns" if strong else "points the right way, too few falls to tell"


def main():
    X = pd.read_csv(OUT / "rows.csv")
    F = pd.read_csv(OUT / "falls.csv")
    X["log variance"] = np.log(X.variance.clip(lower=1e-6))
    t0 = pd.Period("2019-01", "M")
    X["time"] = X.month.map(lambda m: (pd.Period(m, "M") - t0).n)
    flagged = set(F[(F["new market"] == True) | (F["market change"] == True)].wave)  # noqa: E712
    lab = X[X[Y].notna()].copy()
    lab["wave"] = lab.wave.fillna("")
    need = PRICES + WARN + ["headroom"]
    samples = {"all markets": lab.dropna(subset=need), "markets with a battery count": lab.dropna(subset=need + ["log share", "log share counted"])}
    samples["all markets, flagged falls out"] = samples["all markets"][~samples["all markets"].wave.isin(flagged)]
    samples["markets with a battery count, flagged falls out"] = samples["markets with a battery count"][
        ~samples["markets with a battery count"].wave.isin(flagged)]
    rng = np.random.default_rng(SEED)
    S, B, L, A, R, preds = [], [], [], [], [], {}
    for name, d in samples.items():
        models = BATT if "battery" in name else ALL
        base_rate = d[Y].mean()
        for scheme, how in (("leave out region and family", "group"), ("leave out region", "region"), ("forward in time", None)):
            P = {}
            for mo in models:
                cols = MODELS.get(mo) or SINGLE.get(mo) or []
                P[mo] = held_out(d, cols, how) if how else forward(d, cols)
                S.append({"sample": name, "scheme": scheme, "model": mo, **score(P[mo], d[Y])})
            if scheme == "forward in time":
                continue
            P = pd.DataFrame(P)
            if "flagged" not in name:
                preds[(name, scheme)] = P
            for mo in models[1:]:
                for ref in ("M0 base rate", "M1 prices"):
                    if mo != ref and not (ref == "M1 prices" and mo in SINGLE):
                        m_, lo, hi = boot(d, P, ref, mo, how, rng)
                        B.append({"sample": name, "scheme": scheme, "model": mo, "against": ref, "log score difference": m_,
                                  "5%": lo, "95%": hi, "groups": d[how].nunique()})
            if scheme == "leave out region and family" and "flagged" not in name:
                for mo in models:
                    ld, fa = lead(d, P[mo], LINE * base_rate)
                    L += [r | {"sample": name, "model": mo} for r in ld.to_dict("records")]
                    A.append({"sample": name, "model": mo, "line": LINE * base_rate, "false alarms per market-year": fa,
                              "falls warned": int((ld["months ahead"] > 0).sum()), "falls": len(ld)})
                    R += [r | {"sample": name, "model": mo} for r in corp(P[mo], d[Y]).to_dict("records")]
    S = pd.DataFrame(S)
    for (sm, sc), g in S.groupby(["sample", "scheme"]):
        base = g.loc[g.model == "M0 base rate", "log score"].iloc[0]
        S.loc[g.index, "skill"] = 1 - g["log score"] / base
    B = pd.DataFrame(B)

    # placebo: battery shares shuffled across markets within each month
    d = samples["markets with a battery count"]
    real = S.query("sample == 'markets with a battery count' and scheme == 'leave out region and family' and model == 'M4 batteries'")["log score"].iloc[0]
    pl = []
    for _ in range(PLACEBOS):
        x = d.copy()
        for _, i in x.groupby("month").groups.items():
            x.loc[i, "log share"] = rng.permutation(x.loc[i, "log share"].to_numpy())
        pl.append(score(held_out(x, ["log share"], "group"), x[Y])["log score"])
    pl = np.array(pl)
    PL = pd.DataFrame({"model": ["M4 batteries"], "log score": [real], "placebos": [PLACEBOS],
                       "placebos as good": [int((pl <= real).sum())], "placebo median": [np.median(pl) if len(pl) else np.nan]})
    pp = (PL["placebos as good"].iloc[0] + 1) / (PLACEBOS + 1)

    # the answers, leaving out region and family
    def get(sample, model, ref):
        r = B[(B["sample"] == sample) & (B.scheme == "leave out region and family") & (B.model == model) & (B.against == ref)]
        return r.iloc[0] if len(r) else None

    def ls(sample, model):
        return S.query("sample == @sample and scheme == 'leave out region and family' and model == @model")["log score"].iloc[0]

    ans = []
    bs = "markets with a battery count"
    line_ls = ls(bs, "M4 placebo: a line in time")
    for mo in ("M4 batteries", "M5 batteries and headroom", "M4 batteries, date counted", "M5 batteries and headroom, date counted"):
        g0, g1 = get(bs, mo, "M0 base rate"), get(bs, mo, "M1 prices")
        sk = 1 - ls(bs, mo) / ls(bs, "M0 base rate")
        ans.append({"input": mo, "sample": bs, "skill over base rate": sk, "beats prices": g1["log score difference"] < 0,
                    "interval against base rate": f"{-g0['95%']:.4f} to {-g0['5%']:.4f}",
                    "placebo p": pp if mo == "M4 batteries" else np.nan, "beats a line in time": ls(bs, mo) < line_ls,
                    "answer": answer(sk, g1["log score difference"] < 0, -g0["95%"], pp if mo == "M4 batteries" else None, ls(bs, mo) < line_ls)})
    for mo in ("M1 prices", "M2 early warning", "M3 headroom"):
        g0 = get("all markets", mo, "M0 base rate")
        sk = 1 - ls("all markets", mo) / ls("all markets", "M0 base rate")
        ans.append({"input": mo, "sample": "all markets", "skill over base rate": sk, "beats prices": np.nan,
                    "interval against base rate": f"{-g0['95%']:.4f} to {-g0['5%']:.4f}",
                    "answer": answer(sk, True, -g0["95%"])})
    ANS = pd.DataFrame(ans)

    # each market's chance now: fitted on every labelled row, at its latest month
    nowr = X.sort_values("month").groupby("series").tail(1).copy()
    out = nowr[["series", "region", "family", "month", "price", "headroom", "share", "share counted"]].copy()
    for mo, smp in (("M1 prices", "all markets"), ("M3 headroom", "all markets"), ("M4 batteries", bs), ("M5 batteries and headroom", bs)):
        cols = MODELS[mo]
        ok = nowr[cols].notna().all(axis=1)
        out.loc[ok, mo] = fit_predict(samples[smp], nowr[ok], cols)

    S.round(5).to_csv(OUT / "scores.csv", index=False)
    B.round(5).to_csv(OUT / "bootstrap.csv", index=False)
    pd.DataFrame(L).to_csv(OUT / "lead.csv", index=False)
    pd.DataFrame(A).round(4).to_csv(OUT / "alarms.csv", index=False)
    pd.DataFrame(R).round(4).to_csv(OUT / "reliability.csv", index=False)
    PL.round(5).to_csv(OUT / "placebo.csv", index=False)
    ANS.round(4).to_csv(OUT / "answers.csv", index=False)
    out.round(4).to_csv(OUT / "now.csv", index=False)
    for (name, scheme), P in preds.items():
        tag = "battery" if "battery" in name else "all"
        samples[name][["series", "month", Y]].join(P.round(4)).to_csv(OUT / f"chances_{tag}_{'region' if scheme == 'leave out region' else 'group'}.csv", index=False)

    pd.set_option("display.width", 250)
    for name, d in samples.items():
        print(f"{name}: {len(d)} months, {d.series.nunique()} markets, {int(d[Y].sum())} months with a fall ahead, "
              f"{d[d[Y] == 1].wave.nunique()} waves, base rate {d[Y].mean():.3f}")
    print(S[S.scheme == "leave out region and family"].round(3).to_string(index=False))
    print(S[S.scheme != "leave out region and family"].groupby(["sample", "scheme", "model"])[["log score", "skill", "auc"]].first().round(3).to_string())
    print(PL.round(4).to_string(index=False))
    print(pd.DataFrame(A).round(3).to_string(index=False))
    print(ANS.round(3).to_string(index=False))
    print(out.dropna(subset=["M4 batteries"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
