"""The page: _site/index.html, what the backtest shows, each conclusion with the one chart behind it, from results/.
The live forecasts are saved, not shown.
    python src/page.py
"""
import json
import sys
from datetime import datetime, timezone
from functools import cache
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).parent))
from explore import SERIES, WINDOWS  # noqa: E402
from round2_eval import DROP, name  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, SITE = ROOT / "results", ROOT / "_site"
RUN = RES / "all_nla"   # every model without look-ahead, run on github

AMBER, BLUE, VIOLET, RED, GREEN = "#c0800c", "#1c5cab", "#9085e9", "#b32640", "#15803d"
INK, GREY, LINE, GRID, BEIGE, PALE = "#1c1917", "#78716c", "#ebe7e3", "#f0ece8", "#a8a29e", "#d6d3d1"
FONT = "Instrument Sans, Segoe UI, Helvetica Neue, Arial, sans-serif"
PLOTLY_JS = "https://cdn.jsdelivr.net/npm/plotly.js-dist-min@4.1.1/plotly.min.js"
GITHUB = "https://github.com/jacobazu/nordic-reserve-regimes"
ICON = ('<svg width="18" height="18" viewBox="0 0 16 16" fill="currentColor"><path d="M8 0C3.58 0 0 3.58 0 8c0 '
        '3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94'
        '-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78'
        '-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27'
        's1.36.09 2 .27c1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 '
        '3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.01 8.01 0 0 0 16 8c0-4.42-3.58-8-8-8"/></svg>')

MODEL_NAME = {"yesterday": "yesterday's price", "last week": "last week's price", "regime": "regime, 2 states",
              "regime tvtp": "regime, moving chances", "regime 3": "regime, 3 states",
              "combination": "the average (LEAR, regime 3, 7-day mean)", "Chronos-2": "Chronos-2 with inputs",
              "Chronos-2 prices only": "Chronos-2 on prices only (a check)"}
QUESTION = {"Q1": "LEAR beats yesterday's price", "Q2": "a regime model beats LEAR",
            "Q3": "3 states beat LEAR on mFRR", "Q4": "outside inputs help LEAR",
            "Q5": "the average beats LEAR", "Q6": "LEAR earns a battery more than yesterday's price"}


def mname(m):
    return MODEL_NAME.get(m, m)


# small parts

def style(fig, height, legend=True, legend_y=-0.3, **kw):
    fig.update_layout(
        height=height, margin=dict(l=10, r=16, t=34, b=10), font=dict(family=FONT, color=GREY, size=12.5),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", showlegend=legend, bargap=0.35,
        legend=dict(orientation="h", x=0, y=legend_y, font=dict(color=INK)),
        hoverlabel=dict(bgcolor="#ffffff", bordercolor=LINE, font=dict(color=INK, family=FONT)), **kw)
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=LINE, color=GREY, automargin=True)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=LINE, color=GREY, automargin=True)
    fig.update_annotations(font=dict(color=INK, size=13))
    return fig.to_html(full_html=False, include_plotlyjs=False, config=dict(displayModeBar=False, responsive=True))


def table(df, num=()):
    head = "".join(f"<th{' class=n' if c in num else ''}>{escape(str(c))}</th>" for c in df.columns)
    body = "".join("<tr>" + "".join(f"<td{' class=n' if c in num else ''}>{v if str(v).startswith('<') else escape(str(v))}</td>"
                                    for c, v in r.items()) + "</tr>" for _, r in df.iterrows())
    return f"<div class='scroll'><table><tr>{head}</tr>{body}</table></div>"


def light(state):
    s = {"yes": ("yes", "&#10003;"), "no": ("no", "&#10005;")}[state]
    return f"<span class='light {s[0]}'>{s[1]}</span><span class='lw'>{s[0]}</span>"


def ratio(v):
    """short: 0.99, 5.14, 38, 2.7e6 (blown-up models reach 1e40)"""
    if v >= 1e4:
        e = int(np.floor(np.log10(v)))
        return f"{v / 10 ** e:.1f}e{e}"
    return f"{v:.2f}" if v < 10 else f"{v:,.0f}"


def pv(p):
    return "" if pd.isna(p) else "<0.001" if p < 0.0005 else f"{p:.3f}"


def pct(x, d=0):
    return f"{x * 100:.{d}f}%"


def span(lo, hi):
    a, b = f"{lo * 100:.0f}", f"{hi * 100:.0f}"
    return f"{a}%" if a == b else f"{a} to {b}%"


def day(d):
    return f"{d.day} {d:%b %Y}"


def read(path, **kw):
    f = RES / path
    return pd.read_csv(f, **kw) if f.exists() else None


def res(f, **kw):
    return pd.read_csv(RUN / f, **kw)


def row(x, **kw):
    for k, v in kw.items():
        x = x[x[k] == v]
    return x.iloc[0]


def holds(ok, text):
    """a conclusion is only printed while the results still say it"""
    if not ok:
        raise SystemExit(f"the results no longer say: {text}")
    return text


def edge(fig, x, text):
    fig.add_vline(x=x, line=dict(color=INK, width=1))
    fig.add_annotation(x=x, y=1, yref="paper", yanchor="bottom", xanchor="right", xshift=-4, text=text, showarrow=False)


def bars(items, title, height, top=100, suffix="%"):
    """horizontal bars, (label, value, colour), the value written at the end"""
    fig = go.Figure(go.Bar(x=[v for _, v, _ in items], y=[n for n, _, _ in items], orientation="h",
                           marker=dict(color=[c for *_, c in items], cornerradius=4), cliponaxis=False,
                           text=[f"{v:.0f}{suffix}" for _, v, _ in items], textposition="outside", textfont=dict(color=INK),
                           hovertemplate="%{y}: %{x:.1f}" + suffix + "<extra></extra>"))
    fig.update_yaxes(categoryorder="array", categoryarray=[n for n, _, _ in items][::-1], showgrid=False)
    fig.update_xaxes(range=[0, top * 1.08], title=title, ticksuffix=suffix)
    return style(fig, height, legend=False)


def series_name(product, area):
    return product if product.startswith("FCR-") else f"{product} {area}"


@cache
def pooled(loss):
    """per series: each model's loss over yesterday's price's"""
    w = res("scores_drop.csv").pivot_table(index=["product", "area"], columns="model", values=loss)
    return w.div(w["yesterday"], axis=0)


@cache
def days_stats():
    """the average's mean, daily high and ranges against the real price, every series and day of the backtest"""
    x = res("days.csv.gz")
    x = x[x.series != name(*DROP)].sort_values(["series", "date", "hour"])
    R, F, lo, hi = (x[c].to_numpy().reshape(-1, 24) for c in ("real", "mean", "q0.05", "q0.95"))
    return {"fm": F.mean(), "rm": R.mean(), "fh": F.max(1).mean(), "rh": R.max(1).mean(),
            "above": np.mean(R > hi), "below": np.mean(R < lo)}


# the conclusions, each with what shows it

def against_yesterday():
    c, m = pooled("crps")["LEAR"], pooled("mse")["LEAR"]
    q = res("questions_round1_drop.csv")
    a, b = row(q, question="Q1", loss="crps"), row(q, question="Q1", loss="mse")
    wins = (c < 1).sum()
    text = holds(a["p holm"] < .05 and b["p holm"] < .05,
                 f"A lasso per hour (LEAR) beats yesterday's price: CRPS {pct(1 - a['a / b'])} lower, squared error "
                 f"{pct(1 - b['a / b'])} lower, and lower CRPS on {f'all {wins}' if wins == len(c) else f'{wins} of {len(c)}'} series.")
    names = [series_name(*k) for k in c.index]
    jitter = np.random.default_rng(1).uniform(-0.2, 0.2, len(c))
    fig = go.Figure()
    for k, v in enumerate((c, m)):
        fig.add_trace(go.Scatter(x=v.to_numpy(), y=k + jitter, mode="markers", customdata=names,
                                 marker=dict(color=BLUE, size=10, opacity=0.85, line=dict(color="#ffffff", width=1.5)),
                                 hovertemplate="%{customdata}: %{x:.2f}<extra></extra>"))
    edge(fig, 1, "yesterday's price")
    fig.update_yaxes(tickvals=[0, 1], ticktext=["CRPS", "squared error"], range=[-0.6, 1.6], showgrid=False)
    fig.update_xaxes(range=[0, max(1.12, c.max() + .05, m.max() + .05)], title="LEAR's error over yesterday's price's, a dot per series")
    return dict(title="LEAR against yesterday's price, a dot per series", texts=[text], chart=style(fig, 220, legend=False),
                note=f"Pooled over the series, one-sided Diebold-Mariano: p {pv(a['p holm'])} on CRPS and {pv(b['p holm'])} on squared "
                     f"error. {series_name(*DROP)} is left out, its price is near 0.")


def beats_lear():
    q = res("questions_round1_drop.csv")
    rows = [("the average of LEAR, regime 3 and the 7-day mean", row(q, question="Q5", loss="crps"), AMBER),
            ("LEAR with outside inputs", row(q, question="Q4", loss="crps"), BLUE),
            ("LEAR + regime", row(q, question="Q2", a="LEAR + regime"), VIOLET),
            ("regime, 3 states", row(q, question="Q2", a="regime 3"), VIOLET),
            ("regime, 3 states, on mFRR", row(q, question="Q3"), VIOLET)]
    q5m, q4m = row(q, question="Q5", loss="mse"), row(q, question="Q4", loss="mse")
    c = pooled("crps")
    other = c[["regime", "regime tvtp"]].mean() / c["LEAR"].mean()   # the regime models not in the questions
    none = holds(q4m["p holm"] >= .05 and all(r["p holm"] >= .05 for _, r, _ in rows[1:]) and (other > 1).all(),
                 "None of the Markov regime-switching models beats LEAR, and outside inputs don't help it.")
    gain = 1 - np.array([rows[0][1]["a / b"], q5m["a / b"]])
    avg = holds(rows[0][1]["p holm"] < .05 and q5m["p holm"] < .05,
                f"A plain average of LEAR, a 3-state regime model and the 7-day mean is {span(gain.min(), gain.max())} better "
                "than LEAR on both scores.")
    fig = go.Figure()
    for n, r, col in rows:
        fig.add_trace(go.Scatter(x=[r["a / b"]], y=[n], mode="markers+text", marker=dict(color=col, size=13, line=dict(color="#ffffff", width=2)),
                                 text=[f"  {r['a / b']:.2f}, p {pv(r['p holm'])}  "], textfont=dict(color=INK),
                                 textposition="middle left" if r["a / b"] < 1 else "middle right",
                                 hovertemplate=f"{n}: %{{x:.3f}}<extra></extra>"))
    edge(fig, 1, "LEAR")
    xs = [r["a / b"] for _, r, _ in rows]
    fig.update_yaxes(categoryorder="array", categoryarray=[n for n, _, _ in rows][::-1], showgrid=False)
    fig.update_xaxes(range=[min(xs) - .09, max(xs) + .1], title="CRPS over LEAR's")
    return dict(title="Against LEAR, CRPS", texts=[none, avg], chart=style(fig, 270, legend=False),
                note=f"Pooled over the {len(c)} series, one-sided Diebold-Mariano, Holm over the two regime models. On squared "
                     f"error the average is {q5m['a / b']:.2f} (p {pv(q5m['p holm'])}), outside inputs {q4m['a / b']:.2f}. The regime "
                     f"models with 2 states and with moving chances, not in the questions, are at {other['regime']:.2f} and "
                     f"{other['regime tvtp']:.2f}.")


def newer():
    q = res("questions_drop.csv")
    w = res("per_series_drop.csv").query("loss == 'crps'").set_index("a")
    c = q[(q.question == "R2-Q1") & (q.loss == "crps")]
    c = c.assign(wins=c.a.map(w["a lower"]).astype(int), n=c.a.map(w["series"]).astype(int)).sort_values(["wins", "a / b"], ascending=[False, True])
    nets = c[c.a.str.contains("network|PyTorch")]
    bmt = row(c, a="BMT-X")
    p = pooled("crps")
    blown = p["Chronos-2"] / p["LEAR"] > 2
    ck = "Chronos-2 prices only"   # a check in the rules, not a candidate
    ck_r, ck_wins, ck_mse = row(q, question="check", a=ck, loss="crps")["a / b"], int((p[ck] < p["LEAR"]).sum()), pooled("mse")[ck].mean()
    text = holds(bmt["p holm"] >= .05 and abs(bmt["a / b"] - 1) < .02 and nets.wins.max() == 0 and ck_r < 1 and ck_mse > 1
                 and row(c, a="Chronos-2")["p holm"] >= .05 and blown.sum() == 1,
                 "Boosting with multiple testing ties LEAR on CRPS, and the neural networks lose on every series. A pretrained model "
                 f"(Chronos-2) on prices alone has {pct(1 - ck_r)} lower CRPS than LEAR, but on squared error it is worse than "
                 "yesterday's price. It was listed as a check, not a candidate, and the version with inputs breaks down on one series "
                 f"({series_name(*blown.idxmax())}).")
    b = [(mname(a), k, n, r, RED) for a, k, n, r in zip(c.a, c.wins, c.n, c["a / b"])] + [(mname(ck), ck_wins, len(p), ck_r, BEIGE)]
    fig = go.Figure(go.Bar(x=[x[1] for x in b], y=[x[0] for x in b], orientation="h", marker=dict(color=[x[4] for x in b], cornerradius=4),
                           cliponaxis=False, text=[f"{k} of {n}, overall {ratio(r)}" for _, k, n, r, _ in b],
                           textposition="outside", textfont=dict(color=INK), hovertemplate="%{y}: %{x} series<extra></extra>"))
    fig.update_yaxes(categoryorder="array", categoryarray=[x[0] for x in b][::-1], showgrid=False)
    fig.update_xaxes(range=[0, len(p) * 1.45], title="series where its CRPS is below LEAR's")
    t, tp = row(q, question="check", a="Timestral", loss="crps"), row(res("tabpfn_drop.csv"), loss="crps")
    return dict(title="Newer models against LEAR", texts=[text], chart=style(fig, 330, legend=False),
                note="Overall: pooled CRPS over LEAR's. Their rules were written before they ran, on days already known. Chronos-2 on "
                     f"prices only has {ck_mse:.2f} times the squared error of yesterday's price. Not in the test: TabPFN, run every 7th "
                     f"day ({tp['a / b']:.2f} on its {int(tp.days)} days), and Timestral, out after these days, so it may have seen them "
                     f"({t['a / b']:.2f}).")


def ranges():
    b = res("bands_drop.csv").query("model == 'combination'").set_index("group").reindex(["aFRR", "mFRR", "FCR-N/D", "FCR DK1"])
    lo, hi = b["in 90% band"].min(), b["in 90% band"].max()
    text = holds(lo > .85 and hi < .97, f"Its 90% range holds {span(lo, hi)} of the real prices.")
    fig = go.Figure()
    for col, n, c in (("in 50% band", "50% range", BLUE), ("in 90% band", "90% range", AMBER)):
        fig.add_trace(go.Scatter(x=b[col] * 100, y=b.index, mode="markers+text", name=n, marker=dict(color=c, size=13, line=dict(color="#ffffff", width=2)),
                                 text=[f"  {pct(v)}" for v in b[col]], textposition="middle right", textfont=dict(color=INK, size=11.5),
                                 hovertemplate=f"%{{y}}, {n}: %{{x:.1f}}%<extra></extra>"))
    for x in (50, 90):
        fig.add_vline(x=x, line=dict(color=BEIGE, width=1, dash="dot"))
    fig.update_yaxes(categoryorder="array", categoryarray=list(b.index)[::-1], showgrid=False)
    fig.update_xaxes(range=[30, 106], tickvals=[30, 50, 70, 90], ticktext=["30%", "50%", "70%", "90%"], title="real prices inside the range")
    d = days_stats()
    return dict(title="Real prices inside the average's ranges", texts=[text], chart=style(fig, 270), extra=day_chart(),
                note=f"The average's ranges, by product. The real price is below the 5% line in {pct(d['below'], 1)} of hours and above the "
                     f"95% line in {pct(d['above'], 1)}. On average the forecast is right, {d['fm']:.2f} against a real {d['rm']:.2f} EUR "
                     f"per MW and hour, but its daily high is {d['fh']:.0f} against a real {d['rh']:.0f}.")


def battery():
    b = res("battery_vs_lear.csv").set_index("model")
    s = b["share of perfect foresight"]
    lear = (s / b["vs LEAR"]).median()
    q6 = row(res("questions_round1_drop.csv"), question="Q6")
    text = holds(q6["a / b"] > 1 and q6["p holm"] >= .05,
                 f"For a battery, LEAR is worth {pct(q6['a / b'] - 1, 1)} more than yesterday's price, and that is not significant "
                 f"(p {q6['p holm']:.2f}).")
    chart = bars([("day-ahead trading only", s["day-ahead only"] * 100, PALE), ("with reserves, on yesterday's price", s["yesterday"] * 100, BEIGE),
                  ("with reserves, on LEAR", lear * 100, BLUE), ("with reserves, on the average", s["combination"] * 100, AMBER),
                  ("perfect foresight", s["perfect foresight"] * 100, INK)], "share of what perfect foresight earns", 250)
    return dict(title="A battery, share of what perfect foresight earns", texts=[text], chart=chart,
                note=f"1 MW, 2 MWh in {', '.join(sorted(res('battery.csv').area.unique()))}: reserves picked from the forecast, then "
                     "day-ahead trading, paid as cleared, always accepted, no activation, so an upper bound. LEAR earns "
                     f"{pct(q6['a / b'] - 1, 1)} more than yesterday's price (p {pv(q6['p holm'])}), the average "
                     f"{pct(b.loc['combination', 'vs LEAR'] - 1, 1)} more than LEAR (p {pv(b.loc['combination', 'p (earns more than LEAR)'])}).")


FCR3 = ["FCR-D up", "FCR-D down", "FCR-N"]
FC = {"FCR-D up": BLUE, "FCR-D down": VIOLET, "FCR-N": AMBER}


def price_time():
    m = read("cannibal/monthly.csv", parse_dates=["month"])
    pts = pd.read_csv(ROOT / "sources" / "svk_prequalified.csv", parse_dates=["date"])
    pts = pts[pts.kind == "storage"]
    old = pd.read_csv(ROOT / "sources" / "battery_mw.csv", parse_dates=["date"])
    old = old[(old.country == "SE") & (old.date < "2023-06-30") & (old.date >= m.month.min())]
    old = old.assign(product=old.measure.str.replace("battery prequalified ", ""))
    pts = pd.concat([old[["date", "product", "mw"]], pts[["date", "product", "mw"]]])
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1, row_heights=[0.6, 0.4],
                        subplot_titles=["Price, EUR per MW and hour, monthly mean (log)", "Batteries approved per product, MW"])
    for p in FCR3:
        x = m[m["product"] == p]
        fig.add_trace(go.Scatter(x=x.month, y=x.price, name=p, legendgroup=p, line=dict(color=FC[p], width=2),
                                 hovertemplate="%{y:.1f}"), 1, 1)
        fig.add_trace(go.Scatter(x=x.month + pd.Timedelta(days=14), y=x["battery mw"], legendgroup=p, showlegend=False, name=p, line=dict(color=FC[p], width=1, dash="dot"),
                                 hoverinfo="skip"), 2, 1)
        q = pts[pts["product"] == p]
        fig.add_trace(go.Scatter(x=q.date, y=q.mw, mode="markers", legendgroup=p, showlegend=False, name=p,
                                 marker=dict(color=FC[p], size=10, line=dict(color="#ffffff", width=2)), hovertemplate="%{y:,.0f} MW"), 2, 1)
    fig.update_yaxes(type="log", tickvals=[3, 10, 30, 100], row=1, col=1)
    fig.add_vline(x=pd.Timestamp("2024-02-01"), line=dict(color=BEIGE, width=1))
    return style(fig, 500, legend_y=-0.1)


def sweden(t0):
    m = read("cannibal/monthly.csv", parse_dates=["month"]).sort_values("month")
    fall = [1 - g.price.tail(6).mean() / g.price.head(6).mean() for _, g in m.groupby("product")]
    mw = m.groupby("product")["battery mw"].last().max()
    p = read("placebo/scores.csv")
    s = p.set_index(["product", "model"])["rmse (log)"]
    prods = list(p["product"].unique())
    line = sum(s[k, "straight line"] < s[k, "battery MW"] for k in prods)
    month = all(s[k, "mean of the last 28 days"] < min(s[k, "battery MW"], s[k, "straight line"]) for k in prods)
    corr = read("placebo/corr.csv").iloc[:, 1].min()
    text = holds((p[p.model == "no battery"]["p battery better"] < .05).all() and line >= 2 and corr > .95,
                 "Batteries can't be shown to explain the fall in Swedish FCR prices: battery capacity has grown almost along a straight "
                 "line, a line in its place does as well, and there is only one fall in the data. So for now this part only describes "
                 "what happened.")
    return dict(title="Swedish FCR prices and batteries", texts=[text], chart=price_time(),
                note=f"Monthly mean prices and batteries approved, per product. Prices fell {span(min(fall), max(fall))} from "
                     f"{m.month.min().year} to {m.month.max().year} while batteries grew to {round(mw, -1):,.0f} MW. Grey line: 1 Feb 2024, "
                     f"marginal pricing from then. Daily forecasts fitted to {day(t0 - pd.Timedelta(days=1))} and tested on the same days: "
                     f"a battery term beats none on all three, and a straight line in its place, tried after the test, does better on {line} "
                     f"of {len(prods)}. Battery MW and the line correlate {corr:.2f}"
                     + (", and the mean of the last 28 days beats both." if month else "."))


# any day of the backtest, under the peak hour

DAY_JS = """
<script>
const B = __DATA__;
const products = [...new Set(B.series.map(s => s[0]))];
const at = { p: products[0], a: null, i: B.days.length - 1 };
const got = {};
const areas = p => B.series.filter(s => s[0] === p).map(s => s[1]);
const file = () => B.series.find(s => s[0] === at.p && s[1] === at.a)[2];
const W = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"], M = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const when = d => { const t = new Date(d + "T12:00:00Z"); return `${W[t.getUTCDay()]} ${t.getUTCDate()} ${M[t.getUTCMonth()]} ${t.getUTCFullYear()}`; };
const pills = (id, items, on, fn) => {
  const el = document.getElementById(id); el.replaceChildren();
  items.forEach(([v, t]) => { const b = document.createElement("button"); b.textContent = t; b.className = v === on ? "active" : "";
    b.setAttribute("aria-pressed", v === on); b.onclick = () => { fn(v); draw(); }; el.append(b); });
};
function calendar() {
  // a row per month, a square per day
  const el = document.getElementById("btcal"); el.replaceChildren();
  let month, row;
  B.days.forEach((d, i) => {
    const t = new Date(d + "T12:00:00Z");
    if (t.getUTCMonth() !== month) {
      month = t.getUTCMonth(); row = document.createElement("div"); row.className = "mrow";
      const s = document.createElement("span"); s.textContent = M[month]; row.append(s);
      for (let k = 1; k < t.getUTCDate(); k++) row.append(document.createElement("u"));
      el.append(row);
    }
    const b = document.createElement("button"); b.className = i === at.i ? "on" : ""; b.title = when(d);
    b.setAttribute("aria-label", when(d)); b.setAttribute("aria-pressed", i === at.i);
    b.onclick = () => { at.i = i; draw(); }; row.append(b);
  });
}
const H = [...Array(24).keys()];
async function draw() {
  const as = areas(at.p);
  if (!as.includes(at.a)) at.a = as.includes("DK1") ? "DK1" : as[0];
  pills("btp", products.map(p => [p, p]), at.p, v => at.p = v);
  pills("bta", as.map(a => [a, at.p.startsWith("FCR-") ? "Nordic" : a]), at.a, v => at.a = v);
  calendar();
  document.getElementById("btday").textContent = when(B.days[at.i]);
  const f = file(), i = at.i;
  got[f] = got[f] || fetch("days/" + f + ".json").then(r => r.json());
  const z = await got[f];
  if (f !== file() || i !== at.i) return;   // picked again meanwhile
  const line = (y, name, color, extra) => ({ x: H, y, name, mode: "lines", line: Object.assign({ color, width: 2 }, extra), hovertemplate: "%{y:.1f}" });
  const band = (lo, hi, name, color) => [
    { x: H, y: lo, mode: "lines", line: { width: 0 }, hoverinfo: "skip", showlegend: false },
    { x: H, y: hi, mode: "lines", line: { width: 0 }, fill: "tonexty", fillcolor: color, name, hoverinfo: "skip" }];
  Plotly.react("btfan", [...band(z.a[i], z.e[i], "90% range", "rgba(192,128,12,0.14)"), ...band(z.b[i], z.c[i], "50% range", "rgba(192,128,12,0.26)"),
    line(z.m[i], "forecast", "#c0800c"), line(z.y[i], "the day before", "#a8a29e", { dash: "dot" }), line(z.r[i], "real price", "#1c1917")],
    { height: 380, margin: { l: 10, r: 16, t: 10, b: 10 }, hovermode: "x unified", paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
      font: { family: "__FONT__", color: "#78716c", size: 12.5 }, legend: { orientation: "h", x: 0, y: -0.24, font: { color: "#1c1917" } },
      xaxis: { gridcolor: "#f0ece8", zeroline: false, automargin: true, title: { text: "hour" }, dtick: 3 },
      yaxis: { gridcolor: "#f0ece8", zeroline: false, automargin: true, title: { text: "EUR per MW and hour" }, rangemode: "tozero" } },
    { displayModeBar: false, responsive: true });
}
const box = document.getElementById("anyday");
box.addEventListener("toggle", () => { if (box.open) draw(); });   // drawn when opened, so it gets its width
</script>
"""


def day_chart():
    """a small file per series in _site/days, and the chart that loads them, folded"""
    x = res("days.csv.gz").sort_values(["series", "date", "hour"])
    (SITE / "days").mkdir(parents=True, exist_ok=True)
    cols = {"m": "mean", "a": "q0.05", "b": "q0.25", "c": "q0.75", "e": "q0.95", "y": "yesterday", "r": "real"}
    for s, g in x.groupby("series"):
        z = {k: [[None if np.isnan(v) else float(v) for v in d] for d in g[c].to_numpy(float).reshape(-1, 24)] for k, c in cols.items()}
        (SITE / "days" / f"{s}.json").write_text(json.dumps(z, separators=(",", ":")), encoding="utf-8")
    names = {name(p, a): (p, a) for p, a in SERIES}
    d = {"days": sorted(x.date.unique()), "series": [[*names[n], n] for n in names if n in set(x.series)]}
    return ("<details id='anyday'><summary>Any day of the test</summary>"
            "<div class='pick' id='btp'></div><div class='pick' id='bta'></div><div class='cal' id='btcal'></div>"
            "<p class='picked' id='btday'></p><div id='btfan'></div></details>"
            + DAY_JS.replace("__DATA__", json.dumps(d, separators=(",", ":"))).replace("__FONT__", FONT))


# every question with its test, folded at the end

def holm_p(x):
    return next(x[c] for c in ("p holm (within question and loss)", "p holm", "p (a better)") if c in x)


def questions_table():
    nla, lock, lock30 = res("questions_round1_drop.csv"), read("test/questions_drop.csv"), read("test/questions.csv")
    q, p = nla.question.str.split(" ").str[0], holm_p(nla)

    def cell(x, r):
        x = x[(x.question.str.split(" ").str[0] == r.question.split(" ")[0]) & (x.a == r.a) & (x.loss == r.loss)]
        return f"{x['a / b'].iloc[0]:.2f}  (p {pv(holm_p(x).iloc[0])})"

    rows = []
    for i, r in nla.iterrows():
        text = QUESTION[q[i]] + (f" ({mname(r.a)})" if q[i] == "Q2" else "")
        rows.append({"": light("yes" if p[i] < .05 else "no"), "Question": text,
                     "Score": {"mse": "squared error", "crps": "CRPS", "battery eur": "EUR"}[r.loss],
                     "without look-ahead": cell(nla, r), "first run": cell(lock, r), "first run, 30 series": cell(lock30, r)})
    df = pd.DataFrame(rows)
    return table(df, list(df.columns[3:]))


def tests():
    return ("<div class='card' id='tests'><div class='card-title'>The tests</div><p class='note'>Questions, scores and tests were written before "
            f"the test ran, in <a href='{GITHUB}/blob/master/RULES.md'>RULES.md</a>. The first run knew the demand of the day it "
            "forecast, found afterwards, so the run without it counts.</p>"
            f"<details><summary>Every question with its p-value</summary>{questions_table()}</details></div>")


def ref(*k):
    links = " and ".join(f"<a href='#fig{i}'>{i}</a>" for i in k)
    return f" <span class='nw'>({'figs.' if len(k) > 1 else 'fig.'} {links})</span>"


def page():
    """the conclusion, close to what the email says, then the figures"""
    t0, t1 = map(pd.Timestamp, WINDOWS["test_nla"])
    nd = int(res("questions_round1_drop.csv").days.iloc[0])
    figs = [against_yesterday(), beats_lear(), ranges(), newer(), battery(), sweden(t0)]
    one, lear, rng, new, bat, swe = figs
    said = [(one["texts"][0], [one]), (lear["texts"][0], [lear]), (f"{lear['texts'][1]} {rng['texts'][0]}", [lear, rng]),
            (new["texts"][0], [new]), (bat["texts"][0], [bat]), (swe["texts"][0], [swe])]
    setup = (f"Day-ahead forecasts of {len(SERIES)} Nordic reserve capacity prices (aFRR, mFRR and FCR), with models from yesterday's "
             f"price to regime switching, boosting, neural networks and pretrained models. On {nd} test days from {t0:%B} to {t1:%B %Y}, "
             "with the rules written before the run and each forecast made from data up to the day before:")
    items = "".join(f"<li>{t}{ref(*(figs.index(f) + 1 for f in fs))}</li>" for t, fs in said)
    left = (f"One series ({series_name(*DROP)}) is left out of the pooled tests, because its price is close to 0 and its ratios "
            "explode. And the first run knew the demand of the day it forecast, found afterwards. The numbers above are from the "
            "rerun without it; <a href='#tests'>the tests</a> show both.")
    body = "".join(f"<div class='card' id='fig{i}'><div class='card-title'>Fig. {i}. {p['title']}</div>{p['chart']}"
                   f"<p class='note'>{p['note']}</p>{p.get('extra', '')}</div>" for i, p in enumerate(figs, 1))
    return (f"<div class='card'><div class='card-title'>Conclusion</div><p class='setup'>{setup}</p><ul class='concl'>{items}</ul>"
            f"<p class='note'>{left}</p></div>{body}{tests()}")


# the page around it

CSS = f"""
  html {{ background: #ffffff; }}
  body {{ margin: 0; min-height: 100vh; color: {INK}; font: 15px/1.5 {FONT}; background: #ffffff; }}
  header {{ padding: 8px 20px; border-bottom: 1px solid {LINE}; display: flex; flex-wrap: wrap; align-items: center; gap: 4px 14px; }}
  header h1 {{ font-size: 17px; font-weight: 600; margin: 10px 0; }}
  .wip {{ background: #fdf6e8; border: 1px solid #f0dcb4; color: #7a4a00; border-radius: 99px; padding: 1px 10px; font-size: 12px; font-weight: 600; }}
  header .links {{ margin-left: auto; font-size: 14px; display: flex; align-items: center; gap: 16px; }}
  header .links a {{ color: {GREY}; text-decoration: none; }}
  header .links svg {{ display: block; fill: {INK}; }}
  main {{ max-width: 980px; margin: 0 auto; padding: 18px 16px 40px; }}
  .card {{ background: #ffffff; border: 1px solid {LINE}; border-radius: 14px; padding: 16px 20px; margin-bottom: 18px; min-width: 0; scroll-margin-top: 12px; }}
  .card-title {{ font-weight: 500; margin-bottom: 8px; }}
  .setup {{ color: {GREY}; margin: 0 0 6px; }}
  .concl {{ margin: 0; padding-left: 20px; }}
  .concl li {{ padding: 4px 0; }}
  .nw {{ white-space: nowrap; }}
  .scroll {{ overflow-x: auto; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 14px; }}
  th, td {{ text-align: left; padding: 7px 12px 7px 0; border-bottom: 1px solid {LINE}; white-space: nowrap; }}
  th {{ color: {GREY}; font-weight: 500; font-size: 13px; }}
  .n {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .note {{ color: {GREY}; font-size: 13px; margin: 8px 0 0; }}
  .light {{ display: inline-flex; width: 18px; height: 18px; border-radius: 50%; align-items: center; justify-content: center; color: #ffffff; font-size: 11px; }}
  .light.yes {{ background: {GREEN}; }} .light.no {{ background: #b91c1c; }}
  .lw {{ color: {GREY}; font-size: 13px; margin-left: 8px; }}
  .cal {{ overflow-x: auto; padding: 4px 0 2px; }}
  .mrow {{ display: flex; align-items: center; gap: 3px; margin-bottom: 3px; }}
  .mrow span {{ width: 34px; color: {GREY}; font-size: 12px; flex: 0 0 34px; }}
  .mrow u, .mrow button {{ width: 18px; height: 18px; flex: 0 0 18px; border-radius: 4px; border: 0; padding: 0; background: #f3f1ee; }}
  .mrow u {{ background: none; }}
  .mrow button {{ cursor: pointer; }}
  .mrow button:hover {{ background: #e0dbd6; }}
  .mrow button.on {{ background: {INK}; }}
  .picked {{ font-weight: 500; margin: 10px 0 0; }}
  .pick {{ display: flex; flex-wrap: wrap; gap: 6px; margin: 10px 0 0; }}
  .pick button {{ font: 500 13px {FONT}; color: #57534e; background: #ffffff; border: 1px solid #e0dbd6; border-radius: 999px; padding: 4px 13px; cursor: pointer; }}
  .pick button:hover {{ color: {INK}; border-color: {BEIGE}; }}
  .pick button.active {{ color: #ffffff; background: {INK}; border-color: {INK}; }}
  details {{ margin-top: 12px; font-size: 14px; }}
  summary {{ cursor: pointer; color: {GREY}; font-size: 13.5px; }}
  a {{ color: #9a5b06; }}
  footer {{ color: {GREY}; font-size: 12px; text-align: center; padding: 0 16px 24px; }}
  @media (max-width: 700px) {{ header .links {{ margin-left: 0; }} .card {{ padding: 14px 12px; }} }}
"""


def render(body):
    built = datetime.now(timezone.utc)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="built" content="{built:%Y-%m-%dT%H:%M:%SZ}">
<title>Nordic reserve prices, a day ahead</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Instrument+Sans:wght@400;500;600;700&display=swap" rel="stylesheet">
<script src="{PLOTLY_JS}"></script>
<style>{CSS}</style>
</head>
<body>
<header><h1>Nordic reserve prices, a day ahead</h1><span class="wip">WIP</span>
<span class="links"><a href="https://jacobazu.github.io/">jacobazu.github.io</a><a href="{GITHUB}" aria-label="GitHub">{ICON}</a></span></header>
<main>{body}</main>
<footer>Updated {pd.Timestamp(built).tz_convert('Europe/Copenhagen'):%d %b %Y %H:%M} (Danish time). Data: Energi Data Service (Energinet), Svenska kraftnät, Fingrid (CC BY 4.0). <a href="{GITHUB}/blob/master/RULES.md">Rules</a></footer>
</body>
</html>
"""


def main():
    SITE.mkdir(exist_ok=True)
    (SITE / "index.html").write_text(render(page()), encoding="utf-8")
    print("index.html", f"{(SITE / 'index.html').stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
