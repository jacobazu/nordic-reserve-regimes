"""The page: _site/index.html, the backtest written up as an article, every number and chart read from results/.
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
RULES = f"{GITHUB}/blob/master/RULES.md"
SERIF = "'Source Serif 4', Georgia, Cambria, serif"
TITLE = "Forecasting Nordic reserve capacity prices a day ahead"
AUTHOR = "Jacob Qazizada"
NUM = {2: "two", 3: "three", 4: "four", 5: "five"}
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


def pp(p):
    """a p-value in a sentence"""
    return "p &lt; 0.001" if p < 0.0005 else f"p = {p:.3f}" if p < 0.01 else f"p = {p:.2f}"


def pboth(a, b):
    return f"{pp(a)} for both" if pp(a) == pp(b) else f"{pp(a)} and {pp(b)}"


def chg(r, d=0):
    """how far a ratio is from 1: 1.04 and 0.96 are both 4%"""
    return pct(abs(r - 1), d)


def of(k, n):
    return f"all {n}" if k == n else f"{k} of {n}"


def long_day(d):
    return f"{d.day} {d:%B %Y}"


def words(xs):
    xs = list(xs)
    return xs[0] if len(xs) == 1 else f"{', '.join(xs[:-1])} and {xs[-1]}"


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


# the figures, each with the numbers the text needs

def fig_yesterday():
    c, m = pooled("crps")["LEAR"], pooled("mse")["LEAR"]
    q = res("questions_round1_drop.csv")
    names = [series_name(*k) for k in c.index]
    jitter = np.random.default_rng(1).uniform(-0.2, 0.2, len(c))
    fig = go.Figure()
    for k, v in enumerate((c, m)):
        fig.add_trace(go.Scatter(x=v.to_numpy(), y=k + jitter, mode="markers", customdata=names,
                                 marker=dict(color=BLUE, size=10, opacity=0.85, line=dict(color="#ffffff", width=1.5)),
                                 hovertemplate="%{customdata}: %{x:.2f}<extra></extra>"))
    edge(fig, 1, "yesterday's price")
    fig.update_yaxes(tickvals=[0, 1], ticktext=["CRPS", "squared error"], range=[-0.6, 1.6], showgrid=False)
    fig.update_xaxes(range=[0, max(1.12, c.max() + .05, m.max() + .05)], title="LEAR's error over yesterday's price's")
    return dict(chart=style(fig, 220, legend=False), crps=row(q, question="Q1", loss="crps"), mse=row(q, question="Q1", loss="mse"),
                wins=int((c < 1).sum()), wins_mse=int((m < 1).sum()), n=len(c),
                cap="LEAR against yesterday's price. A dot per series: LEAR's mean CRPS or squared error over yesterday's "
                    "price's. Left of the line, LEAR is better.")


def fig_lear():
    q = res("questions_round1_drop.csv")
    rows = [("the average of LEAR, regime 3 and the 7-day mean", row(q, question="Q5", loss="crps"), AMBER),
            ("LEAR with outside inputs", row(q, question="Q4", loss="crps"), BLUE),
            ("LEAR + regime", row(q, question="Q2", a="LEAR + regime"), VIOLET),
            ("regime, 3 states", row(q, question="Q2", a="regime 3"), VIOLET),
            ("regime, 3 states, on mFRR", row(q, question="Q3"), VIOLET)]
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
    c, m = pooled("crps"), pooled("mse")
    return dict(chart=style(fig, 270, legend=False), avg=rows[0][1], avg_m=row(q, question="Q5", loss="mse"), lx=rows[1][1],
                lx_m=row(q, question="Q4", loss="mse"), lr=rows[2][1], r3=rows[3][1], r3_mfrr=rows[4][1],
                r3_m=m["regime 3"].mean() / m["LEAR"].mean(), other=c[["regime", "regime tvtp"]].mean() / c["LEAR"].mean(),
                avg_wins=int((c["combination"] < c["LEAR"]).sum()), n=len(c),
                cap="Against LEAR. Each model's CRPS over LEAR's, pooled over the series, with the p-value of a one-sided "
                    "Diebold-Mariano test (Holm over the two regime models). Left of the line beats LEAR.")


def fig_ranges():
    b = res("bands_drop.csv")
    groups = ["aFRR", "mFRR", "FCR-N/D", "FCR DK1"]
    avg, lear = (b[b.model == m].set_index("group").reindex(groups) for m in ("combination", "LEAR"))
    fig = go.Figure()
    for col, n, c in (("in 50% band", "50% range", BLUE), ("in 90% band", "90% range", AMBER)):
        fig.add_trace(go.Scatter(x=avg[col] * 100, y=avg.index, mode="markers+text", name=n, marker=dict(color=c, size=13, line=dict(color="#ffffff", width=2)),
                                 text=[f"  {pct(v)}" for v in avg[col]], textposition="middle right", textfont=dict(color=INK, size=11.5),
                                 hovertemplate=f"%{{y}}, {n}: %{{x:.1f}}%<extra></extra>"))
    for x in (50, 90):
        fig.add_vline(x=x, line=dict(color=BEIGE, width=1, dash="dot"))
    fig.update_yaxes(categoryorder="array", categoryarray=groups[::-1], showgrid=False)
    fig.update_xaxes(range=[30, 106], tickvals=[30, 50, 70, 90], ticktext=["30%", "50%", "70%", "90%"], title="real prices inside the range")
    return dict(chart=style(fig, 270), extra=day_chart(), avg=avg, lear=lear, **days_stats(),
                cap="Real prices inside the average's 50% and 90% ranges, by product group; the dotted lines are where they "
                    "should be. Below, the forecast and the real price on any day of the test.")


def fig_newer():
    q = res("questions_drop.csv")
    w = res("per_series_drop.csv").query("loss == 'crps'").set_index("a")
    c = q[(q.question == "R2-Q1") & (q.loss == "crps")]
    c = c.assign(wins=c.a.map(w["a lower"]).astype(int), n=c.a.map(w["series"]).astype(int)).sort_values(["wins", "a / b"], ascending=[False, True])
    p = pooled("crps")
    ck = "Chronos-2 prices only"   # a check in the rules, not a candidate
    ck_r, ck_wins = row(q, question="check", a=ck, loss="crps")["a / b"], int((p[ck] < p["LEAR"]).sum())
    b = [(mname(a), k, n, r, RED) for a, k, n, r in zip(c.a, c.wins, c.n, c["a / b"])] + [(mname(ck), ck_wins, len(p), ck_r, BEIGE)]
    fig = go.Figure(go.Bar(x=[x[1] for x in b], y=[x[0] for x in b], orientation="h", marker=dict(color=[x[4] for x in b], cornerradius=4),
                           cliponaxis=False, text=[f"{k} of {n}, overall {ratio(r)}" for _, k, n, r, _ in b],
                           textposition="outside", textfont=dict(color=INK), hovertemplate="%{y}: %{x} series<extra></extra>"))
    fig.update_yaxes(categoryorder="array", categoryarray=[x[0] for x in b][::-1], showgrid=False)
    fig.update_xaxes(range=[0, len(p) * 1.45], title="series where its CRPS is below LEAR's")
    return dict(chart=style(fig, 330, legend=False), bmt=row(c, a="BMT-X"), xgb=row(c, a="XGBoost-X"), ch=row(c, a="Chronos-2"),
                nets=c[c.a.str.contains("network|PyTorch")], blown=(p["Chronos-2"] / p["LEAR"]).sort_values(), n=len(p),
                ck_r=ck_r, ck_mse=pooled("mse")[ck].mean(), tp=row(res("tabpfn_drop.csv"), loss="crps"),
                tim=row(q, question="check", a="Timestral", loss="crps")["a / b"],
                every=row(q, question="check", a="all models, no jsu", loss="crps")["a / b"],
                cap="Newer models against LEAR: the series where each has a lower CRPS than LEAR, and its CRPS over LEAR's "
                    "overall. Grey: Chronos-2 on prices only, a check.")


def fig_battery():
    b = res("battery_vs_lear.csv").set_index("model")
    s = b["share of perfect foresight"]
    lear = (s / b["vs LEAR"]).median()
    a = res("battery.csv")
    share = a.pivot(index="area", columns="model", values="share of perfect foresight")
    eur = a.pivot(index="area", columns="model", values="eur")
    chart = bars([("day-ahead trading only", s["day-ahead only"] * 100, PALE), ("with reserves, on yesterday's price", s["yesterday"] * 100, BEIGE),
                  ("with reserves, on LEAR", lear * 100, BLUE), ("with reserves, on the average", s["combination"] * 100, AMBER),
                  ("perfect foresight", s["perfect foresight"] * 100, INK)], "share of what perfect foresight earns", 250)
    areas = list(share.index)
    return dict(chart=chart, q6=row(res("questions_round1_drop.csv"), question="Q6"), dao=s["day-ahead only"], lear=lear,
                dao_area=(share["day-ahead only"].min(), share["day-ahead only"].max()), lear_area=(share["LEAR"].min(), share["LEAR"].max()),
                vs=(eur["LEAR"] / eur["yesterday"]).sort_values(), avg=b.loc["combination", "vs LEAR"],
                avg_p=b.loc["combination", "p (earns more than LEAR)"], areas=areas,
                cap=f"A 1 MW, 2 MWh battery in {words(areas)}: the share of what perfect foresight earns, over the areas. "
                    "Reserves are picked from the forecast, then the battery trades day-ahead.")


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


def fig_sweden():
    m = read("cannibal/monthly.csv", parse_dates=["month"]).sort_values("month")
    fall = [1 - g.price.tail(6).mean() / g.price.head(6).mean() for _, g in m.groupby("product")]
    p = read("placebo/scores.csv")
    s = p.set_index(["product", "model"])["rmse (log)"]
    prods = list(p["product"].unique())
    return dict(chart=price_time(), fall=(min(fall), max(fall)), y0=m.month.min().year, y1=m.month.max().year,
                mw=round(m.groupby("product")["battery mw"].last().max(), -1), np=len(prods),
                term=(p[p.model == "no battery"]["p battery better"] < .05).all(),
                line=sum(s[k, "straight line"] < s[k, "battery MW"] for k in prods),
                month=all(s[k, "mean of the last 28 days"] < min(s[k, "battery MW"], s[k, "straight line"]) for k in prods),
                corr=read("placebo/corr.csv").iloc[:, 1].min(),
                cap="Swedish FCR prices, monthly mean on a log scale (top), and the batteries approved per product (bottom). "
                    "The grey line is 1 February 2024, when marginal pricing started.")


# any day of the backtest, under figure 3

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


# the article

MODELS = [("yesterday's price", "the same hour the day before"),
          ("last week's price", "the same hour a week before"),
          ("7-day mean", "the mean of the same hour over the last 7 days"),
          ("LEAR", "one lasso per hour on asinh prices, with the prices 1, 2 and 7 days before, the weekday and demand"),
          ("LEAR-X", "LEAR with the day-ahead prices and the other areas' prices of the day before"),
          ("two-part", "the chance of a spike times the spike and normal means"),
          ("regime, 2 states", "own level and spread per state, a shared hour shape, fixed switching chances"),
          ("regime, moving chances", "switching chances that move with demand and the day before's level"),
          ("regime, 3 states", "calm, elevated and spike"),
          ("LEAR + regime", "LEAR for the level, two states on its errors"),
          ("the average", "the mean of LEAR, regime 3 and the 7-day mean, ranges averaged"),
          ("BMT-X, XGBoost-X", "boosting with multiple testing, and gradient boosting, on the inputs of LEAR-X"),
          ("networks", "one in R and three in PyTorch, with the settings tuned for DK1 day-ahead prices"),
          ("Chronos-2, TabPFN", "pretrained models that are given the recent data, not trained on it")]

REFS = [  # (how the text cites it, the entry, doi)
    ("Bezold et al., 2025", "Bezold, Baur and Sauer (2025). ML-based bidding price prediction for pay-as-bid ancillary services "
     "markets: the German control reserve market. International Journal of Electrical Power and Energy Systems 173, 111269.",
     "10.1016/j.ijepes.2025.111269"),
    ("Bordignon et al., 2013", "Bordignon, Bunn, Lisi and Nan (2013). Combining day-ahead forecasts for British electricity "
     "prices. Energy Economics 35, 88-103.", "10.1016/j.eneco.2011.12.001"),
    ("Diebold and Mariano, 1995", "Diebold and Mariano (1995). Comparing predictive accuracy. Journal of Business and Economic "
     "Statistics 13(3), 253-263.", "10.1080/07350015.1995.10524599"),
    ("Giovanelli et al., 2018", "Giovanelli, Sierla, Ichise and Vyatkin (2018). Exploiting artificial neural networks for the "
     "prediction of ancillary energy market prices. Energies 11(7), 1906.", "10.3390/en11071906"),
    ("Hameed et al., 2022", "Hameed, Pollitt, Kattuman and Træholt (2022). Frequency markets and the problem of "
     "predictability. EPRG Working Paper 2220, University of Cambridge.", "10.17863/CAM.93378"),
    ("Hansen et al., 2011", "Hansen, Lunde and Nason (2011). The model confidence set. Econometrica 79(2), 453-497.",
     "10.3982/ECTA5771"),
    ("Holm, 1979", "Holm (1979). A simple sequentially rejective multiple test procedure. Scandinavian Journal of Statistics "
     "6(2), 65-70.", ""),
    ("Huisman and Mahieu, 2003", "Huisman and Mahieu (2003). Regime jumps in electricity prices. Energy Economics 25(5), "
     "425-434.", ""),
    ("Kosater and Mosler, 2006", "Kosater and Mosler (2006). Can Markov regime-switching models improve power-price "
     "forecasts? Applied Energy 83(9), 943-958.", ""),
    ("Kraft et al., 2020", "Kraft, Keles and Fichtner (2020). Modeling of frequency containment reserve prices with "
     "econometrics and artificial intelligence. Journal of Forecasting 39(8), 1179-1197.", "10.1002/for.2693"),
    ("Lago et al., 2021", "Lago, Marcjasz, De Schutter and Weron (2021). Forecasting day-ahead electricity prices: a review of "
     "state-of-the-art algorithms, best practices and an open-access benchmark. Applied Energy 293, 116983.",
     "10.1016/j.apenergy.2021.116983"),
    ("Mirzaei Alavijeh et al., 2025", "Mirzaei Alavijeh et al. (2025). Profit benchmarking and degradation analysis for revenue "
     "stacking of batteries in Sweden's day-ahead and FCR markets. Applied Energy 381, 125151.", "10.1016/j.apenergy.2024.125151"),
    ("Misiorek et al., 2006", "Misiorek, Trück and Weron (2006). Point and interval forecasting of spot electricity prices: "
     "linear vs. non-linear time series models. Studies in Nonlinear Dynamics and Econometrics 10(3).", "10.2202/1558-3708.1362"),
    ("Mount et al., 2006", "Mount, Ning and Cai (2006). Predicting price spikes in electricity markets using a regime-switching "
     "model with time-varying parameters. Energy Economics 28(1), 62-80.", "10.1016/j.eneco.2005.09.008"),
    ("Newey and West, 1987", "Newey and West (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation "
     "consistent covariance matrix. Econometrica 55(3), 703-708.", "10.2307/1913610"),
    ("Nowotarski and Weron, 2018", "Nowotarski and Weron (2018). Recent advances in electricity price forecasting: a review of "
     "probabilistic forecasting. Renewable and Sustainable Energy Reviews 81, 1548-1568.", "10.1016/j.rser.2017.05.234")]


def cite(html):
    """author-year citations link to their entry"""
    for i, (key, _, _) in enumerate(REFS):
        assert key in html, key
        html = html.replace(key, f"<a href='#ref{i}'>{key}</a>")
    return html


def references():
    items = "".join(f"<li id='ref{i}'>{e}" + (f" <a href='https://doi.org/{d}'>doi:{d}</a>" if d else "") + "</li>"
                    for i, (_, e, d) in enumerate(REFS))
    return f"<h2>References</h2><ol class='refs'>{items}</ol>"


def paras(*xs):
    return "".join(f"<p>{x}</p>" for x in xs)


def see(i):
    return f"<a href='#fig{i}'>Figure {i}</a>"


def figure(i, f):
    return (f"<figure id='fig{i}'>{f['chart']}<figcaption><span class='fn'>Figure {i}.</span> {f['cap']}</figcaption>"
            f"{f.get('extra', '')}</figure>")


def article(built):
    """the text, every number from the results, every claim checked against them"""
    t0, t1 = map(pd.Timestamp, WINDOWS["test_nla"])
    nd = int(res("questions_round1_drop.csv").days.iloc[0])
    fit = long_day(t0 - pd.Timedelta(days=1))
    f1, f2, f3, f4, f5, f6 = fig_yesterday(), fig_lear(), fig_ranges(), fig_newer(), fig_battery(), fig_sweden()
    zones = len({a for p, a in SERIES if p.startswith("aFRR")})
    x = res("days.csv.gz")
    x = x[x.series == name(*DROP)]
    mcs = res("mcs_drop.csv")["in set"].mean()

    a, b = f1["crps"], f1["mse"]
    yest = holds(a["p holm"] < .05 and b["p holm"] < .05 and a["a / b"] < 1 and b["a / b"] < 1 and f1["wins"] == f1["n"],
                 f"LEAR beats yesterday's price clearly. Its CRPS is {pct(1 - a['a / b'])} lower and its squared error "
                 f"{pct(1 - b['a / b'])} lower ({pboth(a['p holm'], b['p holm'])}), and its CRPS is lower on all {f1['n']} series "
                 f"({see(1)}). On squared error it is lower on {of(f1['wins_mse'], f1['n'])}.")

    keys = ("r3", "lr", "r3_mfrr", "lx", "lx_m")
    r3, lr, r3m, lx, lxm = (f2[k]["a / b"] for k in keys)
    other = f2["other"] - 1
    regime = holds(all(f2[k]["p holm"] >= .05 for k in keys) and min(r3, lr, r3m, lx, lxm, f2["r3_m"], *f2["other"]) > 1,
                   f"None of the regime-switching models beats LEAR ({see(2)}). The 3-state model's CRPS is {chg(r3)} higher than "
                   f"LEAR's and its squared error {chg(f2['r3_m'])} higher. A regime layer on LEAR's errors adds {chg(lr)} to CRPS, and "
                   f"the models with two states and with moving chances add {span(other.min(), other.max())}. On the two mFRR series, "
                   f"where the regime models did best in the exploration years, the 3-state model is {chg(r3m)} worse. Outside inputs "
                   f"do not help either: LEAR-X is {chg(lx, 1)} worse on CRPS and {chg(lxm, 1)} worse on squared error.")

    avg, avgm = f2["avg"], f2["avg_m"]
    average = holds(avg["p holm"] < .05 and avgm["p holm"] < .05 and avg["a / b"] < 1 and avgm["a / b"] < 1,
                    f"A plain average of LEAR, the 3-state regime model and the 7-day mean beats LEAR. Its CRPS is "
                    f"{pct(1 - avg['a / b'])} lower and its squared error {pct(1 - avgm['a / b'])} lower ({pp(avg['p holm'])} and "
                    f"{pp(avgm['p holm'])}), and its CRPS is lower than LEAR's on {of(f2['avg_wins'], f2['n'])} series ({see(2)}). "
                    "This fits what is known about combining forecasts (Bordignon et al., 2013; Nowotarski and Weron, 2018).")
    g90, l90, g50 = f3["avg"]["in 90% band"], f3["lear"]["in 90% band"], f3["avg"]["in 50% band"]
    ranges = holds((g90 - .9).abs().mean() < (l90 - .9).abs().mean() and g90.min() > .85 and g90.max() < .97,
                   f"Its ranges are also closer to what they should be ({see(3)}). The 90% range holds {span(g90.min(), g90.max())} "
                   f"of the real prices across the product groups, against {span(l90.min(), l90.max())} for LEAR's, and the 50% "
                   f"range holds {span(g50.min(), g50.max())}.")
    flat = (f"On average the forecast is right, {f3['fm']:.2f} against a real {f3['rm']:.2f} EUR per MW and hour, but its daily "
            f"high is {f3['fh']:.0f} against a real {f3['rh']:.0f}. The real price is above the 95% line in {pct(f3['above'], 1)} "
            f"of hours and below the 5% line in {pct(f3['below'], 1)}.")

    n = f4
    worst = n["blown"].index[-1]
    boost = holds(n["bmt"]["p holm"] >= .05 and abs(n["bmt"]["a / b"] - 1) < .02 and n["xgb"]["a / b"] > 1 and n["nets"].wins.max() == 0,
                  f"Boosting with multiple testing (BMT-X) ties LEAR on CRPS ({n['bmt']['a / b']:.2f}, {pp(n['bmt']['p holm'])} after "
                  f"Holm), and XGBoost-X is {chg(n['xgb']['a / b'])} worse ({see(4)}). The networks keep the settings tuned for DK1 "
                  "day-ahead prices and lose to LEAR on every series.")
    chronos = holds(n["ch"]["p holm"] >= .05 and (n["blown"] > 2).sum() == 1 and n["ck_r"] < 1 and n["ck_mse"] > 1
                    and n["tp"]["a / b"] > 1 and n["tim"] < 1,
                    f"Chronos-2, a pretrained model, has a lower CRPS than LEAR on {n['ch']['wins']} of {n['n']} series when it gets "
                    f"the inputs, but on {series_name(*worst)} its CRPS is {n['blown'].iloc[-1]:.0f} times LEAR's, and overall it is "
                    f"{ratio(n['ch']['a / b'])} times. On prices alone it has {pct(1 - n['ck_r'])} lower CRPS than LEAR, but its squared "
                    f"error is {n['ck_mse']:.2f} times yesterday's price's; that version was a check, not a candidate. TabPFN, run on "
                    f"every 7th day because it is slow, is {chg(n['tp']['a / b'])} worse than LEAR on its {int(n['tp']['days'])} days. "
                    f"Timestral has {pct(1 - n['tim'])} lower CRPS, but it came out after these days and may have seen them, so it is "
                    "left out of the tests.")
    every = holds(n["every"] > 1,
                  "An equal average of all the models does not beat the average of three: even without the PyTorch distribution "
                  f"network, its CRPS is {n['every']:.1f} times the three-model average's.")

    bt = f5
    vs = bt["vs"]
    money = holds(bt["dao"] < .5 < bt["lear"],
                  f"Most of the battery's money comes from reserves. Day-ahead trading alone gets {pct(bt['dao'])} of what perfect "
                  f"foresight earns, and with reserves planned on LEAR the battery gets {pct(bt['lear'])} ({see(5)}). By area that "
                  f"is {span(*bt['dao_area'])} and {span(*bt['lear_area'])}.")
    worth = holds(bt["q6"]["a / b"] > 1 and bt["q6"]["p holm"] >= .05 and vs.iloc[0] < 1 < vs.iloc[-1] and bt["avg"] > 1 and bt["avg_p"] < .05,
                  f"The choice of forecast changes little of that. LEAR earns {chg(bt['q6']['a / b'], 1)} more than yesterday's price, "
                  f"which is not significant ({pp(bt['q6']['p holm'])}); by area it goes from {chg(vs.iloc[0], 1)} less in "
                  f"{vs.index[0]} to {chg(vs.iloc[-1], 1)} more in {vs.index[-1]}. The average earns {chg(bt['avg'], 1)} more than "
                  f"LEAR ({pp(bt['avg_p'])}).")

    sw = f6
    fell = holds(sw["term"],
                 f"Swedish FCR prices fell {span(*sw['fall'])} from {sw['y0']} to {sw['y1']}, while the batteries approved for these "
                 f"products grew to {sw['mw']:,.0f} MW ({see(6)}). A daily model of the log price, fitted up to {fit}, forecasts the "
                 f"test days better with log battery MW in it than without, for all {NUM.get(sw['np'], sw['np'])} products.")
    cause = holds(sw["line"] >= 2 and sw["corr"] > .95,
                  "That does not show that batteries caused the fall. Battery MW has grown almost along a straight line in time "
                  f"(correlation {sw['corr']:.2f}), a straight line in its place forecasts better on {NUM.get(sw['line'], sw['line'])} "
                  f"of the {NUM.get(sw['np'], sw['np'])} products" + (", and the mean of the last 28 days beats both" if sw["month"] else "")
                  + ". The straight line was tried after the test. With one fall in the data, batteries and time can't be told "
                  "apart, so for now this part only describes what happened.")

    abstract = (f"Batteries in the Nordics sell reserve capacity in daily auctions, before the price is known. This article "
                f"forecasts {len(SERIES)} hourly reserve capacity prices a day ahead (aFRR, mFRR and FCR) and tests the forecasts on "
                f"{nd} days from {t0:%B} to {t1:%B %Y}. A lasso per hour (LEAR) beats yesterday's price, with {pct(1 - a['a / b'])} "
                f"lower CRPS and {pct(1 - b['a / b'])} lower squared error. None of the regime-switching models beats LEAR, and "
                "neither do outside inputs, boosting or neural networks. A plain average of LEAR, a 3-state regime model and the "
                f"7-day mean is {span(1 - max(avg['a / b'], avgm['a / b']), 1 - min(avg['a / b'], avgm['a / b']))} better than LEAR. "
                f"For a battery a better forecast is worth little: LEAR earns {chg(bt['q6']['a / b'], 1)} more than yesterday's "
                "price, which is not significant.")
    intro = ["A battery in the Nordics can sell its capacity to the grid operators as reserves: FCR, aFRR and mFRR. The "
             "auctions for a day close during the day before, so the owner has to decide what to offer before the prices are "
             "known, and needs a forecast of each hour's price.",
             "I have not found a published day-ahead forecast of Nordic reserve capacity prices across products. Nordic forecasts "
             "cover FCR-N only: week-ahead models for Denmark, Finland and Norway (Hameed et al., 2022) and neural networks for "
             "Finland (Giovanelli et al., 2018). Battery studies use the prices with perfect foresight (Mirzaei Alavijeh et al., "
             "2025). Outside the Nordics, the closest forecasting papers are German and give point forecasts (Kraft et al., 2020; "
             "Bezold et al., 2025).",
             "Reserve prices spike and switch between calm and stressed periods, so Markov regime switching is a natural "
             "candidate (Huisman and Mahieu, 2003; Mount et al., 2006). On spot prices the evidence that regime models forecast "
             "better is mixed (Kosater and Mosler, 2006; Misiorek et al., 2006). Here they are tested against LEAR, a lasso "
             "benchmark for day-ahead electricity prices (Lago et al., 2021), next to simple averages, boosting, neural networks "
             "and pretrained time series models."]
    markets = ["The Nordic grid operators buy reserve capacity in daily auctions for the next day. There has been a common Nordic "
               "aFRR market since December 2022, and DK1 has had its own daily aFRR market since October 2024. mFRR capacity has "
               "been bought in DK1 and DK2 since 2023 and in a common Nordic market since November 2024. FCR-N and FCR-D are "
               "bought in auctions the day before; Svenska kraftnät moved them from pay-as-bid to marginal pricing on 1 February "
               "2024. DK1 buys FCR in the continental cooperation.",
               f"The data are hourly capacity prices from Energi Data Service (Energinet) from 2022 to {long_day(t1)}: aFRR up and "
               f"down in {zones} bidding zones, mFRR up in DK1 and DK2, FCR-N, FCR-D up and FCR-D down (one Nordic price) and DK1 "
               f"FCR, {len(SERIES)} series in all. Battery capacity per product comes from the grid operators' figures for "
               "batteries approved to deliver each reserve.",
               f"One series, {series_name(*DROP)}, is left out of the pooled tests. Its price averaged {x.real.mean():.2f} EUR per "
               f"MW and hour in the test and {pct((x.real == x.yesterday).mean())} of its hours equal the day before, so "
               "yesterday's error is close to 0 and every ratio to it explodes."]
    setup = (f"A forecast for day D uses prices up to the day before and the demand of the day before. The models were built on "
             f"data up to {fit} and refit on 1 May, 1 July and 1 October, each time on the 365 days before. The test covers {nd} "
             f"days, from {t0.day} {t0:%B} to {long_day(t1)}. Table 1 lists the models.")
    models = ("<table class='models'>" + "".join(f"<tr><td>{m}</td><td>{t}</td></tr>" for m, t in MODELS)
              + "<caption><span class='fn'>Table 1.</span> The models. All but two-part also give quantiles from 5% to 95%; "
              "models that only give a mean get them from their own errors of the last 28 days.</caption></table>")
    judged = ["Each forecast is scored on CRPS, from its quantiles, and on the squared error of its mean, the number a battery "
              "plans on. The series are strongly correlated, so they are pooled: each series' daily loss is divided by "
              "yesterday's price's mean loss on that series and averaged over the series for each day. Two forecasts are "
              "compared with a one-sided Diebold-Mariano test on these daily values (Diebold and Mariano, 1995) with Newey-West "
              "errors and 7 lags (Newey and West, 1987), and with Holm's correction where several models face one benchmark "
              f"(Holm, 1979). The questions and tests are in <a href='{RULES}'>RULES.md</a>.",
              f"The battery is 1 MW and 2 MWh with a 90% round trip, in {words(bt['areas'])}. The day before, it picks how much "
              "of each reserve to offer in every hour from the forecast, then trades day-ahead with what is left. It is paid as "
              "cleared, always accepted and never activated, so the euros are an upper bound, and what counts is how the "
              "forecasts rank."]
    discussion = ["The benchmark is the main result. A lasso per hour on asinh prices already captures what the regime models "
                  "are meant to capture, and a regime layer on its errors changes almost nothing. Averaging three sound "
                  "forecasts helps a little and gives better ranges, while averaging every model makes things worse. For a "
                  "battery a better forecast is worth little here, since most of the money comes from being in the reserve "
                  "markets at all.",
                  f"There are limits. The test is one window of {nd} days in summer and autumn. The first run used each day's "
                  "published demand, which for mFRR, FCR-N and FCR-D is only out after the auctions; the numbers here are from a "
                  "rerun with the day before's demand, and the table at the end has both. The newer models were added after the "
                  "first results were in, on the same days. The battery is paid as cleared, always accepted and never activated.",
                  holds(mcs > .9,
                        "The inference is where I am least sure. The series are pooled by scaling each series' loss by "
                        "yesterday's price's and averaging per day; a panel test may do better, and the scaling breaks when a "
                        "price goes to 0. The model confidence set (Hansen et al., 2011), with a 7-day block bootstrap, keeps "
                        f"{pct(mcs)} of the models across the product groups, which I think comes from the very heavy tails of "
                        "some losses. And with "
                        "many models against one benchmark, Holm's correction may be weaker than a test of superior predictive "
                        "ability.")]
    appendix = ("<h2>Appendix: every question</h2>"
                + paras(f"The questions, scores and tests are in <a href='{RULES}'>RULES.md</a>. The first run used each day's "
                        "published demand; the run without it is the one that counts.")
                + f"<details><summary>Every question with its p-value</summary>{questions_table()}</details>")
    body = (f"<h1>{TITLE}</h1><div class='byline'>{AUTHOR}<span>·</span>{built:%B %Y}<span class='wip'>WIP</span></div>"
            f"<div class='abstract'><div class='label'>Abstract</div><p>{abstract}</p></div>"
            "<h2>1. Introduction</h2>" + paras(*intro)
            + "<h2>2. Markets and data</h2>" + paras(*markets)
            + "<h2>3. Forecasts and models</h2>" + paras(setup) + models
            + "<h2>4. How the forecasts are judged</h2>" + paras(*judged)
            + "<h2>5. Results</h2>"
            + "<h3>5.1 Against yesterday's price</h3>" + paras(yest) + figure(1, f1)
            + "<h3>5.2 Regime switching and outside inputs</h3>" + paras(regime) + figure(2, f2)
            + "<h3>5.3 The average</h3>" + paras(average, ranges, flat) + figure(3, f3)
            + "<h3>5.4 Newer models</h3>" + paras(boost, chronos, every) + figure(4, f4)
            + "<h3>5.5 What it is worth to a battery</h3>" + paras(money, worth) + figure(5, f5)
            + "<h3>5.6 Batteries and Swedish FCR prices</h3>" + paras(fell, cause) + figure(6, f6)
            + "<h2>6. Discussion</h2>" + paras(*discussion)
            + appendix)
    return cite(body) + references()


# the page around it

CSS = f"""
  html {{ background: #ffffff; }}
  body {{ margin: 0; color: {INK}; font: 17px/1.65 {SERIF}; background: #ffffff; }}
  header {{ font: 14px {FONT}; padding: 10px 20px; border-bottom: 1px solid {LINE}; display: flex; align-items: center; justify-content: space-between; }}
  header a {{ color: {GREY}; text-decoration: none; }}
  header svg {{ display: block; fill: {INK}; }}
  article {{ max-width: 700px; margin: 0 auto; padding: 36px 20px 40px; }}
  h1 {{ font: 600 34px/1.2 {FONT}; letter-spacing: -0.01em; margin: 0 0 12px; }}
  h2 {{ font: 600 22px/1.3 {FONT}; margin: 44px 0 12px; }}
  h3 {{ font: 600 17.5px/1.35 {FONT}; margin: 30px 0 8px; }}
  p {{ margin: 0 0 14px; }}
  a {{ color: #9a5b06; }}
  .byline {{ font: 14px {FONT}; color: {GREY}; display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}
  .wip {{ background: #fdf6e8; border: 1px solid #f0dcb4; color: #7a4a00; border-radius: 99px; padding: 0 9px; font-size: 12px; font-weight: 600; }}
  .abstract {{ margin: 28px 0 0; padding: 16px 0 4px; border-top: 1px solid {LINE}; border-bottom: 1px solid {LINE}; }}
  .label {{ font: 600 12px {FONT}; letter-spacing: .08em; text-transform: uppercase; color: {GREY}; margin-bottom: 6px; }}
  figure {{ margin: 22px 0 32px; scroll-margin-top: 12px; }}
  figcaption, caption {{ font: 13.5px/1.5 {FONT}; color: {GREY}; text-align: left; }}
  figcaption {{ margin-top: 4px; }}
  caption {{ caption-side: bottom; padding-top: 8px; }}
  .fn {{ color: {INK}; font-weight: 600; }}
  table {{ border-collapse: collapse; width: 100%; font: 14px/1.45 {FONT}; }}
  .models {{ margin: 18px 0 28px; }}
  .models td {{ padding: 6px 14px 6px 0; border-bottom: 1px solid {LINE}; vertical-align: top; }}
  .models td:first-child {{ font-weight: 500; width: 34%; }}
  .scroll {{ overflow-x: auto; }}
  .scroll th, .scroll td {{ text-align: left; padding: 7px 12px 7px 0; border-bottom: 1px solid {LINE}; white-space: nowrap; }}
  .scroll th {{ color: {GREY}; font-weight: 500; font-size: 13px; }}
  .n {{ text-align: right; font-variant-numeric: tabular-nums; }}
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
  details {{ margin-top: 12px; font: 14px/1.5 {FONT}; }}
  summary {{ cursor: pointer; color: {GREY}; font-size: 13.5px; }}
  .refs {{ list-style: none; padding: 0; font-size: 15px; line-height: 1.5; }}
  .refs li {{ margin: 0 0 9px; padding-left: 1.5em; text-indent: -1.5em; scroll-margin-top: 12px; }}
  .refs li:target {{ background: #fdf6e8; }}
  .refs a {{ white-space: nowrap; }}
  footer {{ font: 12px {FONT}; color: {GREY}; text-align: center; padding: 0 16px 24px; }}
  @media (max-width: 700px) {{ body {{ font-size: 16px; }} h1 {{ font-size: 27px; }} article {{ padding-top: 24px; }} .models td:first-child {{ width: auto; }} }}
"""


def render(body, built):
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="built" content="{built:%Y-%m-%dT%H:%M:%SZ}">
<title>{TITLE}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Instrument+Sans:wght@400;500;600;700&family=Source+Serif+4:ital,opsz,wght@0,8..60,400;0,8..60,600;1,8..60,400&display=swap" rel="stylesheet">
<script src="{PLOTLY_JS}"></script>
<style>{CSS}</style>
</head>
<body>
<header><a href="https://jacobazu.github.io/">jacobazu.github.io</a><a href="{GITHUB}" aria-label="GitHub">{ICON}</a></header>
<article>{body}</article>
<footer>Updated {pd.Timestamp(built).tz_convert('Europe/Copenhagen'):%d %b %Y %H:%M} (Danish time). Data: Energi Data Service (Energinet), Svenska kraftnät, Fingrid (CC BY 4.0). <a href="{RULES}">Rules</a></footer>
</body>
</html>
"""


def main():
    SITE.mkdir(exist_ok=True)
    built = datetime.now(timezone.utc)
    (SITE / "index.html").write_text(render(article(built), built), encoding="utf-8")
    print("index.html", f"{(SITE / 'index.html').stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
