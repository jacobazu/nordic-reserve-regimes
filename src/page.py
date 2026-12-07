"""The page: _site/index.html, the backtest and the price falls written up as an article, every number and chart read
from results/.
The live forecasts' record so far is in section 6.10.
    python src/page.py
"""
import json
import re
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
FONT = "system-ui, -apple-system, Segoe UI, Roboto, Helvetica Neue, Arial, sans-serif"
PLOTLY_JS = "https://cdn.jsdelivr.net/npm/plotly.js-dist-min@4.1.1/plotly.min.js"
KATEX = "https://cdn.jsdelivr.net/npm/katex@0.16.22/dist"
GITHUB = "https://github.com/jacobazu/nordic-reserve-regimes"
SERIF = "Georgia, Cambria, 'Times New Roman', serif"
TITLE = "When batteries kill their own market: Nordic reserve prices"
AUTHOR = "Jacob Qazizada"
NUM = {0: "none", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}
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

def style(fig, height, legend=True, legend_y=-0.3, mt=34, **kw):
    fig.update_layout(
        height=height, margin=dict(l=10, r=16, t=mt, b=10), font=dict(family=FONT, color=GREY, size=12.5),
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


def bars(items, title, height, top=100, suffix="%", mt=34, mark=None):
    """horizontal bars, (label, value, colour), the value at the end; mark = (x, text) draws a line, values left of it
    go inside their bar"""
    pos = ["inside" if mark and v < mark[0] else "outside" for _, v, _ in items]
    fig = go.Figure(go.Bar(x=[v for _, v, _ in items], y=[n for n, _, _ in items], orientation="h",
                           marker=dict(color=[c for *_, c in items]), cliponaxis=False,
                           text=[f"{v:.0f}{suffix}" for _, v, _ in items], textposition=pos,
                           insidetextanchor="end", textfont=dict(color=INK),
                           hovertemplate="%{y}: %{x:.1f}" + suffix + "<extra></extra>"))
    fig.update_yaxes(categoryorder="array", categoryarray=[n for n, _, _ in items][::-1], showgrid=False)
    fig.update_xaxes(range=[0, top * 1.08], title=title or None, ticksuffix=suffix)
    if mark:
        edge(fig, *mark)
    return style(fig, height, legend=False, mt=mt)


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
    fig = go.Figure(go.Bar(x=[x[1] for x in b], y=[x[0] for x in b], orientation="h", marker=dict(color=[x[4] for x in b]),
                           cliponaxis=False, text=[f"{k} of {n}, overall {ratio(r)}" for _, k, n, r, _ in b],
                           textposition="outside", textfont=dict(color=INK), hovertemplate="%{y}: %{x} series<extra></extra>"))
    fig.update_yaxes(categoryorder="array", categoryarray=[x[0] for x in b][::-1], showgrid=False)
    fig.update_xaxes(range=[0, len(p) * 1.45], title="series where its CRPS is below LEAR's")
    return dict(chart=style(fig, 330, legend=False), best=c.loc[c["a / b"].idxmin()],
                bmt=row(c, a="BMT-X"), xgb=row(c, a="XGBoost-X"), ch=row(c, a="Chronos-2"),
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
    return dict(chart=chart, q6=row(res("questions_round1_drop.csv"), question="Q6"), s=s, dao=s["day-ahead only"], lear=lear,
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


# the falls (results/cliffs, from src/cliffs.py)

CLIFFS = RES / "cliffs"
GROUPS = {"FCR SE": "FCR, Sweden", "FCR FI": "FCR, Finland", "aFRR up": "aFRR up", "aFRR down": "aFRR down"}
OTHER = {"mFRR up": "mFRR up", "FCR DK1": "FCR DK1"}


def cl(f, **kw):
    return pd.read_csv(CLIFFS / f, **kw)


@cache
def falls():
    return cl("falls.csv", parse_dates=["break", "first week"])


def months(ds):
    """'July to August 2024', 'March 2025', 'September 2023 to March 2026'"""
    ds = pd.to_datetime(pd.Series(list(ds))).sort_values()
    a, b = ds.iloc[0], ds.iloc[-1]
    if (a.year, a.month) == (b.year, b.month):
        return f"{a:%B %Y}"
    return f"{a:%B} to {b:%B %Y}" if a.year == b.year else f"{a:%B %Y} to {b:%B %Y}"


def tab(i, rows, cap, cls=""):
    """a numbered table; the caption sits outside the scrolling part so it never gets cut"""
    return (f"<div class='tab' id='tab{i}'><div class='scroll {cls}'><table>{rows}</table></div>"
            f"<div class='tcap'><span class='fn'>Table {i}.</span> {cap}</div></div>")


def numbered(i, df, cap, num=(), cls=""):
    head = "".join(f"<th{' class=n' if c in num else ''}>{escape(str(c))}</th>" for c in df.columns)
    body = "".join("<tr>" + "".join(f"<td{' class=n' if c in num else ''}>{v}</td>" for c, v in r.items()) + "</tr>"
                   for _, r in df.iterrows())
    return tab(i, f"<tr>{head}</tr>{body}", cap, cls)


def tsee(i):
    return f"<a href='#tab{i}'>Table {i}</a>"


def paths(c, W):
    """each clear fall: its weekly price over the level before, by weeks from the break, -26 to 52"""
    out = {}
    for _, s in c.iterrows():
        y = (W[s.series].clip(lower=.1) / s.before).dropna()
        x = (y.index - s["break"]).days // 7
        keep = (x >= -26) & (x <= 52)
        out[s.series] = pd.Series(y[keep].to_numpy(), index=x[keep])
    return out


def fig_falls():
    F, W = falls(), cl("weekly.csv", index_col=0, parse_dates=True)
    c = F[F.clear]
    fig = make_subplots(rows=2, cols=2, shared_xaxes=True, shared_yaxes=True, vertical_spacing=0.12, horizontal_spacing=0.05,
                        subplot_titles=[f"{t} ({(c.group == g).sum()})" for g, t in GROUPS.items()])
    for k, g in enumerate(GROUPS):
        at = dict(row=k // 2 + 1, col=k % 2 + 1)
        rel = paths(c[c.group == g], W)
        for s, r in rel.items():
            fig.add_trace(go.Scatter(x=r.index, y=r * 100, mode="lines", line=dict(color=PALE, width=1.2), showlegend=False,
                                     name=s, hovertemplate=f"{s}, week %{{x}}: %{{y:.0f}}%<extra></extra>"), **at)
        R = pd.DataFrame(rel).sort_index()
        med = R.median(axis=1)[R.notna().sum(axis=1) >= len(rel) / 2]
        fig.add_trace(go.Scatter(x=med.index, y=med * 100, mode="lines", line=dict(color=BLUE, width=2.5), name="median of the series",
                                 legendgroup="m", showlegend=k == 0, hovertemplate="median, week %{x}: %{y:.0f}%<extra></extra>"), **at)
    fig.add_vline(x=0, line=dict(color=INK, width=1))
    fig.add_hline(y=100, line=dict(color=BEIGE, width=1, dash="dot"))
    fig.update_yaxes(type="log", tickvals=[10, 30, 100, 300], ticktext=["10%", "30%", "100%", "300%"], range=[np.log10(5), 3])
    fig.update_xaxes(tickvals=[-20, 0, 20, 40], range=[-26, 52])
    fig.update_xaxes(title_text="weeks from the fall", row=2)
    return dict(chart=style(fig, 540, legend_y=-0.16), F=F, W=W,
                cap="Every series with a clear fall: its weekly price as a share of the 26 weeks before the fall (log scale), "
                    "from 26 weeks before to 52 weeks after. Grey: each series; blue: their median. The number of series is in "
                    "brackets.")


def table_falls(i):
    F = falls()
    rows = []
    for g, t in {**GROUPS, **OTHER}.items():
        x = F[F.group == g]
        c = x[x.clear]
        w = c["weeks to halfway"]
        rows.append({"Group": t, "Clear falls": f"{len(c)} of {len(x)}",
                     "When": months(c["break"]) if len(c) else "no clear fall",
                     "Fall": span(c.fall.min(), c.fall.max()) if len(c) else "",
                     "Weeks to halfway": "" if not len(c) else f"{w.min():.0f}" if w.min() == w.max() else f"{w.min():.0f} to {w.max():.0f}"})
    cap = ("The falls by group. Fall: the median price of the 26 weeks after the break against the 26 weeks before. Weeks to "
           "halfway: from the last week at the old level to the first week halfway down to the new one, on a log scale.")

    def eur(v, ok):
        return f"{v:.1f}" if ok else ""

    every = pd.DataFrame({"Series": F.series,
                          "Fell": [f"{d:%b %Y}" if ok else "no clear fall" for d, ok in zip(F["break"], F.clear)],
                          "Before": [eur(v, ok) for v, ok in zip(F.before, F.clear)],
                          "After": [eur(v, ok) for v, ok in zip(F.after, F.clear)],
                          "Last 26 weeks": [eur(v, ok) for v, ok in zip(F.now, F.clear)],
                          "Fall": [pct(v) if ok else "" for v, ok in zip(F.fall, F.clear)],
                          "Weeks to halfway": [f"{v:.0f}" if ok else "" for v, ok in zip(F["weeks to halfway"], F.clear)]})
    return (numbered(i, pd.DataFrame(rows), cap, ["Clear falls", "Fall", "Weeks to halfway"])
            + f"<details><summary>All {len(F)} series (prices in EUR per MW and hour, medians of 26 weeks)</summary>"
            + table(every, list(every.columns[2:])) + "</details>")


TELL = {"depth": "how deep the drop is", "fall in 4 weeks": "how fast it fell, last 4 weeks",
        "new low": "a new low for the series", "earlier drops": "earlier drops in the series",
        "others dropping": "other series dropping too", "all, one model": "all of these in one model",
        "4 weeks on": "the price 4 weeks later", "8 weeks on": "the price 8 weeks later"}


def fig_drops():
    D, t = cl("drops.csv", parse_dates=["spotted"]), cl("tell.csv").set_index("input")
    col = {k: BLUE for k in TELL} | {"all, one model": AMBER, "4 weeks on": VIOLET, "8 weeks on": VIOLET}
    names = [TELL[k] for k in TELL]
    fig = go.Figure(go.Bar(x=t.loc[list(TELL), "auc"] * 100, y=names, orientation="h", cliponaxis=False,
                           marker=dict(color=[col[k] for k in TELL]),
                           text=[f"{v * 100:.0f}%" for v in t.loc[list(TELL), "auc"]], textposition="outside",
                           textfont=dict(color=INK), hovertemplate="%{y}: %{x:.0f}%<extra></extra>"))
    edge(fig, 50, "a coin")
    fig.update_yaxes(categoryorder="array", categoryarray=names[::-1], showgrid=False)
    fig.update_xaxes(range=[0, 100], ticksuffix="%", title="lasting drop sorted above a passing one")
    return dict(chart=style(fig, 340, legend=False), D=D, t=t,
                cap="What tells a drop that lasts from one that passes. For one drop of each kind, how often the sign is "
                    "stronger for the one that lasted. Blue: known when the drop is spotted; amber: all of them in one model, "
                    "scored on months it was not fitted on; violet: after waiting.")


def table_nordic(i):
    F = falls().set_index("series")
    head = ("<tr><th></th><th colspan=3 class=c>Sweden</th><th colspan=3 class=c>Finland</th></tr>"
            "<tr><th>Product</th>" + "<th>fell</th><th class=n>fall</th><th class=n>now</th>" * 2 + "</tr>")
    body = ""
    for p in ["FCR-N", "FCR-D up", "FCR-D down"]:
        body += f"<tr><td>{p}</td>" + "".join(
            f"<td>{F.loc[f'{p} {c}', 'break']:%b %Y}</td><td class=n>{pct(F.loc[f'{p} {c}', 'fall'])}</td>"
            f"<td class=n>{F.loc[f'{p} {c}', 'now']:.1f}</td>" for c in ("SE", "FI")) + "</tr>"
    cap = ("The same products in Sweden and Finland: when the price fell, by how much (26 weeks after against 26 weeks "
           "before), and now (the median of the last 26 weeks, EUR per MW and hour).")
    return tab(i, head + body, cap)


# what times the falls (results/tipping, from src/tipping.py)

TIP = RES / "tipping"
PLACE = {"SE": "Sweden", "FI": "Finland", "EE": "Estonia", "LV": "Latvia", "LT": "Lithuania", "DE": "Germany", "GB": "Britain"}
HYDRO = {"SE1", "SE2", "NO1", "NO2", "NO3", "NO4", "NO5"}   # day-ahead prices barely move there
GB_NAME = {"DCL": "Dynamic Containment low", "DCH": "Dynamic Containment high", "DML": "Dynamic Moderation low",
           "DMH": "Dynamic Moderation high", "DRL": "Dynamic Regulation low", "DRH": "Dynamic Regulation high"}


def tp(f, **kw):
    return pd.read_csv(TIP / f, **kw)


def pretty(s):
    *p, a = s.split()
    p = " ".join(p)
    return f"{GB_NAME[p]} in Britain" if a == "GB" else f"{p} in {PLACE.get(a, a)}"


def cover_dots(C, A, height, mt=34, size=11, legend=True, ticks=(.05, .1, .2, .5, 1, 2, 5)):
    names = [pretty(m) for m in dict.fromkeys(C.market)]
    fig = go.Figure()
    for fallen, n, col, fill in ((False, "not fallen yet", GREY, "#ffffff"), (True, "already fallen", INK, INK)):
        x = C[C.fallen == fallen]
        fig.add_trace(go.Scatter(x=x.cover, y=[pretty(m) for m in x.market], mode="markers", name=n,
                                 marker=dict(size=size, color=fill, line=dict(color=col, width=2)),
                                 customdata=x.date, hovertemplate="%{y}, %{customdata}: %{x:.2f}<extra></extra>"))
    a = A.dropna(subset=["cover"])
    fig.add_trace(go.Scatter(x=a.cover, y=[pretty(m) for m in a.market], mode="markers", name="when it fell",
                             marker=dict(size=size, color=AMBER, symbol="diamond", line=dict(color="#ffffff", width=1.5)),
                             customdata=a.fell, hovertemplate="%{y}, fell %{customdata}: %{x:.2f}<extra></extra>"))
    edge(fig, 1, "batteries = MW bought")
    fig.update_xaxes(type="log", tickvals=list(ticks), ticktext=[f"{t:g}" for t in ticks], range=[np.log10(.015), np.log10(6)])
    fig.update_yaxes(categoryorder="array", categoryarray=names[::-1], showgrid=False)
    return style(fig, height, legend=legend, legend_y=-0.22, mt=mt)


def fig_cover():
    C, A = tp("counts.csv"), tp("at_falls.csv")
    A = A[A.region.isin(["Sweden", "Finland"])]
    hit = (C.cover >= 1) == C.fallen
    return dict(chart=cover_dots(C, A, 330), C=C, A=A, hit=int(hit.sum()), n=len(C), miss=C[~hit],
                low=C[C.fallen].cover.min(), high=C[~C.fallen].cover.max(),
                cap="Batteries that can deliver each product over the MW bought, at every count (log scale): Svenska kraftnät's "
                    "counts each January, Finland's year ends. Filled: the market had already fallen. Diamond: when it fell, on a "
                    "straight line between the counts.")


def fig_give_up():
    R = tp("ratio.csv")
    f = R[R.clear]
    h = f.zone.isin(HYDRO)
    rows = [("26 weeks before the fall", f["ratio before"], f.series, BEIGE),
            ("after, other zones", f[~h]["ratio after"], f[~h].series, BLUE),
            ("after, northern hydro zones", f[h]["ratio after"], f[h].series, AMBER),
            ("no clear fall, last 52 weeks", R[~R.clear]["ratio now"], R[~R.clear].series, VIOLET)]
    fig = go.Figure()
    rng = np.random.default_rng(3)
    for k, (n, v, s, col) in enumerate(rows):
        ok = v > 0
        fig.add_trace(go.Scatter(x=v[ok], y=k + rng.uniform(-.22, .22, ok.sum()), mode="markers", customdata=[pretty(x) for x in s[ok]],
                                 marker=dict(color=col, size=9, opacity=.85, line=dict(color="#ffffff", width=1)),
                                 hovertemplate="%{customdata}: %{x:.2f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=[v[ok].median()] * 2, y=[k - .34, k + .34], mode="lines", line=dict(color=INK, width=2),
                                 hoverinfo="skip"))
    edge(fig, 1, "what a battery gives up")
    fig.update_yaxes(tickvals=list(range(len(rows))), ticktext=[r[0] for r in rows], range=[len(rows) - .4, -.6], showgrid=False)
    fig.update_xaxes(type="log", tickvals=[.1, .3, 1, 3, 10, 30], ticktext=["0.1", "0.3", "1", "3", "10", "30"],
                     range=[np.log10(.08), np.log10(40)])
    return dict(chart=style(fig, 330, legend=False), R=R, f=f,
                cap="Each reserve price over what a 1 MW, 2 MWh battery gives up by not trading day-ahead that week (log scale), "
                    "for every series with a clear fall: before it and after it, the hydro zones of northern Sweden and Norway "
                    "(SE1, SE2, NO1 to NO5) apart, and the series with no clear fall over the last 52 weeks. Black: the median.")


def fig_germany():
    D = tp("germany.csv")
    col = [BLUE if c >= 1 else BEIGE for c in D["FCR cover"]]
    fig = go.Figure(go.Bar(x=D.year.astype(str), y=D["FCR ratio"], marker=dict(color=col), cliponaxis=False,
                           text=[f"{v:.1f}" for v in D["FCR ratio"]], textposition="outside", textfont=dict(color=INK),
                           customdata=np.c_[D["FCR price"], D["give-up"], D["FCR cover"]],
                           hovertemplate="%{x}: %{y:.2f}<br>price %{customdata[0]:.1f}, gives up %{customdata[1]:.1f} EUR per MW "
                                         "and hour<br>batteries over MW bought %{customdata[2]:.2f}<extra></extra>"))
    fig.add_hline(y=1, line=dict(color=INK, width=1))
    fig.update_yaxes(title="price over what a battery gives up", range=[0, D["FCR ratio"].max() * 1.18])
    fig.update_xaxes(showgrid=False)
    return dict(chart=style(fig, 260, legend=False), D=D,
                cap="German FCR: the price over what a battery gives up in the German day-ahead market, by year (2019 from July). "
                    "Blue: batteries of 1 MW or more above the MW Germany buys.")


def table_tipping(i, f9, F):
    A = tp("at_falls.csv")
    D = tp("germany.csv")
    rows = []
    for _, r in A.iterrows():
        c = (f"{r.cover:.2f}" if pd.notna(r.cover) else f"at least {r['cover last count']:.2f}, last count before")
        if pd.notna(r.get("cover all dynamic services", np.nan)):
            c = f"{r['cover all dynamic services']:.2f} of all six dynamic services ({r.cover:.1f} of this one)"
        rows.append({"Market": pretty(r.market), "Fell": f"{pd.Timestamp(r.fell):%b %Y}", "Batteries counted": r.counted, "Batteries over MW bought": c})
    cross = D[D["FCR cover"] >= 1].year.min()
    rows.append({"Market": "FCR in Germany", "Fell": "no clear fall", "Batteries counted": "all of 1 MW or more, market register",
                 "Batteries over MW bought": f"above 1 from {cross} ({D.loc[D.year == D.year.max(), 'FCR cover'].iloc[0]:.1f} in {D.year.max()})"})
    b = F[F.region == "Baltic states"]
    c = b[b.clear]
    rows.append({"Market": "FCR, aFRR and mFRR in the Baltic states", "Fell": f"{len(c)} of {len(b)}, {months(c['break'])}",
                 "Batteries counted": "no counts per product", "Batteries over MW bought": ""})
    cap = ("When each market fell and the batteries against the MW bought then. Approved counts only count batteries that can "
           "deliver the product; the totals for Britain and Germany count every battery, so their ratios run higher.")
    return numbered(i, pd.DataFrame(rows), cap, cls="wrap")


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

# can a fall be predicted (results/hazard, from src/hazard.py and src/hazard_fit.py)

HZ = RES / "hazard"
BAT, ALL = "markets with a battery count", "all markets"
LOFO, LOR, FWD = "leave out region and family", "leave out region", "forward in time"
SHORT = {"M1 prices": "prices", "M2 early warning": "early-warning signs", "M3 headroom": "headroom",
         "M4 batteries": "battery share", "M5 batteries and headroom": "battery share and headroom",
         "M4 placebo: a line in time": "a line in time (placebo)"}


def hz(f, **kw):
    return pd.read_csv(HZ / f, **kw)


@cache
def hscores():
    return hz("scores.csv")


def hskill(sample, scheme, model):
    return row(hscores(), sample=sample, scheme=scheme, model=model).skill


def fig_skill():
    """skill over the base rate, with the group bootstrap's 90% interval"""
    S, B = hscores(), hz("bootstrap.csv")
    S, B = S[S.scheme == LOFO], B[(B.scheme == LOFO) & (B.against == "M0 base rate")]
    parts = [(BAT, ["M4 batteries", "M5 batteries and headroom", "M1 prices", "M3 headroom", "M4 placebo: a line in time"]),
             (ALL, ["M1 prices", "M2 early warning", "M3 headroom"])]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=.14, row_heights=[5, 3],
                        subplot_titles=[f"{t}, {row(S, sample=s, model='M0 base rate').rows:,} months"
                                        for (s, _), t in zip(parts, ["Battery markets", "All markets"])])
    fig.update_annotations(x=1, xanchor="right")
    for k, (s, ms) in enumerate(parts):
        base = row(S, sample=s, model="M0 base rate")["log score"]
        sk = [row(S, sample=s, model=m).skill * 100 for m in ms]
        b = [row(B, sample=s, model=m) for m in ms]
        lo = [-x["95%"] / base * 100 for x in b]
        hi = [-x["5%"] / base * 100 for x in b]
        col = [BLUE if m.startswith("M4 b") or m.startswith("M5") else PALE if "placebo" in m else BEIGE for m in ms]
        names = [SHORT[m] for m in ms]
        fig.add_trace(go.Scatter(x=sk, y=names, mode="markers", marker=dict(color=col, size=11), showlegend=False,
                                 error_x=dict(type="data", symmetric=False, array=[h - v for h, v in zip(hi, sk)],
                                              arrayminus=[v - l for v, l in zip(sk, lo)], color=GREY, thickness=1.2, width=0),
                                 customdata=list(zip(lo, hi)),
                                 hovertemplate="%{y}: %{x:.1f}% (%{customdata[0]:.1f} to %{customdata[1]:.1f})<extra></extra>"),
                      row=k + 1, col=1)
        fig.update_yaxes(categoryorder="array", categoryarray=names[::-1], showgrid=False, row=k + 1, col=1)
    fig.add_vline(x=0, line=dict(color=INK, width=1))
    fig.update_xaxes(ticksuffix="%", title_text="better than the base rate", row=2, col=1)
    return dict(chart=style(fig, 380, legend=False),
                cap="How much better each model's chances are than the share of months with a fall ahead, on the log score. "
                    "Each region and product family is left out of the fit in turn and scored. Lines: 90% intervals from "
                    "resampling those groups. Blue: battery share in the model.")


def fig_now():
    """battery markets: the chance of a fall in the next six months, by prices and by battery share"""
    N = hz("now.csv")
    N = N[N["M4 batteries"].notna()].sort_values("M4 batteries")
    base = row(hscores(), sample=BAT, scheme=LOFO, model="M0 base rate")
    rate = base["falls ahead"] / base.rows
    fig = go.Figure()
    for m, c, s in (("M1 prices", BEIGE, 9), ("M4 batteries", BLUE, 11)):
        fig.add_trace(go.Scatter(x=N[m] * 100, y=N.series, mode="markers", name=SHORT[m], marker=dict(color=c, size=s),
                                 customdata=N.share, hovertemplate="%{y}: %{x:.0f}%, batteries %{customdata:.2f} "
                                                                   "of what is bought<extra></extra>"))
    edge(fig, rate * 100, "base rate")
    fig.update_yaxes(categoryorder="array", categoryarray=list(N.series), showgrid=False)
    fig.update_xaxes(ticksuffix="%", range=[-1, 32], title="chance of a fall in the next six months")
    return dict(chart=style(fig, 520, legend_y=-.12), N=N, rate=rate, month=pd.Timestamp(N.month.iloc[0]),
                cap=f"Markets with a battery count, at the end of {pd.Timestamp(N.month.iloc[0]):%B %Y}: the chance of a fall "
                    "within six months from prices alone and from the battery share alone, each fitted on every month "
                    "that can be labelled.")


def table_hazard(i):
    S = hscores()
    ms = ["M1 prices", "M3 headroom", "M4 batteries", "M5 batteries and headroom", "M4 batteries, date counted",
          "M4 placebo: a line in time"]
    cols = {LOFO: "Region and family left out", LOR: "Region left out", FWD: "Forward in time"}
    rows = []
    for m in ms:
        r = {"Model": SHORT.get(m, "battery share, by the date counted")}
        for sc, t in cols.items():
            v = row(S, sample=BAT, scheme=sc, model=m).skill
            r[t] = f"{v * 100:.0f}%" if v > -1 else f"{v * 100:,.0f}%"
        v = row(S, sample=BAT + ", flagged falls out", scheme=LOFO, model=m).skill
        r["New markets and changes out"] = f"{v * 100:.0f}%"
        rows.append(r)
    df = pd.DataFrame(rows)
    cap = ("Markets with a battery count: how much better than the base rate each model scores (log score) in four "
           "checks. Region left out: Sweden, Finland, Britain or Germany in turn. Forward in time: fitted on the past "
           "only. Last column: falls in a market's first six months or within two months of a change in how it works "
           "taken out.")
    return numbered(i, df, cap, list(df.columns[1:]), cls="wrap")


# why the price falls: the model against the data (results/hazard)

REGION_COL = {"Sweden": BLUE, "Finland": VIOLET, "Britain": AMBER, "Germany": GREEN}


@cache
def share_rows():
    """market-months with a battery count: share, price over what a battery gives up"""
    r = hz("rows.csv")
    r = r[r.share.notna()].copy()
    r["ratio"] = np.exp(r.headroom)
    return r


def share_at_falls():
    """the battery share at the end of the month before each fall"""
    r, f = share_rows(), hz("falls.csv")
    f = f[f.fell.notna()].copy()
    f["before"] = (pd.PeriodIndex(f.fell, freq="M") - 1).astype(str)
    r = r.assign(m=pd.PeriodIndex(r.month, freq="M").astype(str))
    return f.merge(r[["series", "m", "share"]], left_on=["series", "before"], right_on=["series", "m"])


def fig_share():
    r = share_rows()
    fig = go.Figure()
    for g, col in REGION_COL.items():
        x = r[(r.region == g) & (r.ratio > 0)]
        fig.add_trace(go.Scatter(x=x.share, y=x.ratio, mode="markers", name=g, customdata=list(zip(x.series, x.month)),
                                 marker=dict(color=col, size=7, opacity=.7, line=dict(color="#ffffff", width=.5)),
                                 hovertemplate="%{customdata[0]}, %{customdata[1]}: share %{x:.2f}, %{y:.2f}<extra></extra>"))
    fig.add_vline(x=1, line=dict(color=INK, width=1))
    fig.add_hline(y=1, line=dict(color=BEIGE, width=1, dash="dot"))
    fig.add_annotation(x=0, xanchor="left", y=1, yanchor="bottom", text="s = 1", showarrow=False, xref="x", yref="paper")
    fig.update_xaxes(type="log", tickvals=[.01, .03, .1, .3, 1, 3, 10], ticktext=["0.01", "0.03", "0.1", "0.3", "1", "3", "10"],
                     title="battery share s, batteries over MW bought")
    fig.update_yaxes(type="log", tickvals=[.03, .1, .3, 1, 3, 10, 30], ticktext=["0.03", "0.1", "0.3", "1", "3", "10", "30"],
                     title="price over what a battery gives up")
    return dict(chart=style(fig, 420, legend_y=-.22), r=r,
                cap="Every month of every market with a battery count: the battery share, by the count public at the end of "
                    "the month, against the reserve price over what a 1 MW, 2 MWh battery gives up in the day-ahead market, "
                    "both over 13 weeks (log scales). Black line: batteries could cover all that is bought.")


# day-ahead forecasts and the battery fleet (backtest days against the swedish counts)

SE_FCR3 = {"FCR-N_SE3": "FCR-N SE", "FCR-D_up_SE3": "FCR-D up SE", "FCR-D_down_SE3": "FCR-D down SE"}
AREA_COL = {"SE3": BLUE, "SE4": VIOLET, "DK1": AMBER, "DK2": RED, "NO2": GREY}


def fleet_se(products=("FCR-D up", "mFRR up")):
    """swedish batteries approved per product, from the day each count was first seen"""
    v = pd.read_csv(ROOT / "sources" / "battery_vintages.csv", parse_dates=["first seen"])
    v = v[(v.country == "SE") & v["product"].isin(products)]
    return v.sort_values("first seen")


def fig_money():
    b = res("battery_days.csv.gz", parse_dates=["date"])
    b = b[b.model.isin(["perfect foresight", "combination"])]
    W = b.pivot_table(index="date", columns=["model", "area"], values="eur").resample("W-SUN").mean()
    V = fleet_se()
    t0, t1 = W.index[0] - pd.Timedelta(days=6), W.index[-1]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=.1, row_heights=[3, 2],
                        subplot_titles=["EUR a day, perfect foresight",
                                        "Swedish FCR-D up batteries, MW"])
    for a, col in AREA_COL.items():
        fig.add_trace(go.Scatter(x=W.index, y=W[("perfect foresight", a)], mode="lines", name=a, line=dict(color=col, width=2),
                                 hovertemplate=f"{a}, week to %{{x|%d %b}}: %{{y:,.0f}} EUR<extra></extra>"), row=1, col=1)
    for p, dash in (("FCR-D up", "solid"),):
        x = V[V["product"] == p]
        before = x[x["first seen"] <= t0].tail(1)
        inside = x[(x["first seen"] > t0) & (x["first seen"] <= t1)]
        pts = pd.concat([before.assign(**{"first seen": t0}), inside])
        xs = list(pts["first seen"]) + [t1]
        ys = list(pts.mw) + [pts.mw.iloc[-1]]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=INK, width=1.6, shape="hv", dash=dash), name=p,
                                 showlegend=False, hovertemplate=f"{p}: %{{y:,.0f}} MW<extra></extra>"), row=2, col=1)
    fig.update_annotations(x=0, xanchor="left", selector=dict(text="EUR a day, perfect foresight"))
    fig.update_annotations(x=0, xanchor="left", selector=dict(text="Swedish FCR-D up batteries, MW"))
    fig.update_yaxes(rangemode="tozero")
    return dict(chart=style(fig, 470, legend_y=-.12), W=W, V=V, t0=t0, t1=t1,
                cap="Top: what a 1 MW, 2 MWh battery could have earned a day, selling reserves and trading day-ahead with "
                    "perfect foresight, week by week over the backtest. Bottom: Svenska kraftnät's count of batteries "
                    "approved for FCR-D up, from the day each count was first seen on its page.")


def error_share():
    """the average's error over yesterday's price's, per swedish fcr series and month, against the battery share"""
    d = res("days.csv.gz", parse_dates=["date"])
    d = d[d.series.isin(SE_FCR3)]
    d = d.assign(month=d.date.dt.strftime("%Y-%m"), em=(d["mean"] - d.real).abs(), ey=(d.yesterday - d.real).abs())
    g = d.groupby(["series", "month"])[["em", "ey"]].mean().reset_index()
    g["ratio"] = g.em / g.ey
    g["series"] = g.series.map(SE_FCR3)
    r = hz("rows.csv")[["series", "month", "share"]]
    r["month"] = (pd.PeriodIndex(r.month, freq="M") + 1).astype(str)   # the count public at the end of the month before
    g = g.merge(r, on=["series", "month"]).dropna()
    ly, lx = np.log(g.ratio), np.log(g.share)

    def slope(k, both):
        """least squares slope of log error ratio on log share, months (and products) taken out"""
        y, x, m, s = ly.loc[k].to_numpy(), lx.loc[k].to_numpy(), g.month.loc[k].to_numpy(), g.series.loc[k].to_numpy()
        for _ in range(50 if both else 1):
            y, x = y - pd.Series(y).groupby(m).transform("mean").to_numpy(), x - pd.Series(x).groupby(m).transform("mean").to_numpy()
            if both:
                y, x = y - pd.Series(y).groupby(s).transform("mean").to_numpy(), x - pd.Series(x).groupby(s).transform("mean").to_numpy()
        return (x * y).sum() / (x ** 2).sum()

    rng, ms = np.random.default_rng(6122026), g.month.unique()
    out = {}
    for both in (False, True):
        bs = []
        for _ in range(2000):
            pick = np.concatenate([g.index[g.month == m] for m in rng.choice(ms, len(ms))])
            bs.append(slope(pick, both))
        out[both] = (slope(g.index, both), *np.nanquantile(bs, [.05, .95]))
    return dict(g=g, month=out[False], both=out[True])


def fig_live():
    """every target day saved live or made afterwards, and the battery's share of perfect foresight on the live days"""
    s = pd.read_csv(ROOT / "forecasts" / "live" / "saved.csv", parse_dates=["day"])
    b = pd.read_csv(ROOT / "forecasts" / "backfill" / "made.csv", parse_dates=["day"])
    f = RES / "live" / "battery_days.csv.gz"
    x = pd.read_csv(f, parse_dates=["date"]) if f.exists() else pd.DataFrame(columns=["area", "model", "date", "eur"])
    x = x[x.date.isin(s.day)]
    w = x.pivot_table(index=["date", "area"], columns="model", values="eur")
    two = [m for m in ("combination", "yesterday") if m in w]
    sh = w[two].div(w["perfect foresight"], axis=0).groupby(level=0).mean() if two else pd.DataFrame()
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=.08, row_heights=[1, 4])
    fig.add_trace(go.Scatter(x=s.day, y=[0] * len(s), mode="markers", marker=dict(color=INK, size=9), showlegend=False,
                             hovertemplate="%{x|%d %b}<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(x=b.day, y=[0] * len(b), mode="markers", marker=dict(color=GREY, size=11, symbol="star"),
                             showlegend=False, hovertemplate="%{x|%d %b}<extra></extra>"), row=1, col=1)
    for m, col in (("combination", INK), ("yesterday", AMBER)):
        if m in sh:
            fig.add_trace(go.Scatter(x=sh.index, y=sh[m], mode="lines+markers", name=mname(m), line=dict(color=col, width=2),
                                     hovertemplate=f"{mname(m)}, %{{x|%d %b}}: %{{y:.0%}}<extra></extra>"), row=2, col=1)
    fig.update_yaxes(visible=False, row=1, col=1)
    fig.update_yaxes(tickformat=".0%", range=[0, 1.05], title="of perfect foresight", row=2, col=1)
    return dict(chart=style(fig, 340, legend_y=-.18), s=s, b=b, sh=sh,
                cap="Top: every day with a saved forecast. Bottom: what a 1 MW, 2 MWh battery earned on each live day, "
                    "run on the forecast, as a share of what it could have earned with perfect foresight; the mean over "
                    "DK1, DK2, NO2, SE3 and SE4.")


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
    ("Bai and Perron, 1998", "Bai and Perron (1998). Estimating and testing linear models with multiple structural changes. "
     "Econometrica 66(1), 47-78.", "10.2307/2998540"),
    ("Bezold et al., 2025", "Bezold, Baur and Sauer (2025). ML-based bidding price prediction for pay-as-bid ancillary services "
     "markets: the German control reserve market. International Journal of Electrical Power and Energy Systems 173, 111269.",
     "10.1016/j.ijepes.2025.111269"),
    ("Bordignon et al., 2013", "Bordignon, Bunn, Lisi and Nan (2013). Combining day-ahead forecasts for British electricity "
     "prices. Energy Economics 35, 88-103.", "10.1016/j.eneco.2011.12.001"),
    ("Diebold and Mariano, 1995", "Diebold and Mariano (1995). Comparing predictive accuracy. Journal of Business and Economic "
     "Statistics 13(3), 253-263.", "10.1080/07350015.1995.10524599"),
    ("Firth, 1993", "Firth (1993). Bias reduction of maximum likelihood estimates. Biometrika 80(1), 27-38.",
     "10.1093/biomet/80.1.27"),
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
     "probabilistic forecasting. Renewable and Sustainable Energy Reviews 81, 1548-1568.", "10.1016/j.rser.2017.05.234"),
    ("Roberts et al., 2017", "Roberts et al. (2017). Cross-validation strategies for data with temporal, spatial, "
     "hierarchical, or phylogenetic structure. Ecography 40(8), 913-929.", "10.1111/ecog.02881"),
    ("Scheffer et al., 2009", "Scheffer et al. (2009). Early-warning signals for critical transitions. Nature 461, 53-59.",
     "10.1038/nature08227"),
    ("Shumway, 2001", "Shumway (2001). Forecasting bankruptcy more accurately: a simple hazard model. Journal of Business "
     "74(1), 101-124.", "10.1086/209665")]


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


def renumber(html):
    """figures and tables numbered in the order they appear"""
    for kind, word in (("fig", "Figure"), ("tab", "Table")):
        new = {o: str(i + 1) for i, o in enumerate(dict.fromkeys(re.findall(rf"id='{kind}(\d+)'", html)))}
        html = re.sub(rf"#{kind}(\d+)'>{word} \1<", lambda m: f"#{kind}@{new[m[1]]}'>{word} @{new[m[1]]}<", html)
        html = re.sub(rf"id='{kind}(\d+)'", lambda m: f"id='{kind}@{new[m[1]]}'", html)
        html = re.sub(rf"'fn'>{word} (\d+)\.<", lambda m: f"'fn'>{word} @{new[m[1]]}.<", html)
        html = html.replace(f"{kind}@", kind).replace(f"{word} @", f"{word} ")
    return html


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
    f1, f2, f3, f4, f5 = fig_yesterday(), fig_lear(), fig_ranges(), fig_newer(), fig_battery()
    f6, f7, f8 = fig_falls(), fig_drops(), fig_sweden()
    zones = len({a for p, a in SERIES if p.startswith("aFRR")})
    x = res("days.csv.gz")
    x = x[x.series == name(*DROP)]
    mcs = res("mcs_drop.csv")["in set"].mean()

    # a day ahead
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

    # the falls
    F, W = f6["F"], f6["W"]
    c = F[F.clear]
    n_s, n_c, n_half = len(F), len(c), int((c.fall >= .5).sum())
    wk = c["weeks to halfway"]
    slow = int((wk > 8).sum())
    grp = {g: c[c.group == g] for g in GROUPS}
    fin_n, fin_d = grp["FCR FI"][grp["FCR FI"].series == "FCR-N FI"], grp["FCR FI"][grp["FCR FI"].series != "FCR-N FI"]
    afrr = c[c.group.str.startswith("aFRR")]
    n_afrr = int(F.group.str.startswith("aFRR").sum())
    in2025 = (afrr["break"].dt.year == 2025).mean()
    method = (f"Each series is turned into weekly means of its hourly prices, from {W.index[0]:%B %Y} to {long_day(W.index[-1])}, "
              "on a log scale. Swedish FCR starts in February 2024, when marginal pricing began, and weekly means under 0.1 EUR "
              "count as 0.1. A series' fall is dated by the one downward break in its mean that leaves the smallest squared "
              "errors, with at least 13 weeks on each side (Bai and Perron, 1998). A break is clear when it explains at least a "
              "quarter of the weekly variation. The level before is the median of the 26 weeks before the break, the level "
              "after the median of the 26 weeks from it. Speed is the number of weeks from the last week at the old level to the "
              "first week halfway down to the new one, on the log scale.")
    serieslist = (f"There are {n_s} series: FCR-N, FCR-D up and FCR-D down in Sweden and in Finland, FCR in DK1, aFRR up and "
                  f"down in {n_afrr // 2} bidding zones and mFRR up in DK1 and DK2.")
    fast = holds(n_c >= n_s - 3 and n_half > n_c / 2 and wk.median() <= 6 and in2025 > .5,
                 f"Prices fell clearly in {n_c} of the {n_s} series, by half or more in {n_half} of them ({see(6)}, {tsee(3)}). The "
                 f"falls were quick: the median series got halfway down in {wk.median():g} weeks, and all but "
                 f"{NUM.get(slow, slow)} within 8. They came at different times: Swedish FCR in {months(grp['FCR SE']['break'])}, "
                 f"Finnish FCR-N in {months(fin_n['break'])} and FCR-D in {months(fin_d['break'])}, aFRR up in "
                 f"{months(grp['aFRR up']['break'])}, and aFRR down zone by zone from {months(grp['aFRR down']['break'])}. FCR in "
                 "DK1 and mFRR up have no clear fall.")
    off = cl("offers.csv")
    shift = c.set_index("series").loc[off.series, "fall"]
    flood = holds((off.after / off.before).max() < 1.3 and shift.min() > 1 / 3,
                  f"Offers did not flood in. In the six Swedish and Finnish FCR markets, {off.before.min():.1f} to "
                  f"{off.before.max():.1f} MW was offered for each MW bought in the 26 weeks before the fall and "
                  f"{off.after.min():.1f} to {off.after.max():.1f} in the 26 weeks after, while the price fell by a third or more. "
                  "The price fell with about the same volume on offer, which points to cheaper offers rather than many more of "
                  "them.")

    D, tl = f7["D"], f7["t"]["auc"]
    allm = f7["t"].loc["all, one model"]
    n_d, n_st = len(D), int(D.stayed.sum())
    spot = tl[["depth", "fall in 4 weeks", "new low", "earlier drops", "others dropping"]]
    weak = tl[["new low", "earlier drops", "others dropping"]]
    blind = (f"Not every drop is a fall. Since {D.spotted.min():%Y} there were {n_d} drops of 40% or more below the 26 weeks "
             f"before, counting a series again only after 26 weeks. {n_st} were still that low 13 to 26 weeks later, and the "
             f"other {n_d - n_st} came back.")
    alike = holds(spot.max() < .7 and allm.auc < .5 and allm.brier > allm["brier same chance"] and tl["8 weeks on"] > tl["4 weeks on"],
                  f"When a drop is spotted, the two kinds look alike ({see(7)}). Take one drop that lasted and one that came back: "
                  f"the deeper of the two is the one that lasted {pct(tl['depth'])} of the time, where a coin gives 50%, and the "
                  f"faster fall does no better ({pct(tl['fall in 4 weeks'])}). A new low for the series, earlier drops and other "
                  f"series dropping in the same week do worse ({span(weak.min(), weak.max())}). All of these in one model, scored "
                  f"on months it was not fitted on, do worse than a coin ({pct(allm.auc)}) and worse than giving every drop the "
                  f"same {pct(allm['same chance'])} chance. Waiting helps, slowly: 8 weeks after a drop is spotted, the price "
                  f"then sorts them right {pct(tl['8 weeks on'])} of the time.")

    sw = f8
    fell = holds(sw["term"],
                 f"Swedish FCR prices fell {span(*sw['fall'])} from {sw['y0']} to {sw['y1']}, while the batteries approved for these "
                 f"products grew to {sw['mw']:,.0f} MW ({see(8)}).")
    cov = cl("battery_cover.csv")
    cover = holds((cov["cover before"] < .2).all() and (cov["cover after"] > .6).all()
                  and cov["date before"].nunique() == 1 and cov["date after"].nunique() == 1,
                  f"Each fall came in the year in which the batteries approved for the product went from "
                  f"{span(cov['cover before'].min(), cov['cover before'].max())} of what the market buys to "
                  f"{span(cov['cover after'].min(), cov['cover after'].max())}, going by Svenska kraftnät's counts on "
                  f"{long_day(pd.Timestamp(cov['date before'].iloc[0]))} and {long_day(pd.Timestamp(cov['date after'].iloc[0]))}. "
                  "The counts are a year apart, so they place each fall within a year but cannot date it.")
    cause = holds(sw["line"] >= 2 and sw["corr"] > .95,
                  f"A daily model of the log price, fitted up to {fit}, forecasts the test days better with log battery MW in it "
                  f"than without, for all {NUM.get(sw['np'], sw['np'])} products. That does not show that batteries caused the "
                  f"fall. Battery MW has grown almost along a straight line in time (correlation {sw['corr']:.2f}), a straight line "
                  f"in its place forecasts better on {NUM.get(sw['line'], sw['line'])} of the {NUM.get(sw['np'], sw['np'])} products"
                  + (", and the mean of the last 28 days beats both" if sw["month"] else "")
                  + ". With one fall per product and yearly counts, batteries and time can't be told apart.")

    Fx = F.set_index("series")
    d_now = [Fx.loc[f"{p} {k}", "now"] for p in ("FCR-D up", "FCR-D down") for k in ("SE", "FI")]
    lag = (Fx.loc["FCR-D up FI", "break"] - Fx.loc["FCR-D up SE", "break"]).days / 30.44
    se, fi = grp["FCR SE"], grp["FCR FI"]
    same = holds(1.5 < min(d_now) and max(d_now) < 5 and lag > 12 and fi.fall.mean() < se.fall.mean()
                 and abs(fi["weeks to halfway"].median() - se["weeks to halfway"].median()) <= 2,
                 f"Finland's FCR-D fell {lag:.0f} months after Sweden's, a little less deep and about as fast, and both ended "
                 f"at {min(d_now):.1f} to {max(d_now):.1f} EUR per MW and hour over the last 26 weeks ({tsee(4)}). FCR-N less so: "
                 f"{Fx.loc['FCR-N SE', 'now']:.1f} in Sweden and {Fx.loc['FCR-N FI', 'now']:.1f} in Finland.")

    dk = Fx.loc["aFRR down DK1"]
    early = W["aFRR down DK1"].dropna().head(13).median()
    steps = holds(early > 5 * dk.before and dk.before < 1,
                  "One break per series is a blunt tool: a series that fell in steps is dated at one of them. aFRR down in DK1 "
                  f"fell from about {early:.0f} EUR in its first weeks to under 1, and its break is put at the last step.")
    ck = cl("afrr_check.csv")
    agree = (ck.agree * ck.hours).sum() / ck.hours.sum()
    revised = holds(agree > .99 and ck.agree.min() > .9,
                    "One more thing about the data. Between 26 November and 3 December 2026 Energinet changed its aFRR history "
                    "for July 2025 to January 2026, with no note on the dataset's page. The new numbers do not match Fingrid's "
                    "own prices for Finland, and in them far more is bought than the market needs, so this article uses the "
                    f"data from before the change. In that data Energinet's Finnish aFRR prices match Fingrid's in "
                    f"{pct(agree, 1)} of hours.")

    # what times the falls
    f9, f10, f11 = fig_cover(), fig_give_up(), fig_germany()
    TF = tp("falls.csv", parse_dates=["break"])
    C9, A9 = f9["C"], f9["A"]
    se9 = A9[A9.region == "Sweden"]
    timing = ("Each fall is set against the batteries that can deliver the product, over the MW the grid operator buys. "
              "Svenska kraftnät counts the batteries approved for each product every January, and Finland's counts are year "
              "ends up to 2024. Britain and Germany only count all batteries, in Britain's planning database and Germany's "
              "market register (units of 1 MW or more). Each fall is also set against what a battery gives up when it sells "
              "reserves instead of trading in the day-ahead market. That is taken as a 1 MW, 2 MWh battery that buys the two "
              "cheapest hours of each day and sells the two dearest at a 90% round trip, spread over the 24 hours. Falls in "
              "Britain, the Baltic states and Germany are dated as in 4.1, from the grid operators' auction results.")
    tipped = holds(f9["low"] > .3 and f9["high"] < 1.5 and f9["hit"] >= .85 * f9["n"] and se9.cover.between(.3, 1.5).all(),
                   f"In Sweden and Finland, every count where batteries covered less than {f9['low']:.2f} of what was bought came "
                   f"before that market's fall, and every count above {f9['high']:.2f} came after it ({see(9)}). Reading a market "
                   f"as fallen once its batteries cover what it buys is right for {f9['hit']} of the {f9['n']} counts. On a "
                   f"straight line between the counts, they covered {se9.cover.min():.2f} to {se9.cover.max():.2f} of it when "
                   f"each Swedish market fell ({tsee(5)}).")
    dn = A9[A9.market == "mFRR down SE"].iloc[0]
    cm = C9[C9.market == "mFRR down SE"].assign(date=lambda d: pd.to_datetime(d.date)).set_index("date")
    m_lo, m_hi = cm[cm.index < pd.Timestamp(dn.fell)].iloc[-1], cm[cm.index > pd.Timestamp(dn.fell)].iloc[0]
    sw_mfrr = holds(m_lo.cover < .5 < 1 < m_hi.cover,
                    f"Swedish mFRR is the newest case. Batteries approved for mFRR down went from {m_lo.batteries:,.0f} MW "
                    f"in {m_lo.name:%B %Y} to {m_hi.batteries:,.0f} MW in {m_hi.name:%B %Y}, against about {m_hi.bought:,.0f} MW "
                    f"bought, and the first Swedish zones fell in {pd.Timestamp(dn.fell):%B %Y}.")
    gb = tp("at_falls.csv").set_index("market")
    capw = tp("britain_cap.csv").iloc[0]
    g6 = gb[gb.index.str.endswith(" GB")]
    yr = g6.fell.map(pd.Timestamp).dt.year
    britain = holds(capw["cover low"] > 1 and g6["cover all dynamic services"].between(.8, 1.3).all() and set(yr) == {2022, 2023},
                    f"Britain's Dynamic Containment low stayed at its £17 cap for {capw['weeks at the cap']:.0f} weeks while all "
                    f"British batteries already came to {capw['cover low']:.1f} to {capw['cover high']:.1f} times its volume. The "
                    "batteries were spread over several services. It fell in "
                    f"{pd.Timestamp(gb.loc['DCL GB', 'fell']):%B %Y}"
                    + "".join(f", together with {GB_NAME[m.split()[0]]}" for m in g6.index[(yr == 2022) & (g6.index != 'DCL GB')])
                    + f". {words(GB_NAME[m.split()[0]] for m in g6.index[yr == 2023])} fell in {months(g6.fell[yr == 2023])}, when NESO "
                    f"moved them to a new auction platform. At each of the {len(g6)} British falls the batteries came to "
                    f"{g6['cover all dynamic services'].min():.2f} to {g6['cover all dynamic services'].max():.2f} times the six "
                    "dynamic services together.")
    R10, f10f = f10["R"], f10["f"]
    rb, ra = f10f["ratio before"].median(), f10f["ratio after"].median()
    both = f10f[f10f.kind == "both ways"]
    one = f10f[f10f.kind == "one way"]
    hy, ot = one[one.zone.isin(HYDRO)], one[~one.zone.isin(HYDRO)]
    give = holds(rb > 2 * ra and .5 < ot["ratio after"].median() < 1.5 and hy["ratio after"].median() > 2 * ot["ratio after"].median()
                 and (both["ratio after"] > ot["ratio after"].median()).all(),
                 f"In the 26 weeks before each of the {len(f10f)} clear falls, the reserve price was a median {rb:.1f} times what a "
                 f"battery gives up in the day-ahead market. After the fall it was {ra:.1f} times ({see(10)}). Where day-ahead "
                 f"prices swing, one-way products ended at a median {ot['ratio after'].median():.2f} times, close to what a battery "
                 "gives up. In the hydro zones of northern Sweden and Norway, day-ahead prices barely move and a battery gives up "
                 f"only {hy['give-up after'].min():.0f} to {hy['give-up after'].max():.0f} EUR per MW and hour. There the price "
                 f"stays at {hy['ratio after'].median():.1f} times, so something else sets it. Products that need room both ways "
                 f"settle higher ({words(f'{pretty(s)} {v:.1f}' for s, v in zip(both.series, both['ratio after']))}).")
    D11 = f11["D"]
    pre, post = D11[D11.year <= 2021], D11[D11.year >= 2022]
    cross = D11[D11["FCR cover"] >= 1].year.min()
    fleet_de = tp("germany_batteries.csv", parse_dates=["month"]).set_index("month").mw
    afrr_mw = D11["aFRR bought"].dropna().mean()
    afrr_cross = fleet_de[fleet_de >= afrr_mw].index.min()
    germany = holds(pre["FCR ratio"].min() > post["FCR ratio"].max() and cross <= 2022,
                    "In Germany the fall does not show in euros. Its FCR price was "
                    f"{pre['FCR ratio'].min():.1f} to {pre['FCR ratio'].max():.1f} times what a battery gives up from {pre.year.min()} "
                    f"to {pre.year.max()}, and {post['FCR ratio'].min():.1f} to {post['FCR ratio'].max():.1f} times from "
                    f"{post.year.min()}, after batteries of 1 MW or more passed the {D11['FCR bought'].mean():.0f} MW Germany buys in "
                    f"{cross} ({see(11)}). In euros the price rose, because German day-ahead prices swing more. A battery gave up "
                    f"{D11['give-up'].iloc[0]:.1f} EUR per MW and hour in {D11.year.iloc[0]} and {D11['give-up'].iloc[-1]:.1f} in "
                    f"{D11.year.iloc[-1]}. German aFRR, where batteries passed the {afrr_mw:,.0f} MW bought in {afrr_cross:%B %Y}, "
                    "has no clear fall yet.")
    hi_now = R10[(~R10.clear) & (R10["ratio now"] >= 2.5)].sort_values("ratio now", ascending=False)
    still = (f"Markets with no clear fall that still pay {hi_now['ratio now'].min():.1f} times or more what a battery gives up, "
             f"over the last 52 weeks, are {words(f'{pretty(s)} ({v:.1f})' for s, v in zip(hi_now.series, hi_now['ratio now']))}. "
             "If more batteries come, these have the most room to fall.")

    # why the price falls: a small model
    f12m = fig_share()
    MR, SF = f12m["r"], share_at_falls()
    near = SF[SF.share.between(.6, 1.4)]
    early = SF[SF.share < .4]
    se_fcr = early[early.series.str.startswith("FCR") & (early.region == "Sweden")]
    mfrr0 = early[early.series.str.startswith("mFRR")]
    lo_r, hi_r = MR[MR.share < .75].ratio.median(), MR[MR.share >= .75].ratio.median()
    after = MR[MR.share >= 1]
    slopes = after.groupby("series").apply(lambda d: np.polyfit(np.log(d.share), d.headroom, 1)[0] if len(d) >= 6
                                            and d.share.nunique() > 1 else np.nan).dropna()
    setting = (r"Take one auction. The grid operator buys \(Q>0\) MW and pays every accepted MW the highest accepted offer. "
               r"Three assumptions. <b>A1</b> (demand): \(Q\) does not depend on the price. <b>A2</b> (batteries): there are "
               r"\(B = sQ\) MW of batteries, and each offers at its own cost, what it gives up in the day-ahead market plus "
               r"wear; the share of battery MW with cost at most \(p\) is \(F(p)\), a distribution function, and "
               r"\(\underline c = \inf\{p : F(p) > 0\} > 0\). <b>A3</b> (other units): other units offer \(S(p)\) MW at "
               r"prices up to \(p\), with \(S\) nondecreasing and right-continuous, \(S(p) = 0\) below "
               r"\(\bar c = \inf\{p : S(p) > 0\}\), \(F(\bar c) = 1\) and \(S(p) \ge Q\) for \(p\) large enough. So every "
               r"battery is cheaper than every other unit. The price clears where offers first cover \(Q\):")
    clear = r"\[ p^*(s) = \inf\{p : sQ\,F(p) + S(p) \ge Q\}. \qquad (1) \]"
    inverse = r"For a nondecreasing \(G\), write \(G^{-1}(u) = \inf\{p : G(p) \ge u\}\)."
    prop1 = (r"<b>Proposition 1</b> (the fall). <i>Under A1 to A3, \(p^*(s)\) is nonincreasing in \(s\), and</i>"
             r"\[ p^*(s) = \begin{cases} S^{-1}\big((1-s)Q\big) \ge \bar c, & s < 1,\\ F^{-1}(1/s) \le \bar c, & s \ge 1. "
             r"\end{cases} \qquad (2) \]"
             r"<i>The price is set by other units as long as batteries cannot cover \(Q\), and by a battery from the moment "
             r"they can.</i>")
    prop1c = (r"So the fall comes at \(s = 1\) and nowhere else. How far it falls depends on the gap between the cheapest "
              r"other unit and the batteries: if \(F^{-1}(1) \le \tfrac12 \bar c\), the price at least halves as \(s\) "
              r"passes 1, which is a fall in the sense of section 5.1.")
    prop2 = (r"<b>Proposition 2</b> (after the fall). <i>For \(s \ge 1\), \(p^*(s) = F^{-1}(1/s)\) is nonincreasing in "
             r"\(s\) and tends to \(\underline c\) as \(s \to \infty\). Every battery added after the fall pushes the price "
             r"toward the cost of the cheapest battery.</i>")
    remark = (r"<b>Remark.</b> Sweden paid FCR as bid until February 2024. With full information, an accepted unit in a "
              r"pay-as-bid auction bids just under the first rejected offer, so the price paid is again close to (2). The proofs are "
              r"in Appendix A. The model leaves out that batteries sell several products at once and that \(F\) moves with "
              r"day-ahead prices; both shift where the fall comes but not that it comes at a cliff.")
    m_data = holds(len(near) > len(SF) / 2 and len(se_fcr) and len(mfrr0) and lo_r > 3 * hi_r and hi_r > 1,
                   f"The data agree with the cliff of Proposition 1 ({see(12)}). The price over what a battery gives up has a median of "
                   f"{lo_r:.1f} in months when batteries cover less than 0.75 of what is bought, and {hi_r:.1f} in months "
                   f"above that. Of the {len(SF)} falls in markets with a battery count, {len(near)} came with the share "
                   f"between 0.6 and 1.4 the month before, in {words(sorted(near.region.unique()))}. The rest came earlier. "
                   f"The Swedish FCR falls came with shares of {se_fcr.share.min():.2f} to {se_fcr.share.max():.2f} by the "
                   f"counts public then, but Svenska kraftnät counts once a year and publishes later; on a line between its "
                   f"counts the share was higher when the prices fell (section 4.6). The first Swedish mFRR falls, "
                   f"{months(mfrr0.fell)}, came with almost no batteries ({mfrr0.share.min():.2f} to "
                   f"{mfrr0.share.max():.2f}), so the model does not explain them.")
    m_after = holds((slopes < 0).sum() < .75 * len(slopes) and after.ratio.median() > 1,
                    f"After the fall, the price over what a battery gives up falls as the share grows in only "
                    f"{(slopes < 0).sum()} of the {len(slopes)} markets with six months or more above \\(s = 1\\), so the "
                    f"data say little either way about Proposition 2 yet. The price stays above what a battery gives up "
                    f"(median {after.ratio.median():.1f} times): a battery's cost "
                    f"\\(\\underline c\\) is more than the day-ahead money it gives up, as wear and the energy it must hold "
                    f"back are not in that number.")
    proofs = ("<h2>Appendix A: proofs</h2>"
              + paras(r"<b>Proof of Proposition 1.</b> Let \(T_s(p) = sQ\,F(p) + S(p)\), the MW offered at prices up to "
                      r"\(p\). It is nondecreasing in \(p\) and, since \(F \ge 0\), in \(s\). If \(s' \ge s\), then "
                      r"\(T_{s'} \ge T_s\), so \(\{p : T_{s'}(p) \ge Q\} \supseteq \{p : T_s(p) \ge Q\}\) and "
                      r"\(p^*(s') \le p^*(s)\).",
                      r"Let \(s < 1\). For \(p < \bar c\), \(S(p) = 0\) and \(T_s(p) \le sQ < Q\), so \(p^*(s) \ge \bar c\). "
                      r"For \(p \ge \bar c\), \(F(p) = 1\) and \(T_s(p) \ge Q\) exactly when \(S(p) \ge (1-s)Q\), so "
                      r"\(p^*(s) = S^{-1}\big((1-s)Q\big)\).",
                      r"Let \(s \ge 1\) and \(q = F^{-1}(1/s)\). As \(F(\bar c) = 1\), \(q \le \bar c\). By right-continuity "
                      r"\(F(q) \ge 1/s\), so \(T_s(q) \ge Q\). For \(p < q\), \(F(p) < 1/s\) and \(p < \bar c\), so "
                      r"\(T_s(p) = sQ\,F(p) < Q\). Hence \(p^*(s) = q\). \(\square\)",
                      r"<b>Proof of Proposition 2.</b> For \(s \ge 1\), \(p^*(s) = F^{-1}(1/s)\) by Proposition 1. As \(1/s\) "
                      r"falls in \(s\) and \(F^{-1}\) is nondecreasing, so does \(p^*\). For \(u > 0\), "
                      r"\(F^{-1}(u) \ge \underline c\). For \(\varepsilon > 0\), \(F(\underline c + \varepsilon) > 0\) by the "
                      r"definition of \(\underline c\), so \(F^{-1}(u) \le \underline c + \varepsilon\) once "
                      r"\(u \le F(\underline c + \varepsilon)\). So \(F^{-1}(1/s) \to \underline c\) as \(s \to \infty\). "
                      r"\(\square\)"))

    # can a fall be predicted
    f12, f13 = fig_skill(), fig_now()
    N13 = f13["N"]
    HF = hz("falls.csv")
    fl = HF[HF.fell.notna()]
    n_f, n_w, n_m, N_m = len(fl), fl.wave.nunique(), fl.series.nunique(), HF.series.nunique()
    one = HF.drop_duplicates("series")
    n_bp, n_hit = one["break"].notna().sum(), HF["is the break"].sum()
    n_new, n_chg = fl["new market"].sum(), fl["market change"].sum()
    S = hscores()
    b0, a0 = row(S, sample=BAT, scheme=LOFO, model="M0 base rate"), row(S, sample=ALL, scheme=LOFO, model="M0 base rate")
    sk = {m: hskill(BAT, LOFO, m) for m in ["M1 prices", "M3 headroom", "M4 batteries", "M5 batteries and headroom",
                                             "M4 placebo: a line in time"]}
    ska = {m: hskill(ALL, LOFO, m) for m in ["M1 prices", "M2 early warning", "M3 headroom"]}
    HB = hz("bootstrap.csv")
    HB = HB[(HB["sample"] == BAT) & (HB.scheme == LOFO)]
    v0, v1 = row(HB, model="M4 batteries", against="M0 base rate"), row(HB, model="M4 batteries", against="M1 prices")
    plc = hz("placebo.csv").iloc[0]
    lor4, fwd4 = hskill(BAT, LOR, "M4 batteries"), hskill(BAT, FWD, "M4 batteries")
    flag = S[(S["sample"].str.endswith("flagged falls out")) & (S.scheme == LOFO) & (S.model != "M0 base rate")]
    bw = fl[fl.series.isin(hz("now.csv").dropna(subset=["M4 batteries"]).series)]
    monthly = (f"Section 4 found one break per series. To ask whether a fall could have been seen coming, a fall is "
               f"dated to a month here by Definition 4, and a market can fall more than once. Falls of one wave "
               f"(Definition 5) are one event seen in several markets. This gives {n_f} falls in {n_w} waves, in {n_m} of "
               f"the {N_m} markets. {n_hit} of the {n_bp} breaks of section 4 are within two months of one of them; most "
               f"of the rest are in markets that fell more than once.")
    flags = (f"{n_new} falls came in a market's first six months and {n_chg} within two months of a change in how a Nordic "
             f"market is run, such as Sweden's move from pay-as-bid to one price for FCR in February 2024. They stay in; "
             f"the last column of {tsee(6)} has the results without them.")
    model = (r"For a market at risk in month \(t\), the outcome \(Y_{it}\) of Definition 12 is whether a fall starts in "
             r"the next six months, about the time it takes to decide on a battery and have it running. The chance is the "
             r"hazard \(h_{it}\) of Definition 13, a logit on market-months (Shumway, 2001) fitted with Firth's penalty "
             r"because some groups have few falls (Firth, 1993). The inputs \(x_{it}\) are only what was public at the end "
             r"of month \(t\). Prices: \(\log(p_{it}/p_{i,t-3})\), \(\log(p_{it}/\max_{t-11 \le s \le t} p_{is})\) and "
             r"\(\log \sigma^2_{iw}\). Early-warning signs: \(\tau^\sigma_{iw}\) and \(\tau^\rho_{iw}\) (Definition 11; "
             r"Scheffer et al., 2009). Headroom: \(H_{it}\). Battery share: \(\log s_{it}\).")
    scoring = (f"Battery counts exist for {len(N13)} markets, in Sweden, Finland, Britain and Germany, dated as in "
               "Definition 6. Each model is fitted with one region and product family left out and scored "
               "on it, in turn (Roberts et al., 2017), so a wave is never scored by a model that saw it. The score is the log "
               f"score of Definition 14 against the base rate, the share of months with a fall ahead: {pct(a0['falls ahead'] / a0.rows)} over "
               f"all {a0.rows:,} market-months, {pct(b0['falls ahead'] / b0.rows)} over the {b0.rows:,} where batteries are "
               "counted.")
    points = holds(sk["M4 batteries"] > sk["M4 placebo: a line in time"] > 0 and v0["95%"] < 0 and v1["5%"] > 0
                   and plc["placebos as good"] == 0 and sk["M1 prices"] > sk["M5 batteries and headroom"] > sk["M4 batteries"],
                   f"The battery share points the right way, but prices alone do better ({see(13)}). With the battery share "
                   f"the chances are {pct(sk['M4 batteries'], 1)} better than the base rate where batteries are counted. The "
                   f"90% interval stays above zero, none of {plc.placebos:,} runs with the shares shuffled among markets in "
                   f"the same month did as well, and it beats a straight line in time "
                   f"({pct(sk['M4 placebo: a line in time'], 1)}). But prices alone are {pct(sk['M1 prices'], 1)} better on "
                   f"the same months and beat the battery share across the whole 90% interval. Adding headroom to the "
                   f"battery share gives {pct(sk['M5 batteries and headroom'], 1)}.")
    signs = holds(ska["M2 early warning"] < 0 and ska["M3 headroom"] < 0 < ska["M1 prices"],
                  f"Over all {N_m} markets, prices give {pct(ska['M1 prices'], 1)}, and the early-warning signs and headroom "
                  f"do worse than the base rate. Rising variance and autocorrelation, the usual signs before a tipping "
                  f"point, do not show up before these falls.")
    thin = holds(lor4 < -.3 and fwd4 < 0 and (flag.skill < 0).all(),
                 f"The result is thin. Where batteries are counted there are falls in {bw.wave.nunique()} waves. Leave a "
                 f"whole region out and the battery share fails badly ({pct(-lor4)} worse than the base rate): Sweden and "
                 f"Finland count batteries per product, Britain and Germany only in total, so a line fitted on one does not "
                 f"carry to the other. Fitted only on the past it loses to the base rate, and without the falls in new "
                 f"markets or after a change in how a market is run, so does every model ({tsee(6)}).")
    AL = hz("alarms.csv")
    al4, al1 = row(AL, sample=BAT, model="M4 batteries"), row(AL, sample=BAT, model="M1 prices")
    warn = (f"With a warning whenever the chance passes twice the base rate, the battery share warned ahead of "
            f"{al4['falls warned']} of the {al4.falls} falls in these markets, with "
            f"{al4['false alarms per market-year']:.2f} false alarms per market-year; prices warned of "
            f"{al1['falls warned']}, with {al1['false alarms per market-year']:.2f}.")
    top = N13.tail(2)
    tops = [f"{s} ({pct(c)})" for s, c in zip(top.series, top["M4 batteries"])]
    fell_before = [HF[(HF.series == s) & HF.fell.notna()].fell.max() for s in top.series]
    high = N13[N13.share > 3]
    now = holds(N13.share.corr(N13["M4 batteries"], method="spearman") < -.9 and (top.share < 1).all() and len(high)
                and (high["M4 batteries"] < f13["rate"]).all() and all(isinstance(d, str) for d in fell_before),
                f"At the end of {f13['month']:%B %Y}, the battery share gives the highest chances where batteries cover "
                f"least of what is bought: {words(tops)}, where they cover {words(f'{s:.2f}' for s in top.share)} of it. "
                f"They last fell in {words(f'{pd.Timestamp(d):%B %Y}' for d in fell_before)}, so this is the chance of a "
                f"further fall. Where batteries cover three "
                f"times or more what is bought, in {words(sorted(high.series))}, the chance is under the base rate "
                f"({see(14)}). Prices alone point elsewhere, to {N13.sort_values('M1 prices').series.iloc[-1]} "
                f"({pct(N13['M1 prices'].max())}).")

    # day-ahead forecasts and the battery fleet
    f15, ES = fig_money(), error_share()
    PF = f15["W"]["perfect foresight"]
    fv = f15["V"][f15["V"]["product"] == "FCR-D up"]
    fv0 = fv[fv["first seen"] <= f15["t0"]].mw.iloc[-1]
    fv1 = fv[fv["first seen"] <= f15["t1"]].mw.iloc[-1]
    e0, e1 = PF.SE3.iloc[:4].mean(), PF.SE3.iloc[-4:].mean()
    up = [a for a in ("DK2", "SE4") if PF[a].iloc[-4:].mean() > 1.2 * PF[a].iloc[:4].mean()]
    G7 = ES["g"]
    sh = G7.pivot(index="month", columns="series", values="share")
    money_fleet = holds(fv1 > fv0 and e1 > .75 * e0 and len(up) == 2 and sh.min().min() > 2,
                        f"Over the backtest, May to November 2026, Svenska kraftnät's count of batteries approved for "
                        f"FCR-D up rose from {fv0:,.0f} to {fv1:,.0f} MW, already {sh.min().min():.1f} to {sh.max().max():.1f} "
                        f"times what the Swedish FCR products buy. What a 1 MW, 2 MWh battery could earn in SE3 with "
                        f"perfect foresight did not fall with it: {e0:,.0f} EUR a day in the first four weeks, {e1:,.0f} in "
                        f"the last four ({see(15)}). In {words(up)} it rose in the autumn, to {PF.DK2.iloc[-4:].mean():,.0f} "
                        f"and {PF.SE4.iloc[-4:].mean():,.0f}. These markets fell before the backtest began, and Proposition 2 "
                        f"says little changes after that. Over seven months a fleet that only grows cannot be told apart "
                        f"from anything else that changes with time, so this is a picture, not a test.")
    bm, bb = ES["month"], ES["both"]
    er7 = G7.pivot(index="month", columns="series", values="ratio")
    n_hard = int((er7["FCR-N SE"] >= er7.max(axis=1)).sum())
    err_share = holds(bm[0] < 0 and bb[1] < 0 < bb[2] and n_hard > len(er7) / 2 and sh.mean().idxmin() == "FCR-N SE",
                      f"The forecasts can be set against the share as well. For the three Swedish FCR products, {tsee(7)} "
                      f"has the average of three's mean absolute error over yesterday's price's, month by month, next to the "
                      f"battery share public at the start of the month. Across the products in the same month, the error is "
                      f"lower where the share is higher: a slope of {bm[0]:.2f} in logs (90% interval {bm[1]:.2f} to "
                      f"{bm[2]:.2f}, months resampled). But FCR-N has the lowest share, and it is also where the average gains "
                      f"least over yesterday's price, in {n_hard} of the {len(er7)} months. Compared with itself over time as well, the slope is {bb[0]:.2f} ({bb[1]:.2f} to {bb[2]:.2f}). "
                      f"The three shares moved together, so three series over seven months cannot say whether more "
                      f"batteries make the price easier or harder to forecast.")
    T7 = pd.DataFrame({"Month": [f"{pd.Timestamp(m):%b %Y}" for m in sh.index]})
    er = G7.pivot(index="month", columns="series", values="ratio")
    for col in ["FCR-N SE", "FCR-D up SE", "FCR-D down SE"]:
        T7[f"{col[:-3]} share"] = [f"{v:.2f}" for v in sh[col]]
        T7[f"{col[:-3]} error"] = [f"{v:.2f}" for v in er[col]]
    table7 = numbered(7, T7, "Swedish FCR, month by month: batteries approved over what is bought (the count public at the "
                             "start of the month), and the average of three's mean absolute error over yesterday's price's "
                             "(under 1: the forecast is better).", list(T7.columns[1:]))
    f16 = fig_live()
    LS, LSH = f16["s"], f16["sh"]
    d0, d7 = LS.day.min(), LS.day.min() + pd.Timedelta(days=7)
    n_before = int(LS["before fcr"].astype(bool).sum())
    live_rec = (f"The models of section 6.1 have made forecasts live since {d0.day} {d0:%B %Y}, each day's saved the evening "
                f"two days before and never changed. Forecasts for {len(LS)} days are saved so far, "
                f"{'all' if n_before == len(LS) else n_before} of them before the FCR auction closed ({see(16)}). Squared "
                f"error and CRPS count only hours where every model has a range, and the point models take theirs from "
                f"seven days of their own live errors, so these scores start on {d7.day} {d7:%B}.")
    if {"combination", "yesterday"} <= set(LSH):
        k = len(LSH)
        live_rec += (f" The battery's money counts from the first day. Over the {k} days with real prices so far, a battery "
                     f"run on the average of three earned {pct(LSH.combination.mean())} of what perfect foresight would, "
                     f"and {pct(LSH.yesterday.mean())} run on yesterday's price."
                     + (" So few days cannot tell the two apart." if k < 30 else ""))

    # what goes up front
    lo_r, hi_r = min(r3, lr, *f2["other"]) - 1, max(r3, lr, *f2["other"]) - 1
    cb, ca = cov["cover before"], cov["cover after"]
    main = pd.DataFrame([
        ("The falls", "Series that fell clearly", f"{n_c} of {n_s}; by half or more: {n_half}"),
        ("", "Weeks to get halfway down", f"median {wk.median():g}; all but {slow} within 8"),
        ("", "Drops of 40% or more that lasted", f"{n_st} of {n_d}"),
        ("", "Sorting a lasting drop from a passing one when it is spotted",
         f"best single sign {pct(spot.max())}, all signs in one model {pct(allm.auc)} (a coin: 50%)"),
        ("", "The same, 8 weeks after it is spotted", pct(tl["8 weeks on"])),
        ("", "Swedish batteries approved, against what is bought",
         f"{span(cb.min(), cb.max())} the January before each fall, {span(ca.min(), ca.max())} the January after"),
        ("What times them", "Batteries over MW bought, Swedish and Finnish counts",
         f"every count under {f9['low']:.2f} before the fall, every count over {f9['high']:.2f} after it"),
        ("", "Reserve price over what a battery gives up in the day-ahead market",
         f"median {rb:.1f} before a fall, {ra:.1f} after ({len(f10f)} falls); {ot['ratio after'].median():.2f} where day-ahead "
         f"prices swing, {hy['ratio after'].median():.1f} in the northern hydro zones"),
        ("", "German FCR, price over what a battery gives up", f"{pre['FCR ratio'].min():.1f} to {pre['FCR ratio'].max():.1f} until {pre.year.max()}, "
                                     f"{post['FCR ratio'].min():.1f} to {post['FCR ratio'].max():.1f} from {post.year.min()}"),
        ("Can it be predicted", "Falls of half or more that lasted six months", f"{n_f} in {n_w} waves, in {n_m} of {N_m} markets"),
        ("", "Chance of a fall from the battery share, against the base rate",
         f"{pct(sk['M4 batteries'], 1)} better; prices alone {pct(sk['M1 prices'], 1)} better"),
        ("", "The same with a whole region left out", f"{pct(-lor4)} worse"),
        ("A day ahead", "LEAR against yesterday's price",
         f"CRPS {pct(1 - a['a / b'])} lower, squared error {pct(1 - b['a / b'])} lower; CRPS lower on all {f1['n']} series"),
        ("", "Regime-switching models against LEAR", f"CRPS {span(lo_r, hi_r)} higher"),
        ("", "Outside inputs (LEAR-X) against LEAR", f"CRPS {chg(lx, 1)} higher"),
        ("", "Boosting, networks and pretrained models against LEAR",
         f"none significantly better; the closest, BMT-X, ties ({n['bmt']['a / b']:.2f})"),
        ("", "The average of three against LEAR",
         f"CRPS {pct(1 - avg['a / b'])} lower, squared error {pct(1 - avgm['a / b'])} lower"),
        ("", "A battery's money, LEAR against yesterday's price",
         f"{chg(bt['q6']['a / b'], 1)} more, not significant ({pp(bt['q6']['p holm'])})"),
    ], columns=["", "What", "Result"])
    main_table = numbered(1, main, "The main results. Why they fall: section 3; the falls: section 4, what times them: "
                                   "4.6; whether a fall can be predicted: section 5. Day ahead: pooled over the series, section 6.",
                     cls="wrap main")

    # the abstract and the introduction
    yl = a["a / b"]
    m4, m1 = sk["M4 batteries"], sk["M1 prices"]
    below, above = MR[MR.share < .75].ratio.median(), MR[MR.share >= .75].ratio.median()
    abstract = holds(len(near) > len(SF) / 2 and m1 > m4 > 0 and lor4 < 0 and abs(bt["q6"]["a / b"] - 1) < .02,
                     "Batteries in the Nordics earn most of their money selling reserve capacity, and as more of them "
                     "join, the prices they sell into fall. This paper asks whether such a fall can be seen coming. A small "
                     "model of a uniform-price auction gives two results: the price drops when the batteries could cover "
                     "all the capacity bought, and after that it tends to the cost of the cheapest battery. In hourly "
                     "reserve prices from the Nordic, British, Baltic and German grid operators, prices halved and stayed "
                     f"down {n_f} times in {n_w} waves, in {n_m} of {N_m} markets; {len(near)} of the {len(SF)} falls with a "
                     "battery count came when the batteries covered 0.6 to 1.4 times what was bought. A hazard model scored "
                     f"on regions and products it never saw gives chances {pct(m4, 1)} better than the base rate from the "
                     f"battery share, but prices alone do better ({pct(m1, 1)}), and with a whole region left out the share "
                     "does worse than the base rate. A day ahead, a better forecast is worth little to a battery. The battery share says where a market will fall; with "
                     "yearly counts and few falls it cannot yet say when.")
    keywords = ("<p class='kw'><b>Keywords:</b> battery storage; balancing reserves; capacity auctions; structural "
                "breaks; discrete-time hazard; early warning; probabilistic forecasting. <b>JEL:</b> C25, C53, L94, Q41, "
                "Q47.</p>")
    gb_years = words(str(y) for y in sorted(set(yr)))
    intro = ["A battery in the Nordics earns most of its money by selling capacity to the grid operators as reserves: FCR, "
             "aFRR and mFRR. In each auction the grid operator buys a set volume and pays every accepted MW the same "
             "price. A battery can offer this capacity for little more than the day-ahead money it gives up, so every "
             "battery that joins pushes down the price the next one is paid. For an owner deciding whether to build, the "
             "question is less what the price will be tomorrow than whether it will still be there in two years.",
             f"Many of these markets have already fallen. Prices fell clearly in {n_c} of {n_s} Nordic series, by half or "
             f"more in {n_half}, and the median series got halfway down in {wk.median():g} weeks: Swedish FCR in "
             f"{months(grp['FCR SE']['break'])}, Finnish FCR-N in {months(fin_n['break'])} and FCR-D in "
             f"{months(fin_d['break'])}, and aFRR down zone by zone from {months(grp['aFRR down']['break'])}. Britain's "
             f"dynamic services fell in {gb_years}. In Sweden and Finland every battery count under {f9['low']:.2f} of "
             f"what a market buys came before its fall, and every count over {f9['high']:.2f} after it.",
             "Two kinds of work bear on this. Forecasts of reserve prices look a day or a week ahead (Hameed et al., 2022; "
             "Giovanelli et al., 2018; Kraft et al., 2020; Bezold et al., 2025), and battery studies take the prices as "
             "given (Mirzaei Alavijeh et al., 2025). Work on early warnings looks for signs in a series itself, such as "
             "rising variance and autocorrelation before a shift (Scheffer et al., 2009). Neither asks whether the entry "
             "of batteries, which can be counted, tells when a market will fall.",
             r"This paper does three things. It writes down a small model of a reserve auction with batteries in it. It "
             r"dates every fall in the Nordic, British, Baltic and German reserve markets and sets each against the battery "
             r"share \(s = B/Q\), the battery MW that can serve a market over the MW it buys, and against what a battery "
             r"gives up in the day-ahead market. And it asks whether the share, the prices or both give the chance of a "
             r"fall in the next six months, with a discrete-time hazard model (Shumway, 2001) scored only on regions and "
             r"products it was not fitted on (Roberts et al., 2017).",
             r"In the model the price is set by other units as long as the batteries cannot cover what is bought, and by a "
             r"battery from the moment they can (Proposition 1). So the fall comes at \(s = 1\) and nowhere else, as a "
             r"cliff rather than a slope. After it, every battery added pushes the price toward the cost of the cheapest "
             r"battery (Proposition 2). In the data the price over what a battery gives up has a median of "
             f"{below:.1f} where the share is under 0.75 and {above:.1f} above it, and {len(near)} of the {len(SF)} falls "
             "with a battery count came at a share of 0.6 to 1.4.",
             f"The battery share points the right way: with it the chances of a fall are {pct(m4, 1)} better than the base "
             f"rate, the 90% interval stays above zero, and none of {plc.placebos:,} runs with the shares shuffled among "
             f"markets in the same month did as well. But prices alone are {pct(m1, 1)} better, and with a whole region "
             f"left out the battery share is {pct(-lor4)} worse than the base rate.",
             "The last part is for readers who want the day-ahead side. LEAR, a lasso per hour that is the usual "
             "benchmark for day-ahead power prices (Lago et al., 2021), is tested against yesterday's price, against "
             "regime-switching models built for prices that jump between calm and stressed spells (Huisman and Mahieu, "
             "2003; Mount et al., 2006) but that have not clearly beaten simpler models on spot prices (Kosater and "
             "Mosler, 2006; Misiorek et al., 2006), and against averages, boosting, networks and pretrained models. "
             f"LEAR beats yesterday's price by {pct(1 - yl)} on CRPS, and only an average of three does better. A better "
             f"forecast changes what a battery earns by about {chg(bt['q6']['a / b'])}.",
             "For an owner the falls matter far more than the forecast. The model and the data agree on where a market "
             "goes: once its batteries can cover what it buys, its price comes down to about what a battery gives up in "
             "the day-ahead market, at least where day-ahead prices swing. When it goes is harder. Battery counts come about once a "
             "year and there are few falls, so the timing cannot be read from the counts yet.",
             "The remainder of the paper is organised as follows. Section 2 sets out the markets, the data, the "
             "notation and the definitions. Section 3 has the model and its two results. Section 4 dates the falls and sets them against the "
             "model. Section 5 asks whether a fall can be predicted. Section 6 has the day-ahead forecasts, what they are "
             "worth to a battery and the live record so far. Section 7 concludes. Appendix A has the proofs, Appendix B "
             f"the limits of the data and methods, and Appendix C every day-ahead question. {tsee(1)} has the main numbers."]
    last0 = pd.Timestamp(hz("rows.csv").query("y6 == 0").month.max())
    notation = (r"A market is indexed by \(i\), a month by \(t\) and a week by \(w\); \(\mathcal F_t\) is what was "
                r"public at the end of month \(t\). Prices are in EUR per MW and hour.")
    definitions = [
        f"<b>Definition 1</b> (market). A market is one product, such as FCR-N or aFRR up, in one area, or one of "
        f"Britain's six dynamic services. Sweden's mFRR totals are left out, as they are the sums of its four zones. "
        f"There are {N_m} markets.",
        r"<b>Definition 2</b> (price). \(p_{iw}\) is the mean price in week \(w\) and \(q_{iw}\) the mean MW bought. "
        r"The monthly price is the volume-weighted mean over the weeks that end in month \(t\),"
        r"\[ p_{it} = \max\Big(0.1,\ \frac{\sum_{w \in t} p_{iw} q_{iw}}{\sum_{w \in t} q_{iw}}\Big), \]"
        r"with equal weights where no volume is published.",
        r"<b>Definition 3</b> (reference level). Let \(t_0\) be the first month of data, or the month after the "
        r"market's last fall. For \(t \ge t_0 + 4\),"
        r"\[ R_{it} = \operatorname{median}\{p_{is} : \max(t_0, t - 12) \le s < t\}. \]",
        r"<b>Definition 4</b> (fall). Market \(i\) falls in month \(t\) if"
        r"\[ p_{it} \le \tfrac12 R_{it} \quad \text{and} \quad \tfrac16 \sum_{k=1}^{6} p_{i,t+k} \le 0.6\, R_{it}: \]"
        r"the price halves and stays down for six months. After a fall in month \(T\), \(t_0 = T + 1\), so the market "
        r"has a reference level again from \(T + 5\).",
        "<b>Definition 5</b> (wave). Falls in the same region and product family (FCR, aFRR, mFRR, Britain's dynamic "
        "services) belong to one wave if each starts at most three months after the one before it.",
        r"<b>Definition 6</b> (battery MW). \(B_{it}\) is the MW in the last battery count public by the end of month "
        r"\(t\). In Sweden and Finland a count is the batteries approved for the product: Swedish counts are public "
        r"from the day the Wayback Machine first saw them on Svenska kraftnät's page, Finnish ones from April 2025. In "
        r"Britain and Germany it is the whole fleet in the registers, taken as public three months after a battery "
        f"started; that is an assumption. A second version dates each count by the day it refers to ({tsee(6)}).",
        r"<b>Definition 7</b> (MW bought). \(Q_{it}\) is the mean of \(q_{iw}\) over the 13 weeks to the end of month "
        r"\(t\). For Britain it is summed over the six dynamic services, and for the Swedish mFRR zones it is Sweden's "
        r"total.",
        r"<b>Definition 8</b> (battery share). \( s_{it} = B_{it} / Q_{it}. \) At \(s_{it} = 1\) the batteries could "
        r"cover all that is bought.",
        r"<b>Definition 9</b> (what a battery gives up). A battery of 1 MW and 2 MWh that buys the two cheapest hours of "
        r"day \(d\) and sells the two dearest at a 90% round trip earns, per MW and hour,"
        r"\[ \begin{aligned} c_{zd} &= \tfrac{1}{24}\max(0, g_{zd}), \\ g_{zd} &= 0.9 \sum_{h \in \mathrm{top}_2(d)} "
        r"\pi_{zh} - \sum_{h \in \mathrm{bottom}_2(d)} \pi_{zh}, \end{aligned} \]"
        r"with \(\pi_{zh}\) the day-ahead price in zone \(z\). A battery that sells reserve capacity gives this up. "
        r"\(c_{it}\) is its mean over the 13 weeks to the end of month \(t\) in the zone of market \(i\).",
        r"<b>Definition 10</b> (headroom). \( H_{it} = \log\big(\max(0.1, \bar p_{it}) / c_{it}\big), \) with "
        r"\(\bar p_{it}\) the mean of \(p_{iw}\) over the same 13 weeks. \(H_{it} = 0\) means the reserve price pays "
        r"exactly what a battery gives up.",
        r"<b>Definition 11</b> (early-warning signs). From \(\ell_{iw} = \log \max(0.1, p_{iw})\), \(\sigma^2_{iw}\) is "
        r"the variance and \(\rho_{iw}\) the lag-1 autocorrelation over the 26 weeks to \(w\). Their trends "
        r"\(\tau^\sigma_{iw}\) and \(\tau^\rho_{iw}\) are Kendall's tau of their last 26 values against time.",
        r"<b>Definition 12</b> (at risk, outcome). Market \(i\) is at risk in month \(t\) if \(R_{it}\) is defined and "
        r"it does not fall in \(t\). With \(T_{ij}\) the month of its \(j\)-th fall, its outcome is"
        r"\[ Y_{it} = \max_j \mathbf 1\{t < T_{ij} \le t + 6\}. \]"
        r"\(Y_{it} = 1\) is known as soon as the fall is. \(Y_{it} = 0\) is known once each of the six months can "
        r"itself be checked, which takes six more months of prices, so the last month with \(Y_{it} = 0\) is "
        f"{last0:%B %Y}.",
        r"<b>Definition 13</b> (hazard). The chance of a fall in the next six months is"
        r"\[ h_{it} = \Pr(Y_{it} = 1 \mid \text{at risk}, \mathcal F_t) = \Lambda(\alpha + \beta^\top x_{it}), \]"
        r"with \(\Lambda(u) = 1/(1 + e^{-u})\), "
        r"\(x_{it}\) built from Definitions 2 to 11 at the end of month \(t\) and scaled by the mean and standard "
        r"deviation of the rows it is fitted on. \(\theta = (\alpha, \beta)\) maximises the log-likelihood with Firth's "
        r"penalty,"
        r"\[ \ell(\theta) + \tfrac12 \log \det I(\theta), \]"
        r"with \(I\) the Fisher information. The base rate \(M_0\) is \((\sum Y + \tfrac12)/(n + 1)\) over the "
        r"\(n\) rows it is fitted on.",
        r"<b>Definition 14</b> (scores). For chances \(\hat h\) and outcomes \(Y\) over \(n\) rows left out of the fit,"
        r"\[ \begin{aligned} \mathrm{LS} &= -\frac1n \sum \big[Y \log \hat h + (1 - Y) \log(1 - \hat h)\big], \\ "
        r"\mathrm{BS} &= \frac1n \sum (\hat h - Y)^2, \end{aligned} \]"
        r"and the skill over the base rate is \(1 - \mathrm{LS} / \mathrm{LS}_{M_0}\)."]
    markets = ["The Nordic grid operators buy reserve capacity in daily auctions for the next day. There has been a common Nordic "
               "aFRR market since December 2022, and DK1 has had its own daily aFRR market since October 2024. mFRR capacity has "
               "been bought in DK1 and DK2 since 2023 and in a common Nordic market since November 2024. FCR-N and FCR-D are "
               "bought in auctions the day before; Svenska kraftnät moved them from pay-as-bid to marginal pricing on 1 February "
               "2024. DK1 buys FCR in the continental cooperation.",
               f"The data are hourly capacity prices from Energi Data Service (Energinet) from 2022 to {long_day(t1)}: aFRR up and "
               f"down in {zones} bidding zones, mFRR up in DK1 and DK2, FCR-N, FCR-D up and FCR-D down (one Nordic price) and DK1 "
               f"FCR, {len(SERIES)} series in all. For the falls, Finland's FCR prices come from Fingrid's hourly FCR market "
               "(hours where nothing was bought are left out), with Fingrid's and Svenska kraftnät's offered and bought volumes. "
               "Battery capacity per product comes from Svenska kraftnät's counts of the batteries approved to deliver each "
               "reserve. For timing the falls: Svenska kraftnät's and Fingrid's mFRR capacity markets, NESO's dynamic response "
               "auctions with Britain's planning database, the Baltic grid operators' reports to ENTSO-E, regelleistung.net with Germany's "
               "market register, and day-ahead prices from ENTSO-E and Elexon.",
               f"One series, {series_name(*DROP)}, is left out of the pooled day-ahead tests. Its price averaged {x.real.mean():.2f} "
               f"EUR per MW and hour in the test and {pct((x.real == x.yesterday).mean())} of its hours equal the day before, so "
               "yesterday's error is close to 0 and every ratio to it explodes. In the part on the falls it stays: being near 0 "
               "is where it fell to."]
    setup = (f"A forecast for day D uses prices up to the day before and the demand of the day before. The models were built on "
             f"data up to {fit} and refit on 1 May, 1 July and 1 October, each time on the 365 days before. The test covers {nd} "
             f"days, from {t0.day} {t0:%B} to {long_day(t1)}. {tsee(2)} lists the models.")
    models = ("<table class='models' id='tab2'>" + "".join(f"<tr><td>{m}</td><td>{t}</td></tr>" for m, t in MODELS)
              + "<caption><span class='fn'>Table 2.</span> The day-ahead models. All but two-part also give quantiles from 5% "
              "to 95%; models that only give a mean get them from their own errors of the last 28 days.</caption></table>")
    scored = ["Each forecast is scored on CRPS, from its quantiles, and on the squared error of its mean, the number a battery "
              "plans on. The series are strongly correlated, so they are pooled: each series' daily loss is divided by "
              "yesterday's price's mean loss on that series and averaged over the series for each day. Two forecasts are "
              "compared with a one-sided Diebold-Mariano test on these daily values (Diebold and Mariano, 1995) with Newey-West "
              "errors and 7 lags (Newey and West, 1987), and with Holm's correction where several models face one benchmark "
              "(Holm, 1979).",
              f"The battery is 1 MW and 2 MWh with a 90% round trip, in {words(bt['areas'])}. The day before, it picks how much "
              "of each reserve to offer in every hour from the forecast, then trades day-ahead with what is left. It is paid as "
              "cleared, always accepted and never activated, so the euros are an upper bound, and what counts is how the "
              "forecasts rank."]
    conclusion = ["Batteries kill their own market in a simple way. As long as the batteries that can serve a reserve "
                  "market cannot cover what it buys, the price is set by the units behind them. Once they can, a battery sets "
                  "it, and the price drops toward what a battery gives up in the day-ahead market. The model says the drop is "
                  "a cliff at a battery share of one, and most of the falls with a battery count came near that point.",
                  "Whether a fall can be seen coming is harder, and the answer here is: not well yet. The battery share points "
                  "the right way and beats both a line in time and shuffled shares, but prices alone do better, and a model "
                  "that has not seen a region does worse than the base rate. The weak part is the counts: once a year in "
                  "Sweden, a few year ends in Finland, and whole fleets in Britain and Germany. Counts per product and market "
                  "each month would let the timing be tested properly.",
                  "For a battery owner the lesson is where to look more than when. The markets most likely to fall next are "
                  "those whose batteries already cover much of what they buy and whose price still pays well above what a "
                  "battery gives up; section 5.4 shows where they stand. Next to that, a better day-ahead forecast is worth "
                  "little. The live forecasts keep running, so their record will grow."]
    limits = [
                  f"The day-ahead test is one window of {nd} days in summer and autumn. The first run used each "
                  "day's published demand, which for mFRR, FCR-N and FCR-D is only out after the auctions; the numbers here are "
                  "from a rerun with the day before's demand, and Appendix C has both. The newer models were added "
                  "after the first results were in, on the same days. The battery is paid as cleared, always accepted and never "
                  f"activated. {steps} The {n_afrr} aFRR series trade in one Nordic market, so their falls are not independent, "
                  "and the battery counts are yearly in Sweden, year ends up to 2024 in Finland and only totals in Britain and "
                  f"Germany, which also count batteries that do not offer in the market. {revised}",
                  holds(mcs > .9,
                        "The inference is where I am least sure. The day-ahead series are pooled by scaling each series' loss by "
                        "yesterday's price's and averaging per day; a panel test may do better, and the scaling breaks when a "
                        "price goes to 0. The model confidence set (Hansen et al., 2011), with a 7-day block bootstrap, keeps "
                        f"{pct(mcs)} of the models across the product groups, which I think comes from the very heavy tails of "
                        "some losses. And with many models against one benchmark, Holm's correction may be weaker than a test of "
                        "superior predictive ability.")]
    appendix = (proofs + "<h2>Appendix B: limits</h2>" + paras(*limits)
                + "<h2>Appendix C: every day-ahead question</h2>"
                + paras("The first run used each day's "
                        "published demand; the run without it is the one that counts.")
                + f"<details><summary>Every question with its p-value</summary>{questions_table()}</details>")
    body = (f"<h1>{TITLE}</h1><div class='byline'>{AUTHOR}, {built:%B %Y}, <span class='wip'>WIP</span></div>"
            f"<div class='abstract'><div class='label'>Abstract</div><p>{abstract}</p>{keywords}</div>"
            "<h2>1. Introduction</h2>" + paras(*intro) + main_table
            + "<h2>2. Setting and data</h2>"
            + "<h3>2.1 Markets</h3>" + paras(markets[0])
            + "<h3>2.2 Data</h3>" + paras(*markets[1:])
            + "<h3>2.3 Notation and definitions</h3>" + paras(notation, *definitions)
            + "<h2>3. Why the price falls: a small model</h2>"
            + "<h3>3.1 Setting</h3>" + paras(setting) + clear + paras(inverse)
            + "<h3>3.2 Results</h3>" + paras(prop1, prop1c, prop2, remark)
            + "<h2>4. The falls</h2>"
            + "<h3>4.1 Finding them</h3>" + paras(serieslist + " " + method)
            + "<h3>4.2 How far and how fast</h3>" + paras(fast) + figure(6, f6) + table_falls(3) + paras(flood)
            + "<h3>4.3 A drop that lasts looks like one that passes</h3>" + paras(blind, alike) + figure(7, f7)
            + "<h3>4.4 Batteries in Sweden</h3>" + paras(fell, cover, cause) + figure(8, f8)
            + "<h3>4.5 Sweden and Finland</h3>" + paras(same) + table_nordic(4)
            + "<h3>4.6 What times the falls</h3>" + paras(timing, tipped) + figure(9, f9)
            + paras(sw_mfrr, britain) + table_tipping(5, f9, TF)
            + paras(give) + figure(10, f10) + paras(germany) + figure(11, f11) + paras(still)
            + "<h3>4.7 Against the model</h3>" + paras(m_data) + figure(12, f12m) + paras(m_after)
            + "<h2>5. Can a fall be predicted?</h2>"
            + "<h3>5.1 Falls month by month</h3>" + paras(monthly, flags)
            + "<h3>5.2 The chance of a fall</h3>" + paras(model, scoring)
            + "<h3>5.3 What it found</h3>" + paras(points) + figure(13, f12) + paras(signs, thin) + table_hazard(6)
            + paras(warn)
            + "<h3>5.4 Where the markets stand now</h3>" + paras(now) + figure(14, f13)
            + "<h2>6. Day-ahead forecasts and batteries</h2>"
            + "<h3>6.1 Models</h3>" + paras(setup) + models
            + "<h3>6.2 How the forecasts are scored</h3>" + paras(*scored)
            + "<h3>6.3 Against yesterday's price</h3>" + paras(yest) + figure(1, f1)
            + "<h3>6.4 Regime switching and outside inputs</h3>" + paras(regime) + figure(2, f2)
            + "<h3>6.5 The average</h3>" + paras(average, ranges, flat) + figure(3, f3)
            + "<h3>6.6 Newer models</h3>" + paras(boost, chronos, every) + figure(4, f4)
            + "<h3>6.7 What it is worth to a battery</h3>" + paras(money, worth) + figure(5, f5)
            + "<h3>6.8 What a battery could earn as the fleet grows</h3>" + paras(money_fleet) + figure(15, f15)
            + "<h3>6.9 Forecast error and the battery share</h3>" + paras(err_share) + table7
            + "<h3>6.10 The live forecasts so far</h3>" + paras(live_rec) + figure(16, f16)
            + "<h2>7. Conclusion</h2>" + paras(*conclusion)
            + appendix)
    return renumber(cite(body)) + references()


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
  .byline {{ font: 14px {FONT}; color: {GREY}; }}
  .wip {{ color: #7a4a00; }}
  .abstract {{ margin: 28px 0 0; padding: 16px 0 4px; border-top: 1px solid {LINE}; border-bottom: 1px solid {LINE}; }}
  .label {{ font: 600 14px {FONT}; color: {INK}; margin-bottom: 6px; }}
  .kw {{ font-size: 15px; }}
  .katex-display {{ overflow-x: auto; overflow-y: hidden; padding: 2px 0; }}
  figure {{ margin: 22px 0 32px; scroll-margin-top: 12px; }}
  figcaption, caption {{ font: 13.5px/1.5 {FONT}; color: {GREY}; text-align: left; }}
  figcaption {{ margin-top: 4px; }}
  caption {{ caption-side: bottom; padding-top: 8px; }}
  .fn {{ color: {INK}; font-weight: 600; }}
  table {{ border-collapse: collapse; width: 100%; font: 14px/1.45 {FONT}; }}
  .models {{ margin: 18px 0 28px; scroll-margin-top: 12px; }}
  .tab {{ margin: 18px 0 28px; scroll-margin-top: 12px; }}
  .tcap {{ font: 13.5px/1.5 {FONT}; color: {GREY}; padding-top: 8px; }}
  .scroll.wrap th, .scroll.wrap td {{ white-space: normal; vertical-align: top; }}
  .main td:first-child {{ font-weight: 600; white-space: nowrap; }}
  .scroll th.c {{ text-align: center; }}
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
  .pick {{ display: flex; flex-wrap: wrap; gap: 4px 16px; margin: 10px 0 0; }}
  .pick button {{ font: 14px {FONT}; color: {GREY}; background: none; border: 0; padding: 2px 0; cursor: pointer; }}
  .pick button:hover {{ color: {INK}; }}
  .pick button.active {{ color: {INK}; text-decoration: underline; text-underline-offset: 4px; }}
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
<script src="{PLOTLY_JS}"></script>
<link rel="stylesheet" href="{KATEX}/katex.min.css">
<script defer src="{KATEX}/katex.min.js"></script>
<script defer src="{KATEX}/contrib/auto-render.min.js" onload="renderMathInElement(document.body, {{delimiters: [{{left: '\\\\[', right: '\\\\]', display: true}}, {{left: '\\\\(', right: '\\\\)', display: false}}]}})"></script>
<style>{CSS}</style>
</head>
<body>
<header><a href="https://jacobazu.github.io/">jacobazu.github.io</a><a href="{GITHUB}" aria-label="GitHub">{ICON}</a></header>
<article>{body}</article>
<footer>Updated {pd.Timestamp(built).tz_convert('Europe/Copenhagen'):%d %b %Y %H:%M} (Danish time). Data: Energi Data Service (Energinet), Svenska kraftnät, Fingrid (CC BY 4.0), NESO, DESNZ, the Baltic TSOs, regelleistung.net, Bundesnetzagentur, ENTSO-E, Elexon.</footer>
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
