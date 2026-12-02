"""The pages: _site/index.html (live), backtest.html and batteries.html, from forecasts/live and results/.
    python src/page.py       real prices of the last days from data/panel.csv.gz, if it is there
"""
import json
import sys
from datetime import datetime, timedelta, timezone
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).parent))
import gate  # noqa: E402
from explore import SERIES, WINDOWS  # noqa: E402
from models import series  # noqa: E402
from round2_eval import CANDIDATES, CHECKS, R1  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, LIVE, BACK, SITE = ROOT / "results", ROOT / "forecasts" / "live", ROOT / "forecasts" / "backfill", ROOT / "_site"
FIRST, LAST, JUDGE = pd.Timestamp("2026-12-03"), pd.Timestamp(gate.END), pd.Timestamp("2027-06-01")   # RULES.md, 1 Dec 2026
SHOWN = 10   # live days in the picker

AMBER, BLUE, VIOLET, RED, GREEN = "#c0800c", "#1c5cab", "#9085e9", "#b32640", "#15803d"
INK, GREY, LINE, GRID, BEIGE = "#1c1917", "#78716c", "#ebe7e3", "#f0ece8", "#a8a29e"
FONT = "Instrument Sans, Segoe UI, Helvetica Neue, Arial, sans-serif"
PLOTLY_JS = "https://cdn.jsdelivr.net/npm/plotly.js-dist-min@4.1.1/plotly.min.js"
GITHUB = "https://github.com/jacobazu/nordic-reserve-regimes"
ICON = ('<svg width="18" height="18" viewBox="0 0 16 16" fill="currentColor"><path d="M8 0C3.58 0 0 3.58 0 8c0 '
        '3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94'
        '-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78'
        '-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27'
        's1.36.09 2 .27c1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 '
        '3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.01 8.01 0 0 0 16 8c0-4.42-3.58-8-8-8"/></svg>')

KIND = {"yesterday": "naive", "last week": "naive", "7-day mean": "naive", "LEAR": "LEAR", "LEAR-X": "LEAR",
        "two-part": "other", "regime": "regime", "regime tvtp": "regime", "regime 3": "regime", "LEAR + regime": "regime",
        "combination": "combination"}
COLOR = {"naive": BEIGE, "LEAR": BLUE, "regime": VIOLET, "combination": AMBER, "learned": RED, "other": BEIGE}
KIND_NAME = {"naive": "naive", "LEAR": "LEAR", "regime": "regime switching", "combination": "combination",
             "learned": "learned and pretrained"}
MODEL_NAME = {"yesterday": "yesterday's price", "last week": "last week's price", "regime": "regime, 2 states",
              "regime tvtp": "regime, moving chances", "regime 3": "regime, 3 states",
              "combination": "combination (LEAR, regime 3, 7-day mean)", "Chronos-2": "Chronos-2 with inputs"}
QUESTION = {"Q1": "LEAR beats yesterday's price", "Q2": "a regime model beats LEAR",
            "Q3": "3 states beat LEAR on mFRR", "Q4": "outside inputs help LEAR",
            "Q5": "the combination beats LEAR", "Q6": "LEAR earns a battery more than yesterday's price",
            "R2-Q1": "a newer model beats LEAR", "R2-Q2": "the average of every model beats the combination"}


def kind(m):
    return KIND.get(m, "learned")


def mname(m):
    return MODEL_NAME.get(m, m)


# parts of a page

def style(fig, height, legend=True, legend_y=-0.14, **kw):
    fig.update_layout(
        height=height, margin=dict(l=10, r=16, t=34, b=10), font=dict(family=FONT, color=GREY, size=12.5),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", showlegend=legend,
        legend=dict(orientation="h", x=0, y=legend_y, font=dict(color=INK)),
        hoverlabel=dict(bgcolor="#ffffff", bordercolor=LINE, font=dict(color=INK, family=FONT)), **kw)
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=LINE, color=GREY, automargin=True)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=LINE, color=GREY, automargin=True)
    fig.update_annotations(font=dict(color=INK, size=13))
    return fig.to_html(full_html=False, include_plotlyjs=False, config=dict(displayModeBar=False, responsive=True))


def card(title, body, note="", extra=""):
    return (f"<div class='card'><div class='card-title'>{title}</div>{body}"
            f"{note and f'<p class=note>{note}</p>'}{extra}</div>")


def table(df, num=()):
    head = "".join(f"<th{' class=n' if c in num else ''}>{escape(str(c))}</th>" for c in df.columns)
    body = "".join("<tr>" + "".join(f"<td{' class=n' if c in num else ''}>{v if str(v).startswith('<') else escape(str(v))}</td>"
                                    for c, v in r.items()) + "</tr>" for _, r in df.iterrows())
    return f"<div class='scroll'><table><tr>{head}</tr>{body}</table></div>"


def folded(df, num=(), label="Numbers"):
    return f"<details><summary>{label}</summary>{table(df, num)}</details>"


def light(state):
    """yes, no or not judged yet: colour, sign and word"""
    s = {"yes": ("yes", "&#10003;"), "no": ("no", "&#10005;"), "wait": ("wait", "&#8226;")}[state]
    return f"<span class='light {s[0]}'>{s[1]}</span><span class='lw'>{ {'yes': 'yes', 'no': 'no', 'wait': 'locked'}[state]}</span>"


def pv(p):
    return "" if pd.isna(p) else "<0.001" if p < 0.0005 else f"{p:.3f}"


def day(d):
    return f"{d.day} {d:%b %Y}"


def read(path, **kw):
    f = RES / path
    return pd.read_csv(f, **kw) if f.exists() else None


# live page

def saved_days():
    f = LIVE / "saved.csv"
    cols = ["day", "saved", "before fcr", "models", "rows"]
    s = pd.read_csv(f, parse_dates=["day", "saved"]) if f.exists() else pd.DataFrame(columns=cols)
    return s.assign(day=pd.to_datetime(s.day), saved=pd.to_datetime(s.saved)).set_index("day")


def made_days():
    """days made afterwards, kept apart in forecasts/backfill"""
    f = BACK / "made.csv"
    return pd.DatetimeIndex(pd.read_csv(f).day if f.exists() else [])


def first_day(s):
    """the test starts on the first day saved in time, 3 Dec 2026 at the earliest"""
    return max(FIRST, s.index.min()) if len(s) else FIRST


def strip(s, m):
    """every day of the live test as a square, the days made afterwards as stars"""
    closed = pd.Timestamp(gate.closed(gate.now_dk()))   # last day whose time is over
    first = first_day(s)
    months, n = {}, {"full": 0, "part": 0, "miss": 0, "star": 0, "wait": 0}
    for d in pd.date_range(min([first, *m]), LAST):
        if d in s.index:
            k = "full" if bool(s.loc[d, "before fcr"]) else "part"
            tip = f"{day(d)}: saved {s.loc[d, 'saved']:%d %b %H:%M}, {int(s.loc[d, 'models'])} models"
        elif d in m:
            k, tip = "star", f"{day(d)} &#9733;"
        elif d < first:
            continue
        elif d <= closed:
            k, tip = "miss", f"{day(d)}: not saved"
        else:
            k, tip = "wait", f"{day(d)}: to come"
        n[k] += 1
        mark = {"miss": "&#10005;", "star": "&#9733;"}.get(k, "")
        months.setdefault(f"{d:%b}", []).append((d.day, f"<i class='{k}' title='{tip}' aria-label='{tip}'>{mark}</i>"))
    rows = "".join(f"<div class='mrow'><span>{m}</span>{''.join('<u></u>' * (v[0][0] - 1) + ''.join(x for _, x in v) for v in [c])}</div>"
                   for m, c in months.items())
    key = ("<p class='key'><span><i class='full'></i>saved before 00:30, all series</span>"
           "<span><i class='part'></i>before 07:15, FCR-N and FCR-D don't count</span>"
           + ("<span><i class='miss'>&#10005;</i>missed</span>" if n["miss"] else "") + "<span><i class='wait'></i>to come</span></p>")
    return f"<div class='strip'>{rows}</div>{key}", n


def live_data(s, m):
    """the combination's forecast, yesterday's price and the real one, for the last days"""
    days = sorted({*s.index, *m})[-SHOWN:]
    if not days:
        return None
    X = pd.concat([pd.read_csv((LIVE if d in s.index else BACK) / f"{d:%Y-%m-%d}.csv.gz", parse_dates=["date"]) for d in days])
    X = X[X.model.isin(["combination", "yesterday"])]
    f = ROOT / "data" / "panel.csv.gz"
    panel = pd.read_csv(f, parse_dates=["time", "date"]) if f.exists() else None
    out = {"days": [f"{d:%Y-%m-%d}" for d in days], "label": [f"{d:%a} {d.day} {d:%b}" + ("" if d in s.index else " \u2605") for d in days], "x": {}}

    def arr(v):
        return [None if not np.isfinite(x) else float(f"{x:.4g}") for x in v]

    for product, area in SERIES:
        n = f"{product.replace(' ', '_')}_{area}"
        P = None
        if panel is not None and ((panel["product"] == product) & (panel.area == area)).any():
            P = series(panel, product, area)[0]
        g = X[X.series == n]
        for d in days:
            c = g[(g.date == d) & (g.model == "combination")].sort_values("hour")
            y = g[(g.date == d) & (g.model == "yesterday")].sort_values("hour")
            if len(c) != 24:
                continue
            r = P.loc[d].to_numpy(float) if P is not None and d in P.index else np.full(24, np.nan)
            out["x"].setdefault(f"{product}|{area}", {})[f"{d:%Y-%m-%d}"] = {
                "m": arr(c["mean"]), "a": arr(c["q0.05"]), "b": arr(c["q0.25"]), "c": arr(c["q0.75"]), "e": arr(c["q0.95"]),
                "y": arr(y["mean"]) if len(y) == 24 else [None] * 24, "r": arr(r)}
    return out


LIVE_JS = """
<script>
const D = __DATA__;
const products = [...new Set(Object.keys(D.x).map(k => k.split("|")[0]))];
let pick = { p: products[0], a: null, d: D.days[D.days.length - 1] };
const areas = p => Object.keys(D.x).filter(k => k.split("|")[0] === p).map(k => k.split("|")[1]);
const row = (id, items, on, fn) => {
  const el = document.getElementById(id); el.replaceChildren();
  items.forEach(([v, t]) => { const b = document.createElement("button"); b.textContent = t; b.className = v === on ? "active" : "";
    b.setAttribute("aria-pressed", v === on); b.onclick = () => { fn(v); draw(); }; el.append(b); });
};
const H = [...Array(24).keys()];
function draw() {
  const as = areas(pick.p);
  if (!as.includes(pick.a)) pick.a = as.includes("DK1") ? "DK1" : as[0];
  row("pickp", products.map(p => [p, p]), pick.p, v => pick.p = v);
  row("picka", as.map(a => [a, pick.p.startsWith("FCR-") ? "Nordic" : a]), pick.a, v => pick.a = v);
  row("pickd", D.days.map((d, i) => [d, D.label[i]]), pick.d, v => pick.d = v);
  const z = (D.x[pick.p + "|" + pick.a] || {})[pick.d];
  if (!z) { Plotly.purge("fan"); return; }
  const line = (y, name, color, extra) => ({ x: H, y, name, mode: "lines", line: Object.assign({ color, width: 2 }, extra), hovertemplate: "%{y:.1f}" });
  const band = (lo, hi, name, color) => [
    { x: H, y: lo, mode: "lines", line: { width: 0 }, hoverinfo: "skip", showlegend: false },
    { x: H, y: hi, mode: "lines", line: { width: 0 }, fill: "tonexty", fillcolor: color, name, hoverinfo: "skip" }];
  const t = [...band(z.a, z.e, "90% range", "rgba(192,128,12,0.14)"), ...band(z.b, z.c, "50% range", "rgba(192,128,12,0.26)"),
    line(z.m, "forecast", "#c0800c"), line(z.y, "the day before", "#a8a29e", { dash: "dot" })];
  if (z.r.some(v => v !== null)) t.push(line(z.r, "real price", "#1c1917"));
  Plotly.react("fan", t, { height: 380, margin: { l: 10, r: 16, t: 10, b: 10 }, hovermode: "x unified", paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)", font: { family: "__FONT__", color: "#78716c", size: 12.5 }, legend: { orientation: "h", x: 0, y: -0.24, font: { color: "#1c1917" } },
    xaxis: { gridcolor: "#f0ece8", zeroline: false, automargin: true, title: { text: "hour" }, dtick: 3 },
    yaxis: { gridcolor: "#f0ece8", zeroline: false, automargin: true, title: { text: "EUR per MW and hour" }, rangemode: "tozero" } },
    { displayModeBar: false, responsive: true });
}
draw();
</script>
"""


def questions_live():
    """the questions with grey lights until the test is judged, then the answers"""
    q1, q2 = read("live/questions_round1_drop.csv"), read("live/questions_drop.csv")
    rows = []
    for q, text in QUESTION.items():
        x = q2[q2.question == q] if q.startswith("R2") and q2 is not None else q1[q1.question == q] if q1 is not None else None
        if x is None or x.empty:
            rows.append({"": light("wait"), "Question": text})
            continue
        p = x["p holm"].fillna(x["p (a better)"]) if "p holm" in x else x["p (a better)"]
        main = (p < .05) & (x.loss != "mse") if q in ("Q2", "Q3", "R2-Q1") else p < .05
        good = bool(main.any()) if q in ("Q2", "R2-Q1") else bool(main.all())
        rows.append({"": light("yes" if good else "no"), "Question": text})
    return pd.DataFrame(rows)


def live_page():
    s, m = saved_days(), made_days()
    grid, n = strip(s, m)
    due = n["full"] + n["part"] + n["miss"] + sum(first_day(s) <= d <= LAST and d not in s.index for d in m)
    left = (JUDGE - pd.Timestamp(gate.now_dk()).normalize()).days
    kpi = lambda v, t, sub="": f"<div><span>{t}</span><b>{v}</b><em>{sub}</em></div>"
    top = ("<div class='card big'>"
           + kpi(f"{n['full'] + n['part']} of {due}", "days saved in time")
           + kpi(len(SERIES), "price series", "aFRR, mFRR, FCR")
           + kpi(len(R1 + CANDIDATES) + 2, "models", "naive to pretrained")
           + kpi(day(JUDGE), "judged once", f"{left} days left" if left > 0 else "done") + "</div>")
    d = live_data(s, m)
    if d:
        fan = ("<div class='pick' id='pickp'></div><div class='pick' id='picka'></div><div class='pick' id='pickd'></div><div id='fan'></div>"
               + LIVE_JS.replace("__DATA__", json.dumps(d, separators=(",", ":")).replace("</", "<\\/")).replace("__FONT__", FONT))
        mid = card("The next day's capacity price", fan,
                   "The combination. The other models are saved with it and not shown before the test is judged.")
    else:
        mid = card("The next day's capacity price", "<p class='empty'>The first forecast is saved in the evening.</p>")
    q = questions_live()
    return (top + card("Every day of the live test", grid) + mid
            + card("Questions, written before the first forecast", table(q), f"Answers on {day(JUDGE)}."))


# backtest page

def answers(x):
    """yes or no per question, from the rules: p < 0.05 (holm where the rules say so)"""
    q = x.question.str.split(" ").str[0]
    return q, holm_p(x)


def holm_p(x):
    return next(x[c] for c in ("p holm (within question and loss)", "p holm", "p (a better)") if c in x)


def questions_table():
    # without look-ahead: the run on github when it is there (today's data), else the laptop's
    nla = read("all_nla/questions_round1_drop.csv")
    nla = read("test_nla/questions_drop.csv") if nla is None else nla
    lock, lock30 = read("test/questions_drop.csv"), read("test/questions.csv")
    q, p = answers(nla)

    def cell(x, r):
        x = x[(x.question.str.split(" ").str[0] == r.question.split(" ")[0]) & (x.a == r.a) & (x.loss == r.loss)]
        return f"{x['a / b'].iloc[0]:.2f}  (p {pv(holm_p(x).iloc[0])})"

    rows = []
    for i, r in nla.iterrows():
        if "reported" in r.question:
            continue
        text = QUESTION[q[i]] + (f" ({mname(r.a)})" if q[i] == "Q2" else "")
        rows.append({"": light("yes" if p[i] < .05 else "no"), "Question": text,
                     "Score": {"mse": "squared error", "crps": "CRPS", "battery eur": "EUR"}[r.loss],
                     "without look-ahead": cell(nla, r), "locked run": cell(lock, r), "locked run, 30 series": cell(lock30, r)})
    df = pd.DataFrame(rows)
    return table(df, list(df.columns[3:]))


def folder():
    """the run with every model if it is there, else round 2 without look-ahead"""
    return "all_nla" if (RES / "all_nla" / "scores_drop.csv").exists() else "round2_nla"


def pooled(loss):
    """mean over the series of the model's loss over yesterday's"""
    s = read(f"{folder()}/scores_drop.csv")
    w = s.pivot_table(index=["product", "area"], columns="model", values=loss)
    w = w.drop(columns=[c for c in w if c.startswith("all models")])
    return w.div(w["yesterday"], axis=0)


def keys(fig, kinds):
    """legend entries of their own, so each shows a plain dot"""
    for k in kinds:
        fig.add_trace(go.Scatter(x=[None], y=["LEAR"], mode="markers", name=KIND_NAME[k], legendgroup=k,
                                 marker=dict(color=COLOR[k], size=11)))
    fig.update_yaxes(type="category")


def score_dots():
    a, b = pooled("crps").mean(), pooled("mse").mean()
    order = a.sort_values(ascending=False).index
    cut = 1.5
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.06,
                        subplot_titles=["CRPS, the whole range", "squared error, the mean"])
    keys(fig, [k for k in KIND_NAME if any(kind(m) == k for m in order)])
    for j, v in enumerate((a, b), 1):
        for k in KIND_NAME:
            ms = [m for m in order if kind(m) == k and m in v.index]
            if not ms:
                continue
            x = [min(v[m], cut) for m in ms]
            fig.add_trace(go.Scatter(
                x=x, y=[mname(m) for m in ms], mode="markers", name=KIND_NAME[k], legendgroup=k, showlegend=False,
                marker=dict(color=COLOR[k], size=11, line=dict(color="#ffffff", width=2),
                            symbol=["triangle-right" if v[m] > cut else "circle" for m in ms]),
                customdata=[f"{v[m]:,.2f}" for m in ms], hovertemplate="%{y}: %{customdata} x yesterday<extra></extra>"), 1, j)
        for m in order:   # off the scale: the number next to the arrow
            if m in v.index and v[m] > cut:
                big = v[m]
                fig.add_annotation(x=cut, y=mname(m), text=f"{big:,.0f}" if big >= 10 else f"{big:.1f}", showarrow=False, xanchor="right", xshift=-10,
                                   font=dict(color=GREY, size=11), row=1, col=j)
        fig.add_vline(x=1, line=dict(color=BEIGE, width=1), row=1, col=j)
    fig.update_yaxes(categoryorder="array", categoryarray=[mname(m) for m in order])
    fig.update_xaxes(range=[0.55, cut + 0.03], tickvals=[0.6, 0.8, 1, 1.2, 1.4], title="times yesterday's price")
    tab = pd.DataFrame({"Model": [mname(m) for m in order[::-1]], "CRPS": [f"{a[m]:,.3f}" for m in order[::-1]],
                        "Squared error": [f"{b[m]:,.3f}" if m in b.index else "" for m in order[::-1]],
                        "Series with lower CRPS": [f"{int((pooled('crps')[m] < 1).sum())} of {len(pooled('crps'))}" for m in order[::-1]]})
    worst = [f"{mname(m)}: {' '.join(pooled('mse')[m].idxmax())}" for m in order if b.get(m, 0) > 1000]
    return style(fig, 560), folded(tab, tab.columns[1:]), worst


def series_heat():
    r = pooled("crps")
    cols = [m for m in r.mean().sort_values().index if m not in ("yesterday",) and r[m].mean() < 1.5]
    order = [s for s in SERIES if s in r.index]
    z = r.loc[order, cols]
    fig = go.Figure(go.Heatmap(
        z=z.to_numpy()[::-1], x=[mname(m).split(" (")[0] for m in cols], y=[f"{p} {a}" if not p.startswith("FCR-") else p for p, a in order][::-1],
        zmin=0.5, zmid=1, zmax=1.5, xgap=2, ygap=2, colorscale=[[0, BLUE], [0.5, GRID], [1, RED]],
        colorbar=dict(title=dict(text="CRPS, times<br>yesterday's"), thickness=12, outlinewidth=0, tickvals=[0.5, 0.75, 1, 1.25, 1.5]),
        hovertemplate="%{y}, %{x}: %{z:.2f}<extra></extra>"))
    fig.update_xaxes(side="top", tickangle=-35)
    tab = z.round(2).reset_index().rename(columns={"product": "Product", "area": "Area"})
    tab.columns = [mname(c).split(" (")[0] for c in tab.columns]
    return style(fig, 760, legend=False), folded(tab, tab.columns[2:])


def coverage():
    b = read("test_nla/bands_drop.csv").dropna(subset=["in 90% band"])
    groups = ["aFRR", "mFRR", "FCR-N/D", "FCR DK1"]
    order = b.groupby("model")["in 90% band"].mean().sort_values().index
    fig = make_subplots(rows=1, cols=4, shared_yaxes=True, horizontal_spacing=0.03, subplot_titles=groups)
    keys(fig, [k for k in KIND_NAME if any(kind(m) == k for m in order if m != 'day-ahead only')])
    for j, g in enumerate(groups, 1):
        for k in KIND_NAME:
            x = b[(b.group == g) & (b.model.map(kind) == k)].set_index("model").reindex([m for m in order if kind(m) == k])
            if x.empty:
                continue
            fig.add_trace(go.Scatter(x=x["in 90% band"] * 100, y=[mname(m).split(" (")[0] for m in x.index], mode="markers", name=KIND_NAME[k],
                                     legendgroup=k, showlegend=False, marker=dict(color=COLOR[k], size=11, line=dict(color="#ffffff", width=2)),
                                     hovertemplate="%{y}: %{x:.0f}%<extra></extra>"), 1, j)
        fig.add_vline(x=90, line=dict(color=INK, width=1), row=1, col=j)
    fig.update_yaxes(categoryorder="array", categoryarray=[mname(m).split(" (")[0] for m in order])
    fig.update_xaxes(range=[78, 98], tickvals=[80, 85, 90, 95], ticktext=["80%", "85%", "90%", "95%"])
    t = b.pivot(index="model", columns="group", values="in 90% band").reindex(order[::-1])[groups]
    t = (t * 100).round(0).astype(int).astype(str) + "%"
    return style(fig, 400), folded(t.reset_index().rename(columns={"model": "Model"}), groups)


def battery():
    b = read("test_nla/battery.csv")
    areas = ["DK1", "DK2", "SE3", "SE4", "NO2"]
    keep = [m for m in b.model.unique() if m not in ("perfect foresight", "day-ahead only", "two-part", "last week", "regime", "regime tvtp")]
    order = ["day-ahead only"] + list(b[b.model.isin(keep)].groupby("model")["share of perfect foresight"].mean().sort_values().index)
    fig = make_subplots(rows=1, cols=5, shared_yaxes=True, horizontal_spacing=0.02, subplot_titles=areas)
    keys(fig, [k for k in KIND_NAME if any(kind(m) == k for m in order if m != 'day-ahead only')])
    for j, a in enumerate(areas, 1):
        x = b[b.area == a].set_index("model")
        for k in KIND_NAME:
            ms = [m for m in order if kind(m) == k or (k == "naive" and m == "day-ahead only")]
            ms = [m for m in ms if not (k == "learned" and m == "day-ahead only")]
            if not ms:
                continue
            v = x.loc[ms, "share of perfect foresight"] * 100
            fig.add_trace(go.Scatter(x=v, y=[mname(m).split(" (")[0] for m in ms], mode="markers", name=KIND_NAME[k], legendgroup=k,
                                     showlegend=False, marker=dict(color=COLOR[k], size=11, line=dict(color="#ffffff", width=2)),
                                     customdata=x.loc[ms, "eur per MW-year"], hovertemplate="%{y}: %{x:.1f}%, %{customdata:,.0f} EUR per MW and year<extra></extra>"), 1, j)
    fig.update_yaxes(categoryorder="array", categoryarray=[mname(m).split(" (")[0] for m in order])
    fig.update_xaxes(range=[20, 103], tickvals=[25, 50, 75, 100], ticktext=["25%", "50%", "75%", "100%"])
    t = b[b.model.isin(order)].pivot(index="model", columns="area", values="share of perfect foresight").reindex(order[::-1])[areas]
    t = (t * 100).round(1).astype(str) + "%"
    return style(fig, 340), folded(t.reset_index().rename(columns={"model": "Model"}), areas)


def tabpfn_note():
    x = read(f"{folder()}/tabpfn_drop.csv")
    if x is None or x.empty:
        return ""
    c = x[x.loss == "crps"].iloc[0]
    return f" TabPFN, only every 7th day: {c['a / b']:.2f} of LEAR's CRPS on its {int(c.days)} days."


def backtest_page():
    t0, t1 = map(pd.Timestamp, WINDOWS["test_nla"])
    nd = int(read("test_nla/questions_drop.csv").days.iloc[0])
    sd, st, worst = score_dots()
    hm, ht = series_heat()
    cv, ct = coverage()
    bt, bt2 = battery()
    nser = len(pooled("crps"))
    return (card(f"Questions, {day(t0)} to {day(t1)}, {nd} days", questions_table(),
                 f"Rules fixed before the run. Below 1: the first one is better (for EUR, above 1). One series is left out, aFRR down DK1, where the price is near 0 and "
                 f"its ratios explode; the last column has it in. The locked run knew the demand of the day it forecast, found afterwards: the run without it counts.")
            + card(f"Every model against yesterday's price, {nser} series", sd,
                   "Left of 1 beats yesterday's price. Triangles are off the scale. Round 1 was a locked test, round 2 (the learned and pretrained models) ran on the "
                   "same, then known, days: the live test is its blind check."
                   + (f" Blown up by a few values on one series: {'; '.join(worst)}." if worst else "") + tabpfn_note(), st)
            + card("Series by series", hm, "Blue beats yesterday's price, red loses to it.", ht)
            + card("Real prices inside the 90% range", cv, "", ct)
            + card("A battery planned on each forecast, share of perfect foresight", bt,
                   "1 MW, 2 MWh, reserves picked from the forecast, then day-ahead trading. Paid as cleared, always accepted, no activation: an upper bound.", bt2))


# batteries page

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
    return style(fig, 540)


def cover():
    m = read("cannibal/monthly.csv", parse_dates=["month"])
    fig = make_subplots(rows=1, cols=3, shared_yaxes=True, horizontal_spacing=0.03, subplot_titles=FCR3)
    for j, p in enumerate(FCR3, 1):
        x = m[m["product"] == p]
        for early, sym in ((True, "circle-open"), (False, "circle")):
            g = x[(x.month < "2024-02-01") == early]
            fig.add_trace(go.Scatter(x=g["battery / bought"] * 100, y=g.price, mode="markers", name="pay-as-bid" if early else "marginal price", legendgroup=str(early),
                                     showlegend=j == 1, marker=dict(color=BEIGE if early else BLUE, size=9, symbol=sym, line=dict(width=1.5 if early else 1, color=GREY if early else "#ffffff")),
                                     customdata=g.month.dt.strftime("%b %Y"), hovertemplate="%{customdata}: %{y:.1f} EUR at %{x:.0f}%<extra></extra>"), 1, j)
    fig.update_xaxes(type="log", tickvals=[1, 3, 10, 30, 100, 300], ticktext=["1%", "3%", "10%", "30%", "100%", "300%"])
    fig.update_xaxes(title="batteries approved / MW bought (log)", row=1, col=2)
    fig.update_yaxes(type="log", tickvals=[3, 10, 30, 100])
    fig.update_yaxes(title="EUR per MW and hour (log)", row=1, col=1)
    return style(fig, 400, legend_y=-0.24)


def ahead():
    f = read("cannibal/forecasts.csv")
    ms = {"no change": BEIGE, "drift": GREY, "battery, battery MW guessed": AMBER, "battery, given battery MW": RED}
    names = {"no change": "no change", "drift": "trend", "battery, battery MW guessed": "batteries, MW guessed", "battery, given battery MW": "batteries, real MW"}
    s = pd.DataFrame([{"h": h, "model": m, "rmse": np.sqrt(((g[m] - g.real) ** 2).mean())} for h, g in f.groupby("h") for m in ms])
    fig = go.Figure()
    for m, c in ms.items():
        x = s[s.model == m]
        fig.add_trace(go.Bar(x=[f"{h} month{'s' if h > 1 else ''}" for h in x.h], y=x.rmse, name=names[m], marker=dict(color=c, cornerradius=4),
                             hovertemplate=names[m] + ": %{y:.2f}<extra></extra>"))
    fig.update_layout(barmode="group", bargap=0.35, bargroupgap=0.08)
    fig.update_yaxes(title="RMSE, log price")
    t = s.pivot(index="model", columns="h", values="rmse").reindex(list(ms)).round(2)
    t.columns = [f"{h} months ahead" for h in t.columns]
    t = t.reset_index().rename(columns={"model": "Model"})
    t["Model"] = t["Model"].map(names)
    first, last = pd.to_datetime(f.target).min(), pd.to_datetime(f.target).max()
    return style(fig, 340), folded(t, t.columns[1:]), f"{first:%b %Y} to {last:%b %Y}"


def placebo():
    s = read("placebo/scores.csv")
    c = read("placebo/corr.csv")
    order = ["no battery", "battery MW", "line, flat from 2026", "straight line", "mean of the last year", "mean of the last 28 days"]
    names = {"no battery": "without batteries", "battery MW": "battery MW", "line, flat from 2026": "a line, flat from 2026",
             "straight line": "a straight line", "mean of the last year": "last year's mean, flat", "mean of the last 28 days": "last 28 days' mean, flat"}
    fig = make_subplots(rows=1, cols=3, shared_yaxes=True, horizontal_spacing=0.03, subplot_titles=FCR3)
    for j, p in enumerate(FCR3, 1):
        x = s[s["product"] == p].set_index("model").reindex(order)
        fig.add_trace(go.Scatter(x=x["rmse (log)"], y=[names[m] for m in order], mode="markers", showlegend=False,
                                 marker=dict(color=[AMBER if m == "battery MW" else BEIGE if "mean" not in m else BLUE for m in order], size=12, line=dict(color="#ffffff", width=2)),
                                 hovertemplate="%{y}: %{x:.2f}<extra></extra>"), 1, j)
    fig.update_yaxes(categoryorder="array", categoryarray=[names[m] for m in order])
    fig.update_xaxes(rangemode="tozero")
    fig.update_xaxes(title="RMSE, log price", row=1, col=2)
    t = s.pivot(index="model", columns="product", values="rmse (log)").reindex(order)[FCR3].round(2).reset_index().rename(columns={"model": "Model"})
    t["Model"] = t["Model"].map(names)
    return style(fig, 320, legend=False), folded(t, FCR3), c.iloc[:, 1].min()


def batteries_page():
    ah, at, span = ahead()
    pl, pt, corr = placebo()
    return (card("FCR prices and batteries in Sweden", price_time(), "Dots are Svenska kraftnät's and the Nordic TSOs' figures, the dotted line only joins them. Grey line: 1 Feb 2024, pay-as-bid before, marginal price after.")
            + card("Price against battery cover", cover(), "Each dot is a month. Cover between the official figures is joined up, so where the fall starts is not exact.")
            + card(f"Monthly prices 1 to 6 months ahead, {span}", ah, "After the fall, no change wins.", at)
            + card("Is it batteries or time?", pl,
                   f"Daily price, fitted to 30 Apr 2026, {int(read('placebo/scores.csv').days.iloc[0])} test days. Battery MW follows a straight line (correlation {corr:.2f}), so on these data the two can't be told apart. "
                   "Checked after the test.", pt))


# the page around it

CSS = f"""
  html {{ background: #ffffff; }}
  body {{ margin: 0; min-height: 100vh; color: {INK}; font: 15px/1.5 {FONT}; background: #ffffff; }}
  header {{ padding: 8px 20px; border-bottom: 1px solid {LINE}; display: flex; flex-wrap: wrap; align-items: center; gap: 4px 20px; }}
  header h1 {{ font-size: 17px; font-weight: 600; margin: 10px 0; }}
  .wip {{ background: #fdf6e8; border: 1px solid #f0dcb4; color: #7a4a00; border-radius: 99px; padding: 1px 10px; font-size: 12px; font-weight: 600; margin-right: 4px; }}
  nav {{ display: flex; flex-wrap: wrap; gap: 2px; }}
  nav a {{ font: 500 14.5px {FONT}; color: {GREY}; padding: 7px 15px; border-radius: 99px; text-decoration: none; }}
  nav a:hover {{ color: {INK}; }}
  nav a.active {{ color: #ffffff; background: {INK}; }}
  header .links {{ margin-left: auto; font-size: 14px; display: flex; align-items: center; gap: 16px; }}
  header .links a {{ color: {GREY}; text-decoration: none; }}
  header .links svg {{ display: block; fill: {INK}; }}
  main {{ max-width: 1180px; margin: 0 auto; padding: 18px 16px 40px; }}
  .card {{ background: #ffffff; border: 1px solid {LINE}; border-radius: 14px; padding: 16px 20px; margin-bottom: 18px; min-width: 0; }}
  .card-title {{ font-weight: 500; margin-bottom: 8px; }}
  .big {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 18px; }}
  .big span {{ display: block; color: {GREY}; font-size: 13px; }}
  .big b {{ display: block; font-size: 30px; font-weight: 500; letter-spacing: -0.02em; line-height: 1.2; }}
  .big em {{ font-style: normal; color: {GREY}; font-size: 13px; }}
  .scroll {{ overflow-x: auto; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 14px; }}
  th, td {{ text-align: left; padding: 7px 12px 7px 0; border-bottom: 1px solid {LINE}; white-space: nowrap; }}
  th {{ color: {GREY}; font-weight: 500; font-size: 13px; }}
  .n {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .note {{ color: {GREY}; font-size: 13px; max-width: 900px; margin: 10px 0 0; }}
  .empty {{ color: {GREY}; }}
  .light {{ display: inline-flex; width: 18px; height: 18px; border-radius: 50%; align-items: center; justify-content: center; color: #ffffff; font-size: 11px; }}
  .light.yes {{ background: {GREEN}; }} .light.no {{ background: #b91c1c; }} .light.wait {{ background: #d6d3d1; }}
  .lw {{ color: {GREY}; font-size: 13px; margin-left: 8px; }}
  .strip {{ overflow-x: auto; padding-bottom: 4px; }}
  .mrow {{ display: flex; align-items: center; gap: 3px; margin-bottom: 3px; }}
  .mrow span {{ width: 34px; color: {GREY}; font-size: 12px; flex: 0 0 34px; }}
  .mrow i, .mrow u, .key i {{ width: 18px; height: 18px; border-radius: 4px; flex: 0 0 18px; display: inline-flex; align-items: center; justify-content: center; font-style: normal; font-size: 11px; box-sizing: border-box; }}
  i.full {{ background: {GREEN}; }} i.part {{ background: #bbe0c5; border: 1px solid {GREEN}; }} i.miss {{ background: #fdecec; color: #b91c1c; border: 1px solid #f3c2c2; }}
  i.wait {{ background: #f3f1ee; }} i.star {{ background: #fdf6e8; color: #9a5b06; border: 1px solid #f0dcb4; }}
  .key {{ color: {GREY}; font-size: 12.5px; display: flex; flex-wrap: wrap; align-items: center; gap: 6px 18px; margin: 10px 0 0; }}
  .key span {{ display: inline-flex; align-items: center; gap: 7px; }}
  .key i {{ width: 13px; height: 13px; flex: 0 0 13px; font-size: 9px; }}
  .pick {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 8px; }}
  .pick button {{ font: 500 13px {FONT}; color: #57534e; background: #ffffff; border: 1px solid #e0dbd6; border-radius: 999px; padding: 4px 13px; cursor: pointer; }}
  .pick button:hover {{ color: {INK}; border-color: {BEIGE}; }}
  .pick button.active {{ color: #ffffff; background: {INK}; border-color: {INK}; }}
  details {{ margin-top: 10px; font-size: 14px; }}
  summary {{ cursor: pointer; color: {GREY}; font-size: 13px; }}
  a {{ color: #9a5b06; }}
  footer {{ color: {GREY}; font-size: 12px; text-align: center; padding: 0 16px 24px; }}
  .stale {{ position: fixed; left: 0; right: 0; bottom: 0; z-index: 1000; background: #fef2f2; color: #991b1b; border-top: 1px solid #fecaca; font-size: 14px; padding: 10px 20px; text-align: center; }}
  @media (max-width: 700px) {{ header .links {{ margin-left: 0; }} .card {{ padding: 14px 12px; }} }}
"""


def render(title, body, here):
    built = datetime.now(timezone.utc)
    nav = "".join(f"<a href='{f}'{' class=active aria-current=page' if f == here else ''}>{t}</a>"
                  for f, t in (("index.html", "Live"), ("backtest.html", "Backtest"), ("batteries.html", "Batteries")))
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="built" content="{built:%Y-%m-%dT%H:%M:%SZ}">
<title>{title}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Instrument+Sans:wght@400;500;600;700&display=swap" rel="stylesheet">
<script src="{PLOTLY_JS}"></script>
<style>{CSS}</style>
</head>
<body>
<header><h1>Nordic reserve prices, a day ahead</h1><span class="wip">WIP</span><nav>{nav}</nav>
<span class="links"><a href="https://jacobazu.github.io/">jacobazu.github.io</a><a href="{GITHUB}" aria-label="GitHub">{ICON}</a></span></header>
<main>{body}</main>
<footer>Updated {pd.Timestamp(built).tz_convert('Europe/Copenhagen'):%d %b %Y %H:%M} (Danish time). Data: Energi Data Service (Energinet), Svenska kraftnät, Fingrid (CC BY 4.0). <a href="{GITHUB}/blob/master/RULES.md">Rules</a></footer>
<div id="stale" class="stale" data-built="{built:%Y-%m-%dT%H:%M:%SZ}" hidden></div>
<script>
// banner when the page is more than 40 hours old
(() => {{
  const el = document.getElementById("stale"), built = new Date(el.dataset.built);
  if (Date.now() - built > 40 * 3600 * 1000) {{
    el.textContent = "Not updated since " + built.toLocaleString("en-GB", {{ timeZone: "Europe/Copenhagen", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" }}) + " (Danish time).";
    el.hidden = false;
  }}
}})();
</script>
</body>
</html>
"""


def main():
    SITE.mkdir(exist_ok=True)
    for f, title, body in (("index.html", "Nordic reserve prices, a day ahead", live_page()),
                           ("backtest.html", "Nordic reserve prices, backtest", backtest_page()),
                           ("batteries.html", "Nordic reserve prices, batteries", batteries_page())):
        (SITE / f).write_text(render(title, body, f), encoding="utf-8")
        print(f, f"{(SITE / f).stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
