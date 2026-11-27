"""The paper's three figures from one window's results, to paper/fig_*.png
    python paper/figures.py [test|explore]
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, GRAY, INK, MUTED = "#2a78d6", "#eb6834", "#a3a29b", "#0b0b0b", "#52514e"
REGIMES = ["regime", "regime tvtp", "regime 3", "LEAR + regime"]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "white", "axes.facecolor": "white"})


def color(m):
    return BLUE if m == "LEAR" else ORANGE if m in REGIMES else GRAY


def fig_scores(out, window):
    drop = (out / "mcs_drop.csv").exists()   # without aFRR down DK1, see RULES.md 27 Nov 2026 section
    m = pd.read_csv(out / ("mcs_drop.csv" if drop else "mcs.csv"))
    groups = ["aFRR", "mFRR", "FCR-N/D", "FCR DK1"]
    fig, axes = plt.subplots(1, 4, figsize=(9, 3.4), sharey=True)
    order = (m[(m.loss == "crps") & (m.group == "aFRR")].sort_values("mean vs yesterday", ascending=False).model)
    for ax, g in zip(axes, groups):
        x = m[(m.loss == "crps") & (m.group == g)].set_index("model").reindex(order)
        y = np.arange(len(order))
        ax.axvline(1, color="#dedcd5", lw=1, zorder=0)
        for yi, (name, r) in zip(y, x.iterrows()):
            if np.isnan(r["mean vs yesterday"]):
                continue
            ax.plot(r["mean vs yesterday"], yi, "o", ms=6, color=color(name),
                    mfc=color(name) if r["in set"] else "white", mew=1.5)
        ax.set_title(g, color=INK, fontsize=9, loc="left")
        ax.set_yticks(y, order)
        ax.grid(axis="x", color="#f0efec", lw=.8)
    axes[0].set_xlabel("CRPS vs yesterday")
    note = " aFRR without DK1 down (price near 0 in the test)." if drop else ""
    fig.text(.01, .01, "Filled: in the 10% model confidence set. Below 1 beats yesterday." + note, color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, .04, 1, 1))
    fig.savefig(ROOT / "paper" / f"fig_scores_{window}.png", dpi=200)


def fig_batteries():
    p = pd.read_csv(ROOT / "data" / "panel.csv.gz", usecols=["product", "area", "date", "price"], parse_dates=["date"])
    s = pd.read_csv(ROOT / "sources" / "battery_mw.csv", parse_dates=["date"])
    s = s[(s.country == "SE") & (s.measure == "battery prequalified FCR-D up")].set_index("date").mw
    fig, (a, b) = plt.subplots(2, 1, figsize=(7, 4.6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    ends = {}
    for prod, c in [("FCR-D up", BLUE), ("FCR-D down", ORANGE), ("FCR-N", GRAY)]:
        x = p[(p["product"] == prod) & (p.area == "SE3")].groupby(pd.Grouper(key="date", freq="MS")).price.mean()
        a.plot(x.index, x.to_numpy(), color=c, lw=2)
        ends[prod] = (x.index[-1], np.log10(x.iloc[-1]))
    last = None
    for prod, (t, v) in sorted(ends.items(), key=lambda kv: kv[1][1]):   # labels at least 0.1 decade apart
        v = v if last is None else max(v, last + .1)
        a.text(t + pd.Timedelta(days=12), 10 ** v, prod, color=MUTED, fontsize=8, va="center")
        last = v
    a.set_yscale("log")
    a.set_ylabel("EUR/MW per hour, monthly mean")
    a.axvspan(pd.Timestamp("2026-05-01"), pd.Timestamp("2026-11-25"), color="#f0efec", zorder=0)
    a.text(pd.Timestamp("2026-05-10"), a.get_ylim()[1] * .6, "test", color=MUTED, fontsize=8)
    b.plot(s.index, s.to_numpy(), "o-", color=BLUE, lw=2, ms=5)
    b.set_ylabel("MW")
    b.set_title("Swedish batteries prequalified for FCR-D up (TSO year-end figures)", color=INK, fontsize=9, loc="left")
    a.set_title("Nordic FCR capacity prices (SE3)", color=INK, fontsize=9, loc="left")
    for ax in (a, b):
        ax.grid(axis="y", color="#f0efec", lw=.8)
    fig.tight_layout()
    fig.savefig(ROOT / "paper" / "fig_batteries.png", dpi=200)


def fig_money(out, window):
    b = pd.read_csv(out / "battery.csv")
    col = "share of perfect foresight"
    b = b[~b.model.isin(["perfect foresight", "day-ahead only"])]   # day-ahead only (10-30%) is in the text
    areas = ["DK1", "DK2", "SE3", "SE4", "NO2"]
    order = b[b.area == "DK1"].sort_values(col).model.tolist()
    fig, axes = plt.subplots(1, 5, figsize=(9, 3.4), sharey=True)
    for ax, ar in zip(axes, areas):
        x = b[b.area == ar].set_index("model").reindex(order)[col]
        y = np.arange(len(order))
        for yi, (name, v) in zip(y, x.items()):
            ax.plot(v, yi, "o", ms=6, color=color(name))
        ax.set_title(ar, color=INK, fontsize=9, loc="left")
        ax.set_yticks(y, order)
        ax.set_xlim(.6, 1)
        ax.grid(axis="x", color="#f0efec", lw=.8)
    axes[0].set_xlabel("share of perfect foresight")
    fig.tight_layout()
    fig.savefig(ROOT / "paper" / f"fig_money_{window}.png", dpi=200)


def main():
    window = sys.argv[1] if len(sys.argv) > 1 else "test"
    out = ROOT / "results" / window
    fig_scores(out, window)
    fig_money(out, window)
    fig_batteries()
    print("written to paper/")


if __name__ == "__main__":
    main()
