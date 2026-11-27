"""The inputs the python tests used, as csv for r/check.R: pooled daily losses, battery money, battery regression data.
    python r/export.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from batteries import PRODUCTS, battery_mw, daily, design  # noqa: E402
from evaluate import GROUPS, losses, pooled  # noqa: E402
from explore import SERIES  # noqa: E402
from inputs import day_ahead  # noqa: E402

OUT = ROOT / "results" / "test" / "r"
OUT.mkdir(parents=True, exist_ok=True)

L = losses("test")
Ld = L[~((L["product"] == "aFRR down") & (L.area == "DK1"))]
for tag, x in [("locked", L), ("drop", Ld)]:
    for loss in ("mse", "crps"):
        pooled(x, loss).to_csv(OUT / f"pooled_{loss}_{tag}.csv")
        for g, prods in GROUPS.items():
            ser = [s for s in SERIES if s[0] in prods]
            pooled(x, loss, ser).to_csv(OUT / f"group_{g.replace('/', '').replace(' ', '')}_{loss}_{tag}.csv")
pooled(L, "crps", [s for s in SERIES if s[0] == "mFRR up"]).to_csv(OUT / "pooled_crps_mfrr.csv")

b = pd.read_csv(ROOT / "results" / "test" / "battery_days.csv.gz", parse_dates=["date"])
w = b.pivot_table(index=["area", "date"], columns="model", values="eur").dropna()
w.div(w.groupby(level=0)["perfect foresight"].transform("mean"), axis=0).groupby(level=1).mean().to_csv(OUT / "battery_pooled.csv")

panel = pd.read_csv(ROOT / "data" / "panel.csv.gz", parse_dates=["date"])
da = day_ahead()
for product, areas in PRODUCTS.items():
    y = daily(panel, product, areas)
    days = pd.DatetimeIndex(y.index[y.notna()])
    X = design(days, product, da, battery_mw(days))
    X["y"] = y.reindex(days).to_numpy()
    X.dropna().to_csv(OUT / f"reg_{product.replace(' ', '_')}.csv", index_label="date")
print("written to", OUT)
