"""Outside inputs for LEAR-X, all known at 07:15 on D-1: the day before's day-ahead prices and the other areas'
prices for the same product.
"""
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
DA_AREAS = ["DK1", "DK2", "NO2", "SE3", "SE4"]


def day_ahead():
    """hourly day-ahead price per area, days x 24 per area (danish dates). 15-min prices from oct 2025: hour mean"""
    a = pd.read_csv(RAW / "Elspotprices.csv.gz")
    b = pd.read_csv(RAW / "DayAheadPrices.csv.gz")
    x = pd.concat([pd.DataFrame({"t": pd.to_datetime(a.HourUTC, utc=True), "area": a.PriceArea, "p": a.SpotPriceEUR}),
                   pd.DataFrame({"t": pd.to_datetime(b.TimeUTC, utc=True), "area": b.PriceArea, "p": b.DayAheadPriceEUR})])
    x = x[x.area.isin(DA_AREAS)]
    local = x.t.dt.tz_convert("Europe/Copenhagen")
    x = x.assign(date=local.dt.tz_localize(None).dt.normalize(), hour=local.dt.hour)
    x = x.groupby(["area", "date", "hour"]).p.mean().reset_index()
    out = {a: g.pivot(index="date", columns="hour", values="p").reindex(columns=range(24)) for a, g in x.groupby("area")}
    out["nordic"] = sum(out[a] for a in DA_AREAS) / len(DA_AREAS)
    return out


def extra(panel, product, area, da):
    """days x k frame of outside inputs for day d's row (lagging is done in the model)"""
    d = da.get(area, da["nordic"])
    cols = {f"da {h}": np.arcsinh(d[h]) for h in range(24)}
    cols["da spread"] = np.arcsinh(d.max(1) - d.min(1))
    x = panel[(panel["product"] == product) & (panel.area != area)]
    if product.startswith("aFRR") or product.startswith("mFRR"):   # fcr-n/d is one nordic price, fcr dk1 has none
        n = x.groupby(["date", "hour"]).price.mean().unstack().reindex(columns=range(24))
        for h in range(24):
            cols[f"others {h}"] = np.arcsinh(n[h].clip(lower=0))
    return pd.DataFrame(cols)
