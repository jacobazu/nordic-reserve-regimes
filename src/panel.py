"""One long table of hourly capacity prices: area, product, price, demand, bought. To data/panel.csv.gz
    python src/panel.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"


def hourly(d, time_col):
    t = pd.to_datetime(d[time_col], utc=True).dt.floor("h")
    return d.assign(time=t)


def main():
    out = []

    a = hourly(pd.read_csv(RAW / "AfrrReservesNordic.csv.gz"), "TimeUTC")
    for side in ["Up", "Down"]:
        out.append(pd.DataFrame({"time": a.time, "area": a.PriceArea, "product": f"aFRR {side.lower()}",
                                 "price": a[f"{side}PriceEUR"], "demand": a[f"{side}DemandMW"],
                                 "bought": a[f"{side}ProcuredMW"]}))

    m = hourly(pd.read_csv(RAW / "mFRRCapacityMarket.csv.gz"), "TimeUTC")
    out.append(pd.DataFrame({"time": m.time, "area": m.PriceArea, "product": "mFRR up", "price": m.UpPriceEUR,
                             "demand": m.UpDemandMW, "bought": m.UpProcuredMW}))

    # fcr-n and fcr-d: the d-1 early auction, the one a battery meets first. one nordic price, kept per area
    f = hourly(pd.read_csv(RAW / "FcrNdDK2.csv.gz"), "HourUTC")
    f = f[f.AuctionType == "D-1 early"]
    names = {"FCR-N": "FCR-N", "FCR-D upp": "FCR-D up", "FCR-D ned": "FCR-D down"}
    out.append(pd.DataFrame({"time": f.time, "area": f.PriceArea, "product": f.ProductName.map(names),
                             "price": f.PriceTotalEUR, "demand": f.PurchasedVolumeTotal,
                             "bought": f.PurchasedVolumeLocal}))

    c = hourly(pd.read_csv(RAW / "FcrDK1.csv.gz"), "HourUTC")
    out.append(pd.DataFrame({"time": c.time, "area": "DK1", "product": "FCR", "price": c.FCRdk_EUR,
                             "demand": c.FCRdomestic_MW + c.FCRabroad_MW, "bought": c.FCRdomestic_MW}))

    p = pd.concat(out, ignore_index=True)
    # before jul 2024 some afrr hours (mostly 01-04) bought nothing and show price 0: not a price, left out
    t = p.time.dt.tz_localize(None)
    p.loc[p["product"].str.startswith("aFRR") & (t < "2024-07-01") & (p.price <= 0), "price"] = np.nan
    p = p.groupby(["time", "area", "product"], as_index=False).mean()   # a few double rows
    local = p.time.dt.tz_convert("Europe/Copenhagen")
    p["date"] = local.dt.tz_localize(None).dt.normalize()
    p["hour"] = local.dt.hour
    p = p.sort_values(["product", "area", "time"])
    p.to_csv(ROOT / "data" / "panel.csv.gz", index=False)

    s = p.groupby(["product", "area"]).agg(first=("date", "min"), last=("date", "max"), hours=("price", "size"),
                                           missing=("price", lambda x: int(x.isna().sum())),
                                           zero_share=("price", lambda x: round(float((x <= 0.01).mean()), 3)),
                                           mean=("price", "mean"))
    print(s.round(2).to_string())
    # is fcr-n/d one price across areas?
    for prod in ["FCR-N", "FCR-D up", "FCR-D down"]:
        w = p[p["product"] == prod].pivot_table(index="time", columns="area", values="price")
        print(prod, "max spread across areas:", float(np.nanmax(w.max(1) - w.min(1))))


if __name__ == "__main__":
    main()
