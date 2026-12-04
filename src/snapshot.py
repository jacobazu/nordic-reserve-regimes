"""The raw TSO data as published today, into data/copy/ for the monthly release (copy.yml).
Energi Data Service reserve sets, Fingrid, Svenska kraftnät's FCR offers. Day-ahead prices stay out (exchange data).
    python src/snapshot.py
"""
import gzip
import time
from pathlib import Path

import requests

import download
import fingrid

OUT = Path(__file__).resolve().parents[1] / "data" / "copy"
PRICES = {"Elspotprices", "DayAheadPrices"}   # nord pool, never public
FINGRID = [317, 316, 285, 318, 315, 286, 283, 281, 282, 52, 51, 1, 2, 424]
SVK_OFFERS = "https://data.svk.se/datastore/dump/bbe7d8c7-912f-4665-99e0-74493c75f7ef"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (time_col, start) in download.SETS.items():
        if name in PRICES:
            continue
        d = download.get(name, time_col, start)   # as published: no afrr fix
        print(name, len(d), "rows", flush=True)
        if len(d):
            d.to_csv(OUT / f"energinet_{name}.csv.gz", index=False)
        time.sleep(15)
    for i in FINGRID:
        d = fingrid.get(i)
        print("fingrid", i, len(d), "rows", flush=True)
        d.to_csv(OUT / f"fingrid_{i}.csv.gz", index=False)
        time.sleep(5)
    r = requests.get(SVK_OFFERS, timeout=600)
    r.raise_for_status()
    (OUT / "svk_fcr_offers.csv.gz").write_bytes(gzip.compress(r.content))
    print("svk offers", len(r.content), "bytes", flush=True)


if __name__ == "__main__":
    main()
