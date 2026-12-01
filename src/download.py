"""Raw data from Energinet's Energi Data Service into data/raw/ (not committed).
    python src/download.py          # skips files already there
    python src/download.py --fresh --live     # only what the live run reads, START and END from the environment
"""
import os
import re
import sys
import time
from pathlib import Path

import pandas as pd
import requests

API = "https://api.energidataservice.dk/dataset/"
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
START = os.environ.get("START", "2022-01-01")   # the live run only needs the last ~15 months
END = os.environ.get("END", "now")   # "now" stops at this hour: the live run needs all of D-1

# dataset, time column, start
SETS = {
    "AfrrReservesNordic": ("TimeUTC", START),     # all nordic price areas, since oct 2024
    "mFRRCapacityMarket": ("TimeUTC", START),
    "MfrrCapacityMarketExtra": ("TimeUTC", START),
    "FcrDK1": ("HourUTC", START),
    "FcrNdDK2": ("HourUTC", START),
    "AfrrReservesDK1": ("HourUTC", START),        # discontinued, older history
    "MfrrReservesDK1": ("HourUTC", START),
    "MfrrReservesDK2": ("HourUTC", START),
    "Elspotprices": ("HourUTC", min(START, "2025-09-25")),    # day-ahead, hourly, until sep 2025 (never empty)
    "DayAheadPrices": ("TimeUTC", max(START, "2025-09-01")),  # 15 min
}
LIVE = ["AfrrReservesNordic", "mFRRCapacityMarket", "FcrDK1", "FcrNdDK2", "Elspotprices", "DayAheadPrices"]


def get(name, time_col, start):
    params = {"start": start, "end": END, "limit": 0, "sort": f"{time_col} ASC"}
    for _ in range(10):
        try:
            r = requests.get(API + name, params=params, timeout=600)
        except requests.RequestException as e:
            print(name, type(e).__name__, "again in 60 s", flush=True)
            time.sleep(60)
            continue
        if r.status_code >= 500:
            print(name, r.status_code, "again in 60 s", flush=True)
            time.sleep(60)
            continue
        if r.status_code == 429:   # wait what it asks
            m = re.search(r"(\d+) seconds", r.text)
            wait = int(m.group(1)) + 5 if m else 120
            print(name, "rate limited, waiting", wait, flush=True)
            time.sleep(wait)
            continue
        if r.status_code == 400 and time_col == "HourUTC":   # some sets use TimeUTC
            return get(name, "TimeUTC", start)
        r.raise_for_status()
        return pd.DataFrame(r.json()["records"])
    raise RuntimeError(name + ": no data after 10 tries")


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    for name, (time_col, start) in SETS.items():
        f = RAW / f"{name}.csv.gz"
        if (f.exists() and "--fresh" not in sys.argv) or ("--live" in sys.argv and name not in LIVE):
            continue
        d = get(name, time_col, start)
        d.to_csv(f, index=False)
        areas = sorted(d["PriceArea"].dropna().unique()) if "PriceArea" in d else "-"
        print(f"{name}: {len(d)} rows, columns {list(d.columns)}, areas {areas}", flush=True)
        time.sleep(15)


if __name__ == "__main__":
    main()
