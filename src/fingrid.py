"""Fingrid open data into data/raw/fingrid_<id>.csv.gz: installed battery MW (424) by default, or the ids given.
Needs FINGRID_API_KEY in the environment (or the Windows user environment). The key is never printed or saved.
    python src/fingrid.py            # 424
    python src/fingrid.py 317 316 285 # any datasets
"""
import os
import time
from pathlib import Path

import pandas as pd
import requests

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
URL = "https://data.fingrid.fi/api/datasets/{}/data"


def key():
    k = os.environ.get("FINGRID_API_KEY")
    if not k and os.name == "nt":   # set with setx but this process started before it
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as r:
            k = winreg.QueryValueEx(r, "FINGRID_API_KEY")[0]
    if not k:
        raise SystemExit("FINGRID_API_KEY is not set")
    return k


def get(dataset, start="2020-01-01T00:00:00Z"):
    """year by year: one query stops at 40,000 rows"""
    out, t = [], pd.Timestamp(start)
    now = pd.Timestamp.now(tz="UTC")
    while t < now:
        e = min(t + pd.DateOffset(years=1), now)
        out.append(get_span(dataset, t.strftime("%Y-%m-%dT%H:%M:%SZ"), e.strftime("%Y-%m-%dT%H:%M:%SZ")))
        t = e
        time.sleep(3)
    d = pd.concat(out, ignore_index=True)
    return d.drop_duplicates(subset=[c for c in ("startTime", "endTime") if c in d]) if len(d) else d


def get_span(dataset, start, end):
    rows, page = [], 1
    while True:
        r = requests.get(URL.format(dataset), headers={"x-api-key": key()}, timeout=120,
                         params={"startTime": start, "endTime": end,
                                 "format": "json", "pageSize": 20000, "page": page, "sortOrder": "asc"})
        if r.status_code == 429:
            time.sleep(10)
            continue
        r.raise_for_status()
        j = r.json()
        rows += j["data"]
        last = j.get("pagination", {}).get("lastPage", page)
        if page >= last:
            break
        page += 1
        time.sleep(2)
    return pd.DataFrame(rows)


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    import sys
    ids = [int(x) for x in sys.argv[1:]]
    for i in ids:
        if (RAW / f"fingrid_{i}.csv.gz").exists():
            continue
        d = get(i)
        d.to_csv(RAW / f"fingrid_{i}.csv.gz", index=False)
        print(i, len(d), "rows", d.startTime.min() if len(d) else "", d.startTime.max() if len(d) else "", flush=True)
        time.sleep(5)
    if ids:
        return
    d = get(424)
    d.to_csv(RAW / "fingrid_424.csv.gz", index=False)
    d["startTime"] = pd.to_datetime(d.startTime)
    m = d.set_index("startTime").value.resample("QE").last()
    print(len(d), "rows from", d.startTime.min(), "to", d.startTime.max())
    print(m.round(0).to_string())


if __name__ == "__main__":
    main()
