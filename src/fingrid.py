"""Finland's installed battery MW (Fingrid open data, dataset 424) into data/raw/fingrid_424.csv.gz.
Needs FINGRID_API_KEY in the environment (or the Windows user environment). The key is never printed or saved.
    python src/fingrid.py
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
    rows, page = [], 1
    while True:
        r = requests.get(URL.format(dataset), headers={"x-api-key": key()}, timeout=120,
                         params={"startTime": start, "endTime": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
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
    d = get(424)
    d.to_csv(RAW / "fingrid_424.csv.gz", index=False)
    d["startTime"] = pd.to_datetime(d.startTime)
    m = d.set_index("startTime").value.resample("QE").last()
    print(len(d), "rows from", d.startTime.min(), "to", d.startTime.max())
    print(m.round(0).to_string())


if __name__ == "__main__":
    main()
