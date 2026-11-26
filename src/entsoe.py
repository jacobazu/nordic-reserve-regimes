"""Installed energy storage MW per Nordic area and year from the ENTSO-E platform (installed capacity, psr B25).
Runs on GitHub with the ENTSOE_TOKEN secret. Writes battery_mw_entsoe.csv (kept as a workflow artifact, not committed).
    python src/entsoe.py
"""
import os
import sys
import time
import xml.etree.ElementTree as ET

import pandas as pd
import requests

URL = "https://web-api.tp.entsoe.eu/api"
AREAS = {"DK1": "10YDK-1--------W", "DK2": "10YDK-2--------M", "FI": "10YFI-1--------U",
         "NO1": "10YNO-1--------2", "NO2": "10YNO-2--------T", "NO3": "10YNO-3--------J", "NO4": "10YNO-4--------9",
         "NO5": "10Y1001A1001A48H", "SE1": "10Y1001A1001A44P", "SE2": "10Y1001A1001A45N",
         "SE3": "10Y1001A1001A46L", "SE4": "10Y1001A1001A47J"}
PSR = {"B25": "energy storage", "B10": "hydro pumped storage"}


def get(params):
    for _ in range(5):
        r = requests.get(URL, params={"securityToken": os.environ["ENTSOE_TOKEN"], **params}, timeout=120)
        if r.status_code == 429:
            time.sleep(30)
            continue
        return r.status_code, r.text   # status only, never the url: it holds the token
    return 429, ""


def points(xml):
    root = ET.fromstring(xml)
    out = []
    for ts in root.iter():
        if not ts.tag.endswith("TimeSeries"):
            continue
        for per in ts:
            if not per.tag.endswith("Period"):
                continue
            start = next(x.text for x in per.iter() if x.tag.endswith("start"))
            for pt in per:
                if pt.tag.endswith("Point"):
                    q = next(x.text for x in pt if x.tag.endswith("quantity"))
                    out.append((start, float(q)))
    return out


def main():
    if not os.environ.get("ENTSOE_TOKEN"):
        sys.exit("ENTSOE_TOKEN is not set")
    rows = []
    for area, code in AREAS.items():
        for psr, name in PSR.items():
            for y in range(2020, pd.Timestamp.now().year + 2):
                status, text = get({"documentType": "A68", "processType": "A33", "in_Domain": code,
                                    "psrType": psr, "periodStart": f"{y}01010000", "periodEnd": f"{y}12310000"})
                pts = points(text) if status == 200 else []
                for start, mw in pts:
                    rows.append({"area": area, "type": name, "year": y, "start": start, "mw": mw})
                print(area, name, y, status, len(pts), flush=True)
                time.sleep(0.5)
    d = pd.DataFrame(rows, columns=["area", "type", "year", "start", "mw"]).drop_duplicates()
    d.to_csv("battery_mw_entsoe.csv", index=False)
    print(d.pivot_table(index=["area", "type"], columns="year", values="mw", aggfunc="last").to_string())


if __name__ == "__main__":
    main()
