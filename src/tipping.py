"""What times the falls. Battery MW against the MW each market buys, and each reserve price against what a battery
gives up by not trading day-ahead: a 1 MW, 2 MWh battery, one cycle a day, buys the 2 cheapest hours and sells the 2
dearest at a 90% round trip, spread over 24 hours.
Sweden and Finland (results/cliffs, Svenska kraftnät, Fingrid), Britain (NESO auctions, planning database), the Baltic
states (their reports to ENTSO-E), Germany (regelleistung.net, the market register). Day-ahead prices from
ENTSO-E and Elexon. Raw data into data/raw/tipping/, results into results/tipping/. Runs after cliffs.py.
Needs ENTSOE_TOKEN and FINGRID_API_KEY.
    python src/tipping.py
"""
import io
import json
import zipfile
import os
import re
import sys
import time
import warnings
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).parent))
import cliffs  # noqa: E402
import fingrid  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT, SRC, CL = ROOT / "data" / "raw" / "tipping", ROOT / "results" / "tipping", ROOT / "sources", ROOT / "results" / "cliffs"
END = pd.Timestamp(os.environ.get("CLIFFS_END", "2026-11-22"))   # last sunday used, as in cliffs.py
warnings.filterwarnings("ignore", message="Workbook contains no default style")
UA = {"User-Agent": "nordic-reserve-regimes (codeberg.org/jacobazu/nordic-reserve-regimes)"}

SVK_XLSX = ("https://www.svk.se/48e5c2/siteassets/aktorsportalen/bidra-med-reserver/behov-av-reserver-idag/"
            "utbud-pa-marknaderna-for-reserver/historisk-data-forkvalificerade-volymer.xlsx")
SVK_MFRR = "https://data.svk.se/sv/datastore/dump/0c56e30d-8fce-4c27-afc8-621c230ae34d"
NESO = {"gb_dc_2020.csv": "https://api.neso.energy/dataset/aca07dcb-f807-409c-a4ec-da5dc052b8ba/resource/0b8dbc3c-e05e-44a4-b855-7dd1aa079c68/download/dynamic_containment_masterdata.csv",
        "gb_dyn_2021.csv": "https://api.neso.energy/datastore/dump/888e5029-f786-41d2-bc15-cbfd1d285e96",
        "gb_eac_fy2023.csv": "https://api.neso.energy/dataset/291e3c28-75f2-4a8f-b5f5-008bebaac368/resource/be5c6b0d-a335-4859-93f2-389585b4e9a1/download/neso-response-reserve-results-summary-fy2023-archive.csv",
        "gb_eac_fy2024.csv": "https://api.neso.energy/dataset/291e3c28-75f2-4a8f-b5f5-008bebaac368/resource/ab130833-3ce4-4361-90fb-69fa3cf30f15/download/neso-response-reserve-results-summary-fy2024-archive.csv",
        "gb_eac_fy2025.csv": "https://api.neso.energy/dataset/291e3c28-75f2-4a8f-b5f5-008bebaac368/resource/be55ee51-b79e-47da-b71e-a0f8865d9d66/download/neso-response-reserve-results-summary-fy2025-archive.csv",
        "gb_eac_now.csv": "https://api.neso.energy/datastore/dump/596f29ac-0387-4ba4-a6d3-95c243140707"}
REPD = "https://assets.publishing.service.gov.uk/media/6af42ff0a4004bdbe54e54a5/REPD_Publication_Q3_2026.csv"   # oct 2026 extract
RL = "https://www.regelleistung.net/apps/cpp-publisher/api/v1/download/tenders"
MASTR = ("https://www.marktstammdatenregister.de/MaStR/Einheit/EinheitJson/GetErweiterteOeffentlicheEinheitStromerzeugung"
         "?sort=&page=1&pageSize=5000&group=&filter=Energietr%C3%A4ger~eq~2496~and~Bruttoleistung%20der%20Einheit~gt~1000")
ENTSOE = "https://web-api.tp.entsoe.eu/api"
ZONES = {"DE": "10Y1001A1001A82H", "DK1": "10YDK-1--------W", "DK2": "10YDK-2--------M", "FI": "10YFI-1--------U",
         "NO1": "10YNO-1--------2", "NO2": "10YNO-2--------T", "NO3": "10YNO-3--------J", "NO4": "10YNO-4--------9",
         "NO5": "10Y1001A1001A48H", "SE1": "10Y1001A1001A44P", "SE2": "10Y1001A1001A45N", "SE3": "10Y1001A1001A46L",
         "SE4": "10Y1001A1001A47J", "EE": "10Y1001A1001A39I", "LV": "10YLV-1001A00074", "LT": "10YLT-1001A0008Q"}


# downloads, each kept in data/raw/tipping

def fetch(name, url, params=None, empty=(404,)):
    p = RAW / name
    if p.exists():
        return p
    for k in range(5):
        try:
            r = requests.get(url, params=params, headers=UA, timeout=300)
            if r.status_code == 200 and r.content:
                p.write_bytes(r.content)
                return p
            if r.status_code in empty:   # nothing for that date
                return None
            if r.status_code == 429:
                time.sleep(30)
        except requests.RequestException:
            pass
        time.sleep(10 * (k + 1))
    raise SystemExit(f"could not download {name}")   # never the url: entso-e's holds the token


def weekly(t, price, mw=None):
    """volume-weighted weekly mean where volumes are given"""
    x = pd.DataFrame({"t": t, "p": price, "q": 1.0 if mw is None else mw}).dropna()
    x = x[x.q > 0]
    w = x.assign(pq=x.p * x.q).groupby(pd.Grouper(key="t", freq="W-SUN")).agg(pq=("pq", "sum"), q=("q", "sum"), n=("q", "size"))
    return (w.pq / w.q)[w.index <= END], (w.q / w.n)[w.index <= END]


# sweden and finland

PRODUCT = {"ffr": "FFR", "fcr-n": "FCR-N", "fcr-d upp": "FCR-D up", "fcr-d ned": "FCR-D down", "afrr upp": "aFRR up",
           "afrr ned": "aFRR down", "mfrr upp": "mFRR up", "mfrr ned": "mFRR down"}
MONTH = {"januari": 1, "april": 4, "juli": 7, "oktober": 10}


def mw(v):
    return 5.0 if str(v).strip() == "<10" else 0.0 if v in (None, "-") else float(v)


def sweden_batteries():
    """batteries prequalified per product: svk's yearly sheets, then the page counts in sources/svk_prequalified.csv"""
    wb = openpyxl.load_workbook(fetch("svk_prequal.xlsx", SVK_XLSX), read_only=True, data_only=True)
    rows = []
    for ws in wb.worksheets:
        date = head = None
        for r in ws.iter_rows(values_only=True):
            m = re.search(r"per (\d+) (\w+) (\d{4})", str(r[0]))
            if m:
                date = pd.Timestamp(int(m.group(3)), MONTH[m.group(2).lower()], int(m.group(1)))
            elif r[0] == "Kraftslag":
                head = [PRODUCT.get(re.sub(r"\(mw\)", "", str(c).lower()).strip()) for c in r]
            elif head and r[0] == "Energilager":
                rows += [{"date": date, "product": p, "mw": mw(v)} for p, v in zip(head[1:], r[1:]) if p]
    s = pd.read_csv(SRC / "svk_prequalified.csv", parse_dates=["date"])
    s = s[s.kind == "storage"][["date", "product", "mw"]]
    x = pd.concat([pd.DataFrame(rows), s]).drop_duplicates(["date", "product"])
    return x.pivot_table(index="date", columns="product", values="mw").sort_index()


def finland_batteries():
    b = pd.read_csv(SRC / "battery_mw.csv", parse_dates=["date"])
    b = b[b.country == "FI"].assign(product=lambda d: d.measure.str.replace("battery prequalified ", ""))
    need = pd.read_csv(SRC / "fingrid_reserves.csv")
    return b.pivot_table(index="date", columns="product", values="mw").sort_index(), need.pivot_table(index="year", columns="product", values="mw")


def sweden_mfrr():
    d = pd.read_csv(fetch("svk_mfrr_cm.csv", SVK_MFRR), usecols=["start_time_utc", "bidding_zone", "reserve_direction", "price", "volume"])
    d["t"] = pd.to_datetime(d.start_time_utc)
    P, V = {}, {}
    for (z, r), g in d.groupby(["bidding_zone", "reserve_direction"]):
        P[f"mFRR {r} {z}"], V[f"mFRR {r} {z}"] = weekly(g.t, g.price, g.volume)
    for r, g in d.groupby("reserve_direction"):   # sweden as a whole
        h = g.assign(pq=g.price * g.volume).groupby("t").agg(pq=("pq", "sum"), q=("volume", "sum"))
        P[f"mFRR {r} SE"], V[f"mFRR {r} SE"] = weekly(h.index, h.pq / h.q, h.q)
    return pd.DataFrame(P), pd.DataFrame(V)


def finland_mfrr():
    P, V = {}, {}
    for r, (pi, vi) in {"up": (329, 327), "down": (330, 328)}.items():
        x = {}
        for i in (pi, vi):
            f = RAW / f"fingrid_{i}.csv"
            if not f.exists():
                fingrid.get(i).to_csv(f, index=False)
                time.sleep(5)
            d = pd.read_csv(f)
            x[i] = pd.Series(d.value.to_numpy(), index=pd.to_datetime(d.startTime, utc=True).dt.tz_convert(None)).sort_index()
        p = x[pi].mask(x[vi].reindex_like(x[pi]) <= 0)   # nothing bought: not a price
        P[f"mFRR {r} FI"], V[f"mFRR {r} FI"] = weekly(p.index, p.to_numpy(), x[vi].reindex(p.index).to_numpy())
    return pd.DataFrame(P), pd.DataFrame(V)


# britain

def britain():
    m = pd.read_csv(fetch("gb_dc_2020.csv", NESO["gb_dc_2020.csv"]))   # the first dc: unit bids, a fixed fee
    m = m[m["Accepted or Rejected"].str.startswith("Accept", na=False)]
    m["t"] = pd.to_datetime(m["Delivery Start UTC"], utc=True).dt.tz_convert(None)
    first = m.assign(pq=m["Availability Fee"] * m["Volume Accepted"]).groupby("t").agg(pq=("pq", "sum"), mw=("Volume Accepted", "sum"))
    first = pd.DataFrame({"t": first.index, "service": "DCL", "mw": first.mw.to_numpy(), "price": (first.pq / first.mw).to_numpy()})
    s = pd.read_csv(fetch("gb_dyn_2021.csv", NESO["gb_dyn_2021.csv"]))
    s = pd.DataFrame({"t": pd.to_datetime(s["Delivery Start"]), "service": s.Service, "mw": s["Cleared Volume"], "price": s["Clearing Price"]})
    e = pd.concat([pd.read_csv(fetch(f, NESO[f])) for f in ("gb_eac_fy2023.csv", "gb_eac_fy2024.csv", "gb_eac_fy2025.csv", "gb_eac_now.csv")])
    e = pd.DataFrame({"t": pd.to_datetime(e.deliveryStart), "service": e.auctionProduct, "mw": e.clearedVolume, "price": e.clearingPrice})
    x = pd.concat([first, s, e.drop_duplicates(["t", "service"])], ignore_index=True)
    x["service"] = x.service.str.upper().str.replace(" ", "")
    P, V = {}, {}
    for sv in ("DCL", "DCH", "DML", "DMH", "DRL", "DRH"):
        g = x[x.service == sv]
        P[f"{sv} GB"], V[f"{sv} GB"] = weekly(g.t, g.price, g.mw)
    r = pd.read_csv(fetch("repd.csv", REPD), encoding="latin-1", low_memory=False)
    b = r[(r["Technology Type"] == "Battery") & r["Development Status (short)"].str.contains("Operational", na=False)]
    on = pd.to_datetime(b["Operational"], dayfirst=True, errors="coerce")
    fleet = pd.Series(pd.to_numeric(b["Installed Capacity (MWelec)"], errors="coerce").to_numpy(), index=on).dropna().sort_index().cumsum()
    return pd.DataFrame(P), pd.DataFrame(V), fleet[~fleet.index.duplicated(keep="last")]


# baltic states: their balancing capacity market as reported to entso-e (A81 contracted reserves, B95 procured).
# the transparency dashboard has the same numbers but turns github's servers away

BALTIC = {"EE": "10Y1001A1001A39I", "LV": "10YLV-1001A00074", "LT": "10YLT-1001A0008Q"}
PROC = {"FCR": "A52", "aFRR": "A51", "mFRR": "A47"}
FLOW = {"A01": " up", "A02": " down", "A03": ""}


def tag(e):
    return e.tag.split("}")[-1]


def a81(content, name):
    """15-minute MW and price per direction; a missing position repeats the last (curve a03)"""
    rows = []
    z = zipfile.ZipFile(io.BytesIO(content))
    for n in z.namelist():
        root = ET.fromstring(z.read(n))
        for ts in (e for e in root.iter() if tag(e) == "TimeSeries"):
            d = next((c.text for c in ts if tag(c) == "flowDirection.direction"), "A03")
            for per in (c for c in ts if tag(c) == "Period"):
                start = pd.Timestamp(next(c.text for c in per.iter() if tag(c) == "start"))
                end = pd.Timestamp(next(c.text for c in per.iter() if tag(c) == "end"))
                step = {"PT15M": 15, "PT30M": 30, "PT60M": 60}[next(c.text for c in per if tag(c) == "resolution")]
                pts = {}
                for pt in (c for c in per if tag(c) == "Point"):
                    x = {tag(c): c.text for c in pt}
                    pts[int(x["position"])] = (float(x.get("quantity", "nan")), float(x.get("procurement_Price.amount", "nan")))
                last = None
                for k in range(1, int((end - start) / pd.Timedelta(minutes=step)) + 1):
                    last = pts.get(k, last)
                    if last is not None:
                        rows.append((start + pd.Timedelta(minutes=step * (k - 1)), name(d), *last))
    return rows


def baltic():
    def month(job):
        area, proc, a = job
        f = fetch(f"baltic_{area}_{proc}_{a:%Y-%m}.zip", ENTSOE,
                  {"securityToken": os.environ["ENTSOE_TOKEN"], "documentType": "A81", "businessType": "B95",
                   "processType": PROC[proc], "Type_MarketAgreement.Type": "A01", "controlArea_Domain": BALTIC[area],
                   "periodStart": f"{a:%Y%m%d}0000", "periodEnd": f"{a + pd.offsets.MonthBegin(1):%Y%m%d}0000"}, empty=(400, 404))
        if f is None or f.read_bytes()[:2] != b"PK":   # no data that month
            return []
        return a81(f.read_bytes(), lambda d: f"{proc}{FLOW[d]} {area}")

    jobs = [(area, proc, a) for area in BALTIC for proc in PROC for a in pd.date_range("2025-02-01", END, freq="MS")]
    with ThreadPoolExecutor(6) as ex:
        rows = [r for got in ex.map(month, jobs) for r in got]
    x = pd.DataFrame(rows, columns=["t", "name", "mw", "price"])
    x["t"] = x.t.dt.tz_convert(None)
    x = x.drop_duplicates(["t", "name"])
    P, V = {}, {}
    for n, g in x.groupby("name"):
        P[n], V[n] = weekly(g.t, g.price, g.mw)
    return pd.DataFrame(P), pd.DataFrame(V)


# germany

def germany():
    rows = []
    for d in pd.date_range("2019-07-01", "2021-11-30"):   # daily files before the monthly ones
        f = fetch(f"de_fcr_{d:%Y-%m-%d}.xlsx", f"{RL}/resultsoverview",
                  {"date": f"{d:%Y-%m-%d}", "exportFormat": "xlsx", "market": "CAPACITY", "productTypes": "FCR"})
        if f is not None and f.read_bytes()[:2] == b"PK":
            rows.append(pd.read_excel(f))
        time.sleep(.2)
    for a in pd.date_range("2021-12-01", END, freq="MS"):
        b = a + pd.offsets.MonthEnd(0)
        f = fetch(f"de_fcr_{a:%Y-%m}.xlsx", f"{RL}/files/RESULT_OVERVIEW_CAPACITY_MARKET_FCR_{a:%Y-%m-%d}_{b:%Y-%m-%d}.xlsx")
        if f is not None and f.read_bytes()[:2] == b"PK":
            rows.append(pd.read_excel(f))
    fcr = []
    for x in rows:
        pc = next(c for c in x.columns if c.startswith(("GERMANY_SETTLEMENTCAPACITY_PRICE", "DE_SETTLEMENTCAPACITY_PRICE")))
        dc = next(c for c in x.columns if c.startswith(("GERMANY_DEMAND", "DE_DEMAND")))
        h = x.PRODUCTNAME.astype(str).str.extract(r"_(\d\d)_(\d\d)").astype(float)
        hours = (h[1] - h[0]).where(h[1] > h[0], 24).fillna(24)
        fcr.append(pd.DataFrame({"t": pd.to_datetime(x.DATE_FROM) + pd.to_timedelta(h[0].fillna(0), unit="h"),
                                 "price": pd.to_numeric(x[pc], errors="coerce") / hours, "mw": pd.to_numeric(x[dc], errors="coerce")}))
    fcr = pd.concat(fcr, ignore_index=True)
    af = []
    for a in pd.date_range("2021-12-01", END, freq="MS"):
        b = a + pd.offsets.MonthEnd(0)
        f = fetch(f"de_afrr_{a:%Y-%m}.xlsx", f"{RL}/files/RESULT_OVERVIEW_CAPACITY_MARKET_aFRR_{a:%Y-%m-%d}_{b:%Y-%m-%d}.xlsx")
        if f is None or f.read_bytes()[:2] != b"PK":
            continue
        x = pd.read_excel(f)
        de = [c for c in x.columns if c.startswith(("GERMANY_", "DE_"))]
        pc, vc = [c for c in de if "MARGINAL_CAPACITY" in c], [c for c in de if "ALLOCATED" in c]
        prod = x.PRODUCT.astype(str)
        af.append(pd.DataFrame({"t": pd.to_datetime(x.DATE_FROM) + pd.to_timedelta(prod.str.extract(r"_(\d\d)_")[0].astype(float).fillna(0), unit="h"),
                                "dir": np.where(prod.str.startswith("POS"), "up", "down"), "price": pd.to_numeric(x[pc[0]], errors="coerce"),
                                "mw": pd.to_numeric(x[vc[0]], errors="coerce") if vc else np.nan}))
    af = pd.concat(af, ignore_index=True)
    P, V = {}, {}
    P["FCR DE"], V["FCR DE"] = weekly(fcr.t, fcr.price, fcr.mw)
    for d in ("up", "down"):
        g = af[af.dir == d]
        P[f"aFRR {d} DE"], _ = weekly(g.t, g.price)   # volumes only published from sep 2025
        V[f"aFRR {d} DE"] = g.groupby(pd.Grouper(key="t", freq="W-SUN")).mw.mean()
    j = json.loads(fetch("mastr_storage.json", MASTR).read_text(encoding="utf-8"))
    u = pd.DataFrame(j["Data"])
    u = u[u.StromspeichertechnologieBezeichnung == "Batterie"]

    def ms(v):
        m = re.search(r"(-?\d+)", str(v)) if v else None
        return pd.to_datetime(int(m.group(1)), unit="ms") if m else pd.NaT

    on, off = u.InbetriebnahmeDatum.map(ms), u.EndgueltigeStilllegungDatum.map(ms)
    live = u.BetriebsStatusName.isin(["In Betrieb", "Endgültig stillgelegt", "Vorübergehend stillgelegt"])
    months = pd.date_range("2015-01-01", END, freq="MS")
    fleet = pd.Series([u.Bruttoleistung[live & (on <= t) & (off.isna() | (off > t))].sum() / 1000 for t in months], index=months)
    return pd.DataFrame(P), pd.DataFrame(V), fleet


# day-ahead and what a battery gives up

def entsoe_zone(z):
    f = RAW / f"da_{z}.csv"
    if f.exists():
        return pd.read_csv(f, index_col=0, parse_dates=True).iloc[:, 0]
    rows = []
    for y in range(2019 if z == "DE" else 2022, END.year + 1):
        r, end = None, min(pd.Timestamp(y + 1, 1, 1), END + pd.Timedelta(days=8))
        for k in range(6):
            r = requests.get(ENTSOE, params={"securityToken": os.environ["ENTSOE_TOKEN"], "documentType": "A44", "in_Domain": ZONES[z],
                                             "out_Domain": ZONES[z], "periodStart": f"{y}01010000", "periodEnd": f"{end:%Y%m%d}0000"}, timeout=180)
            if r.status_code != 429:
                break
            time.sleep(30)
        if r.status_code != 200:
            raise SystemExit(f"entso-e {z} {y}: {r.status_code}")
        root = ET.fromstring(r.text)
        for per in (e for e in root.iter() if e.tag.endswith("Period")):
            start = pd.Timestamp(next(e.text for e in per.iter() if e.tag.endswith("start")))
            end = pd.Timestamp(next(e.text for e in per.iter() if e.tag.endswith("end")))
            res = next(e.text for e in per if e.tag.endswith("resolution"))
            step = {"PT60M": 60, "PT30M": 30, "PT15M": 15}[res]
            pts = {int(next(e.text for e in pt if e.tag.endswith("position"))): float(next(e.text for e in pt if e.tag.endswith("price.amount")))
                   for pt in per if pt.tag.endswith("Point")}
            last = None
            for k in range(1, int((end - start) / pd.Timedelta(minutes=step)) + 1):   # a missing position repeats the last
                last = pts.get(k, last)
                if last is not None:
                    rows.append((start + pd.Timedelta(minutes=step * (k - 1)), step, last))
        time.sleep(2)
    x = pd.DataFrame(rows, columns=["t", "step", "eur"])
    x["t"] = x.t.dt.tz_convert(None)
    x["h"] = x.t.dt.floor("h")
    hourly = x[x.step == 60].groupby("h").eur.mean()   # the hourly auction where there is one
    rest = x[~x.h.isin(hourly.index)].groupby("h").eur.mean()
    s = pd.concat([hourly, rest]).sort_index()
    s.to_csv(f)
    return s


def britain_da():
    f = RAW / "da_GB.csv"
    if f.exists():
        return pd.read_csv(f, index_col=0, parse_dates=True).iloc[:, 0]
    rows = []
    for a in pd.date_range("2020-09-28", END + pd.Timedelta(days=7), freq="7D"):
        b = a + pd.Timedelta(days=7)
        for k in range(4):
            try:
                r = requests.get("https://data.elexon.co.uk/bmrs/api/v1/datasets/MID", headers=UA, timeout=120,
                                 params={"from": f"{a:%Y-%m-%dT%H:%MZ}", "to": f"{b:%Y-%m-%dT%H:%MZ}", "format": "json"})
                d = r.json()["data"]
                break
            except (requests.RequestException, ValueError, KeyError):
                time.sleep(10)
                d = []
        rows += [(x["startTime"], x["price"]) for x in d if x["dataProvider"] == "APXMIDP" and x["volume"] > 0]
    x = pd.DataFrame(rows, columns=["t", "gbp"]).drop_duplicates("t")
    s = x.set_index(pd.to_datetime(x.t, utc=True).dt.tz_convert(None)).gbp.sort_index().resample("h").mean().dropna()
    s.to_csv(f)
    return s


def give_up(p):
    """per MW and hour, weekly"""
    day = p.groupby(p.index.floor("D")).agg(lambda x: max(0.0, 0.9 * x.nlargest(2).sum() - x.nsmallest(2).sum()) / 24
                                             if len(x) >= 20 else np.nan)
    day.index = pd.to_datetime(day.index)
    w = day.resample("W-SUN").mean()
    return w[w.index <= END]


# the tables

def falls(P):
    F = cliffs.falls(np.log(P.clip(lower=.1))).set_index("series")
    F["break"] = pd.to_datetime(F["break"])
    return F


def around(s, t, weeks=26):
    """mean of the weeks before t, or after if there are none"""
    s = s.dropna()
    b = s[(s.index < t) & (s.index >= t - pd.Timedelta(weeks=weeks))]
    return b.mean() if len(b) else s[(s.index >= t) & (s.index < t + pd.Timedelta(weeks=weeks))].mean()


def line(counts, t):
    """straight line between the counts around t, with the counts"""
    c = counts.dropna().sort_index()
    lo, hi = c[c.index <= t], c[c.index > t]
    if not len(lo):
        return np.nan, np.nan, hi.iloc[0] if len(hi) else np.nan
    if not len(hi):
        return np.nan, lo.iloc[-1], np.nan
    w = (t - lo.index[-1]) / (hi.index[0] - lo.index[-1])
    return lo.iloc[-1] + w * (hi.iloc[0] - lo.iloc[-1]), lo.iloc[-1], hi.iloc[0]


def kind(s):
    return "both ways" if s.startswith(("FCR-N", "FCR DK1", "FCR DE", "FCR EE", "FCR LV", "FCR LT")) else "one way"


def zone(s):
    a = s.split()[-1]
    if a in ZONES or a == "GB":
        return a
    return {"SE": "SE3"}.get(a)


def region(s):
    a = s.split()[-1]
    return {"GB": "Britain", "DE": "Germany", "EE": "Baltic states", "LV": "Baltic states", "LT": "Baltic states", "FI": "Finland",
            "DK1": "Denmark", "DK2": "Denmark"}.get(a, "Norway" if a.startswith("NO") else "Sweden")


def reach():
    """one small request to every source first: a refused one stops the run in a minute, not half an hour in"""
    day = {"periodStart": "202611010000", "periodEnd": "202611020000"}
    checks = {"svk": (SVK_XLSX, None), "svk open data": (SVK_MFRR, None), "neso": (NESO["gb_dyn_2021.csv"], None),
              "planning database": (REPD, None), "regelleistung": (f"{RL}/resultsoverview", {"date": "2026-11-02", "exportFormat": "xlsx",
                                                                                          "market": "CAPACITY", "productTypes": "FCR"}),
              "market register": (MASTR, None), "elexon": ("https://data.elexon.co.uk/bmrs/api/v1/datasets/MID",
                                                           {"from": "2026-11-01T00:00Z", "to": "2026-11-01T06:00Z", "format": "json"}),
              "entso-e": (ENTSOE, {"securityToken": os.environ["ENTSOE_TOKEN"], "documentType": "A44", "in_Domain": ZONES["DE"],
                                   "out_Domain": ZONES["DE"], **day}),
              "fingrid": (fingrid.URL.format(329), {"pageSize": 1})}
    bad = []
    for name, (url, params) in checks.items():
        try:
            h = {"x-api-key": fingrid.key()} | UA if name == "fingrid" else UA
            with requests.get(url, params=params, headers=h, timeout=60, stream=True) as r:
                if r.status_code != 200:
                    bad.append(f"{name} {r.status_code}")
        except requests.RequestException as e:
            bad.append(f"{name} {type(e).__name__}")
    if bad:
        raise SystemExit("cannot reach: " + ", ".join(bad))
    print("every source answers", flush=True)


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    reach()
    W = pd.read_csv(CL / "weekly.csv", index_col=0, parse_dates=True)
    Fn = pd.read_csv(CL / "falls.csv", parse_dates=["break"]).set_index("series")
    bought = pd.read_csv(CL / "bought.csv", index_col=0, parse_dates=True)
    Ps, Vs = sweden_mfrr()
    Pf, Vf = finland_mfrr()
    Pg, Vg, gb_fleet = britain()
    Pb, Vb = baltic()
    Pd, Vd, de_fleet = germany()
    print("prices in", flush=True)
    P = pd.concat([Ps, Pf, Pg, Pb, Pd], axis=1, sort=True)
    V = pd.concat([Vs, Vf, Vg, Vb, Vd], axis=1, sort=True)
    Fo = falls(P)
    F = pd.concat([Fn[["break", "clear", "before", "after", "fall", "weeks to halfway"]], Fo[["break", "clear", "before", "after", "fall", "weeks to halfway"]]])
    F.insert(0, "region", [region(s) for s in F.index])
    F.round(4).to_csv(OUT / "falls.csv", index_label="series")

    # battery counts against MW bought, sweden and finland
    se, (fi, need) = sweden_batteries(), finland_batteries()
    first = {d: Fo[Fo.index.str.match(rf"mFRR {d} SE\d") & Fo.clear]["break"].min() for d in ("up", "down")}   # first swedish zone to fall
    markets = {f"{p} SE": (se[p], bought[f"{p} SE"], Fn.loc[f"{p} SE", "break"]) for p in ("FCR-N", "FCR-D up", "FCR-D down")}
    markets |= {f"mFRR {d} SE": (se[f"mFRR {d}"], V[f"mFRR {d} SE"], first[d]) for d in ("up", "down")}
    rows, at = [], []
    for m, (cnt, b, br) in markets.items():
        for t, v in cnt.dropna().items():
            q = around(b, t)
            if pd.notna(q):
                rows.append({"market": m, "date": t.date(), "batteries": v, "bought": q, "cover": v / q, "fallen": bool(t >= br)})
        mid, lo, hi = line(cnt, br)
        q = around(b, br)
        at.append({"market": m, "region": "Sweden", "fell": br.date(), "counted": "approved for the product, yearly",
                   "batteries": mid, "bought": q, "cover": mid / q, "cover last count": lo / q, "cover next count": hi / q})
    for p in ("FCR-N", "FCR-D up"):
        m, br = f"{p} FI", Fn.loc[f"{p} FI", "break"]
        for t, v in fi[p].dropna().items():
            q = need.loc[min(t.year, need.index.max()), p]
            rows.append({"market": m, "date": t.date(), "batteries": v, "bought": q, "cover": v / q, "fallen": bool(t >= br)})
        mid, lo, hi = line(fi[p], br)
        q = need.loc[min(br.year, need.index.max()), p]
        at.append({"market": m, "region": "Finland", "fell": br.date(), "counted": "approved for the product, year end",
                   "batteries": mid, "bought": q, "cover": mid / q, "cover last count": lo / q, "cover next count": hi / q})
    C = pd.DataFrame(rows)
    C.round(3).to_csv(OUT / "counts.csv", index=False)

    # britain: the whole fleet, from the planning database
    fw = gb_fleet.resample("W-SUN").last().ffill()
    dyn = [f"{s} GB" for s in ("DCL", "DCH", "DML", "DMH", "DRL", "DRH")]
    for s in dyn:
        if not Fo.loc[s, "clear"]:
            continue
        br = Fo.loc[s, "break"]
        fl = fw[fw.index <= br].iloc[-1]
        q, allq = around(V[s], br), sum(around(V[d], br) for d in dyn if V[d].dropna().index.min() < br)
        at.append({"market": s, "region": "Britain", "fell": br.date(), "counted": "all batteries, planning database",
                   "batteries": fl, "bought": q, "cover": fl / q, "cover all dynamic services": fl / allq})
    cap = Pg["DCL GB"][(Pg["DCL GB"] >= 16.5) & (Pg.index < Fo.loc["DCL GB", "break"])].index   # weeks at the 17 cap
    capped = (fw.reindex(cap, method="ffill") / Vg["DCL GB"].reindex(cap)).dropna()
    A = pd.DataFrame(at)
    A.round(3).to_csv(OUT / "at_falls.csv", index=False)
    pd.DataFrame({"weeks at the cap": [len(capped)], "cover low": [capped.min()], "cover high": [capped.max()],
                  "last week at the cap": [capped.index.max().date()]}).round(3).to_csv(OUT / "britain_cap.csv", index=False)

    # what a battery gives up, per zone
    G = pd.DataFrame({z: give_up(entsoe_zone(z)) for z in ZONES} | {"GB": give_up(britain_da())})
    G.round(3).to_csv(OUT / "give_up.csv", index_label="week")
    print("day-ahead in", flush=True)

    # reserve price against it, around each fall and over the last 52 weeks
    allp = pd.concat([W, P], axis=1, sort=True)
    allp = allp.loc[:, ~allp.columns.duplicated()]
    rows = []
    for s in allp:
        z = zone(s)
        if z is None or s not in F.index:
            continue
        p, g = allp[s].dropna(), G[z]
        p = p[p.index <= END]
        o = g.reindex(p.index)
        r = {"series": s, "region": region(s), "zone": z, "kind": kind(s), "clear": bool(F.loc[s, "clear"])}
        if r["clear"]:
            br = F.loc[s, "break"]
            bef, aft = (p.index < br) & (p.index >= br - pd.Timedelta(weeks=26)), p.index >= br
            r |= {"fell": br.date(), "price before": p[bef].mean(), "give-up before": o[bef].mean(),
                  "price after": p[aft].mean(), "give-up after": o[aft].mean(), "weeks after": int(aft.sum())}
        last = p.index >= END - pd.Timedelta(weeks=52)
        r |= {"price now": p[last].mean(), "give-up now": o[last].mean()}
        rows.append(r)
    R = pd.DataFrame(rows)
    for k in ("before", "after", "now"):
        R[f"ratio {k}"] = R[f"price {k}"] / R[f"give-up {k}"]
    R.round(3).to_csv(OUT / "ratio.csv", index=False)

    # germany by year
    fcr_v = V["FCR DE"]
    years = []
    for y in range(2019, END.year + 1):
        a, b = pd.Timestamp(y, 7 if y == 2019 else 1, 1), pd.Timestamp(y, 12, 31)
        sel = (P.index >= a) & (P.index <= b)
        fl = de_fleet[(de_fleet.index >= a) & (de_fleet.index <= b)].mean()
        years.append({"year": y, "FCR price": P.loc[sel, "FCR DE"].mean(), "give-up": G.loc[(G.index >= a) & (G.index <= b), "DE"].mean(),
                      "aFRR up price": P.loc[sel, "aFRR up DE"].mean(), "aFRR down price": P.loc[sel, "aFRR down DE"].mean(),
                      "batteries": fl, "FCR bought": fcr_v[(fcr_v.index >= a) & (fcr_v.index <= b)].mean(),
                      "aFRR bought": V.loc[(V.index >= a) & (V.index <= b), ["aFRR up DE", "aFRR down DE"]].mean().mean()})
    D = pd.DataFrame(years)
    D["FCR ratio"] = D["FCR price"] / D["give-up"]
    D["FCR cover"] = D.batteries / D["FCR bought"]
    D.round(3).to_csv(OUT / "germany.csv", index=False)
    de_fleet.round(1).to_csv(OUT / "germany_batteries.csv", index_label="month", header=["mw"])
    gb_fleet.resample("MS").last().ffill().round(1).to_csv(OUT / "britain_batteries.csv", index_label="month", header=["mw"])
    P.round(4).to_csv(OUT / "weekly.csv", index_label="week")   # for src/hazard.py
    V.round(3).to_csv(OUT / "bought.csv", index_label="week")

    pd.set_option("display.width", 220)
    print(C.round(2).to_string(index=False))
    print(A.round(2).to_string(index=False))
    print(D.round(2).to_string(index=False))
    f = R[R.clear]
    print(f"{len(f)} clear falls: ratio before {f['ratio before'].median():.2f}, after {f['ratio after'].median():.2f}")


if __name__ == "__main__":
    main()
