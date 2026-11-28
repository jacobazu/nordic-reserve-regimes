"""What each forecast is worth to a battery: 1 MW / 2 MWh in DK1, DK2, SE3, SE4 and NO2.
At 07:15 on D-1 the battery picks its reserve MW per hour from the forecast (day-ahead guessed as D-1's price), then
trades day-ahead on D's real prices around those reserves. Paid real prices. Writes results/<dir>/battery.csv and
battery_days.csv.gz
    python src/battery.py explore
"""
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import lil_matrix

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

PAY_AS_CLEARED = True   # reserve paid the clearing price, the battery bids 0 and is always taken
POWER, ENERGY, SOC0 = 1.0, 2.0, 1.0
ETA = np.sqrt(0.9)      # one way
ENDURANCE = {"FCR": 0.5, "FCR-N": 1.0, "FCR-D up": 1 / 3, "FCR-D down": 1 / 3,
             "aFRR up": 1.0, "aFRR down": 1.0, "mFRR up": 1.0}   # hours of full power the soc has to hold
SIDE = {"FCR": "both", "FCR-N": "both", "FCR-D up": "up", "FCR-D down": "down",
        "aFRR up": "up", "aFRR down": "down", "mFRR up": "up"}
NORDIC = [("FCR-N", "SE3"), ("FCR-D up", "SE3"), ("FCR-D down", "SE3")]   # one nordic price
AREAS = {"DK1": [("FCR", "DK1"), ("aFRR up", "DK1"), ("aFRR down", "DK1"), ("mFRR up", "DK1")],
         "DK2": NORDIC + [("aFRR up", "DK2"), ("aFRR down", "DK2"), ("mFRR up", "DK2")],
         "SE3": NORDIC + [("aFRR up", "SE3"), ("aFRR down", "SE3")],
         "SE4": NORDIC + [("aFRR up", "SE4"), ("aFRR down", "SE4")],
         "NO2": [("aFRR up", "NO2"), ("aFRR down", "NO2")]}


def day_ahead(area):
    """hourly day-ahead, danish date x hour"""
    a = pd.read_csv(RAW / "Elspotprices.csv.gz", usecols=["HourUTC", "PriceArea", "SpotPriceEUR"])
    b = pd.read_csv(RAW / "DayAheadPrices.csv.gz", usecols=["TimeUTC", "PriceArea", "DayAheadPriceEUR"])
    a, b = a[a.PriceArea == area], b[b.PriceArea == area]
    x = pd.concat([pd.DataFrame({"t": pd.to_datetime(a.HourUTC, utc=True), "p": a.SpotPriceEUR}),
                   pd.DataFrame({"t": pd.to_datetime(b.TimeUTC, utc=True), "p": b.DayAheadPriceEUR})])
    x["t"] = x.t.dt.floor("h")
    x = x.groupby("t").p.mean().reset_index()   # 15 min from oct 2025: hour mean
    local = x.t.dt.tz_convert("Europe/Copenhagen")
    x["date"], x["hour"] = local.dt.tz_localize(None).dt.normalize(), local.dt.hour
    return x.groupby(["date", "hour"]).p.mean().unstack().reindex(columns=range(24))


class LP:
    """one day: c, d, s (24 each) then r (24 per product). built once, only prices and bounds change"""

    def __init__(self, products):
        self.k = len(products)
        n = 72 + 24 * self.k
        self.n = n
        C, D, S = 0, 24, 48
        R = [72 + 24 * j for j in range(self.k)]
        up = [j for j, p in enumerate(products) if SIDE[p] in ("up", "both")]
        dn = [j for j, p in enumerate(products) if SIDE[p] in ("down", "both")]
        e = np.array([ENDURANCE[p] for p in products])
        # soc: s_h - s_h-1 - eta c_h + d_h / eta = 0, s_-1 = soc0, s_23 = soc0
        Aeq = lil_matrix((25, n))
        beq = np.zeros(25)
        for h in range(24):
            Aeq[h, S + h] = 1
            if h:
                Aeq[h, S + h - 1] = -1
            else:
                beq[h] = SOC0
            Aeq[h, C + h] = -ETA
            Aeq[h, D + h] = 1 / ETA
        Aeq[24, S + 23] = 1
        beq[24] = SOC0
        # power and energy, energy held at the start and the end of each hour
        A = lil_matrix((24 * 6, n))
        b = np.zeros(24 * 6)
        i = 0
        for h in range(24):
            A[i, D + h] = 1
            for j in up:
                A[i, R[j] + h] = 1
            b[i] = POWER; i += 1
            A[i, C + h] = 1
            for j in dn:
                A[i, R[j] + h] = 1
            b[i] = POWER; i += 1
            for s_idx in (S + h, S + h - 1 if h else None):
                # up: sum r e - s <= 0, down: sum r e + s <= energy
                if s_idx is None:
                    for j in up:
                        A[i, R[j] + h] = e[j]
                    b[i] = SOC0; i += 1
                    for j in dn:
                        A[i, R[j] + h] = e[j]
                    b[i] = ENERGY - SOC0; i += 1
                else:
                    A[i, s_idx] = -1
                    for j in up:
                        A[i, R[j] + h] = e[j]
                    i += 1
                    A[i, s_idx] = 1
                    for j in dn:
                        A[i, R[j] + h] = e[j]
                    b[i] = ENERGY; i += 1
        self.Aeq, self.beq, self.A, self.b = Aeq.tocsr(), beq, A.tocsr(), b
        self.R = R

    def solve(self, da, res, r_fixed=None):
        """da 24, res k x 24 (nan = can't sell). returns (r k x 24, c - d per hour)"""
        cost = np.zeros(self.n)
        cost[:24] = np.nan_to_num(da)           # charging costs da
        cost[24:48] = -np.nan_to_num(da)        # discharging earns it
        lo, hi = np.zeros(self.n), np.ones(self.n)
        hi[48:72] = ENERGY
        hi[:48] = np.where(np.isnan(np.r_[da, da]), 0, POWER)
        for j in range(self.k):
            sl = slice(self.R[j], self.R[j] + 24)
            if r_fixed is not None:
                lo[sl] = hi[sl] = r_fixed[j]
            else:
                cost[sl] = -np.nan_to_num(res[j])
                hi[sl] = np.where(np.isnan(res[j]), 0, POWER)
        out = linprog(cost, A_ub=self.A, b_ub=self.b, A_eq=self.Aeq, b_eq=self.beq,
                      bounds=np.column_stack([lo, hi]), method="highs")
        if out.status != 0:
            return None
        x = out.x
        return np.array([x[self.R[j]:self.R[j] + 24] for j in range(self.k)]), x[:24] - x[24:48]


def run(job):
    folder, area = job
    t0 = time.time()
    prods = AREAS[area]
    fc = {}
    for prod, a in prods:
        f = folder / f"forecasts_{prod.replace(' ', '_')}_{a}.csv.gz"
        if f.exists():
            fc[prod] = pd.read_csv(f, parse_dates=["date"]).set_index(["date", "hour"])
    prods = [p for p, _ in prods if p in fc]
    models = None
    for p in prods:
        m = [c for c in fc[p].columns if c != "real" and not c.startswith("spike chance")]
        models = m if models is None else [x for x in models if x in m]
    da = day_ahead(area)
    days = sorted(set.union(*[set(fc[p].index.get_level_values(0)) for p in prods]))
    lp = LP(prods)

    # every product and column as days x 24 arrays, looked up by row number
    pos = {d: i for i, d in enumerate(days)}
    full = pd.MultiIndex.from_product([days, range(24)], names=["date", "hour"])
    arr = {p: {c: fc[p][c].reindex(full).to_numpy(float).reshape(len(days), 24) for c in ["real"] + models}
           for p in prods}

    def grid(p, col, d):
        return arr[p][col][pos[d]]

    rows = []
    for d in days:
        if d not in da.index or d - pd.Timedelta(days=1) not in da.index:
            continue
        real_da = da.loc[d].to_numpy(float)
        guess_da = da.loc[d - pd.Timedelta(days=1)].to_numpy(float)
        guess_da = np.where(np.isnan(guess_da), np.nanmean(guess_da), guess_da)
        real = np.array([grid(p, "real", d) for p in prods])
        if np.isnan(real).all():
            continue

        def earn(r, net):
            return float(np.nansum(np.where(np.isnan(real), 0, real) * r) - np.nansum(np.nan_to_num(real_da) * net))

        # perfect foresight and day-ahead only
        x = lp.solve(real_da, real)
        if x is not None:
            rows.append({"area": area, "model": "perfect foresight", "date": d, "eur": earn(*x)})
        x = lp.solve(real_da, None, r_fixed=np.zeros((len(prods), 24)))
        if x is not None:
            rows.append({"area": area, "model": "day-ahead only", "date": d, "eur": earn(*x)})
        for m in models:
            f = np.array([grid(p, m, d) for p in prods])
            if (np.isnan(f).all(1) & ~np.isnan(real).all(1)).any():   # sold that day but no forecast: left out
                continue
            f = np.where(np.isnan(real), np.nan, f)   # nothing bought: can't sell it
            x = lp.solve(guess_da, f)
            if x is None:
                continue
            x = lp.solve(real_da, None, r_fixed=np.where(np.isnan(real), 0, x[0]))
            if x is not None:
                rows.append({"area": area, "model": m, "date": d, "eur": earn(*x)})
    print(f"{area}: {len(days)} days, {len(prods)} products, {time.time() - t0:.0f}s", flush=True)
    return rows


def main():
    folder = ROOT / "results" / (sys.argv[1] if len(sys.argv) > 1 else "explore")
    with Pool(len(AREAS)) as pool:
        res = pool.map(run, [(folder, a) for a in AREAS], chunksize=1)
    dd = pd.DataFrame([r for x in res for r in x])
    dd.to_csv(folder / "battery_days.csv.gz", index=False)
    out = []
    for area, g in dd.groupby("area"):
        w = g.pivot_table(index="date", columns="model", values="eur")
        common = w.drop(columns=["TabPFN"], errors="ignore").dropna()   # days every model has
        for m in w.columns:
            if m == "TabPFN":   # every 7th day only: its own days
                c = w[[m, "perfect foresight"]].dropna()
                out.append({"area": area, "model": m, "days": len(c), "days own": len(c), "eur": c[m].sum(),
                            "eur per MW-year": c[m].sum() / max(len(c), 1) * 365,
                            "share of perfect foresight": c[m].sum() / c["perfect foresight"].sum()})
                continue
            eur = common[m].sum()
            out.append({"area": area, "model": m, "days": len(common), "days own": int(w[m].notna().sum()),
                        "eur": eur, "eur per MW-year": eur / max(len(common), 1) * 365,
                        "share of perfect foresight": eur / common["perfect foresight"].sum()})
    s = pd.DataFrame(out)
    s.round(3).to_csv(folder / "battery.csv", index=False)
    print(s.pivot_table(index="model", columns="area", values="eur per MW-year").round(0).to_string())
    print(s.pivot_table(index="model", columns="area", values="share of perfect foresight").round(3).to_string())
    print(s.groupby("area")["days"].first().to_string())


if __name__ == "__main__":
    main()
