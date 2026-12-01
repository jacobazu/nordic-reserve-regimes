"""Which day the live run forecasts now, and if it should run at all. Danish time, no packages needed.
Day D is forecast from 15:00 on D-2 (everything dated D-1 is out) until 06:30 on D-1.
    python src/gate.py [dry]      day, go and missed to GITHUB_OUTPUT. exit 1 if the last day was missed
"""
import os
import sys
from datetime import datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
OPEN, LAST = time(15, 0), time(6, 30)
END = datetime(2027, 5, 31).date()      # last day of the live test (RULES.md)
FCR_CUT, CUT = time(0, 25), time(7, 10)   # fcr-n/d auction closes 00:30 on D-1, the others 07:30


def now_dk():
    return datetime.now(ZoneInfo("Europe/Copenhagen")).replace(tzinfo=None)


def due(now):
    """the day to forecast, or in the pause 06:30-15:00 the day whose time just ran out"""
    return now.date() + timedelta(days=2 if now.time() >= OPEN else 1)


def is_open(now):
    return now.time() >= OPEN or now.time() < LAST


def counts(saved, D):
    """if a forecast for D saved at this time counts: (fcr-n and fcr-d, the other series)"""
    eve = datetime.combine(D - timedelta(days=1), time())   # 00:00 on D-1
    return saved < datetime.combine(eve, FCR_CUT), saved < datetime.combine(eve, CUT)


def check(now, saved, dry=False):
    D = due(now)
    if dry:
        return D, True, False
    if saved(D) or D > END:
        return D, False, False
    return D, is_open(now), not is_open(now)


def main():
    D, go, missed = check(now_dk(), lambda d: (ROOT / "forecasts" / "live" / f"{d}.csv.gz").exists(), "dry" in sys.argv)
    print(f"{now_dk():%d %b %H:%M} danish time, day {D}: run = {go}, missed = {missed}")
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write(f"day={D}\ngo={str(go).lower()}\n")
    if missed:
        print(f"::error::{D} was not saved in time and stays missing")
        sys.exit(1)


if __name__ == "__main__":
    main()
