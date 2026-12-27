"""PV production records from PVOutput, one file per system and day.

PVOutput does not allow the records to be redistributed, so each reader
downloads them with their own account. Reading the history of another system
needs an account with donation mode. Create the API key in the account
settings of pvoutput.org and set

    export PVOUTPUT_API_KEY=...        the key
    export PVOUTPUT_SYSTEM_ID=...      the id of your own system

    python -m pvf.data.pvoutput [plant ...]

The API gives one day per request and allows 300 requests per hour in donation
mode, so the six systems take about 20 hours. Days already on disk are skipped
and the script waits when the hourly limit is reached.
"""
from __future__ import annotations

import os
import sys
import time

import pandas as pd
import requests

from pvf import config

URL = "https://pvoutput.org/service/r2/getstatus.jsp"
FIELDS = ["date", "time", "energy_gen", "energy_eff", "inst_power", "avg_power", "normalised",
          "energy_cons", "power_cons", "temperature", "voltage"]


def folder(plant: int):
    return config.data_dir("raw", "pvoutput", str(plant))


def session() -> requests.Session:
    try:
        key, system = os.environ["PVOUTPUT_API_KEY"], os.environ["PVOUTPUT_SYSTEM_ID"]
    except KeyError as exc:
        raise SystemExit(f"set {exc.args[0]} first, see the top of pvf/data/pvoutput.py") from None
    s = requests.Session()
    s.headers.update({"X-Pvoutput-Apikey": key, "X-Pvoutput-SystemId": system, "X-Rate-Limit": "1"})
    return s


def wait(headers, now=time.time, sleep=time.sleep):
    """Sleep until the hourly allowance is renewed."""
    reset = float(headers.get("X-Rate-Limit-Reset", now() + 3600))
    pause = min(max(reset - now(), 0) + 5, 3700)
    print(f"hourly limit reached, waiting {pause / 60:.0f} min", flush=True)
    sleep(pause)


def fetch_day(s: requests.Session, plant: int, day: pd.Timestamp, tries: int = 5) -> str:
    """The records of one day, one per line; empty when the system sent nothing."""
    q = {"d": f"{day:%Y%m%d}", "h": 1, "asc": 1, "limit": 288, "sid1": plant}
    for k in range(tries):
        try:
            r = s.get(URL, params=q, timeout=60)
        except (requests.ConnectionError, requests.Timeout):
            time.sleep(30 * (k + 1))
            continue
        if r.status_code == 200:
            if r.headers.get("X-Rate-Limit-Remaining") == "0":
                wait(r.headers)
            return "\n".join(r.text.strip().split(";")) + "\n"
        if r.status_code == 400 and "No status found" in r.text:
            return ""
        if r.status_code == 403 and "xceeded" in r.text:
            wait(r.headers)
        elif r.status_code in (401, 403):
            raise SystemExit(f"PVOutput refused the request: {r.text.strip()}")
        else:
            time.sleep(30 * (k + 1))
    raise RuntimeError(f"no answer for system {plant} on {day:%Y-%m-%d}")


def download(plants: list[int]):
    from pvf.data import targets
    s, meta = session(), targets.metadata()
    for plant in plants:
        days = pd.date_range(meta[str(plant)]["first_day"], config.load()["targets"]["last_day"])
        folder(plant).mkdir(parents=True, exist_ok=True)
        todo = [d for d in days if not (folder(plant) / f"{d:%Y%m%d}.csv").exists()]
        print(f"{plant}: {len(days)} days, {len(todo)} to download", flush=True)
        for d in todo:
            text = fetch_day(s, plant, d)
            tmp = folder(plant) / f"{d:%Y%m%d}.part"
            tmp.write_text(text)
            tmp.replace(tmp.with_suffix(".csv"))


def read(plant: int) -> pd.DataFrame:
    """All records of one system, indexed by the time stamp as PVOutput gives it."""
    files = sorted(folder(plant).glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"no PVOutput records for {plant}, run: python -m pvf.data.pvoutput {plant}")
    rows = [line.split(",")[:len(FIELDS)] for f in files for line in f.read_text().splitlines() if line]
    df = pd.DataFrame(rows, columns=FIELDS)
    df.insert(0, "ts", pd.to_datetime(df.pop("date") + df.pop("time"), format="%Y%m%d%H:%M"))
    for c in FIELDS[2:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.drop_duplicates("ts").sort_values("ts").set_index("ts")


if __name__ == "__main__":
    download([int(p) for p in sys.argv[1:]] or config.load()["plants"])
