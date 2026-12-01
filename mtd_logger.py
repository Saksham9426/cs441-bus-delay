"""
CS 441 final project: CUMTD bus data logger.

Polls MTD's developer API and saves every raw response, so nothing is lost
even if we later change how we parse it.

  every 30 s : getvehicles            -> GPS position of every bus
  every 60 s : getdeparturesbystop    -> MTD's expected times at our stops (pt=60)
  every 15 min: Open-Meteo current weather for Champaign
  once at start (and daily): MTD GTFS schedule zip + stop list

Usage (Windows, from this folder):
  1. Put your MTD API key in a file called key.txt next to this script.
  2. python mtd_logger.py --find-stops      (prints the stop IDs it will use)
  3. python mtd_logger.py                   (runs until you stop it with Ctrl+C)

Data goes to ./data/YYYY-MM-DD/*.jsonl.gz (one JSON record per line).
"""
import argparse
import datetime as dt
import gzip
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
BASE = "https://developer.mtd.org/api/v2.2/json/"
GTFS_URL = "https://developer.mtd.org/gtfs/google_transit.zip"
WEATHER_URL = ("https://api.open-meteo.com/v1/forecast?latitude=40.1106&longitude=-88.2272"
               "&current=temperature_2m,precipitation,rain,snowfall,snow_depth,wind_speed_10m,weather_code"
               "&timezone=America%2FChicago")

# Busy campus stops on the 22 Illini / 12 Teal / 13 Silver corridors.
# Each entry is matched against MTD's stop names (case-insensitive, all words must appear).
STOP_QUERIES = [
    "Illini Union",
    "Green Wright",
    "Transit Plaza",
    "Krannert Center",
    "Wright Chalmers",
    "Goodwin Main",
    "PAR",
    "Lincoln Square",
]
MAX_STOPS = 10          # 120 (vehicles) + 60 * stops must stay under 1000 requests/hour
VEHICLE_EVERY = 30
DEPARTURE_EVERY = 60
WEATHER_EVERY = 15 * 60
GTFS_EVERY = 24 * 3600


def now():
    return dt.datetime.now().astimezone()


def log(msg):
    line = f"[{now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(HERE / "logger_status.txt", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def read_key():
    key = os.environ.get("MTD_API_KEY", "").strip()
    if not key and (HERE / "key.txt").exists():
        key = (HERE / "key.txt").read_text(encoding="utf-8").strip()
    if not key:
        sys.exit("No API key found. Put your MTD key in key.txt next to this script.")
    return key


def get(url, timeout=20):
    req = urllib.request.Request(url, headers={"User-Agent": "cs441-bus-delay-project"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def mtd(method, key, **params):
    params["key"] = key
    url = BASE + method + "?" + urllib.parse.urlencode(params)
    body = json.loads(get(url).decode("utf-8"))
    status = body.get("status", {})
    if isinstance(status, dict) and status.get("code") not in (None, 200):
        raise RuntimeError(f"MTD status {status.get('code')}: {status.get('msg')}")
    return body


RUN_TAG = ""


def save(kind, record):
    t = now()
    folder = DATA / f"{t:%Y-%m-%d}"
    folder.mkdir(parents=True, exist_ok=True)
    rec = {"logged_at": t.isoformat(), **record}
    name = f"{kind}_{RUN_TAG}.jsonl.gz" if RUN_TAG else f"{kind}.jsonl.gz"
    with gzip.open(folder / name, "at", encoding="utf-8") as f:
        f.write(json.dumps(rec, separators=(",", ":")) + "\n")


def find_stops(key, verbose=True):
    body = mtd("getstops", key)
    stops = body.get("stops", [])
    chosen = []
    for q in STOP_QUERIES:
        words = q.lower().split()
        hits = [s for s in stops
                if all(w in re.findall(r"[a-z0-9]+", s.get("stop_name", "").lower()) for w in words)]
        if hits:
            s = hits[0]
            chosen.append({"query": q, "stop_id": s.get("stop_id"), "stop_name": s.get("stop_name")})
        elif verbose:
            print(f"  (no match for '{q}')")
    chosen = chosen[:MAX_STOPS]
    (HERE / "stops_used.json").write_text(json.dumps(chosen, indent=2), encoding="utf-8")
    with gzip.open(HERE / "all_stops.json.gz", "wt", encoding="utf-8") as f:
        json.dump(body, f)
    if verbose:
        print("Stops that will be logged:")
        for c in chosen:
            print(f"  {c['stop_id']:<12} {c['stop_name']}")
    return [c["stop_id"] for c in chosen]


def save_gtfs():
    t = now()
    path = DATA / "gtfs" / f"google_transit_{t:%Y-%m-%d}.zip"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_bytes(get(GTFS_URL, timeout=120))
        log(f"saved GTFS schedule ({path.stat().st_size // 1024} KB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--find-stops", action="store_true", help="only print the stops that will be logged")
    ap.add_argument("--minutes", type=float, default=0, help="stop after this many minutes (0 = run forever)")
    ap.add_argument("--tag", default="", help="suffix for this run's data files (used by the GitHub Actions runs)")
    args = ap.parse_args()
    global RUN_TAG
    RUN_TAG = args.tag
    end_time = time.time() + args.minutes * 60 if args.minutes else None

    key = read_key()
    try:
        stop_ids = find_stops(key, verbose=True)
    except urllib.error.HTTPError as e:
        sys.exit(f"MTD API refused the request (HTTP {e.code}). Check that key.txt has the right key.")
    if args.find_stops:
        return
    if not stop_ids:
        sys.exit("No stops matched. Check the stop names in STOP_QUERIES.")

    log(f"logger started: {len(stop_ids)} stops, vehicles every {VEHICLE_EVERY}s, departures every {DEPARTURE_EVERY}s")
    next_vehicle = next_dep = next_weather = next_gtfs = 0.0
    counts = {"vehicles": 0, "departures": 0, "weather": 0, "errors": 0}
    last_report = time.time()

    while end_time is None or time.time() < end_time:
        t = time.time()
        try:
            if t >= next_gtfs:
                next_gtfs = t + GTFS_EVERY
                save_gtfs()
            if t >= next_vehicle:
                next_vehicle = t + VEHICLE_EVERY
                save("vehicles", {"response": mtd("getvehicles", key)})
                counts["vehicles"] += 1
            if t >= next_dep:
                next_dep = t + DEPARTURE_EVERY
                for sid in stop_ids:
                    try:
                        save("departures", {"stop_id": sid, "response": mtd("getdeparturesbystop", key, stop_id=sid, pt=60)})
                        counts["departures"] += 1
                    except Exception as e:
                        counts["errors"] += 1
                        log(f"departures {sid} failed: {e}")
            if t >= next_weather:
                next_weather = t + WEATHER_EVERY
                save("weather", {"response": json.loads(get(WEATHER_URL).decode("utf-8"))})
                counts["weather"] += 1
        except KeyboardInterrupt:
            raise
        except Exception as e:
            counts["errors"] += 1
            log(f"request failed (will retry): {e}")
            time.sleep(10)

        if time.time() - last_report >= 600:
            log(f"ok - last 10 min: {counts}")
            counts = {k: 0 for k in counts}
            last_report = time.time()
        time.sleep(1)
    log(f"run finished after {args.minutes:g} minutes")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log("logger stopped by user")
