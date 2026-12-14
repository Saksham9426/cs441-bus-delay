"""Load the raw logger files into flat tables (vehicles, departures, weather)."""
import glob, gzip, json, sys, zipfile
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "data"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "tables"
OUT.mkdir(parents=True, exist_ok=True)

# unzip the GTFS feed saved on the first day (stop locations and names)
GTFS = HERE.parent / "gtfs"
if not (GTFS / "stops.txt").exists():
    zipfile.ZipFile(sorted(glob.glob(str(DATA / "gtfs" / "google_transit_*.zip")))[0]).extractall(GTFS)


def read(kind):
    for f in sorted(glob.glob(str(DATA / "20*" / f"{kind}*.jsonl.gz"))):
        try:
            with gzip.open(f, "rt", encoding="utf-8") as fh:
                for line in fh:
                    yield json.loads(line)
        except (EOFError, OSError):
            continue


veh = []
for r in read("vehicles"):
    t = r["logged_at"]
    for v in r["response"].get("vehicles", []):
        tr = v.get("trip") or {}
        loc = v.get("location") or {}
        veh.append((t, v.get("vehicle_id"), tr.get("trip_id"), tr.get("route_id"), tr.get("block_id"),
                    tr.get("direction"), loc.get("lat"), loc.get("lon"), v.get("previous_stop_id"),
                    v.get("next_stop_id"), v.get("last_updated")))
veh = pd.DataFrame(veh, columns=["logged_at", "vehicle_id", "trip_id", "route_id", "block_id", "direction",
                                 "lat", "lon", "prev_stop", "next_stop", "last_updated"])
veh["logged_at"] = pd.to_datetime(veh["logged_at"], utc=True)
veh["last_updated"] = pd.to_datetime(veh["last_updated"], utc=True)
veh = veh.drop_duplicates(["vehicle_id", "last_updated", "trip_id"])
veh.to_parquet(OUT / "vehicles.parquet")

dep = []
for r in read("departures"):
    t = r["logged_at"]
    for d in r["response"].get("departures", []):
        tr = d.get("trip") or {}
        rt = d.get("route") or {}
        dep.append((t, r.get("stop_id"), d.get("stop_id"), tr.get("trip_id"), tr.get("route_id"),
                    rt.get("route_short_name"), d.get("headsign"), tr.get("direction"), tr.get("block_id"),
                    d.get("vehicle_id"), d.get("is_monitored"), d.get("scheduled"), d.get("expected")))
dep = pd.DataFrame(dep, columns=["logged_at", "parent_stop", "stop_id", "trip_id", "route_id", "route_short",
                                 "headsign", "direction", "block_id", "vehicle_id", "is_monitored",
                                 "scheduled", "expected"])
for c in ["logged_at", "scheduled", "expected"]:
    dep[c] = pd.to_datetime(dep[c], utc=True)
dep.to_parquet(OUT / "departures.parquet")

wx = []
for r in read("weather"):
    c = r["response"].get("current", {})
    wx.append({"logged_at": r["logged_at"], **{k: c.get(k) for k in
               ["temperature_2m", "precipitation", "rain", "snowfall", "snow_depth", "wind_speed_10m", "weather_code"]}})
wx = pd.DataFrame(wx)
wx["logged_at"] = pd.to_datetime(wx["logged_at"], utc=True)
wx.sort_values("logged_at").to_parquet(OUT / "weather.parquet")
print(f"vehicles {len(veh):,} rows | departures {len(dep):,} rows | weather {len(wx):,} rows")
print("vehicle time range", veh.logged_at.min(), veh.logged_at.max())
