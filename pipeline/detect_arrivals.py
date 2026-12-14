"""Work out when each bus actually reached each logged stop, from its GPS pings."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
T = HERE / "tables"
G = HERE.parent / "gtfs"
veh = pd.read_parquet(T / "vehicles.parquet")
dep = pd.read_parquet(T / "departures.parquet")
stops = pd.read_csv(G / "stops.txt", dtype=str)
stops["stop_lat"] = stops.stop_lat.astype(float)
stops["stop_lon"] = stops.stop_lon.astype(float)
targets = sorted(dep.stop_id.dropna().unique())
pos = stops.set_index("stop_id").loc[targets, ["stop_lat", "stop_lon"]]


def meters(lat1, lon1, lat2, lon2):
    k = 111320.0
    return np.hypot((lat1 - lat2) * k, (lon1 - lon2) * k * np.cos(np.radians(40.11)))


veh = veh.dropna(subset=["trip_id", "last_updated"]).sort_values(["vehicle_id", "last_updated"])
veh["svc_day"] = veh.last_updated.dt.tz_convert("America/Chicago").dt.date
rows = []
for (vid, trip, day), g in veh.groupby(["vehicle_id", "trip_id", "svc_day"], sort=False):
    nxt = g.next_stop.to_numpy()
    t = g.last_updated.to_numpy(); lat = g.lat.to_numpy(); lon = g.lon.to_numpy()
    for s in set(nxt) & set(targets):
        idx = np.where(nxt == s)[0]
        j = idx[-1]                                        # last ping still heading to s
        if j + 1 >= len(nxt):
            continue                                       # never saw it pass s
        i = j + 1                                          # first ping after passing s
        slat, slon = pos.loc[s]
        d = meters(lat[idx[0]: i + 1], lon[idx[0]: i + 1], slat, slon)
        close = np.where(d <= 30)[0]
        if len(close):
            arr = t[idx[0] + close[0]]; method = "within_30m"; width = 0.0
        else:
            da = meters(lat[j], lon[j], slat, slon); db = meters(lat[i], lon[i], slat, slon)
            frac = da / (da + db) if (da + db) > 0 else 0.5
            arr = t[j] + (t[i] - t[j]) * frac; method = "interpolated"
            width = (t[i] - t[j]) / np.timedelta64(1, "s")
        rows.append((vid, trip, s, pd.Timestamp(arr), method, width))

arr = pd.DataFrame(rows, columns=["vehicle_id", "trip_id", "stop_id", "actual", "method", "bracket_s"])
arr["actual"] = pd.to_datetime(arr["actual"], utc=True)

# scheduled time and MTD's final expected time for each (trip, stop, scheduled time) in the departures log
dep = dep.sort_values("logged_at")
last = dep.groupby(["trip_id", "stop_id", "scheduled"]).agg(
    route_id=("route_id", "first"), route_short=("route_short", "first"),
    headsign=("headsign", "first"), direction=("direction", "first"), block_id=("block_id", "first"),
    mtd_last_expected=("expected", "last"), mtd_last_seen=("logged_at", "last"),
    ever_monitored=("is_monitored", "max")).reset_index()
lab = last.merge(arr, on=["trip_id", "stop_id"], how="inner")
lab["delay_min"] = (lab.actual - lab.scheduled).dt.total_seconds() / 60
lab = lab[(lab.delay_min > -10) & (lab.delay_min < 45)]       # same trip id on other days is far away
lab = lab.sort_values("delay_min", key=abs).drop_duplicates(["trip_id", "stop_id", "scheduled"])
lab["label_vs_mtd_s"] = (lab.actual - lab.mtd_last_expected).dt.total_seconds()
lab.to_parquet(T / "arrivals.parquet")

print(f"arrivals detected: {len(arr):,}; matched to scheduled trips at our stops: {len(lab):,}")
print(lab.method.value_counts().to_string())
print("bracket width (s) for interpolated:", lab.loc[lab.method == 'interpolated', 'bracket_s'].describe().round(1).to_dict())
lab["day"] = lab.scheduled.dt.tz_convert("America/Chicago").dt.date
print(lab.groupby("day").size().to_string())
print("delay minutes:", lab.delay_min.describe().round(2).to_dict())
m = lab[lab.ever_monitored]
print("label minus MTD final expected (s), monitored trips:",
      m.label_vs_mtd_s.describe().round(1).to_dict(), " median abs:", round(m.label_vs_mtd_s.abs().median(), 1))
