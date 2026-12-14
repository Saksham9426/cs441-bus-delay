"""Build one training example per (labeled arrival, horizon).

For horizon h, the prediction time is t = scheduled - h minutes, and every
feature only uses data logged at or before t.
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TABLES = os.path.join(HERE, "tables")
GTFS = os.path.join(HERE, "..", "gtfs")
HORIZONS = [15, 30, 45]
TZ = "America/Chicago"


def meters(lat1, lon1, lat2, lon2):
    r = 6371000.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = p2 - p1, np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def asof(left, right, left_on, right_on, by, tol=None, exact=True):
    """merge_asof that keeps the original row order of `left`."""
    left = left.reset_index().sort_values(left_on)
    right = right.sort_values(right_on)
    out = pd.merge_asof(left, right, left_on=left_on, right_on=right_on, by=by,
                        tolerance=tol, allow_exact_matches=exact, direction="backward")
    return out.sort_values("index").set_index("index")


def main():
    arr = pd.read_parquet(os.path.join(TABLES, "arrivals.parquet"))
    dep = pd.read_parquet(os.path.join(TABLES, "departures.parquet"))
    veh = pd.read_parquet(os.path.join(TABLES, "vehicles.parquet"),
                          columns=["block_id", "trip_id", "last_updated", "lat", "lon"])
    wx = pd.read_parquet(os.path.join(TABLES, "weather.parquet"))
    stops = pd.read_csv(os.path.join(GTFS, "stops.txt"), usecols=["stop_id", "stop_lat", "stop_lon"])

    arr = arr.dropna(subset=["delay_min"]).reset_index(drop=True)
    arr["route_short"] = arr.route_short.astype(str)
    arr["svc_day"] = arr.scheduled.dt.tz_convert(TZ).dt.strftime("%Y-%m-%d")

    rows = []
    for h in HORIZONS:
        e = arr.copy()
        e["horizon"] = h
        e["t"] = e.scheduled - pd.Timedelta(minutes=h)
        rows.append(e)
    ex = pd.concat(rows, ignore_index=True)

    # 1) MTD's live estimate for this trip at this stop, as of t
    d = dep[["logged_at", "trip_id", "stop_id", "scheduled", "expected", "is_monitored"]].copy()
    d["key"] = d.trip_id + "|" + d.stop_id + "|" + d.scheduled.astype("int64").astype(str)
    d = d.drop(columns=["trip_id", "stop_id", "scheduled"])
    ex["key"] = ex.trip_id + "|" + ex.stop_id + "|" + ex.scheduled.astype("int64").astype(str)
    ex = asof(ex, d, "t", "logged_at", "key", tol=pd.Timedelta(minutes=5))
    ex["mtd_delay"] = (ex.expected - ex.scheduled).dt.total_seconds() / 60
    ex["mtd_monitored"] = ex.is_monitored.astype(float)
    ex = ex.drop(columns=["logged_at", "expected", "is_monitored", "key"])

    # 2) where the bus that will run this trip (same block) is at t
    v = veh.dropna(subset=["block_id", "last_updated"]).rename(columns={"trip_id": "veh_trip"})
    ex = asof(ex, v, "t", "last_updated", "block_id", tol=pd.Timedelta(minutes=3))
    ex = ex.merge(stops, on="stop_id", how="left")
    ex["veh_dist_km"] = meters(ex.lat, ex.lon, ex.stop_lat, ex.stop_lon) / 1000
    ex["veh_on_trip"] = (ex.veh_trip == ex.trip_id).astype(float)
    ex.loc[ex.lat.isna(), "veh_on_trip"] = np.nan
    ex["veh_seen"] = ex.lat.notna().astype(float)
    ex = ex.drop(columns=["last_updated", "lat", "lon", "veh_trip", "stop_lat", "stop_lon"])

    # 3) delays of earlier buses (known by t; one minute margin for detection)
    a = arr[["stop_id", "route_short", "actual", "delay_min"]].sort_values("actual").copy()
    a["known_at"] = a.actual + pd.Timedelta(minutes=1)
    g = a.groupby(["stop_id", "route_short"]).delay_min
    a["prev3_same_stop"] = g.transform(lambda s: s.rolling(3, min_periods=1).mean())
    s1 = a[["stop_id", "route_short", "known_at", "delay_min", "prev3_same_stop"]].rename(
        columns={"delay_min": "prev_same_stop", "known_at": "prev_same_stop_at"})
    ex = asof(ex, s1, "t", "prev_same_stop_at", ["stop_id", "route_short"], tol=pd.Timedelta(hours=2))
    ex["prev_same_stop_age"] = (ex.t - ex.prev_same_stop_at).dt.total_seconds() / 60
    ex = ex.drop(columns=["prev_same_stop_at"])

    r = a.sort_values("known_at").copy()
    r["prev5_route"] = r.groupby("route_short").delay_min.transform(lambda s: s.rolling(5, min_periods=1).mean())
    r = r[["route_short", "known_at", "prev5_route"]].rename(columns={"known_at": "prev_route_at"})
    ex = asof(ex, r, "t", "prev_route_at", "route_short", tol=pd.Timedelta(hours=1))
    ex = ex.drop(columns=["prev_route_at"])

    al = a[["known_at", "delay_min"]].sort_values("known_at").copy()
    al["prev10_all"] = al.delay_min.rolling(10, min_periods=1).mean()
    al = al[["known_at", "prev10_all"]]
    ex = asof(ex, al, "t", "known_at", None, tol=pd.Timedelta(minutes=30))
    ex = ex.drop(columns=["known_at"])

    # 4) weather at t
    w = wx.drop_duplicates("logged_at").rename(columns={"logged_at": "wx_at"})
    ex = asof(ex, w, "t", "wx_at", None, tol=pd.Timedelta(hours=2))
    ex = ex.drop(columns=["wx_at"])

    # 5) calendar features
    loc = ex.scheduled.dt.tz_convert(TZ)
    ex["hour"] = loc.dt.hour
    ex["minute_of_day"] = loc.dt.hour * 60 + loc.dt.minute
    ex["dow"] = loc.dt.dayofweek
    ex["weekend"] = (ex.dow >= 5).astype(int)

    ex = ex.reset_index(drop=True)
    ex.to_parquet(os.path.join(TABLES, "examples.parquet"))
    print(len(ex), "examples")
    print(ex.groupby("horizon")[["mtd_delay", "veh_dist_km", "prev_same_stop", "prev5_route", "temperature_2m"]]
          .apply(lambda g: g.notna().mean().round(3)))


if __name__ == "__main__":
    main()
