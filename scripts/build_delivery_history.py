# scripts/build_delivery_history.py
# Create data/training/delivery_history.csv by joining ops logs with Open-Meteo historical weather.

from pathlib import Path
import pandas as pd
import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[1]
OPS_CSV = ROOT / "data" / "ops" / "operations.csv"
CITIES_CSV = ROOT / "data" / "logistics" / "cities.csv"
OUT_CSV = ROOT / "data" / "training" / "delivery_history.csv"
TZ = "Europe/Berlin"

def nearest_hour_index(times, target):
    """
    Return index of the timestamp in `times` (Series or DatetimeIndex)
    that is closest to `target`. Works with pandas 2.x.
    """
    idx = pd.DatetimeIndex(times)  # safe even if `times` is a Series
    # Make sure target is comparable (tz-aware). Our pipeline localizes to TZ elsewhere,
    # but this keeps it robust if target comes in naive for any reason.
    if getattr(target, "tzinfo", None) is None:
        target = target.tz_localize(TZ)
    else:
        try:
            target = target.tz_convert(idx.tz)
        except Exception:
            pass
    diffs_ns = np.abs((idx - target).asi8)  # nanosecond int64 differences
    return int(diffs_ns.argmin())

def fetch_open_meteo_hourly(lat: float, lon: float, start_date: str, end_date: str, tz: str) -> pd.DataFrame:
    base = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,   # YYYY-MM-DD
        "end_date": end_date,       # YYYY-MM-DD
        "hourly": ",".join([
            "precipitation",
            "wind_speed_10m",
            "apparent_temperature",
            "visibility"
        ]),
        "timezone": tz
    }
    r = requests.get(base, params=params, timeout=30)
    r.raise_for_status()
    data = r.json()
    if "hourly" not in data or "time" not in data["hourly"]:
        return pd.DataFrame()
    h = pd.DataFrame(data["hourly"])
    h["time"] = pd.to_datetime(h["time"]).dt.tz_localize(tz)
    h = h.rename(columns={
        "precipitation": "precip",
        "wind_speed_10m": "wind",
        "apparent_temperature": "feels_like"
    })
    return h[["time", "precip", "wind", "feels_like", "visibility"]]

def main():
    if not OPS_CSV.exists():
        raise FileNotFoundError(f"Missing: {OPS_CSV}")
    if not CITIES_CSV.exists():
        raise FileNotFoundError(f"Missing: {CITIES_CSV}")

    ops = pd.read_csv(OPS_CSV)
    cities = pd.read_csv(CITIES_CSV)

    # parse datetimes (as Europe/Berlin local)
    for col in ["scheduled_departure","actual_departure","scheduled_arrival","actual_arrival"]:
        if col in ops.columns:
            ops[col] = (
                pd.to_datetime(ops[col], errors="coerce")
                .dt.tz_localize(TZ, nonexistent="shift_forward", ambiguous="NaT")
            )

    # reference time for weather lookup: prefer actual_arrival
    ops["ref_time"] = (
        ops.get("actual_arrival").fillna(ops.get("scheduled_arrival"))
           .fillna(ops.get("actual_departure"))
           .fillna(ops.get("scheduled_departure"))
    )
    ops = ops.dropna(subset=["ref_time","src_city","dst_city"]).copy()

    # delay label (minutes); if arrivals missing -> 0
    arr_ok = ops.get("actual_arrival").notna() & ops.get("scheduled_arrival").notna()
    ops["delay_minutes"] = np.where(
        arr_ok,
        (ops["actual_arrival"] - ops["scheduled_arrival"]).dt.total_seconds() / 60.0,
        0.0
    )
    ops["delay_minutes"] = ops["delay_minutes"].clip(lower=0).round(0)

    # destination coordinates
    city_latlon = cities.set_index("city")[["lat","lon"]]
    ops = ops.merge(city_latlon, left_on="dst_city", right_index=True, how="left")
    if ops["lat"].isna().any():
        missing = ops[ops["lat"].isna()]["dst_city"].unique().tolist()
        print(f"Warning: unknown dst_city(s) in cities.csv: {missing}")

    # one weather call per (city, date-range)
    ops["date_local"] = ops["ref_time"].dt.tz_convert(TZ).dt.floor("D")
    weather_rows = []

    for city, g in ops.groupby("dst_city"):
        lat = g["lat"].iloc[0]; lon = g["lon"].iloc[0]
        if pd.isna(lat) or pd.isna(lon):
            continue
        start = g["date_local"].min().strftime("%Y-%m-%d")
        end   = (g["date_local"].max() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")  # inclusive
        wx = fetch_open_meteo_hourly(lat, lon, start, end, TZ)
        if wx.empty:
            print(f"Warning: no weather for {city} [{start}..{end}]")
            continue
        for idx, row in g.iterrows():
            rt = row["ref_time"].tz_convert(TZ)
            j = nearest_hour_index(wx["time"], rt)
            wr = wx.iloc[j]
            weather_rows.append({
                "row_id": idx,
                "precip": float(wr["precip"]) if pd.notna(wr["precip"]) else np.nan,
                "wind": float(wr["wind"]) if pd.notna(wr["wind"]) else np.nan,
                "feels_like": float(wr["feels_like"]) if pd.notna(wr["feels_like"]) else np.nan,
                "visibility": float(wr["visibility"]) if pd.notna(wr["visibility"]) else np.nan
            })

    wx_df = pd.DataFrame(weather_rows).set_index("row_id")
    ops = ops.join(wx_df, how="left")

    out = ops[["ref_time","src_city","dst_city","precip","wind","feels_like","visibility","delay_minutes"]].copy()
    out = out.rename(columns={"ref_time": "date"})
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_CSV, index=False)
    print(f"✅ Wrote {OUT_CSV} ({len(out)} rows)")

if __name__ == "__main__":
    main()
