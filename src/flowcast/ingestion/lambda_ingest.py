"""
AWS Lambda: the daily ingestion step of the pipeline (daily_update + upload_to_s3, in the cloud).

WHAT IT DOES (once a day, started by EventBridge Scheduler)
  1. Reads what it needs from S3 (the newest copy of each):
       - the USGS series list and the site -> grid square map (which series / squares to pull)
       - the current combined USGS and weather files (2020 to the last run)
  2. Pulls the last LOOKBACK_DAYS (30) from USGS and Open-Meteo, the same pull
     daily_update.py does on a laptop (it calls the same functions).
  3. Merges: old combined file + new pull; for any day that appears twice the
     NEW value wins (picks up USGS corrections and Open-Meteo's improved recent days).
  4. Writes back to S3, same folders upload_to_s3.py uses, so nothing downstream changes:
       raw/usgs/daily_updates/<date>/<date>.csv            exactly what USGS sent today
       raw/usgs/daily_values/<date>/usgs_daily_2020_present.csv
       raw/usgs/active_sites/<date>/usgs_active_sites.csv
       raw/openmeteo/daily_updates/<date>/<date>.csv       exactly what Open-Meteo sent today
       raw/openmeteo/daily_weather/<date>/weather_daily_2020_present.csv
  5. ONLY if both sources succeeded, writes the marker
       raw/_ready/<date>/_READY.json
     That file is the record that the day's data arrived complete (both sources).

If one source fails, the other is still saved, no marker is written, and the
Lambda reports an error (it shows up red in CloudWatch). Running it again the
same day is safe: it just replaces that day's files.

The backfills are NOT part of this. Their output is already in S3; this only adds days.

LAMBDA SETTINGS (see deploy/ingest/README.md)
    Handler: set by the Dockerfile   Memory: 2048 MB   Timeout: 15 min   Ephemeral storage: 1024 MB
    Environment variables: S3_BUCKET_NAME, API_USGS_PAT
    Role: flowcast-lambda-role

TEST ON A LAPTOP (uses your .env, really reads/writes S3, makes today's files):
    python -m src.flowcast.ingestion.lambda_ingest
"""

import json
import os
import tempfile
import time

import pandas as pd
import requests

from src.flowcast import storage
from src.flowcast.ingestion import daily_update
from src.flowcast.ingestion import usgs_backfill as usgs
from src.flowcast.ingestion import weather_backfill as weather

READY_FOLDER = "raw/_ready"
WORK_DIR = os.path.join(tempfile.gettempdir(), "flowcast")  # /tmp/flowcast on Lambda (the only writable disk)


def _write_csv(df, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    df.to_csv(path, index=False)
    return path


# ---------------------------------------------------------------- USGS
def merge_usgs(old, new):
    """Old combined file + new pull. Newest value wins for a repeated series/day."""
    df = pd.concat([old.drop(columns=["variable"], errors="ignore"), new], ignore_index=True)
    df = df.drop_duplicates(subset=["time_series_id", "time"], keep="last")
    df["variable"] = df["parameter_code"].map(usgs.PARAMETERS) + "_" + df["statistic_id"].map(usgs.STATISTICS)
    return df.sort_values(["monitoring_location_id", "variable", "time"]).reset_index(drop=True)


def run_usgs(start, today):
    series = storage.read_dataset("usgs_daily_series", dtype=usgs.TEXT_COLUMNS)
    old = storage.read_dataset("usgs_daily", dtype=usgs.TEXT_COLUMNS)

    print(f"USGS: pulling {start} to today for {series['time_series_id'].nunique()} series...")
    new = daily_update.pull_usgs_recent(series, start)
    print(f"  got {len(new):,} rows ({new['time'].min()} to {new['time'].max()})")

    combined = merge_usgs(old, new)
    if len(combined) < len(old):  # merging can only add rows; fewer means something is badly wrong
        raise RuntimeError(f"USGS merge shrank the data ({len(old):,} -> {len(combined):,} rows); not saving.")

    # write_active_sites() reads the full site list from its usual local path
    sites_all = storage.read_dataset("usgs_sites_all", dtype={"monitoring_location_id": str})
    _write_csv(sites_all, usgs.SITES_FILE)

    storage.upload_file(_write_csv(new, os.path.join(usgs.UPDATE_DIR, f"{today}.csv")), "raw/usgs/daily_updates")
    storage.upload_file(_write_csv(combined, usgs.COMBINED_FILE), storage.DATASETS["usgs_daily"][1])
    usgs.write_active_sites(combined)
    storage.upload_file(usgs.ACTIVE_SITES_FILE, storage.DATASETS["usgs_active_sites"][1])

    return {"new_rows": len(new), "total_rows": len(combined), "last_date": combined["time"].max()}


# ------------------------------------------------------------- weather
def merge_weather(old, new):
    df = pd.concat([old, new], ignore_index=True)
    df = df.drop_duplicates(subset=["cell_id", "date"], keep="last")
    return df.sort_values(["cell_id", "date"]).reset_index(drop=True)


def run_weather(start, end, today):
    mapping = storage.read_dataset("weather_cell_map", dtype={"monitoring_location_id": str, "cell_id": str})
    old = storage.read_dataset("weather_daily", dtype={"cell_id": str})

    print(f"\nWeather: pulling {start} to {end} for {mapping['cell_id'].nunique()} grid squares...")
    new = daily_update.pull_weather_recent(mapping, start, end)
    print(f"  got {len(new):,} rows")

    combined = merge_weather(old, new)
    if len(combined) < len(old):
        raise RuntimeError(f"Weather merge shrank the data ({len(old):,} -> {len(combined):,} rows); not saving.")

    storage.upload_file(_write_csv(new, os.path.join(weather.UPDATE_DIR, f"{today}.csv")), "raw/openmeteo/daily_updates")
    storage.upload_file(_write_csv(combined, weather.COMBINED_FILE), storage.DATASETS["weather_daily"][1])

    return {"new_rows": len(new), "total_rows": len(combined), "last_date": combined["date"].max()}


# ------------------------------------------------------------- handler
def handler(event=None, context=None):
    os.makedirs(WORK_DIR, exist_ok=True)
    os.chdir(WORK_DIR)  # the scripts use relative paths like data/...; on Lambda only /tmp is writable

    start, end = daily_update.window()
    today = time.strftime("%Y-%m-%d")
    result = {"run_date": today, "pulled_from": start}

    for name, job in (("usgs", lambda: run_usgs(start, today)),
                      ("weather", lambda: run_weather(start, end, today))):
        try:
            result[name] = job()
        except (usgs.DataRetrievalError, weather.DailyLimitReached, requests.RequestException,
                RuntimeError, KeyError, ValueError) as e:
            print(f"  {name.upper()} FAILED: {type(e).__name__}: {e}")
            result[name] = {"error": f"{type(e).__name__}: {e}"}

    ok = all("error" not in result[k] for k in ("usgs", "weather"))
    if not ok:
        print(json.dumps(result, indent=2))
        # Raising makes the run count as FAILED in CloudWatch, and lets the scheduler retry.
        raise RuntimeError(f"Daily ingest incomplete: {json.dumps(result)}")

    os.makedirs("data", exist_ok=True)
    marker = os.path.join("data", "_READY.json")
    with open(marker, "w") as f:
        json.dump(result, f, indent=2)
    storage.upload_file(marker, READY_FOLDER)  # -> raw/_ready/<date>/_READY.json  (today's data is complete)

    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    handler()
