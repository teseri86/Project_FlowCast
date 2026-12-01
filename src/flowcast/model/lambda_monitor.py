"""
AWS Lambda: daily model health check (the "monitoring" step of the pipeline).

Every morning, after the daily ingestion, it asks: "over the last 30 days, how often were the
models right?" It can answer now because the river readings for those days have since arrived.

FOR EACH MODEL (high water 1 day ahead, drought 7 days ahead), for every gauge and every recent day:
    1. Rebuild the model's inputs for that day exactly like the API does (predict.build_inputs),
       using the data in S3 (river readings + the weather that actually fell).
    2. Ask the model yes/no.
    3. Compare with what actually happened on the day it was predicting.

SENDS TO CLOUDWATCH (namespace "FlowCast"; alarms watch these):
    Accuracy        (Model = high_water / drought)  share of gauge-days it got right, 0-1
    Caught          (Model = ...)                   share of real high-water / drought days it flagged
                                                    (only sent when there were some)
    DaysChecked     (Model = ...)                   how many gauge-days were graded
    DataAgeDays                                     days since the newest river reading in S3
                                                    (catches a broken daily ingestion)

Also saves the details to S3: processed/monitoring/<today>/model_health.csv

NOTE: it uses the rain that actually fell, not the forecast the app had at the time, so it measures
the models themselves (like the "perfect forecast" test), not the weather forecast.

LAMBDA SETTINGS (deploy/app/README.md)
    Image: flowcast-app, CMD src.flowcast.model.lambda_monitor.handler
    Memory 3008 MB, timeout 15 min. Env: S3_BUCKET_NAME. Role: flowcast-lambda-role
    (needs cloudwatch:PutMetricData)
"""

import os
import time

# Lambda's clock runs on UTC, so after 7 p.m. Eastern "today" would already be tomorrow.
# Use Charlotte's time instead (Eastern, with daylight saving; this rule needs no time-zone files).
os.environ["TZ"] = "EST5EDT,M3.2.0,M11.1.0"
time.tzset()

import json
import tempfile
from datetime import date

import boto3
import numpy as np
import pandas as pd

from src.flowcast.api import predict
from src.flowcast.storage import read_dataset, upload_file

EVAL_DAYS = 30
NAMESPACE = "FlowCast"
VARIABLE = {"streamflow": "streamflow_cfs_mean", "gauge_height": "gauge_height_ft_mean"}


def actual_labels(levels, ruler_gauge, settings):
    """What really happened each day: is_high / is_drought, scored like training."""
    full = pd.DataFrame({"date": pd.date_range(levels["date"].min(), levels["date"].max())})
    lv = full.merge(levels, on="date", how="left")
    lv["level_7d"] = lv["level_value"].rolling(settings["smooth_days"], min_periods=5).mean().round(6)
    lv = predict.score_days(lv, ruler_gauge, settings)
    high = lv["hw_score"] >= settings["high_pct"]
    lv["is_high"] = high.astype(float).where(lv["hw_score"].notna())
    lv["is_drought"] = ((lv["dry_score"] < settings["low_pct"]) & ~high).astype(float).where(lv["dry_score"].notna())
    return lv.set_index("date")


def grade_gauge(gid, bundle, ruler, usgs, weather, sites, cells, last_river_day):
    """One row per (model, day) for one gauge: predicted vs actual."""
    settings = bundle["scoring"]
    ruler_gauge = ruler[ruler["monitoring_location_id"] == gid]
    if ruler_gauge.empty:
        return []
    measure = ruler_gauge["measure"].iloc[0]
    start = last_river_day - pd.Timedelta(days=EVAL_DAYS + 7 + predict.HISTORY_DAYS + 10)
    lv = usgs[(usgs["monitoring_location_id"] == gid) & (usgs["variable"] == VARIABLE[measure])
              & (usgs["date"] >= start)][["date", "value"]].rename(columns={"value": "level_value"})
    if lv["level_value"].notna().sum() < 30:
        return []
    cell = cells.loc[cells["monitoring_location_id"] == gid, "cell_id"]
    site = sites[sites["monitoring_location_id"] == gid]
    if cell.empty or site.empty:
        return []
    w = weather[(weather["cell_id"] == cell.iloc[0]) & (weather["date"] >= start)]
    drainage = float(pd.to_numeric(site["drainage_area"], errors="coerce").iloc[0])

    actual = actual_labels(lv, ruler_gauge, settings)
    rows = []
    for name, m in bundle["models"].items():
        label = "is_high" if name == "high_water" else "is_drought"
        h = m["horizon_days"]
        # the last EVAL_DAYS days whose answer day is already known
        day0s = pd.date_range(last_river_day - pd.Timedelta(days=EVAL_DAYS + h - 1), last_river_day - pd.Timedelta(days=h))
        for day0 in day0s:
            truth = actual[label].get(day0 + pd.Timedelta(days=h), np.nan)
            if pd.isna(truth) or pd.isna(actual["level_value"].get(day0, np.nan)):
                continue
            window = lv[(lv["date"] > day0 - pd.Timedelta(days=predict.HISTORY_DAYS)) & (lv["date"] <= day0)]
            x, _, _ = predict.build_inputs(window, w, drainage, settings, ruler_gauge, day0)
            row = pd.DataFrame([{c: x.get(c, np.nan) for c in m["features"]}]).fillna(m["fill_values"])
            prob = float(m["model"].predict_proba(row)[:, 1][0])
            rows.append({"model": name, "gauge": gid, "day0": day0.date().isoformat(),
                         "for_date": (day0 + pd.Timedelta(days=h)).date().isoformat(),
                         "predicted": int(prob >= m["cutoff"]), "actual": int(truth)})
    return rows


def summarize(detail):
    out = {}
    for name, g in detail.groupby("model"):
        yes = g["actual"] == 1
        out[name] = {"days_checked": int(len(g)),
                     "accuracy": float((g["predicted"] == g["actual"]).mean()),
                     "real_events": int(yes.sum()),
                     "caught": float(g.loc[yes, "predicted"].mean()) if yes.any() else None,
                     "false_alarms": int(((g["predicted"] == 1) & ~yes).sum())}
    return out


def handler(event=None, context=None):
    os.chdir(tempfile.gettempdir())
    bundle, ruler = predict.load_final()
    usgs = read_dataset("usgs_daily", dtype={"monitoring_location_id": str},
                        usecols=["monitoring_location_id", "variable", "time", "value"])
    usgs["date"] = pd.to_datetime(usgs["time"])
    weather = read_dataset("weather_daily", dtype={"cell_id": str})
    weather["date"] = pd.to_datetime(weather["date"])
    sites = read_dataset("usgs_active_sites", dtype={"monitoring_location_id": str})
    cells = read_dataset("weather_cell_map", dtype={"monitoring_location_id": str, "cell_id": str})

    last_river_day = usgs.loc[usgs["value"].notna(), "date"].max()
    data_age = (pd.Timestamp(date.today()) - last_river_day).days
    print(f"Newest river reading: {last_river_day.date()} ({data_age} days old)")

    rows = []
    for gid in bundle["trained_on"]["gauges"]:
        rows += grade_gauge(gid, bundle, ruler, usgs, weather, sites, cells, last_river_day)
    detail = pd.DataFrame(rows, columns=["model", "gauge", "day0", "for_date", "predicted", "actual"])
    summary = summarize(detail)

    metrics = [{"MetricName": "DataAgeDays", "Value": data_age, "Unit": "Count"}]
    for name, s in summary.items():
        dims = [{"Name": "Model", "Value": name}]
        metrics.append({"MetricName": "Accuracy", "Dimensions": dims, "Value": s["accuracy"], "Unit": "None"})
        metrics.append({"MetricName": "DaysChecked", "Dimensions": dims, "Value": s["days_checked"], "Unit": "Count"})
        if s["caught"] is not None:
            metrics.append({"MetricName": "Caught", "Dimensions": dims, "Value": s["caught"], "Unit": "None"})
    boto3.client("cloudwatch").put_metric_data(Namespace=NAMESPACE, MetricData=metrics)

    path = os.path.join(tempfile.gettempdir(), "model_health.csv")
    detail.to_csv(path, index=False)
    upload_file(path, "processed/monitoring")

    result = {"newest_river_day": last_river_day.date().isoformat(), "data_age_days": data_age,
              "model_trained_through": bundle["trained_on"]["last_day"], "models": summary}
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    handler()
