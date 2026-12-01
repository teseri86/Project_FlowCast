"""
AWS Lambda behind API Gateway: the FlowCast prediction API (what the Streamlit app calls).

It wraps predict.py - same models, same scoring, same live USGS + Open-Meteo data - and returns JSON.

ENDPOINTS (GET)
    /predict?address=600 E 4th St, Charlotte, NC     nearest gauge with a model (within 10 miles)
    /predict?lat=35.22&lon=-80.84                     same, from coordinates
    /predict?gauge=USGS-0212419274                     one gauge
    /gauges                                            every gauge that has a model (for the map)
    /health                                            model date and gauge count (quick "is it up?")

RESPONSE for /predict (all dates YYYY-MM-DD):
    {"gauge": {"id", "name", "miles_away", "latitude", "longitude"},
     "latest_complete_day", "latest_reading", "units", "hw_score", "dry_score",
     "high_water": {"answer": true/false, "for_date", "method", "past_test": {...}},
     "drought":    {"answer": true/false, "for_date", "method", "past_test": {...}},
     "summary": "plain-text version", "model_trained_through", "attribution"}
    Errors come back as {"error": "..."} with status 400 (bad request / nothing nearby) or 500.

LAMBDA SETTINGS (deploy/app/README.md)
    Image: flowcast-app, CMD src.flowcast.api.lambda_api.handler
    Memory 3008 MB, timeout 60 s. Env: S3_BUCKET_NAME, API_USGS_PAT. Role: flowcast-lambda-role
"""

import os
import time

# Lambda's clock runs on UTC, so after 7 p.m. Eastern "today" would already be tomorrow.
# Use Charlotte's time instead (Eastern, with daylight saving; this rule needs no time-zone files).
os.environ["TZ"] = "EST5EDT,M3.2.0,M11.1.0"
time.tzset()

import json
import traceback

import numpy as np
import pandas as pd

from src.flowcast.api import predict
from src.flowcast.storage import read_dataset

ATTRIBUTION = ("River data: USGS Water Data. Weather data by Open-Meteo.com (CC BY 4.0). "
               "Geocoding: U.S. Census Bureau. Not an official warning - see weather.gov and droughtmonitor.unl.edu.")

# Loaded once per Lambda container and reused by later requests (much faster after the first call).
_STATE = {}


def _load():
    if not _STATE:
        bundle, ruler = predict.load_final()
        sites = read_dataset("usgs_active_sites", dtype={"monitoring_location_id": str})
        _STATE.update(bundle=bundle, ruler=ruler, sites=sites)
    return _STATE["bundle"], _STATE["ruler"], _STATE["sites"]


def _plain(value):
    """numpy / pandas / date values -> things json can write."""
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if np.isnan(value) else round(float(value), 3)
    if hasattr(value, "isoformat"):
        return value.isoformat()[:10]
    return value


def _response(status, body):
    return {"statusCode": status,
            "headers": {"Content-Type": "application/json", "Access-Control-Allow-Origin": "*"},
            "body": json.dumps(_plain(body))}


def _format(result, gauge, bundle, miles):
    units = "cfs" if result["measure"] == "streamflow" else "ft"
    out = {"gauge": {"id": result["gauge"], "name": result["gauge_name"],
                     "miles_away": miles, "latitude": gauge.get("latitude"), "longitude": gauge.get("longitude")},
           "latest_complete_day": result["day0"], "latest_reading": result["latest_reading"], "units": units,
           "hw_score": result["hw_score"], "dry_score": result["dry_score"]}
    for name, a in result["answers"].items():
        out[name] = {"answer": a["answer"], "for_date": a["for_date"], "method": a["method"],
                     "past_test": bundle["models"][name].get("measured_accuracy")}
    out["summary"] = predict.describe(result, bundle, miles)
    out["model_trained_through"] = bundle["trained_on"]["last_day"]
    out["attribution"] = ATTRIBUTION
    return out


def predict_near(lat, lon, bundle, ruler):
    """Nearest gauge first; skip gauges with no recent readings (same rule as predict.py)."""
    candidates, closest = predict.nearest_gauges(lat, lon, bundle)
    if candidates.empty:
        raise ValueError(f"No gauge with a model within {predict.MAX_DISTANCE_MILES} miles "
                         f"(nearest is {closest:.1f} miles away).")
    skipped = []
    for _, gauge in candidates.iterrows():
        try:
            result = predict.predict_gauge(gauge, bundle, ruler)
        except ValueError as e:
            skipped.append(f"{gauge['monitoring_location_id']}: {e}")
            continue
        out = _format(result, gauge, bundle, float(gauge["miles"]))
        if skipped:
            out["skipped_gauges"] = skipped
        return out
    raise ValueError(f"None of the {len(candidates)} gauges within {predict.MAX_DISTANCE_MILES} miles "
                     f"has recent readings.")


def handle(path, params):
    bundle, ruler, sites = _load()
    path = "/" + path.strip("/").split("/")[-1] if path else "/"

    if path == "/health":
        return 200, {"status": "ok", "model_trained_through": bundle["trained_on"]["last_day"],
                     "gauges_with_model": len(bundle["trained_on"]["gauges"])}

    if path == "/gauges":
        cols = ["monitoring_location_id", "monitoring_location_name", "county_name", "latitude", "longitude"]
        modeled = sites[sites["monitoring_location_id"].isin(bundle["trained_on"]["gauges"])]
        return 200, {"gauges": modeled[[c for c in cols if c in modeled.columns]].to_dict("records")}

    if path == "/predict":
        if params.get("gauge"):
            gid = params["gauge"]
            if gid not in bundle["trained_on"]["gauges"]:
                return 400, {"error": f"{gid} has no model."}
            gauge = sites[sites["monitoring_location_id"] == gid].iloc[0]
            return 200, _format(predict.predict_gauge(gauge, bundle, ruler), gauge, bundle, None)
        if params.get("lat") and params.get("lon"):
            out = predict_near(float(params["lat"]), float(params["lon"]), bundle, ruler)
            return 200, out
        if params.get("address"):
            lat, lon, matched = predict.geocode(params["address"])
            out = predict_near(lat, lon, bundle, ruler)
            out = {"matched_address": matched, "latitude": lat, "longitude": lon, **out}
            return 200, out
        return 400, {"error": "Give one of: address=..., lat=...&lon=..., or gauge=..."}

    return 404, {"error": f"Unknown path {path}. Use /predict, /gauges or /health."}


def handler(event, context=None):
    event = event or {}
    path = event.get("rawPath") or event.get("path") or "/predict"
    params = event.get("queryStringParameters") or {}
    try:
        status, body = handle(path, params)
    except ValueError as e:                      # bad input or nothing nearby: the caller's problem
        status, body = 400, {"error": str(e)}
    except Exception as e:                       # anything else: ours. Full detail goes to CloudWatch.
        traceback.print_exc()
        status, body = 500, {"error": f"{type(e).__name__}: {e}"}
    print(json.dumps({"path": path, "params": params, "status": status}))
    return _response(status, body)
