# FlowCast

High-water and drought prediction for rivers and streams in Mecklenburg County, NC and 15 surrounding
NC/SC counties, built on USGS river readings and Open-Meteo weather, with a serverless AWS pipeline.

**Quick links:** [Get started](#get-started-train-the-demo-and-get-a-prediction-for-an-address) ·
[Web app](#web-app) · [Running on AWS](#running-on-aws) · [AWS setup guide](docs/aws_setup.md) ·
[Prediction API](#prediction-api) ·
[Code documentation](docs/documentation.md) · [Examples in bin/](bin/) · [License](LICENSE) ·
[Contact](#contact)

**Status:** prototype, running on AWS. Data ingestion (daily at 7:00 a.m. Eastern), SageMaker
retraining (weekly), the prediction API, daily model monitoring, email alerts and the Streamlit
[web app](#web-app) are live. FlowCast is **not** an official warning service; see
[Limitations](#limitations).

## What it predicts

For the USGS gauge nearest an address, FlowCast gives two yes/no answers:

| Answer | Question | Meaning of "yes" |
|---|---|---|
| **High water** | Will the river be in high water 1 day after the latest complete day of readings? | The daily level is in the top 10% of that gauge's history (any time of year) |
| **Drought** | Will the river be in drought 7 days after the latest complete day? | The 7-day average level is in the bottom 10% of that gauge's history *for that time of year* (within ±15 calendar days) |

If a day would be both, it counts as high water. "High water" means *unusually high for this river*,
not official flood stage.

**Timing:** USGS publishes a day's average after the day ends, so the latest complete day is usually
yesterday. Each answer is labeled with the date it is for (answers for a date that has already passed
are marked "already past").

## How it works

```
Address ─► US Census Geocoder ─► nearest gauge with a model (≤ 10 miles; skips gauges with no recent readings)
        ─► latest USGS readings + Open-Meteo recent weather and rain forecast
        ─► score today against the gauge's history ("ruler")  ─► two models ─► yes / no answers
```

1. **Ingestion** downloads USGS daily river readings and Open-Meteo daily weather (all gauges, all
   measures; nothing is filtered at download time) and stores them in S3. On AWS, a Lambda function
   adds the last 30 days every morning.
2. **Training data** turns each gauge's readings into two 0–100 scores compared against the gauge's own
   history, adds weather inputs, and labels each day.
3. **Model comparison** tests the models year by year (2017–2025+) against a "same as today" baseline.
4. **Final models** are trained on all years and saved, with everything needed to use them, to S3.
   On AWS, a SageMaker Training job retrains them weekly.
5. **Prediction** (`predict.py`) runs both models for one address or gauge. On AWS, it is served by a
   Lambda function behind API Gateway.
6. **Monitoring** grades the last 30 days of predictions every morning and raises CloudWatch alarms;
   when the models start missing real events (recall drops), retraining starts automatically.

## Project structure

```
src/flowcast/
  storage.py                     where every dataset lives, locally and in S3 (read_dataset / write_dataset)
  ingestion/
    pull_usgs.py                 builds the candidate USGS site list (rarely rerun)
    usgs_backfill.py             one-time: USGS daily values, 2020 to now
    weather_backfill.py          one-time: Open-Meteo weather, 2020 to now
    usgs_history_backfill.py     one-time: USGS daily values, 2007-2019
    weather_history_backfill.py  one-time: Open-Meteo weather, 2007-2019 (about 2 days: free-tier limit)
    daily_update.py              last 30 days of both sources (now run daily by lambda_ingest.py)
    upload_to_s3.py              uploads the raw data to S3 (one-time; the Lambda handles daily files)
    lambda_ingest.py             AWS Lambda: the daily update, reading and writing S3 directly
  model/
    build_training_data.py       scores, inputs and labels: one row per gauge per day
    compare_models.py            9-year test of baseline vs decision tree vs boosted trees
    train_final_models.py        trains and saves the two final models + the ruler (also the SageMaker job)
    lambda_retrain.py            AWS Lambda: starts a SageMaker Training job
    lambda_monitor.py            AWS Lambda: grades the last 30 days, sends results to CloudWatch
    validate_labels.py           LEGACY - checks the OLD labels against NWS flood stages / Drought Monitor
  api/
    predict.py                   address or gauge -> both answers
    lambda_api.py                AWS Lambda behind API Gateway: /predict, /gauges, /health
  geocoding/                     (empty - geocoding currently lives in api/predict.py)
deploy/
  ingest/                        Dockerfile + steps for the daily ingestion Lambda (image flowcast-ingest)
  app/                           Dockerfile + setup.sh for the API, retraining and monitoring (image flowcast-app)
bin/
  quickstart.py                  train both models on a small sample, then predict for an address - no keys or AWS
  run_pipeline.ps1 / .sh         the full pipeline in order (Windows / macOS-Linux)
  sample_data/                   3 gauges' streamflow, weather and series IDs, 2007 to Oct 2026 (for the quickstart)
docs/
  documentation.md               what every module and major function does
notebooks/
  eda_raw_data.ipynb             exploratory analysis; section 9 lists the design decisions
resources/                       USGS candidate site list
data/                            local data files (not in git)
app/                             Streamlit web app: address lookup, both answers, trend charts (runs on ECS Fargate)
tests/                           (not built yet)
```

## Setup

1. Clone the repository.
2. Create the environment (Python 3.12):
   ```
   conda create -n flowcast_env python=3.12 -y
   conda activate flowcast_env
   python -m pip install -r requirements.txt
   ```
3. Copy `.env.example` to `.env` and fill in your USGS token, AWS keys, and
   `S3_BUCKET_NAME=flowcast-pred-app-data`. Never commit `.env`.
4. For Jupyter, register the kernel:
   ```
   python -m pip install ipykernel
   python -m ipykernel install --user --name flowcast_env --display-name "Python (flowcast_env)"
   ```

## Get started: train the demo and get a prediction for an address

After the setup steps 1–2 above (no `.env`, API keys or AWS needed), from the repo root:
```
python bin/quickstart.py --address "600 E 4th St, Charlotte, NC"
```
(Or run `python bin/quickstart.py` and type an address when asked.) In about a minute it:

1. **Trains and tests** a decision tree and boosted trees on a small sample included in the repo
   (3 gauges: Briar Creek, Coddle Creek and the Catawba River, 2007 to Oct 2026), and prints how they did on
   2024 to Oct 2026 against "same as today".
2. **Trains the demo models** on all sample years and saves them to `bin/quickstart_output/`.
3. **Predicts for your address**, like the app: finds the nearest sample gauge, downloads its latest
   USGS readings and the Open-Meteo rain forecast, and prints both answers:
```
Address found: 600 E 4TH ST, CHARLOTTE, NC, 28202 (35.2215, -80.8378)

Gauge: BRIAR CREEK NEAR CHARLOTTE, NC (USGS-0214642825), 3.9 miles away
Latest complete day: ...  reading ... cfs  (... of past days; 7-day average ... at this time of year)
  High water on ...: no   [boosted model]
      in the sample test: caught about 67% of high water days; about 68% of its warnings were right
  Drought on ...: no   [boosted model]
      in the sample test: caught about 82% of drought days; about 67% of its warnings were right
```
The demo only knows the 3 sample gauges, so use an address in or near Charlotte, Davidson or Rock Hill.
No internet? Add `--offline` to replay a recent day from the sample. The full app
(`src/flowcast/api/predict.py` and the [prediction API](#prediction-api)) covers 85 gauges
(as of the Nov 30, 2026 training run).

## Running the pipeline

Run everything from the repo root in the `flowcast_env` terminal, with `python -m ...`.
Scripts read from S3 by default; add `--local` to use the local `data/` folder instead.

**1. One-time downloads** (already done for this project; all are safe to rerun and resume where they stopped):
```
python -m src.flowcast.ingestion.usgs_backfill
python -m src.flowcast.ingestion.weather_backfill
python -m src.flowcast.ingestion.usgs_history_backfill
python -m src.flowcast.ingestion.weather_history_backfill    # stops at the daily limit; rerun the next day
```
Add `--status` to any backfill to check progress without calling the API.

**2. Keeping the data current:** done automatically on AWS every morning by `flowcast-daily-ingest`
(see [Running on AWS](#running-on-aws)). **Do not run `daily_update` + `upload_to_s3` from a laptop
any more:** a laptop upload on the same day would replace the Lambda's files. To refresh only your local
copy, run `python -m src.flowcast.ingestion.daily_update` without uploading. After an AWS outage of more
than 30 days, raise `LOOKBACK_DAYS` in `daily_update.py`, rebuild the ingest image, and run it once.

**3. Models** (after new data, or when changing the design):
```
python -m src.flowcast.model.build_training_data    # ~1 min; optional (the next two rebuild it themselves)
python -m src.flowcast.model.compare_models         # ~25 min; the 9-year test
python -m src.flowcast.model.train_final_models     # ~1-2 min; saves the final models to S3
```

(All of these steps, in order: [`bin/run_pipeline.ps1`](bin/run_pipeline.ps1) or
[`bin/run_pipeline.sh`](bin/run_pipeline.sh). What each function does: [docs/documentation.md](docs/documentation.md).)

**4. A prediction:**
```
python -m src.flowcast.api.predict --address "600 E 4th St, Charlotte, NC"
python -m src.flowcast.api.predict --gauge USGS-0212419274
```

## Web app

**Current address:** [FlowCast Streamlit App][http://100.26.249.202/] (as of 2026-12-01)

Type an address in Mecklenburg County or the surrounding counties to get the nearest gauge's high-water
and drought answers, the latest reading, and trend charts of the last 30–365 days. The first lookup after
a quiet period can take up to 30 seconds while the API starts.

The app runs on ECS Fargate without a load balancer, to keep costs down, so **its address changes
whenever it is redeployed**. To get the current one, run `bash deploy/app/setup.sh app-url` in AWS
CloudShell. To run it locally against the live API: `pip install -r app/requirements.txt`, then
`streamlit run app/streamlit_app.py`.

## Running on AWS

Everything below runs in AWS region **us-east-1**, with S3 bucket `flowcast-pred-app-data`.
Nobody needs to run anything by hand day to day. **To build the whole pipeline in a new AWS account,
follow [docs/aws_setup.md](docs/aws_setup.md)**, which covers IAM roles, the bucket, the first data load,
and every deploy step in order.

```
7:00 a.m.   EventBridge Scheduler ─► Lambda flowcast-daily-ingest ─► S3 raw/ (+ raw/_ready/<date>/_READY.json)
7:30 a.m.   EventBridge Scheduler ─► Lambda flowcast-monitor ─► CloudWatch metrics ─► alarms ─► SNS email
Sun 8 a.m.  EventBridge Scheduler ─► Lambda flowcast-retrain ─► SageMaker Training job ─► S3 models/final/
caught < 50% two days running ─► CloudWatch alarm ─► email + flowcast-retrain (automatic fix)
any time    API Gateway flowcast-api ─► Lambda flowcast-predict ─► newest model + live USGS/Open-Meteo ─► JSON
```

| Piece | AWS service | Code | Image (ECR) |
|---|---|---|---|
| Daily ingestion | Lambda + EventBridge Scheduler | `src/flowcast/ingestion/lambda_ingest.py` | `flowcast-ingest` |
| Retraining | Lambda + SageMaker Training job | `src/flowcast/model/lambda_retrain.py`, `train_final_models.py` | `flowcast-app` |
| Prediction API | Lambda + API Gateway | `src/flowcast/api/lambda_api.py` | `flowcast-app` |
| Monitoring | Lambda + CloudWatch | `src/flowcast/model/lambda_monitor.py` | `flowcast-app` |
| Alerts | CloudWatch alarms + SNS topic `flowcast-alerts` | `deploy/app/setup.sh alerts` | |
| Web app | ECS Fargate | `app/` | `flowcast-streamlit` |

**Set up or update** (in AWS CloudShell, from the repo root):
- Ingestion: follow [`deploy/ingest/README.md`](deploy/ingest/README.md).
- API, retraining, monitoring and alerts: [`deploy/app/README.md`](deploy/app/README.md), using
  `bash deploy/app/setup.sh <step>`. After a code change: `git pull`, `bash deploy/app/setup.sh build`,
  then `bash deploy/app/setup.sh update`.
- Web app: `bash deploy/app/setup.sh streamlit` (after a change to `app/`, run it again).
- See everything at once: `bash deploy/app/setup.sh status`.

**IAM roles:** `flowcast-lambda-role` (Lambdas), `flowcast-scheduler-role` (EventBridge Scheduler),
the SageMaker execution role (training jobs), `flowcast-ecs-execution-role` and `flowcast-streamlit-role`
(web app). Team members are in the `flowcast-developers` group.

**Keys:** the USGS token is an environment variable on the Lambda functions, never in the repository.
Open-Meteo needs no key.

## Prediction API

Base address: `https://4lgodh4wy8.execute-api.us-east-1.amazonaws.com`

| Call | Returns |
|---|---|
| `GET /predict?address=600 E 4th St, Charlotte, NC` | the nearest gauge with a model (within 10 miles) and both answers |
| `GET /predict?lat=35.22&lon=-80.84` | the same, from coordinates |
| `GET /predict?gauge=USGS-02146409` | one gauge |
| `GET /history?gauge=USGS-02146409&days=90` | the last 30–365 days for one gauge: level, 7-day average, drought line, both scores, and the high-water line (for the app's charts) |
| `GET /gauges` | every gauge that has a model (for a map) |
| `GET /health` | the model's training date and gauge count |

```python
import requests
API = "https://4lgodh4wy8.execute-api.us-east-1.amazonaws.com"
data = requests.get(f"{API}/predict", params={"address": "600 E 4th St, Charlotte, NC"}, timeout=60).json()
data["high_water"]["answer"], data["drought"]["for_date"], data["summary"]
```

Each answer has `answer` (true/false), `for_date`, `method` and `past_test` (accuracy in the 9-year
test). Problems come back as `{"error": "..."}` with status 400 (for example, no gauge within 10 miles).
The first call after a quiet period can take 20–30 seconds while the Lambda starts.

## Main files

| File (in `data/`) | What it holds |
|---|---|
| `usgs_daily_2020_present.csv`, `usgs_daily_2007_2019.csv` | Daily streamflow and gauge height, every series, one row per series per day |
| `weather_daily_2020_present.csv`, `weather_daily_2007_2019.csv` | Daily weather per ~11 km grid square |
| `usgs_active_sites.csv` | Active gauges: name, county, coordinates, drainage area |
| `site_weather_cell_map.csv` | Which weather grid square each gauge is in |
| `training_data.csv` | One row per gauge per day: scores, inputs, labels |
| `model/compare_results.csv`, `model/compare_summary.csv` | The 9-year test, every model and year / averaged |
| `model/final_models.joblib` | Both final models, their inputs, fill values and yes/no cut-offs |
| `model/final_models_info.json` | The same, readable, with tested accuracy |
| `model/ruler.csv` | Each gauge's river history used to score new readings |

**S3** (`flowcast-pred-app-data`), each file in a dated folder (`<folder>/<YYYY-MM-DD>/<file>`); scripts read the newest:

| Folder | Contents |
|---|---|
| `raw/usgs/...`, `raw/openmeteo/...` | Downloaded data, 2020 to now, and each daily update |
| `raw/_ready/` | One `_READY.json` per day: that day's ingestion finished for both sources |
| `reference/usgs/...`, `reference/openmeteo/...` | 2007–2019 history (uploaded once; never changes) |
| `processed/training_data/`, `processed/model/`, `processed/validation/` | Training data, test results, validation files |
| `processed/monitoring/` | The daily model health check: predicted vs actual, per gauge and day |
| `models/final/` | The deployed models, their info file and the ruler (the API loads the newest) |
| `models/training_jobs/` | SageMaker's record of each training job |

## Method

- **Gauges and measure:** streamflow if it has readings on ≥ 90% of 2020–2024 days, else gauge height,
  else the gauge is left out. A gauge also needs 10 years of history before it is used.
- **Scores ("the ruler"):** each day is ranked against the gauge's readings from every *other* year
  since 2007 (never its own year), so dry and wet years show up as they really were.
  `hw_score` ranks the daily level against all days; `dry_score` ranks the 7-day average against days
  within ±15 calendar days. Comparing high water to all days but drought to the same time of year follows
  the recommendation of a Cabarrus County Soil and Water Conservation District specialist.
- **Inputs (16 + future rain):** today's scores and their recent changes, rain over 1/3/7/30 days,
  evapotranspiration, a 30-day water balance, temperature, month and river size. Each model also gets
  the rain over its own horizon (1 day / 7 days): the rain that actually fell in training, the
  Open-Meteo forecast in the app.
- **Models compared:** "same as today" baseline, one decision tree, boosted trees (scikit-learn
  `HistGradientBoostingClassifier`), each with class weighting and a yes/no cut-off chosen on the last
  training year only.
- **Test:** one round per year, 2017 to 2025+, always training on earlier years only.
  Main measure: F1 (balances catching events and being right when warning). A model must beat the
  baseline in **every** year; the simpler tree is kept unless boosted trees beat it by ≥ 0.05 F1.

## Results (9 test years)

| Model | Without rain information | With the rain that actually fell |
|---|---|---|
| High water, 1 day (boosted trees) | does not beat "same as today" | catches ~71% of high-water days; ~71% of warnings right |
| Drought, 7 days (boosted trees) | does not beat "same as today" | catches ~66% of drought days; ~56% of warnings right |

Most of the predictive power comes from knowing the rain ahead. Real accuracy with real forecasts will be
**lower** than the right-hand column; it has not been measured yet. (The API reports these figures as
`past_test` with each answer.)

**Daily monitoring:** `flowcast-monitor` grades the last 30 days every morning (CloudWatch namespace
`FlowCast`: `Accuracy`, `Caught`, `DaysChecked`, `DataAgeDays`). Its first numbers after a retrain are
optimistic, because those days were part of the training data; they become a fair test as new days
arrive. High accuracy can hide missed events (most days are "no"), so `Caught` is the number to watch.

## Limitations

- Accuracy with real rain forecasts is unmeasured (the tests used rain that actually fell).
- Short horizons by design: 1 day for high water, 7 days for drought. Past a few days, the answer depends
  mostly on the rain forecast. Longer horizons are future work.
- Daily averages hide short flood peaks on fast creeks; "high water" is relative to each river, not
  official flood stage.
- History starts in 2007; gauges with less than 10 years are not covered.
- Weather is a ~11 km grid estimate; small thunderstorms can be missed.
- Gauges concentrate in urban Mecklenburg; rural areas have fewer or none.
- A gauge's chosen measure can stop reporting (e.g. Big Dutchman Creek streamflow stopped in June 2026);
  the predictor then skips to the next-nearest gauge.

## Use of AI

This project used an AI assistant (Claude, by Anthropic) to help draft and debug code and draft documentation and write-ups.

- **Decisions were made by the team.** The AI proposed options and explained trade-offs; team members
  made the final decision.
- **Every change was reviewed.** Team members read the code and documentation the AI drafted, verified code, made corrections, and approved changes before they were kept.
- **Results were verified by running them.** All scripts were run on the team's own setup, and their
  outputs were checked against expected results before being used or reported.

The team is responsible for the final code, results and conclusions.

## Data sources

- USGS Water Data API (streamflow, gauge height). Token: https://api.waterdata.usgs.gov/signup/
- Open-Meteo Historical Weather and Forecast APIs (free for non-commercial use): https://open-meteo.com/
- U.S. Census Bureau Geocoder (address to coordinates)

Weather data by [Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0).

## Acknowledgments

We thank the resource education specialist at the **Cabarrus County Soil and Water Conservation District**
for consulting on how to define high water and drought, and which metrics to utilise. Their recommendation, to judge high water against
all days of the year but drought against the same time of year, is the labeling rule FlowCast uses.

## Contact

Questions about FlowCast:  
Eric: etesten@charlotte.edu  
Andrew: afarme28@charlotte.edu  
Sanchit: sthakar3@charlotte.edu  
Samip: skhanal4@charlotte.edu  
  
Or open an issue on this GitHub repository.

## License

MIT License — see the [LICENSE](LICENSE) file.

## Contributors

- Andrew Farmer
- Samip Khanal
- Eric Testen
- Sanchit Thakare
