# FlowCast app image: retraining, prediction API, monitoring

One image (`flowcast-app` in ECR) does four jobs. The same image both **trains** the models (SageMaker)
and **loads** them (Lambda), so the scikit-learn version always matches.

| Piece | What it is | Runs | Code |
|---|---|---|---|
| `flowcast-retrain` | Lambda that starts a SageMaker Training job | weekly (Sun 8 a.m.), when accuracy drops, or by hand | `src/flowcast/model/lambda_retrain.py` |
| SageMaker Training job `flowcast-retrain-<time>` (ml.g6.xlarge) | runs `train_final_models` and saves the models to `models/final/<date>/` | started by the Lambda above | `src/flowcast/model/train_final_models.py` |
| `flowcast-predict` + API Gateway `flowcast-api` | the prediction web address the app calls | on every request | `src/flowcast/api/lambda_api.py` (wraps `predict.py`) |
| `flowcast-monitor` | grades the last 30 days of predictions and sends the results to CloudWatch | daily, 7:30 a.m. | `src/flowcast/model/lambda_monitor.py` |
| SNS topic `flowcast-alerts` + alarms | emails you; an accuracy drop also starts retraining | when an alarm goes off | `deploy/app/setup.sh alerts` |

The whole pipeline, each morning:
```
7:00  flowcast-daily-ingest   USGS + Open-Meteo -> S3 raw/
7:30  flowcast-monitor        how did the models do?  -> CloudWatch metrics
        accuracy < 85%  ->  alarm  ->  email + flowcast-retrain -> SageMaker Training job -> new model
Sun 8 flowcast-retrain        routine weekly retrain
any   flowcast-predict        API Gateway -> newest model + live USGS/Open-Meteo -> JSON
```

## Setup (AWS CloudShell, us-east-1, from the repo root)

```bash
cd ~/Project_FlowCast && git pull
bash deploy/app/setup.sh build             # ~5 min
bash deploy/app/setup.sh permissions
bash deploy/app/setup.sh retrain           # starts a training job
bash deploy/app/setup.sh training-status   # repeat until Completed (~10-20 min)
bash deploy/app/setup.sh predict           # asks for your USGS token
bash deploy/app/setup.sh api               # prints the API address and tests it
bash deploy/app/setup.sh monitor           # runs it once (~5-10 min)
bash deploy/app/setup.sh schedules
bash deploy/app/setup.sh alerts you@example.com   # then confirm the email AWS sends you
bash deploy/app/setup.sh status
```

After a code change: `git pull`, `bash deploy/app/setup.sh build`, `bash deploy/app/setup.sh update`.

## Calling the API

```
GET <api>/health
GET <api>/gauges
GET <api>/predict?address=600 E 4th St, Charlotte, NC
GET <api>/predict?lat=35.22&lon=-80.84
GET <api>/predict?gauge=USGS-0212419274
```
From Python (e.g. Streamlit):
```python
r = requests.get(f"{API}/predict", params={"address": "600 E 4th St, Charlotte, NC"}, timeout=60)
data = r.json()        # data["high_water"]["answer"], data["drought"]["for_date"], data["summary"], ...
```
The first request after a quiet period can take ~20-30 s while the Lambda starts; later ones take a few seconds.

## If something goes wrong

- **Training job `ResourceLimitExceeded`**: the account has no quota for that machine type. See which ones it has:
  `aws service-quotas list-service-quotas --service-code sagemaker --query "Quotas[?contains(QuotaName,'for training job usage') && Value>\`0\`].[QuotaName,Value]" --output table`
  then switch (this also updates the existing Lambda): `TRAINING_INSTANCE=ml.m5.large bash deploy/app/setup.sh retrain`
  Default is `ml.g6.xlarge` (a GPU machine, ~$1/hour; the code doesn't use the GPU). Request the
  `ml.m5.large for training job usage` quota in Service Quotas to retrain for pennies.
- **Training job Failed**: `training-status` shows the reason; full log in CloudWatch → Log groups →
  `/aws/sagemaker/TrainingJobs`.
- **API returns 500**: the error is in CloudWatch → Log groups → `/aws/lambda/flowcast-predict`.
- **Monitor accuracy alarm threshold** (85%) is a starting guess. After a week of real numbers, adjust it in
  CloudWatch → Alarms → `flowcast-accuracy-...` → Edit.
