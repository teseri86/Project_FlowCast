# FlowCast app image: retraining, prediction API, monitoring, web app

For setting up the whole pipeline from an empty AWS account, start with [`docs/aws_setup.md`](../../docs/aws_setup.md).

One image (`flowcast-app` in ECR) does four jobs. The same image both **trains** the models (SageMaker)
and **loads** them (Lambda), so the scikit-learn version always matches.

| Piece | What it is | Runs | Code |
|---|---|---|---|
| `flowcast-retrain` | Lambda that starts a SageMaker Training job | weekly (Sun 8 a.m.), when the models start missing events, or by hand | `src/flowcast/model/lambda_retrain.py` |
| SageMaker Training job `flowcast-retrain-<time>` (ml.g6.xlarge) | runs `train_final_models` and saves the models to `models/final/<date>/` | started by the Lambda above | `src/flowcast/model/train_final_models.py` |
| `flowcast-predict` + API Gateway `flowcast-api` | the prediction web address the app calls | on every request | `src/flowcast/api/lambda_api.py` (wraps `predict.py`) |
| `flowcast-monitor` | grades the last 30 days of predictions and sends the results to CloudWatch | daily, 7:30 a.m. | `src/flowcast/model/lambda_monitor.py` |
| SNS topic `flowcast-alerts` + alarms | emails you; a drop in recall ("caught") also starts retraining | when an alarm goes off | `deploy/app/setup.sh alerts` |
| Streamlit web app on ECS Fargate | the page people use; calls the API | always on | `app/` (its own image, `flowcast-streamlit`) |

The whole pipeline, each morning:
```
7:00  flowcast-daily-ingest   USGS + Open-Meteo -> S3 raw/
7:30  flowcast-monitor        how did the models do?  -> CloudWatch metrics
        caught < 50% two days running  ->  alarm  ->  email + flowcast-retrain -> SageMaker Training job -> new model
Sun 8 flowcast-retrain        routine weekly retrain
any   flowcast-predict        API Gateway -> newest model + live USGS/Open-Meteo -> JSON
any   web app (ECS Fargate)   address -> API -> answers + trend charts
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
bash deploy/app/setup.sh streamlit         # builds app/ and runs it on ECS Fargate; prints its address (~8 min)
bash deploy/app/setup.sh status
```

Run each line on its own (CloudShell can mangle a multi-line paste).

After a change to `src/`: `git pull`, `bash deploy/app/setup.sh build`, `bash deploy/app/setup.sh update`.
After a change to `app/`: `git pull`, `bash deploy/app/setup.sh streamlit`.

**The web app's address changes every time it is redeployed** (it has no load balancer, to keep costs
down). `bash deploy/app/setup.sh app-url` prints the current one.

## Calling the API

```
GET <api>/health
GET <api>/gauges
GET <api>/history?gauge=USGS-02146409&days=90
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
- **Alarm thresholds** are starting points: `flowcast-caught-*` retrains when recall stays under 50% for two
  days; `flowcast-accuracy-*` (under 85%) only emails. After a few weeks of real numbers, adjust them in
  CloudWatch → Alarms → Edit, or in `step_alerts` in `setup.sh` (then rerun `bash deploy/app/setup.sh alerts`).
- **Web app won't load**: CloudWatch → Log groups → `/ecs/flowcast-streamlit`. A task that keeps stopping:
  ECS → Clusters → `flowcast` → Tasks → Stopped → the stopped reason.
- **Stop paying for the web app** (about $15/month) after grading:
  `aws ecs update-service --cluster flowcast --service flowcast-streamlit --desired-count 0`
