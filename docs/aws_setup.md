# Setting up the FlowCast pipeline on AWS, from scratch

This guide builds the whole FlowCast pipeline in an empty AWS account, in the order the pieces depend on
each other. It takes about **half a day**, plus waiting time: Open-Meteo's free daily limit spreads the
first weather download over **2–3 days**.

The finished pipeline:

```
7:00 a.m.   EventBridge Scheduler ─► Lambda flowcast-daily-ingest ─► S3 raw/
7:30 a.m.   EventBridge Scheduler ─► Lambda flowcast-monitor ─► CloudWatch ─► alarms ─► SNS email
Sun 8 a.m.  EventBridge Scheduler ─► Lambda flowcast-retrain ─► SageMaker Training job ─► S3 models/final/
recall low  CloudWatch alarm ─► email + flowcast-retrain (the automatic fix)
any time    web app (ECS Fargate) ─► API Gateway ─► Lambda flowcast-predict ─► answers + trend charts
```

| Part | What you set up | Where | Time |
|---|---|---|---|
| [1](#1-aws-account-basics) | Region, budget alert, team access | AWS console | 15 min |
| [2](#2-s3-bucket) | The S3 bucket | AWS console | 5 min |
| [3](#3-iam-roles) | Five IAM roles | AWS console | 30 min |
| [4](#4-first-data-load-laptop) | Download 2007–today and upload it to S3 | your laptop | 2–3 days (mostly waiting) |
| [5](#5-first-models-laptop) | The 9-year test and the first models | your laptop | 30 min |
| [6](#6-daily-ingestion) | The 7:00 a.m. ingestion Lambda | CloudShell + console | 30 min |
| [7](#7-api-retraining-monitoring-alerts) | Retraining, API, monitoring, schedules, alerts | CloudShell | 1 hour |
| [8](#8-web-app) | The Streamlit web app | CloudShell | 10 min |
| [9](#9-check-everything) | Check that it all runs | CloudShell | 5 min |

Names used throughout: region **us-east-1**, bucket **`flowcast-pred-app-data`**. If you use a different
bucket name, change `BUCKET=` in `deploy/app/setup.sh` and `S3_BUCKET_NAME` everywhere below.

**Tips for CloudShell:** open it from the `>_` icon in the console's top bar, with the region set to
N. Virginia (us-east-1). **Paste one command at a time.** CloudShell can mangle a multi-line paste, and
then only part of it runs.

---

## 1. AWS account basics

1. **Region:** use **us-east-1 (N. Virginia)** for everything. Resources in another region don't show up
   in us-east-1, and the pieces can't find each other across regions.
2. **Budget alert:** Billing → Budgets → Create budget → *Zero spend budget*, with your email. Normal
   running cost is about $20/month, mostly the web app and weekly training. See [Costs](#costs).
3. **Team access:** IAM → User groups → Create group **`flowcast-developers`**, and give each team member
   an IAM user in it. Attach these AWS managed policies to the group:
   - `AmazonSageMakerFullAccess`
   - `AWSLambda_FullAccess`
   - `AmazonEC2ContainerRegistryFullAccess`
   - `AmazonECS_FullAccess`
   - `CloudWatchFullAccess`, `AmazonSNSFullAccess`, `AmazonEventBridgeFullAccess`,
     `AmazonAPIGatewayAdministrator` (optional, for teammates who work on those parts)

   Whoever runs the setup steps below needs administrator access (`AdministratorAccess`), because the
   steps create roles and policies.

## 2. S3 bucket

S3 → Create bucket → name **`flowcast-pred-app-data`**, region us-east-1, everything else at its
defaults (Block all public access stays **on**). It holds:

| Folder | Contents |
|---|---|
| `raw/` | downloaded data, 2020 to now, plus each day's update and `_ready/` markers |
| `reference/` | the 2007–2019 history (uploaded once) |
| `processed/` | training data, test results (`compare_summary.csv`), daily monitoring results |
| `models/` | the deployed models (`final/<date>/`) and SageMaker training job records |

Every file is saved under a dated folder (`<folder>/<YYYY-MM-DD>/<file>`), and the code always reads the
newest one.

## 3. IAM roles

Roles let each AWS service act for you. Create them in IAM → Roles → Create role. For each one, the
*trusted entity* is who may use the role, and the *permissions* are what it may do. Replace
`123456789012` with your account ID (top-right account menu).

| Role | Trusted entity | Permissions |
|---|---|---|
| **`flowcast-lambda-role`** | AWS service → **Lambda** | managed `AWSLambdaBasicExecutionRole` + inline `flowcast-s3-access` and `flowcast-start-sagemaker` (below). `setup.sh permissions` adds `flowcast-monitoring` in part 7. |
| **`flowcast-scheduler-role`** | **Custom trust policy** (below). The "EventBridge" preset in the list is the wrong one. | inline `flowcast-invoke-lambdas` (below) |
| **`flowcast-ecs-execution-role`** | AWS service → Elastic Container Service → **Elastic Container Service Task** | managed `AmazonECSTaskExecutionRolePolicy` |
| **`flowcast-streamlit-role`** | the same as above | inline S3 read-only (below) |
| **SageMaker execution role** (`AmazonSageMaker-ExecutionRole-…`) | created for you when you set up a SageMaker AI domain (SageMaker AI → Domains → *Set up for single user*) | add inline `flowcast-s3-access`. `setup.sh permissions` adds ECR and log access in part 7. |

Inline policies are added on the role's page: Add permissions → Create inline policy → JSON.

**`flowcast-s3-access`** (on `flowcast-lambda-role` and the SageMaker execution role):
```json
{"Version": "2012-10-17", "Statement": [
  {"Effect": "Allow", "Action": "s3:ListBucket", "Resource": "arn:aws:s3:::flowcast-pred-app-data"},
  {"Effect": "Allow", "Action": ["s3:GetObject", "s3:PutObject"], "Resource": "arn:aws:s3:::flowcast-pred-app-data/*"}]}
```

**`flowcast-start-sagemaker`** (on `flowcast-lambda-role`; paste the SageMaker execution role's ARN):
```json
{"Version": "2012-10-17", "Statement": [
  {"Effect": "Allow", "Action": ["sagemaker:CreateTrainingJob", "sagemaker:DescribeTrainingJob",
     "sagemaker:CreateProcessingJob", "sagemaker:DescribeProcessingJob", "sagemaker:AddTags"], "Resource": "*"},
  {"Effect": "Allow", "Action": "iam:PassRole", "Resource": "PASTE-SAGEMAKER-EXECUTION-ROLE-ARN",
   "Condition": {"StringEquals": {"iam:PassedToService": "sagemaker.amazonaws.com"}}}]}
```

**Trust policy for `flowcast-scheduler-role`:**
```json
{"Version": "2012-10-17", "Statement": [
  {"Effect": "Allow", "Principal": {"Service": "scheduler.amazonaws.com"}, "Action": "sts:AssumeRole"}]}
```

**`flowcast-invoke-lambdas`** (on `flowcast-scheduler-role`):
```json
{"Version": "2012-10-17", "Statement": [
  {"Effect": "Allow", "Action": "lambda:InvokeFunction", "Resource": "arn:aws:lambda:*:123456789012:function:flowcast-*"}]}
```

**S3 read-only** (on `flowcast-streamlit-role`):
```json
{"Version": "2012-10-17", "Statement": [
  {"Effect": "Allow", "Action": "s3:ListBucket", "Resource": "arn:aws:s3:::flowcast-pred-app-data"},
  {"Effect": "Allow", "Action": "s3:GetObject", "Resource": "arn:aws:s3:::flowcast-pred-app-data/*"}]}
```

**`flowcast-pass-roles`**: an inline policy on the **`flowcast-developers` group**, so teammates can pick
these roles when they build things:
```json
{"Version": "2012-10-17", "Statement": [
  {"Effect": "Allow", "Action": "iam:PassRole", "Resource": "arn:aws:iam::123456789012:role/flowcast-*"},
  {"Effect": "Allow", "Action": ["iam:ListRoles", "iam:GetRole"], "Resource": "*"}]}
```

**Name every Lambda function `flowcast-…`.** The scheduler role and the pass-role policy only cover
names with that prefix.

## 4. First data load (laptop)

Set up the project on your laptop as in the [README](../README.md#setup). Then, in `.env`, fill in
`API_USGS_PAT` (a free [USGS API token](https://api.waterdata.usgs.gov/signup/)), your AWS keys, and
`S3_BUCKET_NAME=flowcast-pred-app-data`. Never commit `.env`.

Run these in order, from the repo root (the same order as `bin/run_pipeline.sh`):

```
python -m src.flowcast.ingestion.usgs_backfill              # USGS, 2020 to now (~10 min)
python -m src.flowcast.ingestion.weather_backfill           # Open-Meteo, 2020 to now
python -m src.flowcast.ingestion.usgs_history_backfill      # USGS, 2007-2019 -> S3 reference/
python -m src.flowcast.ingestion.weather_history_backfill   # Open-Meteo, 2007-2019 -> S3 reference/
python -m src.flowcast.ingestion.daily_update               # fills in the last few days
python -m src.flowcast.ingestion.upload_to_s3               # uploads raw/ (and the site list) to S3
```

- The two **weather** scripts stop when Open-Meteo's free daily limit is used up. **Run the same command
  again the next day**: finished grid squares are skipped. Expect 2–3 days in total.
- USGS allows 1,000 requests an hour. If a script stops with HTTP 429, wait an hour and run it again.
- Check: `aws s3 ls s3://flowcast-pred-app-data/raw/usgs/monitoring_locations/ --recursive` lists a file.
  The ingestion Lambda needs it.

This is the **only** time `upload_to_s3` runs. From part 6 on, the Lambda owns the daily files.

## 5. First models (laptop)

```
python -m src.flowcast.model.build_training_data    # ~1 min
python -m src.flowcast.model.compare_models         # ~25 min: the 9-year test
python -m src.flowcast.model.train_final_models     # ~2 min: first models to S3 models/final/
```

`compare_models` saves `processed/model/compare_summary.csv`. The training jobs and the API read their
"past test" accuracy figures from it, so run it before part 7. Rerun it whenever the model design
changes; weekly retraining does not rerun it.

## 6. Daily ingestion

Follow [`deploy/ingest/README.md`](../deploy/ingest/README.md):

1. In CloudShell: `git clone https://github.com/teseri86/Project_FlowCast.git` and `cd Project_FlowCast`.
2. ECR → Create repository **`flowcast-ingest`**, then build and push the image as that README shows.
3. Create the Lambda **`flowcast-daily-ingest`** from the image:
   - **Architecture x86_64.** The image is x86_64; arm64 fails with `Runtime.InvalidEntrypoint`. To fix
     one created as arm64: `aws lambda update-function-code --function-name flowcast-daily-ingest --image-uri <ECR URI>:latest --architectures x86_64`.
   - Role `flowcast-lambda-role`; 2048 MB memory, 1024 MB ephemeral storage, 15 min timeout.
   - Environment variables `S3_BUCKET_NAME` and `API_USGS_PAT`.
4. Test it with `{}` (about 1–2 minutes). Today's folders and `raw/_ready/<today>/_READY.json` appear in S3.
5. EventBridge → Scheduler → Create schedule: cron `0 7 * * ? *`, time zone America/New_York, target the
   Lambda, role `flowcast-scheduler-role`.

## 7. API, retraining, monitoring, alerts

Everything here is in `deploy/app/setup.sh`. Run each line on its own, in CloudShell, from the repo root.
[`deploy/app/README.md`](../deploy/app/README.md) explains each piece.

```
cd ~/Project_FlowCast && git pull
bash deploy/app/setup.sh build             # the flowcast-app image (~5 min)
bash deploy/app/setup.sh permissions       # adds to flowcast-lambda-role and the SageMaker role
bash deploy/app/setup.sh retrain           # creates flowcast-retrain and starts a SageMaker training job
bash deploy/app/setup.sh training-status   # repeat until Completed (~10-20 min)
bash deploy/app/setup.sh predict           # creates flowcast-predict (press Enter at the token prompt)
bash deploy/app/setup.sh api               # creates flowcast-api and prints its address
bash deploy/app/setup.sh monitor           # creates flowcast-monitor and runs it once (~5-10 min)
bash deploy/app/setup.sh schedules         # 7:30 a.m. monitor, Sunday 8 a.m. retrain
bash deploy/app/setup.sh alerts you@example.com
```

After the `predict` step, add the USGS token in the console: Lambda → `flowcast-predict` → Configuration
→ Environment variables → `API_USGS_PAT`. Pasting into CloudShell's hidden prompt often fails.

After the `alerts` step, **click "Confirm subscription"** in the email from AWS. To add teammates:
`aws sns subscribe --topic-arn $(aws sns create-topic --name flowcast-alerts --query TopicArn --output text) --protocol email --notification-endpoint them@example.com`.
Each person confirms their own email.

**If `retrain` fails with `ResourceLimitExceeded`:** new accounts often have no SageMaker training quota
for the usual machine types. List the ones you have, then pick one:
```
aws service-quotas list-service-quotas --service-code sagemaker --query "Quotas[?contains(QuotaName,'for training job usage') && Value>\`0\`].[QuotaName,Value]" --output table
TRAINING_INSTANCE=ml.g6.xlarge bash deploy/app/setup.sh retrain
```
The default is `ml.g6.xlarge`, a GPU machine (about $1/hour; the code doesn't use the GPU). For cheaper
weekly runs, request `ml.m5.large for training job usage` in Service Quotas, then rerun with
`TRAINING_INSTANCE=ml.m5.large`.

## 8. Web app

```
bash deploy/app/setup.sh streamlit         # builds app/, runs it on ECS Fargate, prints its address (~8 min)
```

Open the printed `http://…` address (http, not https) and look up 600 E 4th St, Charlotte, NC. The first
lookup after a quiet period can take up to 30 seconds while the API starts.

**The address changes every time the app is redeployed.** It has no load balancer, which keeps the cost
down. `bash deploy/app/setup.sh app-url` prints the current one. A fixed address would need an
Application Load Balancer (about $16/month more).

## 9. Check everything

```
bash deploy/app/setup.sh status
```

You should see four Lambdas (all `Image`, `x86_64`), three schedules `ENABLED`, alarms `OK`, the API
address, the web app address, and a model under `models/final/`. The next morning, check for
`raw/_ready/<date>/_READY.json` (7:00) and `processed/monitoring/<date>/model_health.csv` (7:30).

---

## Day-to-day changes

| You changed… | Run (CloudShell, after `git pull`) |
|---|---|
| anything in `src/` except ingestion | `bash deploy/app/setup.sh build`, then `bash deploy/app/setup.sh update` |
| `src/flowcast/ingestion/` | rebuild and push the ingest image (`deploy/ingest/README.md` step 1), then Lambda → `flowcast-daily-ingest` → Deploy new image |
| `app/` | `bash deploy/app/setup.sh streamlit` (the address changes) |
| alarm thresholds in `setup.sh` | `bash deploy/app/setup.sh alerts` |
| only docs | nothing |

Retrain by hand: Lambda → `flowcast-retrain` → Test, or `bash deploy/app/setup.sh retrain`.

## Costs

Approximate, us-east-1:

| Piece | Cost |
|---|---|
| Web app (Fargate 0.5 vCPU / 1 GB, plus a public IP) | ~$15/month |
| Weekly training on `ml.g6.xlarge` (~20 min) | ~$1.50/month (pennies on `ml.m5.large`) |
| Lambdas, API Gateway, EventBridge, SNS, CloudWatch | within or near the free tier |
| S3 (a few GB) and ECR images | ~$1/month |

To stop most charges after grading:
- `aws ecs update-service --cluster flowcast --service flowcast-streamlit --desired-count 0` stops the web app;
- EventBridge → Scheduler → disable the three schedules;
- CloudWatch → Alarms → disable actions.

## Troubleshooting

| Problem | Fix |
|---|---|
| A command "can't find" a file or cluster that an earlier step should have made | That step was probably pasted as a block and only partly ran. Run its lines one at a time. |
| Lambda test fails in milliseconds with `Runtime.InvalidEntrypoint` | Architecture mismatch: the function must be x86_64 (part 6, step 3). |
| `not authorized to perform iam:PassRole` | Add `flowcast-pass-roles` to the group (part 3) and check the function name starts with `flowcast-`. |
| API returns 500 mentioning Open-Meteo `503` | Open-Meteo is briefly down. The API retries, then answers "same as today"; it recovers by itself. |
| An alarm stays in ALARM after a one-time failure | Error alarms look back one hour; it clears within the hour. Check `bash deploy/app/setup.sh status`. |
| Web app won't load | CloudWatch → Log groups → `/ecs/flowcast-streamlit`; ECS → `flowcast` → Tasks → Stopped → reason. |
| Training job `Failed` | `bash deploy/app/setup.sh training-status`; the full log is in `/aws/sagemaker/TrainingJobs`. |
