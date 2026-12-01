# Daily ingestion Lambda: build, deploy, schedule

What runs: `src/flowcast/ingestion/lambda_ingest.py`, the same pull as `daily_update.py`, but it reads
and writes S3 directly. After a successful run it writes `raw/_ready/<date>/_READY.json`, a record that
that day's data arrived complete (both USGS and Open-Meteo).

Account `<ACCOUNT_ID>`, region **us-east-1**, ECR repo `flowcast-ingest`, bucket `flowcast-pred-app-data`.

Replace `<ACCOUNT_ID>` below with your AWS account ID (top-right account menu in the console).
---

## 0. Before you start (once)

- These files must be pushed to GitHub (CloudShell builds from the repo):
  `src/flowcast/ingestion/lambda_ingest.py`, `daily_update.py`, `weather_backfill.py`,
  `deploy/ingest/Dockerfile`, `deploy/ingest/requirements.txt`, `.dockerignore`
- In CloudShell, check the full site list is in S3 (the Lambda needs it to rebuild active_sites):
  ```
  aws s3 ls s3://flowcast-pred-app-data/raw/usgs/monitoring_locations/ --recursive
  ```
  If nothing is listed, run `python -m src.flowcast.ingestion.upload_to_s3` once on your laptop.

## 1. Build and push the image (CloudShell, region us-east-1)

```bash
git clone https://github.com/teseri86/Project_FlowCast.git
cd Project_FlowCast

aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin <ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com

docker build --provenance=false -f deploy/ingest/Dockerfile -t flowcast-ingest .
docker tag flowcast-ingest:latest <ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com/flowcast-ingest:latest
docker push <ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com/flowcast-ingest:latest
```

- `unknown flag: --provenance` → run the build line without `--provenance=false`.
- `no space left on device` → `docker system prune -af`, then build again.
- Already cloned before? `cd Project_FlowCast && git pull` instead of cloning.

## 2. Create the Lambda (console)

1. **Lambda → Create function → Container image**
   - Function name: `flowcast-daily-ingest`
   - Container image URI: **Browse images** → `flowcast-ingest` → tag `latest`
   - Architecture: **x86_64**
   - **Change default execution role → Use an existing role → `flowcast-lambda-role`**
   - **Create function**
2. **Configuration → General configuration → Edit**
   - Memory **2048 MB**, Ephemeral storage **1024 MB**, Timeout **15 min 0 sec** → Save
3. **Configuration → Environment variables → Edit → Add**
   - `S3_BUCKET_NAME` = `flowcast-pred-app-data`
   - `API_USGS_PAT` = your USGS token (the same value as in your `.env`)

## 3. Test it once

**Test** tab → event JSON `{}` → **Test**. A run takes about 3-6 minutes.

Success = green result showing `"usgs": {...}` and `"weather": {...}` with `new_rows` counts, and in S3:
- `raw/usgs/daily_values/<today>/usgs_daily_2020_present.csv`
- `raw/openmeteo/daily_weather/<today>/weather_daily_2020_present.csv`
- `raw/_ready/<today>/_READY.json`

Logs for every run: **Monitor → View CloudWatch logs**.

## 4. Schedule it daily (EventBridge Scheduler)

**EventBridge → Scheduler → Schedules → Create schedule**
- Name: `flowcast-daily-ingest`
- Schedule pattern: **Recurring → Cron-based** → `0 7 * * ? *`, time zone **America/New_York**
- Flexible time window: **Off** → Next
- Target: **AWS Lambda → Invoke** → function `flowcast-daily-ingest`, payload `{}` → Next
- Permissions: **Use existing role → `flowcast-scheduler-role`** → Next → **Create schedule**

Keep the run in the morning (Eastern). Lambda's clock is UTC, so a run after 7 p.m. Eastern would
label its files with tomorrow's date.

## 5. After it's live

- **Stop running `daily_update` + `upload_to_s3` on laptops.** Lambda now owns the daily files; a
  laptop upload on the same day would replace Lambda's copy with whatever that laptop has.
- Changed the code? Repeat step 1 (`git pull`, build, tag, push), then **Lambda → Image →
  Deploy new image → latest → Save**.
