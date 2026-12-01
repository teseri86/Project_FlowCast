"""
AWS Lambda: start a SageMaker Training job that retrains the two final models.

WHO CALLS IT
    - EventBridge Scheduler, once a week (routine refresh with the newest data)
    - the CloudWatch alarm on model accuracy (the automatic fix when the models start missing)
    - you, from the Lambda Test tab, any time

WHAT THE TRAINING JOB RUNS
    The flowcast-app image with the command
        python3 -m src.flowcast.model.train_final_models
    i.e. exactly what you run on a laptop: read S3 -> build training data -> train both models ->
    save final_models.joblib, final_models_info.json and ruler.csv to models/final/<today>/.
    The prediction API picks up the newest models/final/ copy the next time it starts.

It will not start a second job while one is already running.

LAMBDA SETTINGS (deploy/app/README.md)
    Image: flowcast-app, CMD src.flowcast.model.lambda_retrain.handler
    Memory 512 MB, timeout 60 s. Role: flowcast-lambda-role
    Env: S3_BUCKET_NAME, APP_IMAGE_URI, SAGEMAKER_ROLE_ARN, TRAINING_INSTANCE (default ml.g6.xlarge)
"""

import os
import time

# Lambda's clock runs on UTC, so after 7 p.m. Eastern "today" would already be tomorrow.
# Use Charlotte's time instead (Eastern, with daylight saving; this rule needs no time-zone files).
os.environ["TZ"] = "EST5EDT,M3.2.0,M11.1.0"
time.tzset()

import json

import boto3

JOB_PREFIX = "flowcast-retrain"


def handler(event=None, context=None):
    event = event or {}
    sm = boto3.client("sagemaker")

    running = sm.list_training_jobs(NameContains=JOB_PREFIX, StatusEquals="InProgress")["TrainingJobSummaries"]
    if running:
        msg = f"Not starting: {running[0]['TrainingJobName']} is still running."
        print(msg)
        return {"started": False, "reason": msg}

    bucket = os.environ["S3_BUCKET_NAME"]
    # Why this run happened, so it's visible on the job's tags (schedule / alarm / manual test).
    why = "alarm" if "AlarmData" in event or "alarmData" in event else event.get("reason", "manual")
    name = f"{JOB_PREFIX}-{time.strftime('%Y%m%d-%H%M%S')}"

    sm.create_training_job(
        TrainingJobName=name,
        AlgorithmSpecification={
            "TrainingImage": os.environ["APP_IMAGE_URI"],
            "TrainingInputMode": "File",
            "ContainerEntrypoint": ["python3", "-m", "src.flowcast.model.train_final_models"],
        },
        RoleArn=os.environ["SAGEMAKER_ROLE_ARN"],
        OutputDataConfig={"S3OutputPath": f"s3://{bucket}/models/training_jobs/"},
        ResourceConfig={"InstanceType": os.environ.get("TRAINING_INSTANCE", "ml.g6.xlarge"),
                        "InstanceCount": 1, "VolumeSizeInGB": 30},
        StoppingCondition={"MaxRuntimeInSeconds": 2 * 3600},
        Environment={"S3_BUCKET_NAME": bucket, "FLOWCAST_DATA_SOURCE": "s3",
                     "AWS_DEFAULT_REGION": os.environ.get("AWS_REGION", "us-east-1")},
        Tags=[{"Key": "project", "Value": "flowcast"}, {"Key": "started_by", "Value": str(why)[:256]}],
    )
    result = {"started": True, "job": name, "started_by": why}
    print(json.dumps(result))
    return result
