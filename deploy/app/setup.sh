#!/usr/bin/env bash
# FlowCast AWS setup for the app image: retraining, prediction API, monitoring, alerts.
# Run in AWS CloudShell (us-east-1) from the repo root, ONE STEP AT A TIME, in this order:
#
#   bash deploy/app/setup.sh build          # build the image and push it to ECR        (~5 min)
#   bash deploy/app/setup.sh permissions    # small permission additions to two roles
#   bash deploy/app/setup.sh retrain        # create flowcast-retrain and START a training job
#   bash deploy/app/setup.sh training-status    # check on the job (repeat until Completed, ~10-20 min)
#   bash deploy/app/setup.sh predict        # create flowcast-predict (asks for your USGS token)
#   bash deploy/app/setup.sh api            # create the web address (API Gateway) and test it
#   bash deploy/app/setup.sh monitor        # create flowcast-monitor and run it once   (~5-10 min)
#   bash deploy/app/setup.sh schedules      # daily monitor 7:30 a.m., weekly retrain Sunday 8 a.m.
#   bash deploy/app/setup.sh alerts you@example.com   # email alerts + alarms + automatic retraining
#   bash deploy/app/setup.sh status         # summary of everything
#
# After a code change: git pull, then `build`, then `update` (points every Lambda at the new image).
# Every step can be rerun safely.

set -euo pipefail

REGION=us-east-1
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
BUCKET=flowcast-pred-app-data
REPO_NAME=flowcast-app
REGISTRY=$ACCOUNT.dkr.ecr.$REGION.amazonaws.com
IMAGE=$REGISTRY/$REPO_NAME:latest
LAMBDA_ROLE=arn:aws:iam::$ACCOUNT:role/flowcast-lambda-role
SCHEDULER_ROLE=arn:aws:iam::$ACCOUNT:role/flowcast-scheduler-role
FN_ARN=arn:aws:lambda:$REGION:$ACCOUNT:function
TRAINING_INSTANCE=${TRAINING_INSTANCE:-ml.g6.xlarge}   # the account's training quota; switch to ml.m5.large once approved
export AWS_DEFAULT_REGION=$REGION
WORK=$(mktemp -d)

sagemaker_role() {
  local arn
  arn=$(aws iam list-roles --query "Roles[?starts_with(RoleName,'AmazonSageMaker-ExecutionRole')].Arn | [0]" --output text)
  if [[ -z "$arn" || "$arn" == "None" ]]; then
    echo "Could not find the SageMaker execution role (AmazonSageMaker-ExecutionRole-...)." >&2; exit 1
  fi
  echo "$arn"
}

# create a Lambda from the image, or point an existing one at the newest image
lambda_from_image() {   # name handler memory timeout ephemeral env-json
  local name=$1 handler=$2 memory=$3 timeout=$4 ephemeral=$5 env=$6
  if aws lambda get-function --function-name "$name" >/dev/null 2>&1; then
    echo "  $name exists - deploying the newest image"
    aws lambda update-function-code --function-name "$name" --image-uri "$IMAGE" >/dev/null
    aws lambda wait function-updated --function-name "$name"
  else
    echo "  creating $name (x86_64)"
    aws lambda create-function --function-name "$name" --package-type Image \
      --code ImageUri="$IMAGE" --role "$LAMBDA_ROLE" --architectures x86_64 \
      --memory-size "$memory" --timeout "$timeout" --ephemeral-storage Size="$ephemeral" \
      --image-config "{\"Command\":[\"$handler\"]}" --environment "$env" >/dev/null
    aws lambda wait function-active --function-name "$name"
  fi
  echo "  $name ready"
}

step_build() {
  aws ecr describe-repositories --repository-names "$REPO_NAME" >/dev/null 2>&1 \
    || aws ecr create-repository --repository-name "$REPO_NAME" >/dev/null
  aws ecr get-login-password | docker login --username AWS --password-stdin "$REGISTRY"
  docker build --provenance=false -f deploy/app/Dockerfile -t "$REPO_NAME" . \
    || docker build -f deploy/app/Dockerfile -t "$REPO_NAME" .
  docker tag "$REPO_NAME:latest" "$IMAGE"
  docker push "$IMAGE"
  echo "Built and pushed $IMAGE ($(docker inspect "$REPO_NAME" --format '{{.Architecture}}'))"
}

step_permissions() {
  local sm_role sm_name
  sm_role=$(sagemaker_role); sm_name=${sm_role##*/}
  # Lambdas: send monitoring numbers to CloudWatch; see whether a training job is already running.
  cat > "$WORK/lambda-extra.json" <<EOF
{"Version":"2012-10-17","Statement":[
 {"Effect":"Allow","Action":["cloudwatch:PutMetricData","sagemaker:ListTrainingJobs","sagemaker:DescribeTrainingJob"],"Resource":"*"}]}
EOF
  aws iam put-role-policy --role-name flowcast-lambda-role --policy-name flowcast-monitoring \
    --policy-document "file://$WORK/lambda-extra.json"
  # SageMaker: pull the flowcast-app image from ECR, write its logs.
  cat > "$WORK/sm-extra.json" <<EOF
{"Version":"2012-10-17","Statement":[
 {"Effect":"Allow","Action":["ecr:GetAuthorizationToken"],"Resource":"*"},
 {"Effect":"Allow","Action":["ecr:BatchGetImage","ecr:GetDownloadUrlForLayer","ecr:BatchCheckLayerAvailability"],
  "Resource":"arn:aws:ecr:$REGION:$ACCOUNT:repository/$REPO_NAME"},
 {"Effect":"Allow","Action":["logs:CreateLogGroup","logs:CreateLogStream","logs:PutLogEvents","logs:DescribeLogStreams"],
  "Resource":"arn:aws:logs:$REGION:$ACCOUNT:log-group:/aws/sagemaker/*"}]}
EOF
  aws iam put-role-policy --role-name "$sm_name" --policy-name flowcast-ecr-logs \
    --policy-document "file://$WORK/sm-extra.json"
  echo "Permissions added to flowcast-lambda-role and $sm_name"
}

step_retrain() {
  local sm_role
  sm_role=$(sagemaker_role)
  echo "  SageMaker role: $sm_role   training instance: $TRAINING_INSTANCE"
  lambda_from_image flowcast-retrain src.flowcast.model.lambda_retrain.handler 512 60 512 \
    "{\"Variables\":{\"S3_BUCKET_NAME\":\"$BUCKET\",\"APP_IMAGE_URI\":\"$IMAGE\",\"SAGEMAKER_ROLE_ARN\":\"$sm_role\",\"TRAINING_INSTANCE\":\"$TRAINING_INSTANCE\"}}"
  # an existing function keeps its old settings unless we set them again (e.g. a new TRAINING_INSTANCE)
  aws lambda update-function-configuration --function-name flowcast-retrain --environment \
    "{\"Variables\":{\"S3_BUCKET_NAME\":\"$BUCKET\",\"APP_IMAGE_URI\":\"$IMAGE\",\"SAGEMAKER_ROLE_ARN\":\"$sm_role\",\"TRAINING_INSTANCE\":\"$TRAINING_INSTANCE\"}}" >/dev/null
  aws lambda wait function-updated --function-name flowcast-retrain
  echo "Starting a training job..."
  aws lambda invoke --function-name flowcast-retrain --cli-binary-format raw-in-base64-out \
    --payload '{"reason":"first run from setup.sh"}' "$WORK/out.json" >/dev/null
  cat "$WORK/out.json"; echo
  echo "Check on it with:  bash deploy/app/setup.sh training-status"
}

step_training_status() {
  aws sagemaker list-training-jobs --name-contains flowcast-retrain --sort-by CreationTime --sort-order Descending \
    --max-results 3 --query 'TrainingJobSummaries[].[TrainingJobName,TrainingJobStatus,CreationTime]' --output table
  local last
  last=$(aws sagemaker list-training-jobs --name-contains flowcast-retrain --sort-by CreationTime --sort-order Descending \
    --max-results 1 --query 'TrainingJobSummaries[0].TrainingJobName' --output text)
  if [[ "$last" != "None" ]]; then
    aws sagemaker describe-training-job --training-job-name "$last" \
      --query '{Status:TrainingJobStatus,Step:SecondaryStatus,Why:FailureReason}' --output table
    echo "Logs: CloudWatch -> Log groups -> /aws/sagemaker/TrainingJobs -> $last/..."
  fi
  aws s3 ls "s3://$BUCKET/models/final/" --recursive | tail -3
}

step_predict() {
  local token
  if aws lambda get-function --function-name flowcast-predict >/dev/null 2>&1; then
    token=unused
  else
    read -rsp "Paste your USGS API token (from .env, API_USGS_PAT) and press Enter: " token; echo
  fi
  lambda_from_image flowcast-predict src.flowcast.api.lambda_api.handler 3008 60 1024 \
    "{\"Variables\":{\"S3_BUCKET_NAME\":\"$BUCKET\",\"API_USGS_PAT\":\"$token\"}}"
}

step_api() {
  local api_id url
  api_id=$(aws apigatewayv2 get-apis --query "Items[?Name=='flowcast-api'].ApiId | [0]" --output text)
  if [[ "$api_id" == "None" || -z "$api_id" ]]; then
    api_id=$(aws apigatewayv2 create-api --name flowcast-api --protocol-type HTTP \
      --target "$FN_ARN:flowcast-predict" --query ApiId --output text)
    aws lambda add-permission --function-name flowcast-predict --statement-id flowcast-api \
      --action lambda:InvokeFunction --principal apigateway.amazonaws.com \
      --source-arn "arn:aws:execute-api:$REGION:$ACCOUNT:$api_id/*" >/dev/null
  fi
  url=$(aws apigatewayv2 get-api --api-id "$api_id" --query ApiEndpoint --output text)
  echo "API address: $url"
  echo; echo "--- $url/health  (first call can take ~20-30 s while the Lambda starts)"
  curl -s --max-time 60 "$url/health"; echo
  echo; echo "--- $url/predict?address=600 E 4th St, Charlotte, NC"
  curl -s --max-time 60 -G "$url/predict" --data-urlencode "address=600 E 4th St, Charlotte, NC"; echo
}

step_monitor() {
  lambda_from_image flowcast-monitor src.flowcast.model.lambda_monitor.handler 3008 900 1024 \
    "{\"Variables\":{\"S3_BUCKET_NAME\":\"$BUCKET\"}}"
  echo "Running it once (5-10 minutes)..."
  aws lambda invoke --function-name flowcast-monitor --cli-read-timeout 0 "$WORK/out.json" >/dev/null
  cat "$WORK/out.json"; echo
}

schedule() {   # name cron target-function input-json
  cat > "$WORK/target.json" <<EOF
{"Arn":"$FN_ARN:$3","RoleArn":"$SCHEDULER_ROLE","Input":$(printf '%s' "$4" | python3 -c 'import json,sys;print(json.dumps(sys.stdin.read()))')}
EOF
  local verb=create-schedule
  aws scheduler get-schedule --name "$1" >/dev/null 2>&1 && verb=update-schedule
  aws scheduler $verb --name "$1" --schedule-expression "$2" --schedule-expression-timezone America/New_York \
    --flexible-time-window Mode=OFF --target "file://$WORK/target.json" >/dev/null
  echo "  $1: $2 (America/New_York) -> $3"
}

step_schedules() {
  schedule flowcast-daily-monitor "cron(30 7 * * ? *)" flowcast-monitor '{}'
  schedule flowcast-weekly-retrain "cron(0 8 ? * SUN *)" flowcast-retrain '{"reason":"weekly schedule"}'
}

step_alerts() {
  local email=${1:?Usage: bash deploy/app/setup.sh alerts you@example.com}
  local topic
  topic=$(aws sns create-topic --name flowcast-alerts --query TopicArn --output text)
  cat > "$WORK/topic-policy.json" <<EOF
{"Version":"2012-10-17","Statement":[
 {"Sid":"owner","Effect":"Allow","Principal":{"AWS":"arn:aws:iam::$ACCOUNT:root"},"Action":["SNS:Publish","SNS:Subscribe","SNS:Receive","SNS:GetTopicAttributes","SNS:SetTopicAttributes","SNS:ListSubscriptionsByTopic","SNS:AddPermission","SNS:RemovePermission","SNS:DeleteTopic"],"Resource":"$topic"},
 {"Sid":"alarms-and-events","Effect":"Allow","Principal":{"Service":["cloudwatch.amazonaws.com","events.amazonaws.com"]},
  "Action":"sns:Publish","Resource":"$topic","Condition":{"StringEquals":{"aws:SourceAccount":"$ACCOUNT"}}}]}
EOF
  aws sns set-topic-attributes --topic-arn "$topic" --attribute-name Policy --attribute-value "file://$WORK/topic-policy.json"
  aws sns subscribe --topic-arn "$topic" --protocol email --notification-endpoint "$email" >/dev/null
  echo "Email subscription requested: CHECK $email AND CLICK 'Confirm subscription'."

  lambda_errors() {   # alarm-name function threshold period
    aws cloudwatch put-metric-alarm --alarm-name "$1" --namespace AWS/Lambda --metric-name Errors \
      --dimensions Name=FunctionName,Value="$2" --statistic Sum --period "$4" --evaluation-periods 1 \
      --threshold "$3" --comparison-operator GreaterThanOrEqualToThreshold --treat-missing-data notBreaching \
      --alarm-actions "$topic"
    echo "  alarm $1"
  }
  lambda_errors flowcast-ingest-failed flowcast-daily-ingest 1 86400
  lambda_errors flowcast-monitor-failed flowcast-monitor 1 86400
  lambda_errors flowcast-predict-errors flowcast-predict 5 3600

  aws cloudwatch put-metric-alarm --alarm-name flowcast-data-stale --namespace FlowCast --metric-name DataAgeDays \
    --statistic Maximum --period 86400 --evaluation-periods 1 --threshold 3 --comparison-operator GreaterThanThreshold \
    --treat-missing-data notBreaching --alarm-actions "$topic"
  echo "  alarm flowcast-data-stale"

  # THE AUTOMATIC FIX: accuracy drops -> email + start retraining.
  aws lambda add-permission --function-name flowcast-retrain --statement-id cloudwatch-alarms \
    --action lambda:InvokeFunction --principal lambda.alarms.cloudwatch.amazonaws.com \
    --source-account "$ACCOUNT" >/dev/null 2>&1 || true
  for model in high_water drought; do
    aws cloudwatch put-metric-alarm --alarm-name "flowcast-accuracy-$model" --namespace FlowCast --metric-name Accuracy \
      --dimensions Name=Model,Value=$model --statistic Minimum --period 86400 --evaluation-periods 1 \
      --threshold 0.85 --comparison-operator LessThanThreshold --treat-missing-data notBreaching \
      --alarm-actions "$topic" "$FN_ARN:flowcast-retrain"
    echo "  alarm flowcast-accuracy-$model (below 85% -> email + retrain)"
  done

  # A failed or stopped training job -> email.
  aws events put-rule --name flowcast-training-failed --event-pattern \
    '{"source":["aws.sagemaker"],"detail-type":["SageMaker Training Job State Change"],"detail":{"TrainingJobStatus":["Failed","Stopped"]}}' >/dev/null
  aws events put-targets --rule flowcast-training-failed --targets "Id=email,Arn=$topic" >/dev/null
  echo "  rule flowcast-training-failed"
}

step_update() {
  for fn in flowcast-predict flowcast-retrain flowcast-monitor; do
    aws lambda get-function --function-name "$fn" >/dev/null 2>&1 || continue
    aws lambda update-function-code --function-name "$fn" --image-uri "$IMAGE" >/dev/null
    aws lambda wait function-updated --function-name "$fn"
    echo "  $fn -> newest image"
  done
}

step_status() {
  echo "Lambdas:"; aws lambda list-functions --query "Functions[?starts_with(FunctionName,'flowcast')].[FunctionName,PackageType,Architectures[0],MemorySize,Timeout]" --output table
  echo "Schedules:"; aws scheduler list-schedules --query "Schedules[?starts_with(Name,'flowcast')].[Name,State]" --output table
  echo "Alarms:"; aws cloudwatch describe-alarms --alarm-name-prefix flowcast --query "MetricAlarms[].[AlarmName,StateValue]" --output table
  echo "API:"; aws apigatewayv2 get-apis --query "Items[?Name=='flowcast-api'].ApiEndpoint" --output text
  echo "Newest models:"; aws s3 ls "s3://$BUCKET/models/final/" --recursive | tail -3
}

case "${1:-}" in
  build) step_build ;;
  permissions) step_permissions ;;
  retrain) step_retrain ;;
  training-status) step_training_status ;;
  predict) step_predict ;;
  api) step_api ;;
  monitor) step_monitor ;;
  schedules) step_schedules ;;
  alerts) shift; step_alerts "$@" ;;
  update) step_update ;;
  status) step_status ;;
  *) sed -n '2,17p' "$0"; exit 1 ;;
esac
