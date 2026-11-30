# One image, three jobs (choose with the command):
#   Lambda flowcast-predict  -> CMD src.flowcast.api.lambda_api.handler       (default below)
#   Lambda flowcast-retrain  -> CMD src.flowcast.model.lambda_retrain.handler
#   Lambda flowcast-monitor  -> CMD src.flowcast.model.lambda_monitor.handler
#   SageMaker Training job   -> entrypoint python3 -m src.flowcast.model.train_final_models
# Build from the REPO ROOT:
#   docker build --provenance=false -f deploy/app/Dockerfile -t flowcast-app .
FROM public.ecr.aws/lambda/python:3.12

ENV HOME=/tmp
WORKDIR ${LAMBDA_TASK_ROOT}

COPY deploy/app/requirements.txt ${LAMBDA_TASK_ROOT}/requirements.txt
RUN pip install --no-cache-dir -r ${LAMBDA_TASK_ROOT}/requirements.txt

COPY src ${LAMBDA_TASK_ROOT}/src

CMD ["src.flowcast.api.lambda_api.handler"]
