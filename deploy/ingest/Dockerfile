# Container image for the daily ingestion Lambda (flowcast-daily-ingest).
# Build from the REPO ROOT (so src/ is visible):
#   docker build --provenance=false -f deploy/ingest/Dockerfile -t flowcast-ingest .
FROM public.ecr.aws/lambda/python:3.12

# Some libraries write small cache files to the home folder; on Lambda only /tmp is writable.
ENV HOME=/tmp

COPY deploy/ingest/requirements.txt ${LAMBDA_TASK_ROOT}/requirements.txt
RUN pip install --no-cache-dir -r ${LAMBDA_TASK_ROOT}/requirements.txt

# Our code. Only src/ is copied - no .env, no data/, no notebooks.
COPY src ${LAMBDA_TASK_ROOT}/src

# module path . function name
CMD ["src.flowcast.ingestion.lambda_ingest.handler"]
