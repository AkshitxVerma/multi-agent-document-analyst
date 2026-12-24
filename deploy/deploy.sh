#!/usr/bin/env bash
# Build the image with Cloud Build and deploy an IAM-protected Cloud Run service,
# plus a Cloud Run Job for ingestion. Reads VECTOR_* settings from the environment (.env).
set -euo pipefail

: "${GOOGLE_CLOUD_PROJECT:?set GOOGLE_CLOUD_PROJECT}"
: "${VECTOR_INDEX_ID:?run 'docanalyst provision-index' first}"
: "${VECTOR_INDEX_ENDPOINT_ID:?run 'docanalyst provision-index' first}"
REGION="${GOOGLE_CLOUD_LOCATION:-us-central1}"
REPO="${AR_REPO:-docanalyst}"
SERVICE="${SERVICE:-docanalyst}"
SA="${SA_NAME:-docanalyst-run}@${GOOGLE_CLOUD_PROJECT}.iam.gserviceaccount.com"
IMAGE="${REGION}-docker.pkg.dev/${GOOGLE_CLOUD_PROJECT}/${REPO}/${SERVICE}:$(date +%Y%m%d-%H%M%S)"

ENV_VARS="BACKEND=vertex,GOOGLE_CLOUD_PROJECT=${GOOGLE_CLOUD_PROJECT},GOOGLE_CLOUD_LOCATION=${REGION}"
ENV_VARS+=",VECTOR_INDEX_ID=${VECTOR_INDEX_ID},VECTOR_INDEX_ENDPOINT_ID=${VECTOR_INDEX_ENDPOINT_ID}"
ENV_VARS+=",VECTOR_DEPLOYED_INDEX_ID=${VECTOR_DEPLOYED_INDEX_ID:-docanalyst_deployed}"
ENV_VARS+=",ROUTER_MODEL=${ROUTER_MODEL:-gemini-2.5-flash},ANSWER_MODEL=${ANSWER_MODEL:-gemini-2.5-flash}"
ENV_VARS+=",CRITIC_MODEL=${CRITIC_MODEL:-gemini-2.5-flash},SELF_CHECK_ENABLED=${SELF_CHECK_ENABLED:-true}"
ENV_VARS+=",AUTH_MODE=${AUTH_MODE:-google_id_token},ENABLE_CLOUD_TRACE=${ENABLE_CLOUD_TRACE:-true}"
[[ -n "${ALLOWED_DOMAIN:-}" ]] && ENV_VARS+=",ALLOWED_DOMAIN=${ALLOWED_DOMAIN}"

echo "==> building $IMAGE"
gcloud builds submit --tag "$IMAGE" .

echo "==> deploying Cloud Run service $SERVICE (IAM-protected)"
gcloud run deploy "$SERVICE" \
  --image "$IMAGE" --region "$REGION" \
  --service-account "$SA" \
  --no-allow-unauthenticated \
  --cpu 1 --memory 1Gi --concurrency 20 --timeout 120 \
  --min-instances "${MIN_INSTANCES:-0}" --max-instances "${MAX_INSTANCES:-10}" \
  --set-env-vars "$ENV_VARS"

URL="$(gcloud run services describe "$SERVICE" --region "$REGION" --format 'value(status.url)')"
# ID tokens minted for the service URL carry it as the audience.
gcloud run services update "$SERVICE" --region "$REGION" --update-env-vars "AUTH_AUDIENCE=${URL}" >/dev/null

echo "==> ingestion job (run with: gcloud run jobs execute ${SERVICE}-ingest --region $REGION --args=ingest,gs://BUCKET/docs/)"
gcloud run jobs deploy "${SERVICE}-ingest" \
  --image "$IMAGE" --region "$REGION" --service-account "$SA" \
  --memory 2Gi --task-timeout 3600 \
  --command docanalyst --args "ingest,/app/data/sample_docs" \
  --set-env-vars "$ENV_VARS"

cat <<EOF

Service URL: $URL
Try it:
  curl -s -X POST "$URL/v1/ask" \\
    -H "Authorization: Bearer \$(gcloud auth print-identity-token --audiences=$URL)" \\
    -H "Content-Type: application/json" \\
    -d '{"question": "What is the nightly hotel cap in London?"}' | jq .
EOF
