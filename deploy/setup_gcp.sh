#!/usr/bin/env bash
# One-time project setup: APIs, Artifact Registry, Firestore, runtime service account + IAM.
set -euo pipefail

: "${GOOGLE_CLOUD_PROJECT:?set GOOGLE_CLOUD_PROJECT}"
REGION="${GOOGLE_CLOUD_LOCATION:-us-central1}"
REPO="${AR_REPO:-docanalyst}"
SA_NAME="${SA_NAME:-docanalyst-run}"
SA="${SA_NAME}@${GOOGLE_CLOUD_PROJECT}.iam.gserviceaccount.com"

gcloud config set project "$GOOGLE_CLOUD_PROJECT"

echo "==> enabling APIs"
gcloud services enable \
  run.googleapis.com aiplatform.googleapis.com firestore.googleapis.com \
  artifactregistry.googleapis.com cloudbuild.googleapis.com secretmanager.googleapis.com \
  cloudtrace.googleapis.com logging.googleapis.com storage.googleapis.com

echo "==> Artifact Registry repo"
gcloud artifacts repositories describe "$REPO" --location "$REGION" >/dev/null 2>&1 || \
  gcloud artifacts repositories create "$REPO" --repository-format=docker --location "$REGION"

echo "==> Firestore (native mode) for chunk payloads"
gcloud firestore databases describe --database="(default)" >/dev/null 2>&1 || \
  gcloud firestore databases create --location="$REGION" --type=firestore-native

echo "==> runtime service account"
gcloud iam service-accounts describe "$SA" >/dev/null 2>&1 || \
  gcloud iam service-accounts create "$SA_NAME" --display-name "Doc Analyst Cloud Run runtime"

for ROLE in roles/aiplatform.user roles/datastore.user roles/logging.logWriter \
            roles/cloudtrace.agent roles/storage.objectViewer roles/secretmanager.secretAccessor; do
  gcloud projects add-iam-policy-binding "$GOOGLE_CLOUD_PROJECT" \
    --member "serviceAccount:$SA" --role "$ROLE" --condition=None >/dev/null
done

echo "done. Next: create the vector index with"
echo "  BACKEND=vertex docanalyst provision-index   # ~30 min; prints VECTOR_* ids for .env"
