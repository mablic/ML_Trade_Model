#!/bin/bash
# Deployment script for Cloud Run service
# Deploys a single Cloud Run service that handles both weekday and weekly predictions

set -e

PROJECT_ID="autotrader-5998a"
REGION="us-central1"
SERVICE_NAME="trading-predictions"
IMAGE_NAME="gcr.io/${PROJECT_ID}/${SERVICE_NAME}"

echo "🚀 Deploying to Cloud Run..."
echo "Project: ${PROJECT_ID}"
echo "Region: ${REGION}"
echo "Service: ${SERVICE_NAME}"
echo ""

# Build the Docker image
echo "📦 Building Docker image..."
gcloud builds submit --tag ${IMAGE_NAME} --project=${PROJECT_ID}

echo "✅ Image built successfully"
echo ""

# Deploy to Cloud Run
echo "🚀 Deploying to Cloud Run..."
gcloud run deploy ${SERVICE_NAME} \
  --image=${IMAGE_NAME} \
  --platform=managed \
  --region=${REGION} \
  --allow-unauthenticated \
  --memory=2Gi \
  --cpu=2 \
  --timeout=3600 \
  --max-instances=1 \
  --min-instances=0 \
  --port=8080 \
  --project=${PROJECT_ID}

echo ""
echo "✅ Cloud Run service deployed successfully!"
echo ""
echo "Service URL:"
gcloud run services describe ${SERVICE_NAME} --region=${REGION} --format="value(status.url)"
echo ""
echo "Next steps:"
echo "1. Set up Cloud Scheduler jobs:"
echo "   ./setup_cloud_run_schedulers.sh"

