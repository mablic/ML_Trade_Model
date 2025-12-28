#!/bin/bash
# Deployment script for Firebase Cloud Functions
# Deploys weekday_cloud_function.py and weekly_cloud_function.py

set -e

PROJECT_ID="autotrader-5998a"
REGION="us-central1"

echo "🚀 Deploying Firebase Cloud Functions..."
echo "Project: ${PROJECT_ID}"
echo "Region: ${REGION}"
echo ""

# Deploy weekday function
echo "📦 Deploying weekday_predict_stocks function..."
gcloud functions deploy weekday_predict_stocks \
  --gen2 \
  --runtime=python313 \
  --region=${REGION} \
  --source=. \
  --entry-point=weekday_predict_stocks \
  --trigger-http \
  --allow-unauthenticated \
  --timeout=540s \
  --memory=512MB \
  --max-instances=10

echo "✅ Weekday function deployed"
echo ""

# Deploy weekly function
echo "📦 Deploying weekly_predict_stocks function..."
gcloud functions deploy weekly_predict_stocks \
  --gen2 \
  --runtime=python313 \
  --region=${REGION} \
  --source=. \
  --entry-point=weekly_predict_stocks \
  --trigger-http \
  --allow-unauthenticated \
  --timeout=540s \
  --memory=512MB \
  --max-instances=10

echo "✅ Weekly function deployed"
echo ""
echo "🎉 All functions deployed successfully!"
echo ""
echo "Next steps:"
echo "1. Set up Cloud Scheduler jobs to trigger these functions:"
echo "   - Weekday: */15 * * * 1-5 (every 15 minutes, Mon-Fri)"
echo "   - Weekly: 0 0 * * 6 (every Saturday at midnight)"
echo ""
echo "To create scheduler jobs, run:"
echo "  ./setup_schedulers.sh"

