"""
Cloud Run server - Handles HTTP requests for weekday predictions

Routes:
- /weekday - Runs make_predictions_on_next_data() every 15 minutes on weekdays (Mon-Fri)

Weekday route is triggered by Google Cloud Scheduler:
- Schedule: Every 15 minutes from 8:01 AM to 4:46 PM CST (Monday-Friday)
"""

import functions_framework
from datetime import datetime
import logging
import json
import os

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@functions_framework.http
def run_server(request):
    """
    Main Cloud Run server endpoint
    Handles weekday prediction requests
    
    Schedule:
    - Weekday: Every 15 minutes from 8:01 AM to 4:46 PM CST, Monday-Friday (triggered by Cloud Scheduler)
    """
    try:
        # Get the route from the request path
        path = request.path.strip('/')
        
        logger.info("=" * 80)
        logger.info(f"🚀 Request received: {path}")
        logger.info(f"   Method: {request.method}")
        logger.info(f"   Execution time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        logger.info("=" * 80)
        
        if path == 'weekday' or path == 'weekday_predict_stocks':
            # Weekday prediction: make_predictions_on_next_data()
            # Schedule: Every 15 minutes from 8:01 AM to 4:46 PM CST (Monday-Friday)
            # Triggered by: Cloud Scheduler with schedule "1,16,31,46 8-16 * * 1-5"
            
            logger.info("📅 Running weekday prediction (make_predictions_on_next_data)...")
            import importlib
            main_module = importlib.import_module('main')
            main_module.make_predictions_on_next_data()
            
            logger.info("=" * 80)
            logger.info("✅ Weekday prediction completed successfully")
            logger.info("=" * 80)
            
            response_data = {
                'status': 'success',
                'message': 'Weekday predictions completed and saved to Firebase',
                'timestamp': datetime.now().isoformat()
            }
            return json.dumps(response_data), 200, {'Content-Type': 'application/json'}
            
        elif path == '' or path == 'health':
            # Health check endpoint
            return json.dumps({'status': 'healthy', 'timestamp': datetime.now().isoformat()}), 200, {'Content-Type': 'application/json'}
            
        else:
            # Unknown route
            response_data = {
                'status': 'error',
                'message': f'Unknown route: {path}. Use /weekday',
                'timestamp': datetime.now().isoformat()
            }
            return json.dumps(response_data), 404, {'Content-Type': 'application/json'}
        
    except Exception as e:
        logger.error("=" * 80)
        logger.error(f"❌ Error in Cloud Run server: {str(e)}", exc_info=True)
        logger.error("=" * 80)
        response_data = {
            'status': 'error',
            'message': str(e),
            'timestamp': datetime.now().isoformat()
        }
        return json.dumps(response_data), 500, {'Content-Type': 'application/json'}

