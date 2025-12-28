"""
Firebase Cloud Function - Triggered every 15 minutes on weekdays by Cloud Scheduler
Runs trading predictions and saves results to Firebase Firestore
"""

import functions_framework
from firebase_admin import initialize_app
import firebase_admin
from datetime import datetime
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize Firebase
try:
    initialize_app()
except:
    pass  # Already initialized


@functions_framework.http
def weekday_predict_stocks(request):
    """
    Cloud Function triggered every 15 minutes on weekdays (Monday-Friday) by Cloud Scheduler
    Runs LSTM model predictions and saves to Firebase Firestore
    
    Schedule: */15 * * * 1-5 (Every 15 minutes, Monday through Friday)
    """
    try:
        logger.info("=" * 80)
        logger.info("🚀 Weekday prediction task started")
        logger.info(f"   Execution time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        logger.info("=" * 80)
        
        # Import here to avoid issues at initialization
        from main import make_predictions_on_next_data
        
        # Run predictions
        logger.info("🔮 Calling make_predictions_on_next_data...")
        make_predictions_on_next_data()
        
        logger.info("=" * 80)
        logger.info("✅ Weekday prediction task completed successfully")
        logger.info("=" * 80)
        
        return {
            'status': 'success', 
            'message': 'Weekday predictions completed and saved to Firebase',
            'timestamp': datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error("=" * 80)
        logger.error(f"❌ Error in weekday prediction task: {str(e)}", exc_info=True)
        logger.error("=" * 80)
        return {
            'status': 'error', 
            'message': str(e),
            'timestamp': datetime.now().isoformat()
        }

