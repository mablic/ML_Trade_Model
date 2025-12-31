import firebase_admin
from firebase_admin import credentials, firestore, storage
import os
from pathlib import Path
import json

# Try to use service account file for local development
# In Cloud Functions, use default credentials
credentials_path = os.path.join(Path(__file__).parent, 'autotrader.json')

# Get project ID - prefer from env, fallback to hardcoded
PROJECT_ID = os.environ.get('GOOGLE_CLOUD_PROJECT') or os.environ.get('GCP_PROJECT') or 'autotrader-5998a'

def _initialize_firebase():
    """Initialize Firebase Admin SDK with proper storage bucket configuration"""
    if firebase_admin._apps:
        # Already initialized, check if it has storage bucket
        app = firebase_admin.get_app()
        # If bucket name is needed, we'll specify it when getting the bucket
        return
    
    try:
        # Try to load from file (local development)
        if os.path.exists(credentials_path):
            with open(credentials_path) as f:
                cred_dict = json.load(f)
                project_id = cred_dict.get('project_id', PROJECT_ID)
            
            cred = credentials.Certificate(credentials_path)
            firebase_admin.initialize_app(cred, {
                'storageBucket': f'{project_id}.firebasestorage.app'
            })
        else:
            # Use default credentials (Cloud Functions/Cloud Run)
            firebase_admin.initialize_app(options={
                'storageBucket': f'{PROJECT_ID}.firebasestorage.app'
            })
    except ValueError as e:
        # Already initialized or other error
        if 'already exists' not in str(e):
            raise

# Initialize Firebase on module load
_initialize_firebase()

# Get Firestore client and Storage bucket - lazy initialization to avoid crashes
def _get_db():
    try:
        _initialize_firebase()
        return firestore.client()
    except Exception as e:
        raise RuntimeError(f"Firebase not initialized. Cannot get Firestore client. Error: {str(e)}")

def _get_bucket():
    try:
        _initialize_firebase()
        # Always specify bucket name explicitly
        bucket_name = f'{PROJECT_ID}.firebasestorage.app'
        return storage.bucket(bucket_name)
    except Exception as e:
        raise RuntimeError(f"Firebase not initialized. Cannot get Storage bucket. Error: {str(e)}")

# Lazy-loaded clients - only initialize when accessed
class _LazyClient:
    def __init__(self, getter_func):
        self._getter = getter_func
        self._client = None
    
    def _ensure_client(self):
        if self._client is None:
            self._client = self._getter()
        return self._client
    
    def __getattr__(self, name):
        client = self._ensure_client()
        return getattr(client, name)

# Export lazy-loaded clients
db = _LazyClient(_get_db)
bucket = _LazyClient(_get_bucket)

