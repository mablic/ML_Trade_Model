"""
Firebase Storage utilities for saving and loading ML models (.pth files)
"""

import sys
from pathlib import Path
import os
import io
import torch
import pickle
from datetime import datetime
from sklearn.preprocessing import StandardScaler

# Add lib directory to path
sys.path.insert(0, str(Path(__file__).parent))

from firebase_init import bucket

def upload_model_to_firebase(model_object, firebase_path: str, model_number: int):
    try:
        # Convert model to bytes in memory
        buffer = io.BytesIO()
        torch.save(model_object.state_dict(), buffer)
        buffer.seek(0)
        
        # Upload directly to Firebase Storage
        blob_path = f"models/{firebase_path}_{model_number}.pth"
        blob = bucket.blob(blob_path)
        blob.upload_from_string(buffer.read(), content_type='application/octet-stream')
        
        return True
        
    except Exception as e:
        return False

def download_model_from_firebase(firebase_path: str, model_number: int):
    try:
        # Download from Firebase Storage into memory
        blob_path = f"models/{firebase_path}_{model_number}.pth"
        blob = bucket.blob(blob_path)
        
        # Check if blob exists
        if not blob.exists():
            raise FileNotFoundError(f"Model file not found: {blob_path}")
        
        model_bytes = blob.download_as_bytes()  
        
        # Validate that we got actual data
        if not model_bytes or len(model_bytes) == 0:
            raise ValueError(f"Downloaded model file is empty: {blob_path}")
        
        return model_bytes
    except Exception as e:
        import logging
        logger = logging.getLogger(__name__)
        logger.error(f"Error downloading model {firebase_path}_{model_number}: {str(e)}", exc_info=True)
        raise  # Re-raise instead of returning None

def save_scaler_to_firestore_params(scaler: StandardScaler, model_name: str):
    """Save scaler to Firebase Storage as pickled bytes (similar to model upload)"""
    try:
        # Convert scaler to bytes in memory
        buffer = io.BytesIO()
        pickle.dump(scaler, buffer)
        buffer.seek(0)
        
        # Upload directly to Firebase Storage
        blob_path = f"scalers/{model_name}.pkl"
        blob = bucket.blob(blob_path)
        blob.upload_from_string(buffer.read(), content_type='application/octet-stream')
        
        return True
    except Exception as e:
        import logging
        logger = logging.getLogger(__name__)
        logger.error(f"Error saving scaler for {model_name}: {str(e)}", exc_info=True)
        return False

def get_scaler_from_firestore_params(model_name: str) -> StandardScaler:
    """Load scaler from Firebase Storage"""
    try:
        # Download from Firebase Storage into memory
        blob_path = f"scalers/{model_name}.pkl"
        blob = bucket.blob(blob_path)
        
        # Check if blob exists
        if not blob.exists():
            raise FileNotFoundError(f"Scaler file not found: {blob_path}")
        
        scaler_bytes = blob.download_as_bytes()
        
        # Validate that we got actual data
        if not scaler_bytes or len(scaler_bytes) == 0:
            raise ValueError(f"Downloaded scaler file is empty: {blob_path}")
        
        # Load scaler from bytes
        buffer = io.BytesIO(scaler_bytes)
        return pickle.load(buffer)
    except Exception as e:
        import logging
        logger = logging.getLogger(__name__)
        logger.error(f"Error loading scaler for {model_name}: {str(e)}", exc_info=True)
        raise


if __name__ == '__main__':
    print("=" * 50)
    print("Firebase Storage Test")
    print("=" * 50)
    
    # Test 1: Upload text content as binary
    print("\n📤 Test 1: Uploading test data...")
    test_content = b"This is test model data\nGenerated on cloud\nNo local files!"
    
    try:
        blob = bucket.blob("models/test_model.txt")
        blob.upload_from_string(test_content, content_type='text/plain')
        print("✅ Test data uploaded to Firebase Storage: models/test_model.txt")
    except Exception as e:
        print(f"❌ Upload failed: {str(e)}")
    
    # Test 2: Download text content
    print("\n📥 Test 2: Downloading test data...")
    try:
        blob = bucket.blob("models/test_model.txt")
        downloaded_content = blob.download_as_bytes()
        print(f"✅ Test data downloaded from Firebase Storage")
        print(f"Content: {downloaded_content.decode()}")
    except Exception as e:
        print(f"❌ Download failed: {str(e)}")
    
    print("\n" + "=" * 50)
    print("✅ Test completed!")
    print("=" * 50)
