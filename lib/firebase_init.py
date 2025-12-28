import firebase_admin
from firebase_admin import credentials, firestore, storage
import os
from pathlib import Path
import json

# Path to service account key (in lib folder)
credentials_path = os.path.join(Path(__file__).parent, 'autotrader.json')

# Read credentials file to get project_id
with open(credentials_path) as f:
    cred_dict = json.load(f)
    project_id = cred_dict.get('project_id')

# Initialize Firebase
cred = credentials.Certificate(credentials_path)
firebase_admin.initialize_app(cred, {
  'storageBucket': f'{project_id}.firebasestorage.app'
})

# Get Firestore client
db = firestore.client()
bucket = storage.bucket()

