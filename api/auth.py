# api/auth.py
import os
import json
from cryptography.fernet import Fernet
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request
from sqlalchemy.orm import Session

from . import models
from .config import settings

fernet = Fernet(settings.secret_key.encode())

# Updated scopes to include Calendar API
SCOPES = [
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/gmail.modify",
    "https://www.googleapis.com/auth/calendar"
]
CREDENTIALS_FILE = "credentials.json"

def encrypt_token(token_json: str) -> str:
    return fernet.encrypt(token_json.encode()).decode()

def decrypt_token(encrypted_token: str) -> str:
    return fernet.decrypt(encrypted_token.encode()).decode()

def get_user_credentials(db: Session, user_email: str = "default.user@example.com"):
    db_user = db.query(models.User).filter(models.User.email == user_email).first()

    if not db_user:
        db_user = models.User(email=user_email)
        db.add(db_user)
        db.commit()
        db.refresh(db_user)

    creds = None
    if db_user.encrypted_token:
        try:
            token_json = decrypt_token(db_user.encrypted_token)
            creds = Credentials.from_authorized_user_info(json.loads(token_json), SCOPES)
        except Exception as e:
            print(f"Error decrypting token: {e}")
            creds = None
    
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            try:
                creds.refresh(Request())
            except Exception as e:
                print(f"Error refreshing token: {e}")
                creds = None
        
        if not creds:
            if not os.path.exists(CREDENTIALS_FILE):
                raise FileNotFoundError(f"Error: {CREDENTIALS_FILE} not found.")
            flow = InstalledAppFlow.from_client_secrets_file(CREDENTIALS_FILE, SCOPES)
            creds = flow.run_local_server(port=0)
        
        db_user.encrypted_token = encrypt_token(creds.to_json())
        db.commit()
        
    return creds