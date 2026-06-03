# api/config.py
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    # Database settings
    database_url: str

    # Auth settings
    secret_key: str
    
    # Gemini API Key for RAG system
    gemini_api_key: str
    
    class Config:
        env_file = ".env"

# Create a single, reusable instance of the settings
settings = Settings()