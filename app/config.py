# Configuration module - to be implemented
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    # App Settings
    app_name: str = "KnowledgeBase AI"
    debug: bool = True

    # Database Settings
    lance_db_dir: str = "./lance_db"

    # API Keys
    # We don't define a default value here, meaning GOOGLE_API_KEY is REQUIRED.
    # If it is missing in the environment or .env, the app will refuse to start.
    google_api_key: str

    # Local Models for Embedding & Reranking
    embed_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    rerank_model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Telling Pydantic where to look for environment variables
    model_config = SettingsConfigDict(
        # Read from a file named ".env"
        env_file=".env",
        # Ignore extra variables in .env that we haven't defined in our class
        extra="ignore",
        # Enable case-insensitive matching (so GOOGLE_API_KEY matches google_api_key)
        case_sensitive=False
    )

# Create a single instance of settings to be imported across the app
settings = Settings()
