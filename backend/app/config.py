from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_embedding_model: str = "gemini-embedding-001"
    mongodb_url: str = "mongodb://localhost:27017"
    mongodb_database: str = "career_copilot"
    chroma_host: str = "localhost"
    chroma_port: int = 8000
    jwt_secret: str = "development-only-change-me"
    access_token_minutes: int = 60
    max_upload_mb: int = 10
    frontend_origin: str = "http://localhost:5173"


settings = Settings()
