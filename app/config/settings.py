import os
from pathlib import Path
from typing import Dict, List, Optional, Set
from pydantic_settings import BaseSettings
from dotenv import load_dotenv

load_dotenv()

class ProductionConfig(BaseSettings):
    """Production configuration matching Flask app structure"""
    
    # Server settings
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    WORKERS: int = 1
    
    # File settings
    UPLOAD_FOLDER: str = "uploads"
    OUTPUT_FOLDER: str = "outputs"
    TEMP_FOLDER: str = "temp"
    MAX_CONTENT_LENGTH: int = 16 * 1024 * 1024
    ALLOWED_EXTENSIONS: set = {'jpg', 'png', 'bmp', 'pdf', 'jpeg', 'webp', 'mp3', 'mp4', 'wav', 'm4a', 'flac', 'ogg'}
    
    # Performance settings
    MEMORY_THRESHOLD_MB: int = 500
    MAX_CONCURRENT_REQUESTS: int = 20
    REQUEST_QUEUE_SIZE: int = 50
    REQUEST_TIMEOUT: int = 300
    CLEANUP_INTERVAL: int = 3600
    
    # Model settings
    MODEL_PATHS: Dict[str, str] = {
        'segmentation': 'opg seg final.pt',
        'detection': 'opg annot.pt',
        'numbering': 'best_numbering.pt',
        'rvg_instance': 'rvg seg.pt',
        'rvg_detection': 'best_rvg_annotation.pt',
        'boneloss': 'best_boneloss_model.pt',
        'gender': 'best_gender.pt',
        'age': 'best_age.pt'
    }
    
    # API Keys — MUST EXIST IF THEY ARE IN .env
    GOOGLE_API_KEY: Optional[str] = None
    GEMINI_API_KEY: Optional[str] = None
    OPENAI_API_KEY: Optional[str] = None
    OPENAI_API_KEY_1: Optional[str] = None   # your own extra key

    # CORS
    ALLOWED_ORIGINS: List[str] = [
        "http://localhost:3000",
        "https://test-frontend-q34c.onrender.com",
        "https://medecro.co",
        "https://medecro.ai",
        "https://frontend.medecro.ai",
        "https://backend.medecro.ai",
        "http://localhost:8080",
        "http://localhost"
    ]
    
    class Config:
        env_file = ".env"
        case_sensitive = True


# Initialize configuration
config = ProductionConfig()

# Create required directories
Path(config.UPLOAD_FOLDER).mkdir(exist_ok=True)
Path(config.OUTPUT_FOLDER).mkdir(exist_ok=True)
Path(config.TEMP_FOLDER).mkdir(exist_ok=True)
