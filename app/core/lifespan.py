import logging
from contextlib import asynccontextmanager
from pathlib import Path
import torch

from app.config.settings import config
from app.utils.memory_utils import get_system_info

logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan_manager(app):
    """Manage app lifespan - startup and shutdown"""
    # Startup
    logger.info("🚀 Starting Production Dental Analysis API...")
    
    # Create necessary directories
    for folder in [config.UPLOAD_FOLDER, config.OUTPUT_FOLDER, config.TEMP_FOLDER]:
        Path(folder).mkdir(exist_ok=True)
    
    # Log system information
    sys_info = get_system_info()
    # logger.info(f"System Info: {json.dumps(sys_info, indent=2)}")
    
    logger.info("✅ Production API startup completed")
    
    yield
    
    # Shutdown
    logger.info("🔄 Shutting down Production API...")
    
    # Clear model cache
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    logger.info("✅ Production API shutdown completed")