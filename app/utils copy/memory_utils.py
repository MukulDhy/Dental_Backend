import psutil
import torch
import logging

from app.config.settings import config

logger = logging.getLogger(__name__)

def check_available_memory() -> bool:
    """Check if available memory is above threshold."""
    mem = psutil.virtual_memory()
    available_memory = mem.available / (1024 * 1024)
    logger.info(f"Available memory: {available_memory:.2f} MB")
    
    if torch.cuda.is_available():
        total_memory = torch.cuda.get_device_properties(0).total_memory / (1024 * 1024)
        allocated_memory = torch.cuda.memory_allocated() / (1024 * 1024)
        free_memory = total_memory - allocated_memory
        logger.info(f"Available GPU memory: {free_memory:.2f} MB")
        
    return available_memory >= config.MEMORY_THRESHOLD_MB

def get_system_info() -> dict:
    """Get system information"""
    import sys
    import multiprocessing
    
    info = {
        "cpu_count": multiprocessing.cpu_count(),
        "memory_total_mb": psutil.virtual_memory().total / (1024 * 1024),
        "memory_available_mb": psutil.virtual_memory().available / (1024 * 1024),
        "python_version": sys.version,
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available()
    }
    
    if torch.cuda.is_available():
        info["cuda_info"] = {
            "device_name": torch.cuda.get_device_name(0),
            "cuda_version": torch.version.cuda,
            "memory_total_mb": torch.cuda.get_device_properties(0).total_memory / (1024 * 1024),
            "memory_allocated_mb": torch.cuda.memory_allocated() / (1024 * 1024)
        }
    
    return info