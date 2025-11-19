import torch
import threading
import os
import logging
from ultralytics import YOLO

from app.config.settings import config

logger = logging.getLogger(__name__)

def clean_class_name(class_name: str) -> str:
    """
    Clean class names by removing common suffixes and prefixes.
    MUST MATCH FLASK IMPLEMENTATION EXACTLY
    """
    if not class_name:
        return class_name
    
    # Define suffixes to remove (order matters - longer first)
    suffixes_to_remove = [
        '_polygon_polygon',
        '_detection_box',
        '_segmentation',
        '_detection',
        '_polygon',
        '_instance',
        '_mask',
        '_bbox',
        '_bbox_bbox'
    ]
    
    # Define prefixes to remove
    prefixes_to_remove = [
        'dental_',
        'tooth_',
        'disease_'
    ]
    
    cleaned_name = class_name.lower()
    
    # Remove suffixes
    for suffix in suffixes_to_remove:
        if cleaned_name.endswith(suffix):
            cleaned_name = cleaned_name[:-len(suffix)]
            break  # Only remove one suffix
    
    # Remove prefixes
    for prefix in prefixes_to_remove:
        if cleaned_name.startswith(prefix):
            cleaned_name = cleaned_name[len(prefix):]
            break  # Only remove one prefix
    
    return cleaned_name

class ProductionModelManager:
    """Model manager matching Flask implementation"""
    
    def __init__(self):
        self.models = {}
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self._model_lock = threading.RLock()
        
        # Set environment variables to optimize CUDA operations (same as Flask)
        if torch.cuda.is_available():
            os.environ['CUDA_LAUNCH_BLOCKING'] = '0'
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.enabled = True
            torch.backends.cudnn.deterministic = False
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        
        logger.info(f"Using device: {self.device}")
        
        if torch.cuda.is_available():
            logger.info(f"CUDA Device: {torch.cuda.get_device_name(0)}")
            logger.info(f"Total GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
            torch.cuda.empty_cache()
        else:
            logger.warning("CUDA is not available. Using CPU for model inference.")
            
        self._load_models()
    
    def _load_models(self):
        """Load all models directly to GPU for faster first inference."""
        try:
            for model_name, model_path in config.MODEL_PATHS.items():
                if not os.path.exists(model_path):
                    logger.warning(f"Model file not found: {model_path}")
                    continue
                    
                logger.info(f"Loading model: {model_name} from {model_path}")
                
                # Load model
                model = YOLO(model_path)
                
                if torch.cuda.is_available():
                    model.to('cuda')
                    if hasattr(model, 'fuse'):
                        model.fuse()
                else:
                    model.to('cpu')
                    
                self.models[model_name] = model
                logger.info(f"Loaded model: {model_name} on {'GPU' if torch.cuda.is_available() else 'CPU'}")
                
        except Exception as e:
            logger.error(f"Error loading models: {e}")
            raise
    
    def get_model(self, model_name: str) -> YOLO:
        """Get model by name"""
        with self._model_lock:
            if model_name not in self.models:
                raise ValueError(f"Model {model_name} not found")
            return self.models[model_name]

# Initialize model manager
model_manager = ProductionModelManager()