import asyncio
import time
import uuid
import json
import cv2
import torch
from typing import Dict, Any, AsyncGenerator
import logging

from app.config.settings import config
from app.services.model_service import model_manager
from app.services.image_service import ImageProcessor, BoneLossProcessor
from app.utils.mapping_utils import compute_iou_mappings_gpu, compute_iou_mappings_cpu_fallback, gpu_based_mask_matching, calculate_mask_overlaps_cpu

logger = logging.getLogger(__name__)

# Global storage for async results and active requests
async_results: Dict[str, Any] = {}
active_requests: Dict[str, Any] = {}

class RequestContext:
    """Context for individual requests with async result tracking"""
    
    def __init__(self, request_id: str = None):
        self.request_id = request_id or str(uuid.uuid4())
        self.start_time = time.time()
        self.temp_files: list = []
        self.gpu_allocated = False
        self.cleanup_callbacks: list = []
        self.result_ready = asyncio.Event()
        self.partial_results: Dict[str, Any] = {}
        
    def add_temp_file(self, file_path: str):
        """Track temporary files for cleanup"""
        self.temp_files.append(file_path)
        
    def add_cleanup_callback(self, callback: callable):
        """Add cleanup callback"""
        self.cleanup_callbacks.append(callback)
        
    def set_partial_result(self, key: str, value: Any):
        """Set a partial result and notify waiters"""
        self.partial_results[key] = value
        self.result_ready.set()
        
    def cleanup(self):
        """Clean up resources for this request"""
        # Clean up temp files
        for file_path in self.temp_files:
            try:
                if os.path.exists(file_path):
                    os.unlink(file_path)
                    logger.debug(f"Cleaned up temp file: {file_path}")
            except Exception as e:
                logger.warning(f"Failed to cleanup temp file {file_path}: {e}")
        
        # Run cleanup callbacks
        for callback in self.cleanup_callbacks:
            try:
                callback()
            except Exception as e:
                logger.warning(f"Cleanup callback failed: {e}")
        
        # Free GPU memory if allocated
        if self.gpu_allocated and torch.cuda.is_available():
            torch.cuda.empty_cache()
            
        elapsed = time.time() - self.start_time
        logger.info(f"Request {self.request_id} completed in {elapsed:.2f}s")

# Async wrapper for dual model inference
async def run_model_inference_dual_async(
    raw_image,
    enhanced_image,
    model_name: str,
    model_type: str,
    include_mask_coords: bool = True
) -> Dict[str, Any]:
    """Async wrapper for dual model inference"""
    loop = asyncio.get_event_loop()
    
    # Run inference in thread pool
    def _run_inference():
        model = model_manager.get_model(model_name)
        if model_name == 'boneloss':
            return BoneLossProcessor.process_boneloss_dual(raw_image, enhanced_image, model)
        else:
            return ImageProcessor.run_model_inference_dual(
                raw_image, enhanced_image, model, model_type, 
                include_mask_coords=include_mask_coords
            )
    
    return await loop.run_in_executor(None, _run_inference)

async def run_model_inference_async(image, model_name: str, model_type: str, include_mask_coords: bool = True):
    """Async wrapper for single model inference"""
    loop = asyncio.get_event_loop()
    
    def _run_inference():
        model = model_manager.get_model(model_name)
        if torch.cuda.is_available():
            with torch.cuda.amp.autocast():
                results = model(image, conf=0.3, iou=0.2, device=model.device, imgsz=1080)
                torch.cuda.synchronize()
        else:
            results = model(image, conf=0.3, iou=0.2, device='cpu', imgsz=1080)
        
        return ImageProcessor._process_model_results(results, model, model_type, include_mask_coords)
    
    return await loop.run_in_executor(None, _run_inference)

# Process dental image with dual processing
async def process_dental_image_dual_async(
    raw_path: str,
    enhanced_path: str,
    context: RequestContext
) -> AsyncGenerator[Dict[str, Any], None]:
    """Process dental images (both raw and enhanced) and yield results as they become available"""
    
    # Load both images
    raw_image = cv2.imread(raw_path)
    enhanced_image = cv2.imread(enhanced_path)
    
    if raw_image is None or enhanced_image is None:
        yield {
            "error": "Failed to load images",
            "status": "error"
        }
        return
    
    # Initialize result structure matching Flask but with dual processing
    results = {
        'OPG Segmentation': {
            'raw_image': None,
            'enhanced_image': None
        },
        'OPG Detection': {
            'raw_image': None,
            'enhanced_image': None
        },
        'Boneloss Key Point': {
            'raw_image': None,
            'enhanced_image': None
        },
        'Classification': {
            'Gender': {
                'raw_image': None,
                'enhanced_image': None
            },
            'Age': {
                'raw_image': None,
                'enhanced_image': None
            }
        }
    }
    
    # Define processing tasks
    tasks = [
        ('segmentation', 'segmentation', 'OPG Segmentation'),
        ('detection', 'detection', 'OPG Detection'),
        ('boneloss', 'boneloss', 'Boneloss Key Point'),
        ('gender', 'classification', 'Gender'),
        ('age', 'classification', 'Age')
    ]
    
    # Process models concurrently
    async def process_model(model_name, model_type, result_key):
        try:
            result = await run_model_inference_dual_async(
                raw_image, enhanced_image, model_name, model_type,
                include_mask_coords=(model_type == 'segmentation')
            )
            
            # Update results based on key
            if result_key in ['Gender', 'Age']:
                results['Classification'][result_key] = result
            else:
                results[result_key] = result
            
            # Yield partial result
            return {
                "type": "partial",
                "model": model_name,
                "key": result_key,
                "data": result,
                "timestamp": time.time()
            }
        except Exception as e:
            logger.error(f"Error in {model_name}: {e}")
            # Return error result with dual structure
            default_result = {
                "raw_image": {
                    "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
                    "scaling_factor": 0.0,
                    "bone_loss_threshold": 0.0,
                    "measurements": []
                } if model_name == 'boneloss' else [],
                "enhanced_image": {
                    "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
                    "scaling_factor": 0.0,
                    "bone_loss_threshold": 0.0,
                    "measurements": []
                } if model_name == 'boneloss' else []
            }
            
            if result_key in ['Gender', 'Age']:
                results['Classification'][result_key] = default_result
            else:
                results[result_key] = default_result
                
            return {
                "type": "error",
                "model": model_name,
                "error": str(e)
            }
    
    # Run all tasks concurrently
    model_tasks = [process_model(model_name, model_type, result_key) 
                   for model_name, model_type, result_key in tasks]
    
    # Process results as they complete
    for coro in asyncio.as_completed(model_tasks):
        partial_result = await coro
        yield partial_result
    
    # Yield final complete result
    yield {
        "type": "complete",
        "data": results,
        "timestamp": time.time()
    }

# Process RVG image with dual processing
async def process_rvg_image_dual_async(
    raw_path: str,
    enhanced_path: str,
    context: RequestContext
) -> AsyncGenerator[Dict[str, Any], None]:
    """Process RVG images (both raw and enhanced) and yield results as they become available"""
    
    # Load both images
    raw_image = cv2.imread(raw_path)
    enhanced_image = cv2.imread(enhanced_path)
    
    if raw_image is None or enhanced_image is None:
        yield {
            "error": "Failed to load images",
            "rvg_instance": {"raw_image": [], "enhanced_image": []},
            "rvg_detection": {"raw_image": [], "enhanced_image": []}
        }
        return
    
    # Process models
    tasks = [
        ('rvg_instance', 'segmentation'),
        ('rvg_detection', 'detection')
    ]
    
    results = {}
    
    for model_name, model_type in tasks:
        try:
            result = await run_model_inference_dual_async(
                raw_image, enhanced_image, model_name, model_type,
                include_mask_coords=(model_type == 'segmentation')
            )
            results[model_name] = result
            
            # Yield partial result
            yield {
                "type": "partial",
                "model": model_name,
                "data": result,
                "timestamp": time.time()
            }
        except Exception as e:
            logger.error(f"Error in {model_name}: {e}")
            results[model_name] = {"raw_image": [], "enhanced_image": []}
            yield {
                "type": "error",
                "model": model_name,
                "error": str(e)
            }
    
    # Yield final result matching Flask format
    yield {
        "type": "complete",
        "data": results,
        "timestamp": time.time()
    }

# Async numbering and mapping processing
async def process_numbering_and_mapping_async(
    file_path: str,
    context: RequestContext
) -> AsyncGenerator[Dict[str, Any], None]:
    """Process numbering and mapping with async result streaming"""
    
    # Load image
    image = cv2.imread(file_path)
    if image is None:
        yield {
            "status": "error",
            "error": "Failed to load image",
            "message": f"Could not read image at {file_path}"
        }
        return
    
    logger.info(f"Processing numbering and mapping for: {file_path}")
    
    # Standard parameters
    standard_params = {
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'imgsz': 1080,
        'verbose': False
    }
    
    # Run models concurrently
    loop = asyncio.get_event_loop()
    
    # Step 1: Get numbering detections
    numbering_detections = await run_model_inference_async(
        image, 'numbering', 'detection', include_mask_coords=False
    )
    
    # Yield numbering results immediately
    yield {
        "type": "partial",
        "stage": "numbering",
        "data": numbering_detections,
        "timestamp": time.time()
    }
    
    # Step 2: Run all models for mapping in parallel
    async def run_model_raw(model_name: str, conf: float):
        def _run():
            model = model_manager.get_model(model_name)
            return model(image, conf=conf, iou=0.2, **standard_params)
        return await loop.run_in_executor(None, _run)
    
    # Run models concurrently
    numbering_task = run_model_raw('numbering', 0.5)
    detection_task = run_model_raw('detection', 0.3)
    segmentation_task = run_model_raw('segmentation', 0.3)
    
    numbering_results, detection_results, segmentation_results = await asyncio.gather(
        numbering_task, detection_task, segmentation_task
    )
    
    # Step 3: Process annotation mapping
    if torch.cuda.is_available():
        annotation_mappings = compute_iou_mappings_gpu(numbering_results, detection_results)
    else:
        annotation_mappings = compute_iou_mappings_cpu_fallback(numbering_results, detection_results)
    
    annotation_mapping = {
        "status": "success",
        "disease_detections": len(detection_results[0].boxes) if detection_results and detection_results[0].boxes else 0,
        "tooth_detections": len(numbering_results[0].boxes) if numbering_results and numbering_results[0].boxes else 0,
        "mappings": annotation_mappings
    }
    
    # Yield annotation mapping
    yield {
        "type": "partial",
        "stage": "annotation_mapping",
        "data": annotation_mapping,
        "timestamp": time.time()
    }
    
    # Step 4: Process segmentation mapping
    segmentation_mapping = await process_segmentation_mapping_async(
        numbering_results, segmentation_results
    )
    
    # Yield segmentation mapping
    yield {
        "type": "partial",
        "stage": "segmentation_mapping",
        "data": segmentation_mapping,
        "timestamp": time.time()
    }
    
    # Yield final complete result
    yield {
        "type": "complete",
        "data": {
            "status": "success",
            "processing_info": {
                "device_used": standard_params['device'],
                "image_shape": image.shape,
                "filename": Path(file_path).name
            },
            "numbering": numbering_detections,
            "annotation_mapping": annotation_mapping,
            "segmentation_mapping": segmentation_mapping,
            "summary": {
                "total_numbering_detections": len(numbering_detections),
                "total_annotation_mappings": len(annotation_mapping.get('mappings', [])),
                "total_segmentation_mappings": len(segmentation_mapping.get('mappings', []))
            }
        },
        "timestamp": time.time()
    }

async def process_segmentation_mapping_async(numbering_results, segmentation_results):
    """Process segmentation mapping asynchronously"""
    try:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # Extract data
        if segmentation_results and len(segmentation_results) > 0 and segmentation_results[0].masks is not None:
            disease_masks = segmentation_results[0].masks.data
            disease_classes = [
                clean_class_name(model_manager.models['segmentation'].names[int(cls)]) 
                for cls in (segmentation_results[0].boxes.cls.cpu().numpy() 
                           if torch.cuda.is_available() 
                           else segmentation_results[0].boxes.cls.numpy())
            ]
        else:
            return {
                "status": "success",
                "disease_detections": 0,
                "tooth_detections": 0,
                "mappings": []
            }
        
        if numbering_results and len(numbering_results) > 0 and numbering_results[0].masks is not None:
            tooth_masks = numbering_results[0].masks.data
            tooth_classes = [
                clean_class_name(model_manager.models['numbering'].names[int(cls)]) 
                for cls in (numbering_results[0].boxes.cls.cpu().numpy() 
                           if torch.cuda.is_available() 
                           else numbering_results[0].boxes.cls.numpy())
            ]
            tooth_confidences = (numbering_results[0].boxes.conf.cpu().numpy() 
                               if torch.cuda.is_available() 
                               else numbering_results[0].boxes.conf.numpy())
        else:
            return {
                "status": "success",
                "disease_detections": len(disease_masks),
                "tooth_detections": 0,
                "mappings": []
            }
        
        # Use appropriate method based on device
        if torch.cuda.is_available():
            return gpu_based_mask_matching(
                disease_masks, tooth_masks, disease_classes,
                tooth_classes, tooth_confidences, 0.15
            )
        else:
            mappings = calculate_mask_overlaps_cpu(
                disease_masks, tooth_masks, disease_classes,
                tooth_classes, tooth_confidences, 0.15
            )
            return {
                "status": "success",
                "mappings": mappings,
                "disease_detections": len(disease_masks),
                "tooth_detections": len(tooth_masks)
            }
            
    except Exception as e:
        logger.error(f"Segmentation mapping failed: {e}")
        return {
            "status": "error",
            "disease_detections": 0,
            "tooth_detections": 0,
            "mappings": [],
            "error": str(e)
        }