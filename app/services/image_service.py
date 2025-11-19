import cv2
import numpy as np
import torch
import fitz
from pathlib import Path
import logging
from typing import Tuple, Dict, List, Any
from datetime import datetime
import os

from app.config.settings import config
from app.utils.image_utils import enhance_and_save_image
from app.services.model_service import model_manager, clean_class_name

from ultralytics import YOLO


logger = logging.getLogger(__name__)

class ImageProcessor:
    @staticmethod
    def convert_pdf_to_png(file_path: str) -> str:
        """Convert PDF to PNG and return the path to the PNG file."""
        if not file_path.lower().endswith('.pdf'):
            return file_path

        doc = fitz.open(file_path)
        output_filename = f"{Path(file_path).stem}_page0.png"
        output_path = Path(config.UPLOAD_FOLDER) / output_filename

        page = doc.load_page(0)
        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
        pix.save(str(output_path))
        doc.close()

        return str(output_path)

    @staticmethod
    def preprocess_image(image_path: str) -> tuple:
        """Preprocess image and return paths to both raw and enhanced images."""
        # Convert PDF if needed
        if not Path(image_path).suffix.lower() in ['.jpg', '.png', '.bmp', '.jpeg', '.webp']:
            raw_path = ImageProcessor.convert_pdf_to_png(image_path)
        else:
            raw_path = image_path
        
        # Create enhanced version
        enhanced_path = enhance_and_save_image(raw_path)
        
        return raw_path, enhanced_path

    @staticmethod
    def run_model_inference_dual(
        raw_image: np.ndarray,
        enhanced_image: np.ndarray, 
        model: YOLO, 
        model_type: str, 
        include_mask_coords=True, 
        standard_size=1080
    ) -> Dict[str, List[Dict[str, Any]]]:
        """Run model inference on both raw and enhanced images"""
        
        results = {
            "raw_image": [],
            "enhanced_image": []
        }
        
        # Process raw image
        try:
            if torch.cuda.is_available():
                with torch.cuda.amp.autocast():
                    raw_results = model(
                        raw_image, 
                        conf=0.3, 
                        iou=0.2,
                        device=model.device, 
                        imgsz=standard_size
                    )
                    torch.cuda.synchronize()
            else:
                raw_results = model(
                    raw_image, 
                    conf=0.3, 
                    iou=0.2,
                    device='cpu',
                    imgsz=standard_size
                )
            
            results["raw_image"] = ImageProcessor._process_model_results(
                raw_results, model, model_type, include_mask_coords
            )
            
        except RuntimeError as e:
            if 'CUDA out of memory' in str(e) and torch.cuda.is_available():
                logger.warning(f"GPU memory exhausted for {model_type} raw image, falling back to CPU")
                torch.cuda.empty_cache()
                raw_results = model(
                    raw_image, 
                    conf=0.3,
                    iou=0.2,
                    device='cpu', 
                    imgsz=standard_size
                )
                results["raw_image"] = ImageProcessor._process_model_results(
                    raw_results, model, model_type, include_mask_coords
                )
            else:
                logger.error(f"Error processing raw image: {e}")
                results["raw_image"] = []
        
        # Process enhanced image
        try:
            if torch.cuda.is_available():
                with torch.cuda.amp.autocast():
                    enhanced_results = model(
                        enhanced_image, 
                        conf=0.3, 
                        iou=0.2,
                        device=model.device, 
                        imgsz=standard_size
                    )
                    torch.cuda.synchronize()
            else:
                enhanced_results = model(
                    enhanced_image, 
                    conf=0.3, 
                    iou=0.2,
                    device='cpu',
                    imgsz=standard_size
                )
            
            results["enhanced_image"] = ImageProcessor._process_model_results(
                enhanced_results, model, model_type, include_mask_coords
            )
            
        except RuntimeError as e:
            if 'CUDA out of memory' in str(e) and torch.cuda.is_available():
                logger.warning(f"GPU memory exhausted for {model_type} enhanced image, falling back to CPU")
                torch.cuda.empty_cache()
                enhanced_results = model(
                    enhanced_image, 
                    conf=0.3,
                    iou=0.2,
                    device='cpu', 
                    imgsz=standard_size
                )
                results["enhanced_image"] = ImageProcessor._process_model_results(
                    enhanced_results, model, model_type, include_mask_coords
                )
            else:
                logger.error(f"Error processing enhanced image: {e}")
                results["enhanced_image"] = []
        
        # Free GPU memory only if GPU was used
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            
        return results

    @staticmethod
    def _process_model_results(results, model, model_type: str, include_mask_coords=True) -> List[Dict[str, Any]]:
        """Process model results into standardized format"""
        if not results or len(results) == 0:
            logger.info(f"No detections found for {model_type} model")
            return []

        # Handle classification models
        if model_type == 'classification':
            extracted_data = []
            for result in results:
                if result.probs is not None:
                    # Clean the predicted class name
                    predicted_class = clean_class_name(model.names[result.probs.top1])
                    
                    top_predictions = []
                    for idx, conf in zip(result.probs.top5, result.probs.top5conf):
                        clean_name = clean_class_name(model.names[idx])
                        top_predictions.append({
                            'class': clean_name,
                            'confidence': float(conf)
                        })
                    
                    data = {
                        'predicted_class': predicted_class,
                        'confidence': float(result.probs.top1conf),
                        'top_predictions': top_predictions
                    }
                    extracted_data.append(data)
            return extracted_data

        # Handle detection/segmentation models
        extracted_data = []
        for result in results:
            boxes = result.boxes
            if boxes is None or len(boxes) == 0:
                continue
                
            if model_type == 'segmentation' or model == model_manager.models.get('numbering'):
                masks = result.masks
                if masks is None:
                    continue
                    
                for i in range(len(boxes)):
                    # Clean the class name
                    class_name = clean_class_name(model.names[int(boxes[i].cls)])
                    
                    data_point = {
                        'label': class_name,
                        'bbox': boxes[i].xyxy[0].tolist(),
                        'score': float(boxes[i].conf)
                    }
                    
                    if include_mask_coords:
                        mask = masks[i].data.cpu().numpy()[0] if torch.cuda.is_available() else masks[i].data.numpy()[0]
                        y_coords, x_coords = np.where(mask)
                        if len(y_coords) > 0 and len(x_coords) > 0:
                            data_point['mask'] = {
                                'y_coords': y_coords.tolist(),
                                'x_coords': x_coords.tolist()
                            }
                    
                    extracted_data.append(data_point)
            else:
                for i in range(len(boxes)):
                    # Clean the class name
                    class_name = clean_class_name(model.names[int(boxes[i].cls)])
                    
                    extracted_data.append({
                        'label': class_name,
                        'bbox': boxes[i].xyxy[0].tolist(),
                        'score': float(boxes[i].conf)
                    })

        return extracted_data

class BoneLossProcessor:
    @staticmethod
    def calculate_distance(point1, point2):
        return np.linalg.norm(np.array(point1) - np.array(point2))

    @staticmethod
    def get_scaling_factor(image):
        original_height, original_width = image.shape[:2]
        # Use 1080 as the standard resolution base
        base_resolution = 1080
        scaling_factor = max(original_width, original_height) / base_resolution
        return scaling_factor

    @staticmethod
    def process_boneloss_dual(raw_image: np.ndarray, enhanced_image: np.ndarray, model: YOLO) -> Dict[str, Any]:
        """Process both raw and enhanced images for bone loss detection"""
        results = {
            "raw_image": BoneLossProcessor._process_single_boneloss(raw_image, model, "raw"),
            "enhanced_image": BoneLossProcessor._process_single_boneloss(enhanced_image, model, "enhanced")
        }
        return results

    @staticmethod
    def _process_single_boneloss(image: np.ndarray, model: YOLO, image_type: str) -> Dict[str, Any]:
        """Process single image for bone loss detection"""
        # Calculate scaling factor based on 1080 resolution
        scaling_factor = BoneLossProcessor.get_scaling_factor(image)
        base_threshold = 16
        bone_loss_threshold = base_threshold * scaling_factor

        try:
            # Use mixed precision only if GPU is available
            if torch.cuda.is_available():
                with torch.cuda.amp.autocast():
                    results = model(
                        image, 
                        conf=0.20, 
                        iou=0.2,
                        device=model.device, 
                        imgsz=1080
                    )
                    torch.cuda.synchronize()
            else:
                results = model(
                    image, 
                    conf=0.20, 
                    iou=0.2,
                    device='cpu', 
                    imgsz=1080
                )
        except RuntimeError as e:
            if 'CUDA out of memory' in str(e) and torch.cuda.is_available():
                logger.warning(f"GPU memory exhausted for boneloss {image_type}, falling back to CPU")
                torch.cuda.empty_cache()
                results = model(
                    image, 
                    conf=0.20, 
                    iou=0.2,
                    device='cpu', 
                    imgsz=1080
                )
            else:
                raise

        # Record results structure - MUST MATCH FLASK EXACTLY
        analysis_results = {
            "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
            "scaling_factor": float(scaling_factor),
            "bone_loss_threshold": float(bone_loss_threshold),
            "measurements": []
        }

        if not results or len(results) == 0:
            logger.info(f"No bone loss detections found for {image_type} image")
            return analysis_results

        for result in results:
            if result.keypoints is None or len(result.keypoints.xy) == 0:
                continue
                
            # Handle keypoints for both CPU and GPU
            keypoints = result.keypoints.xy.cpu().numpy() if torch.cuda.is_available() else result.keypoints.xy.numpy()
            classes = result.boxes.cls.cpu().numpy() if torch.cuda.is_available() else result.boxes.cls.numpy()

            for idx, points in enumerate(keypoints):
                class_id = int(classes[idx])
                class_name = clean_class_name(model.names[class_id])

                segment_measurements = []
                for i in range(len(points) - 1):
                    point1 = (int(points[i][0]), int(points[i][1]))
                    point2 = (int(points[i + 1][0]), int(points[i + 1][1]))

                    # Calculate distance
                    distance = BoneLossProcessor.calculate_distance(point1, point2)

                    segment_data = {
                        "class_name": class_name,
                        "segment_id": i,
                        "point1": {"x": int(points[i][0]), "y": int(points[i][1])},
                        "point2": {"x": int(points[i + 1][0]), "y": int(points[i + 1][1])},
                        "distance": float(distance),
                        "exceeds_threshold": bool(distance > bone_loss_threshold)
                    }
                    segment_measurements.append(segment_data)

                analysis_results["measurements"].append(segment_measurements)

        return analysis_results