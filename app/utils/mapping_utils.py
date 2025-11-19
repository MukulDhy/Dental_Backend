import numpy as np
import torch
import cv2
import logging
from typing import List, Dict, Any

from app.services.model_service import clean_class_name

logger = logging.getLogger(__name__)

def calculate_iou(mask1, mask2):
    """Calculate IoU between two masks"""
    intersection = np.logical_and(mask1, mask2)
    union = np.logical_or(mask1, mask2)
    iou = np.sum(intersection) / np.sum(union)
    return iou

def resize_mask(mask, target_shape):
    """Resize mask to target shape"""
    return cv2.resize(mask, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_LANCZOS4)

def compute_iou_mappings_gpu(results_teeth, results_disease):
    """Compute IoU mappings using GPU - matching Flask implementation"""
    mappings = []
    
    # Check if we have valid results and boxes to process
    if (not results_teeth or len(results_teeth) == 0 or 
        not results_disease or len(results_disease) == 0):
        logger.warning("Empty results provided to compute_iou_mappings_gpu")
        return mappings
    
    # Check if boxes exist and are not empty
    teeth_result = results_teeth[0]
    disease_result = results_disease[0]
    
    if (teeth_result.boxes is None or len(teeth_result.boxes) == 0 or
        disease_result.boxes is None or len(disease_result.boxes) == 0):
        logger.warning("No boxes found in detection results")
        return mappings
    
    try:
        # Get teeth boxes, class names and scores - with proper tensor handling
        teeth_boxes = teeth_result.boxes.xyxy
        teeth_class_ids = teeth_result.boxes.cls
        teeth_scores = teeth_result.boxes.conf
        teeth_class_names = teeth_result.names
        
        # Get disease boxes, class names and scores
        disease_boxes = disease_result.boxes.xyxy
        disease_class_ids = disease_result.boxes.cls
        disease_scores = disease_result.boxes.conf
        disease_class_names = disease_result.names
        
        # Ensure we're working with the correct device
        device = teeth_boxes.device if hasattr(teeth_boxes, 'device') else 'cpu'
        
        # Keep processing on GPU if available, otherwise CPU
        with torch.cuda.amp.autocast() if device.type == 'cuda' else torch.no_grad():
            # For each disease box
            for i in range(len(disease_boxes)):
                best_match_index = -1
                best_match_score = 0
                best_iou = 0
                
                disease_box = disease_boxes[i]
                disease_score = disease_scores[i]
                
                # For each tooth box, compute IoU
                for j in range(len(teeth_boxes)):
                    tooth_box = teeth_boxes[j]
                    tooth_score = teeth_scores[j]
                    
                    # Compute intersection coordinates
                    x1 = torch.max(disease_box[0], tooth_box[0])
                    y1 = torch.max(disease_box[1], tooth_box[1])
                    x2 = torch.min(disease_box[2], tooth_box[2])
                    y2 = torch.min(disease_box[3], tooth_box[3])
                    
                    # Calculate intersection area
                    intersection_width = torch.clamp(x2 - x1, min=0)
                    intersection_height = torch.clamp(y2 - y1, min=0)
                    intersection_area = intersection_width * intersection_height
                    
                    # Calculate individual box areas
                    disease_area = (disease_box[2] - disease_box[0]) * (disease_box[3] - disease_box[1])
                    tooth_area = (tooth_box[2] - tooth_box[0]) * (tooth_box[3] - tooth_box[1])
                    
                    # Calculate union area
                    union_area = disease_area + tooth_area - intersection_area
                    
                    # Compute IoU with safe division
                    if union_area > 0:
                        iou = intersection_area / union_area
                    else:
                        iou = torch.tensor(0.0, device=device)
                    
                    # Calculate match score combining IoU and confidence scores
                    match_score = (iou + disease_score + tooth_score) / 3
                    
                    # Convert to float for comparison
                    match_score_float = float(match_score.item() if hasattr(match_score, 'item') else match_score)
                    iou_float = float(iou.item() if hasattr(iou, 'item') else iou)
                    
                    # Update best match if this is better
                    if match_score_float > best_match_score:
                        best_match_score = match_score_float
                        best_match_index = j
                        best_iou = iou_float
                
                # If we found a valid match, add it to mappings
                if best_match_index >= 0 and best_match_score > 0.1:
                    disease_class_id = int(disease_class_ids[i].item() if hasattr(disease_class_ids[i], 'item') else disease_class_ids[i])
                    tooth_class_id = int(teeth_class_ids[best_match_index].item() if hasattr(teeth_class_ids[best_match_index], 'item') else teeth_class_ids[best_match_index])
                    
                    disease_class = clean_class_name(disease_class_names[disease_class_id])
                    tooth_class = clean_class_name(teeth_class_names[tooth_class_id])
                    
                    mappings.append({
                        'disease_class': disease_class,
                        'disease_index': str(i),
                        'match_score': float(best_match_score),
                        'tooth_class': tooth_class,
                        'tooth_index': str(best_match_index),
                        'iou': float(best_iou)
                    })
        
        logger.info(f"Successfully computed {len(mappings)} annotation mappings")
        return mappings
        
    except Exception as e:
        logger.error(f"Error in compute_iou_mappings_gpu: {str(e)}")
        # Fallback to CPU implementation
        return compute_iou_mappings_cpu_fallback(results_teeth, results_disease)

def compute_iou_mappings_cpu_fallback(results_teeth, results_disease):
    """CPU fallback for IoU computation when GPU fails."""
    mappings = []
    
    try:
        # Check if we have valid results
        if (not results_teeth or len(results_teeth) == 0 or 
            not results_disease or len(results_disease) == 0):
            return mappings
        
        teeth_result = results_teeth[0]
        disease_result = results_disease[0]
        
        if (teeth_result.boxes is None or len(teeth_result.boxes) == 0 or
            disease_result.boxes is None or len(disease_result.boxes) == 0):
            return mappings
        
        # Convert to CPU and numpy
        teeth_boxes = teeth_result.boxes.xyxy.cpu().numpy()
        teeth_class_ids = teeth_result.boxes.cls.cpu().numpy()
        teeth_scores = teeth_result.boxes.conf.cpu().numpy()
        teeth_class_names = teeth_result.names
        
        disease_boxes = disease_result.boxes.xyxy.cpu().numpy()
        disease_class_ids = disease_result.boxes.cls.cpu().numpy()
        disease_scores = disease_result.boxes.conf.cpu().numpy()
        disease_class_names = disease_result.names
        
        # CPU-based IoU calculation
        for i in range(len(disease_boxes)):
            best_match_index = -1
            best_match_score = 0
            best_iou = 0
            
            disease_box = disease_boxes[i]
            disease_score = disease_scores[i]
            
            for j in range(len(teeth_boxes)):
                tooth_box = teeth_boxes[j]
                tooth_score = teeth_scores[j]
                
                # Calculate IoU
                x1 = max(disease_box[0], tooth_box[0])
                y1 = max(disease_box[1], tooth_box[1])
                x2 = min(disease_box[2], tooth_box[2])
                y2 = min(disease_box[3], tooth_box[3])
                
                intersection = max(0, x2 - x1) * max(0, y2 - y1)
                
                disease_area = (disease_box[2] - disease_box[0]) * (disease_box[3] - disease_box[1])
                tooth_area = (tooth_box[2] - tooth_box[0]) * (tooth_box[3] - tooth_box[1])
                union = disease_area + tooth_area - intersection
                
                iou = intersection / union if union > 0 else 0
                match_score = (iou + disease_score + tooth_score) / 3
                
                if match_score > best_match_score:
                    best_match_score = match_score
                    best_match_index = j
                    best_iou = iou
            
            if best_match_index >= 0 and best_match_score > 0.1:
                disease_class = clean_class_name(disease_class_names[int(disease_class_ids[i])])
                tooth_class = clean_class_name(teeth_class_names[int(teeth_class_ids[best_match_index])])
                
                mappings.append({
                    'disease_class': disease_class,
                    'disease_index': str(i),
                    'match_score': float(best_match_score),
                    'tooth_class': tooth_class,
                    'tooth_index': str(best_match_index),
                    'iou': float(best_iou)
                })
        
        return mappings
        
    except Exception as e:
        logger.error(f"Error in CPU fallback: {str(e)}")
        return []

def calculate_mask_overlaps_cpu(disease_masks, tooth_masks, disease_classes, tooth_classes, tooth_confidences, overlap_threshold=0.15):
    """CPU implementation for mask overlap calculation."""
    
    # Initialize the list to store mappings
    comprehensive_mappings = []
    
    # Convert masks to numpy if they're torch tensors
    if torch.is_tensor(disease_masks):
        disease_masks = disease_masks.cpu().numpy()
    
    if torch.is_tensor(tooth_masks):
        tooth_masks = tooth_masks.cpu().numpy()
    
    # Get target shape for resizing
    target_shape = None
    if hasattr(disease_masks, 'shape') and len(disease_masks.shape) > 1:
        target_shape = disease_masks.shape[1:]
    elif hasattr(tooth_masks, 'shape') and len(tooth_masks.shape) > 1:
        target_shape = tooth_masks.shape[1:]
    
    if target_shape is None:
        return []
        
    # Process each disease mask
    for i in range(len(disease_masks)):
        best_tooth_match = None
        best_match_score = 0
        
        disease_mask = disease_masks[i]
        
        # For each tooth mask, find the best match
        for j in range(len(tooth_masks)):
            tooth_mask = tooth_masks[j]
            
            resized_disease_mask = resize_mask(disease_mask, target_shape)
            resized_tooth_mask = resize_mask(tooth_mask, target_shape)
            
            pixel_intersection = np.sum(resized_disease_mask * resized_tooth_mask)
            disease_pixels = np.sum(resized_disease_mask)
            tooth_pixels = np.sum(resized_tooth_mask)
            
            iou = pixel_intersection / (disease_pixels + tooth_pixels - pixel_intersection) if (disease_pixels + tooth_pixels - pixel_intersection) > 0 else 0
            pixel_overlap_percentage = pixel_intersection / disease_pixels if disease_pixels > 0 else 0
            
            match_score = (
                pixel_overlap_percentage * 0.6 +
                iou * 0.3 +
                (tooth_confidences[j] if j < len(tooth_confidences) else 0) * 0.1
            )
            
            if (match_score > best_match_score and
                pixel_overlap_percentage > overlap_threshold):
                best_match_score = match_score
                best_tooth_match = {
                    "disease_class": clean_class_name(disease_classes[i]),
                    "tooth_class": clean_class_name(tooth_classes[j]),
                    "disease_index": str(i),
                    "tooth_index": str(j),
                    "iou": float(iou),
                    "pixel_overlap": float(pixel_overlap_percentage),
                    "match_score": float(match_score)
                }
        
        if best_tooth_match:
            comprehensive_mappings.append(best_tooth_match)
            
    return comprehensive_mappings

def gpu_based_mask_matching(disease_masks_gpu, tooth_masks_gpu, disease_classes, tooth_classes, tooth_confidences, overlap_threshold):
    """
    Perform mask matching between disease and tooth masks using GPU tensors with cleaned class names.
    """
    # Clean class names before processing
    cleaned_disease_classes = [clean_class_name(cls) for cls in disease_classes]
    cleaned_tooth_classes = [clean_class_name(cls) for cls in tooth_classes]
    
    if len(disease_masks_gpu) == 0 or len(tooth_masks_gpu) == 0:
        return {
            "status": "success",
            "mappings": [],
            "disease_detections": len(disease_masks_gpu),
            "tooth_detections": len(tooth_masks_gpu),
            "message": "No detections found in one of the categories"
        }
    
    comprehensive_mappings = []
    
    # Keep all operations on GPU for maximum speed
    with torch.cuda.amp.autocast():
        disease_pixels = torch.sum(disease_masks_gpu.float(), dim=(1, 2))
        tooth_pixels = torch.sum(tooth_masks_gpu.float(), dim=(1, 2))
        
        for i in range(len(disease_masks_gpu)):
            disease_mask = disease_masks_gpu[i]
            best_tooth_match = None
            best_match_score = 0
            
            disease_pixel_count = disease_pixels[i]
            
            if disease_pixel_count == 0:
                continue
            
            for j in range(len(tooth_masks_gpu)):
                tooth_mask = tooth_masks_gpu[j]
                
                if tooth_pixels[j] == 0:
                    continue
                
                intersection = torch.logical_and(disease_mask, tooth_mask).sum().float()
                union = disease_pixel_count + tooth_pixels[j] - intersection
                
                iou = intersection / union if union > 0 else torch.tensor(0.0, device='cuda')
                pixel_overlap_percentage = intersection / disease_pixel_count
                
                pixel_overlap_float = pixel_overlap_percentage.item()
                conf_score = tooth_confidences[j] if j < len(tooth_confidences) else 0.0
                
                match_score = (
                    pixel_overlap_float * 0.6 + 
                    iou.item() * 0.3 + 
                    conf_score * 0.1
                )
                
                if match_score > best_match_score and pixel_overlap_float > overlap_threshold:
                    best_match_score = match_score
                    best_tooth_match = {
                        "disease_class": cleaned_disease_classes[i] if i < len(cleaned_disease_classes) else f"Unknown-{i}",
                        "tooth_class": cleaned_tooth_classes[j] if j < len(cleaned_tooth_classes) else f"Unknown-{j}",
                        "disease_index": str(i),
                        "tooth_index": str(j),
                        "iou": float(iou.item()),
                        "pixel_overlap": float(pixel_overlap_float),
                        "match_score": float(match_score)
                    }
            
            if best_tooth_match:
                comprehensive_mappings.append(best_tooth_match)
    
    torch.cuda.empty_cache()
    
    return {
        "status": "success",
        "mappings": comprehensive_mappings,
        "disease_detections": len(disease_masks_gpu),
        "tooth_detections": len(tooth_masks_gpu)
    } 