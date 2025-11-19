import cv2
import numpy as np
import logging
import os
logger = logging.getLogger(__name__)

def gamma_correction(image, gamma=1.5):
    """Apply gamma correction to image"""
    inv_gamma = 1.0 / gamma
    table = np.array([(i / 255.0) ** inv_gamma * 255 for i in range(256)]).astype("uint8")
    return cv2.LUT(image, table)

def apply_clahe(image):
    """Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)"""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_clahe = clahe.apply(l)
    lab_clahe = cv2.merge((l_clahe, a, b))
    return cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2BGR)

def apply_all_filters(image):
    """Apply all enhancement filters"""
    gamma_corrected = gamma_correction(image, gamma=1.5)
    clahe_applied = apply_clahe(gamma_corrected)
    return clahe_applied

def enhance_and_save_image(image_path: str) -> str:
    """Enhance image and save with 'enh_' prefix"""
    image = cv2.imread(image_path)
    if image is None:
        logger.error(f"Failed to load image: {image_path}")
        return image_path
    
    enhanced_image = apply_all_filters(image)
    
    # Save with prefix 'enh_'
    base_dir = os.path.dirname(image_path)
    base_name = os.path.basename(image_path)
    enhanced_name = f"enh_{base_name}"
    enhanced_path = os.path.join(base_dir, enhanced_name)
    
    cv2.imwrite(enhanced_path, enhanced_image)
    logger.info(f"✅ Enhanced image saved at: {enhanced_path}")
    
    return enhanced_path