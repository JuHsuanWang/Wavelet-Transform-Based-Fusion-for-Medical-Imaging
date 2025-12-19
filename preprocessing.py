"""
preprocessing.py - Image preprocessing functions for CT and MRI images
"""

import cv2
import numpy as np


def create_mask(img_ct):
    """
    Create a binary mask from CT image to isolate the head region.
    
    Args:
        img_ct: Grayscale CT image (uint8)
    
    Returns:
        mask: Float mask array (0.0 to 1.0)
    """
    # Threshold to find head region
    _, thresh = cv2.threshold(img_ct, 10, 255, cv2.THRESH_BINARY)
    
    # Find contours and get the largest one (head)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    mask = np.zeros_like(img_ct)
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        cv2.drawContours(mask, [largest_contour], -1, 255, thickness=-1)
        
        # Dilate to ensure full coverage
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.dilate(mask, kernel, iterations=2)
        mask = mask.astype(float) / 255.0
    else:
        mask = np.ones_like(img_ct).astype(float)
    
    return mask


def normalize_image(img):
    """
    Normalize image to 0-1 range.
    
    Args:
        img: Input image (uint8, 0-255)
    
    Returns:
        Normalized image (float, 0-1)
    """
    return img.astype(float) / 255.0


def enhance_mri(img_mri_norm, gamma=0.8, gain=1.15):
    """
    Enhance MRI image using gamma correction.
    
    Args:
        img_mri_norm: Normalized MRI image (0-1)
        gamma: Gamma value for correction (default: 0.8)
        gain: Brightness gain (default: 1.15)
    
    Returns:
        Enhanced MRI image (0-1)
    """
    enhanced = np.power(img_mri_norm, gamma) * gain
    return np.clip(enhanced, 0, 1)


def preprocess_images(img_ct, img_mri):
    """
    Full preprocessing pipeline for CT and MRI images.
    
    Args:
        img_ct: Raw CT image (uint8)
        img_mri: Raw MRI image (uint8)
    
    Returns:
        ct_norm: Normalized CT (0-1)
        mri_enhanced: Enhanced MRI (0-1)
        mask: Binary mask (0-1)
    """
    # Ensure same size
    if img_ct.shape != img_mri.shape:
        img_mri = cv2.resize(img_mri, (img_ct.shape[1], img_ct.shape[0]))
    
    # Create mask from CT
    mask = create_mask(img_ct)
    
    # Normalize
    ct_norm = normalize_image(img_ct)
    mri_norm = normalize_image(img_mri)
    
    # Enhance MRI
    mri_enhanced = enhance_mri(mri_norm)
    
    return ct_norm, mri_enhanced, mask


def apply_mask(img, mask):
    """
    Apply mask to image.
    
    Args:
        img: Input image (float, 0-1)
        mask: Binary mask (float, 0-1)
    
    Returns:
        Masked image (uint8, 0-255)
    """
    result = (img * 255).astype(np.uint8) * mask.astype(np.uint8)
    return result
