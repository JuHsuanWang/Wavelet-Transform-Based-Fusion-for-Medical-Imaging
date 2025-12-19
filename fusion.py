"""
fusion.py - Wavelet-based image fusion core algorithm
"""

import pywt
import numpy as np

from config import WAVELET, DECOMP_LEVEL


def wavelet_decompose(img, wavelet=WAVELET, level=DECOMP_LEVEL):
    """
    Perform 2D discrete wavelet decomposition.
    
    Args:
        img: Input image (float, 0-1)
        wavelet: Wavelet type (default: 'db2')
        level: Decomposition level (default: 2)
    
    Returns:
        coeffs: Wavelet coefficients [LL, (LH, HL, HH), ...]
    """
    return pywt.wavedec2(img, wavelet, level=level)


def wavelet_reconstruct(coeffs, wavelet=WAVELET):
    """
    Reconstruct image from wavelet coefficients.
    
    Args:
        coeffs: Wavelet coefficients
        wavelet: Wavelet type (default: 'db2')
    
    Returns:
        Reconstructed image
    """
    return pywt.waverec2(coeffs, wavelet)


def weighted_max_fusion(c1, w1, c2, w2):
    """
    Fuse two coefficient arrays using weighted maximum selection.
    
    Args:
        c1: Coefficients from image 1
        w1: Weight for image 1
        c2: Coefficients from image 2
        w2: Weight for image 2
    
    Returns:
        Fused coefficients
    """
    c1_weighted = c1 * w1
    c2_weighted = c2 * w2
    return np.where(np.abs(c1_weighted) > np.abs(c2_weighted), c1_weighted, c2_weighted)


def compute_weights(balance):
    """
    Compute CT and MRI weights from balance value.
    
    Balance 0-50: CT=100%, MRI increases from 0% to 100%
    Balance 50-100: MRI=100%, CT decreases from 100% to 0%
    
    Args:
        balance: Balance value (0-100)
    
    Returns:
        (w_ct, w_mri): Weight tuple
    """
    if balance <= 50:
        w_ct = 1.0
        w_mri = balance / 50.0
    else:
        w_ct = (100 - balance) / 50.0
        w_mri = 1.0
    return w_ct, w_mri


def fuse_coefficients(coeffs_ct, coeffs_mri, w_ct=1.0, w_mri=1.0):
    """
    Fuse wavelet coefficients from CT and MRI.
    
    Args:
        coeffs_ct: CT wavelet coefficients
        coeffs_mri: MRI wavelet coefficients
        w_ct: Weight for CT (0-1)
        w_mri: Weight for MRI (0-1)
    
    Returns:
        fused_coeffs: Fused wavelet coefficients
    """
    fused_coeffs = []
    
    # Fuse low-frequency (LL) component using maximum
    LL_ct_weighted = coeffs_ct[0] * w_ct
    LL_mri_weighted = coeffs_mri[0] * w_mri
    LL_fused = np.maximum(LL_ct_weighted, LL_mri_weighted)
    fused_coeffs.append(LL_fused)
    
    # Fuse high-frequency components (LH, HL, HH) at each level
    for i in range(1, len(coeffs_ct)):
        LH_ct, HL_ct, HH_ct = coeffs_ct[i]
        LH_mri, HL_mri, HH_mri = coeffs_mri[i]
        
        LH_fused = weighted_max_fusion(LH_ct, w_ct, LH_mri, w_mri)
        HL_fused = weighted_max_fusion(HL_ct, w_ct, HL_mri, w_mri)
        HH_fused = weighted_max_fusion(HH_ct, w_ct, HH_mri, w_mri)
        
        fused_coeffs.append((LH_fused, HL_fused, HH_fused))
    
    return fused_coeffs


def fuse_images(coeffs_ct, coeffs_mri, mask, balance=50):
    """
    Complete fusion pipeline: fuse coefficients, reconstruct, and apply mask.
    
    Args:
        coeffs_ct: CT wavelet coefficients
        coeffs_mri: MRI wavelet coefficients
        mask: Binary mask
        balance: Balance value (0-100)
    
    Returns:
        fused_image: Fused grayscale image (0-1)
        w_ct: Actual CT weight used
        w_mri: Actual MRI weight used
    """
    w_ct, w_mri = compute_weights(balance)
    
    fused_coeffs = fuse_coefficients(coeffs_ct, coeffs_mri, w_ct, w_mri)
    fused_image = wavelet_reconstruct(fused_coeffs)
    
    # Apply mask and clip to valid range
    fused_image = fused_image * mask
    fused_image = np.clip(fused_image, 0, 1)
    
    return fused_image, w_ct, w_mri


def create_color_fusion(fused_gray, ct_norm, mri_enhanced, mask, w_ct, w_mri, brightness=1.2):
    """
    Create color-coded fusion image.
    
    Color mapping:
        - Red channel: MRI (soft tissue)
        - Green channel: Fused grayscale
        - Blue channel: CT (bone)
    
    Args:
        fused_gray: Fused grayscale image (0-1)
        ct_norm: Normalized CT image (0-1)
        mri_enhanced: Enhanced MRI image (0-1)
        mask: Binary mask
        w_ct: CT weight
        w_mri: MRI weight
        brightness: Brightness multiplier
    
    Returns:
        color_image: BGR color fusion image (uint8)
    """
    h, w = fused_gray.shape[:2]
    color_view = np.zeros((h, w, 3), dtype=np.float32)
    
    # BGR format: Blue=CT, Green=Fused, Red=MRI
    color_view[:, :, 0] = mri_enhanced * mask * w_mri  # Blue channel
    color_view[:, :, 1] = fused_gray                   # Green channel
    color_view[:, :, 2] = ct_norm * mask * w_ct        # Red channel
    
    color_view = np.clip(color_view * brightness, 0, 1)
    return (color_view * 255).astype(np.uint8)
