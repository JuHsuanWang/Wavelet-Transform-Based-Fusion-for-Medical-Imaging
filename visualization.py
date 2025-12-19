"""
visualization.py - Visualization functions for decomposition, spectrum, and UI
"""

import os
import cv2
import numpy as np

from config import OUTPUT_DIR


# =============================================================================
# Utility Functions
# =============================================================================

def normalize_coeffs(coeffs):
    """
    Normalize wavelet coefficients to 0-255 for visualization.
    
    Args:
        coeffs: Wavelet coefficient array
    
    Returns:
        Normalized uint8 array
    """
    c_min, c_max = coeffs.min(), coeffs.max()
    if c_max - c_min > 1e-6:
        return ((coeffs - c_min) / (c_max - c_min) * 255).astype(np.uint8)
    else:
        return np.zeros_like(coeffs, dtype=np.uint8)


def add_text_label(img, text, position, font_scale=0.5, color=(255, 255, 255), thickness=1):
    """
    Add text label to image.
    
    Args:
        img: Input BGR image
        text: Text string
        position: (x, y) position
        font_scale: Font scale
        color: Text color (BGR)
        thickness: Text thickness
    
    Returns:
        Image with text
    """
    cv2.putText(img, text, position, cv2.FONT_HERSHEY_SIMPLEX, 
                font_scale, color, thickness, cv2.LINE_AA)
    return img


# =============================================================================
# Spectrum Visualization
# =============================================================================

def compute_spectrum(img):
    """
    Compute 2D FFT spectrum with log scale.
    
    Args:
        img: Input grayscale image (float, 0-1)
    
    Returns:
        Spectrum image (uint8)
    """
    f = np.fft.fft2(img)
    fshift = np.fft.fftshift(f)
    magnitude = np.abs(fshift)
    
    # Log scale to compress dynamic range
    spectrum = np.log1p(magnitude)
    
    # Normalize to 0-255
    spectrum = (spectrum - spectrum.min()) / (spectrum.max() - spectrum.min() + 1e-8) * 255
    return spectrum.astype(np.uint8)


def save_spectrum_image(img_ct, img_mri, fused_img, filename):
    """
    Save comparison of CT, MRI, and fused spectrums.
    
    Args:
        img_ct: CT image (float, 0-1)
        img_mri: MRI image (float, 0-1)
        fused_img: Fused image (float, 0-1)
        filename: Output filename (without extension)
    """
    # Compute spectrums
    spec_ct = compute_spectrum(img_ct)
    spec_mri = compute_spectrum(img_mri)
    spec_fused = compute_spectrum(fused_img)
    
    # Resize to uniform size
    target_size = (200, 200)
    spec_ct = cv2.resize(spec_ct, target_size)
    spec_mri = cv2.resize(spec_mri, target_size)
    spec_fused = cv2.resize(spec_fused, target_size)
    
    # Apply colormap
    spec_ct_color = cv2.applyColorMap(spec_ct, cv2.COLORMAP_JET)
    spec_mri_color = cv2.applyColorMap(spec_mri, cv2.COLORMAP_JET)
    spec_fused_color = cv2.applyColorMap(spec_fused, cv2.COLORMAP_JET)
    
    # Add labels
    add_text_label(spec_ct_color, "CT", (5, 20))
    add_text_label(spec_mri_color, "MRI", (5, 20))
    add_text_label(spec_fused_color, "Fused", (5, 20))
    
    # Combine horizontally
    combined = np.hstack((spec_ct_color, spec_mri_color, spec_fused_color))
    
    # Add header
    header = np.zeros((35, combined.shape[1], 3), dtype=np.uint8)
    add_text_label(header, "2D FFT Spectrum (log scale)", (10, 25), 0.6)
    
    # Add footer with explanation
    footer = np.zeros((30, combined.shape[1], 3), dtype=np.uint8)
    add_text_label(footer, "Center=Low freq | Edge=High freq | Brighter=More energy", 
                   (10, 20), 0.35, (180, 180, 180))
    
    final = np.vstack((header, combined, footer))
    
    # Save
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUT_DIR, f"{filename}_spectrum.png")
    cv2.imwrite(out_path, final)
    print(f"[Saved] Spectrum: {out_path}")


# =============================================================================
# Wavelet Decomposition Visualization
# =============================================================================

def save_decomposition_image(coeffs_ct, coeffs_mri, filename):
    """
    Save wavelet decomposition visualization in pyramid layout.
    
    Pyramid structure:
    ┌─────┬─────┬───────────┐
    │ LL2 │ LH2 │           │
    ├─────┼─────┤    LH1    │
    │ HL2 │ HH2 │           │
    ├─────┴─────┼───────────┤
    │    HL1    │    HH1    │
    └───────────┴───────────┘
    
    Args:
        coeffs_ct: CT wavelet coefficients
        coeffs_mri: MRI wavelet coefficients
        filename: Output filename (without extension)
    """
    def build_pyramid_view(coeffs, title):
        # Extract coefficients: [LL2, (LH2, HL2, HH2), (LH1, HL1, HH1)]
        LL2 = normalize_coeffs(coeffs[0])
        LH2, HL2, HH2 = [normalize_coeffs(c) for c in coeffs[1]]
        LH1, HL1, HH1 = [normalize_coeffs(c) for c in coeffs[2]]
        
        # Ensure even dimensions for proper alignment
        h1, w1 = LH1.shape
        h1 = (h1 // 2) * 2
        w1 = (w1 // 2) * 2
        h2, w2 = h1 // 2, w1 // 2
        
        # Resize all coefficients
        LH1 = cv2.resize(LH1, (w1, h1), interpolation=cv2.INTER_NEAREST)
        HL1 = cv2.resize(HL1, (w1, h1), interpolation=cv2.INTER_NEAREST)
        HH1 = cv2.resize(HH1, (w1, h1), interpolation=cv2.INTER_NEAREST)
        LL2 = cv2.resize(LL2, (w2, h2), interpolation=cv2.INTER_NEAREST)
        LH2 = cv2.resize(LH2, (w2, h2), interpolation=cv2.INTER_NEAREST)
        HL2 = cv2.resize(HL2, (w2, h2), interpolation=cv2.INTER_NEAREST)
        HH2 = cv2.resize(HH2, (w2, h2), interpolation=cv2.INTER_NEAREST)
        
        def label(img, text, font_scale=0.5):
            """Add label at bottom-right corner"""
            img_c = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            h, w = img_c.shape[:2]
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
            cv2.putText(img_c, text, (w - tw - 5, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 
                        font_scale, (0, 255, 255), 1, cv2.LINE_AA)
            return img_c
        
        # Build Level 2 block (top-left 2x2)
        top_L2 = np.hstack((label(LL2, "LL2", 0.4), label(LH2, "LH2", 0.4)))
        bot_L2 = np.hstack((label(HL2, "HL2", 0.4), label(HH2, "HH2", 0.4)))
        block_L2 = np.vstack((top_L2, bot_L2))
        
        # Build pyramid
        top_row = np.hstack((block_L2, label(LH1, "LH1")))
        bot_row = np.hstack((label(HL1, "HL1"), label(HH1, "HH1")))
        pyramid = np.vstack((top_row, bot_row))
        
        # Add title header
        header_h = 25
        header = np.zeros((header_h, pyramid.shape[1], 3), dtype=np.uint8)
        cv2.putText(header, f"{title} DWT (db2, lv2)", (5, 18), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        
        return np.vstack((header, pyramid))
    
    # Build views for CT and MRI
    ct_view = build_pyramid_view(coeffs_ct, "CT")
    mri_view = build_pyramid_view(coeffs_mri, "MRI")
    
    # Pad to same size
    max_h = max(ct_view.shape[0], mri_view.shape[0])
    max_w = max(ct_view.shape[1], mri_view.shape[1])
    
    def pad_to_size(img, target_h, target_w):
        h, w = img.shape[:2]
        if h < target_h or w < target_w:
            padded = np.zeros((target_h, target_w, 3), dtype=np.uint8)
            padded[:h, :w] = img
            return padded
        return img
    
    ct_view = pad_to_size(ct_view, max_h, max_w)
    mri_view = pad_to_size(mri_view, max_h, max_w)
    
    # Add separator and combine
    sep = np.ones((max_h, 5, 3), dtype=np.uint8) * 80
    combined = np.hstack((ct_view, sep, mri_view))
    
    # Add footer explanation
    footer = np.zeros((55, combined.shape[1], 3), dtype=np.uint8)
    cv2.putText(footer, "LL = Approximation (Low-Low) | LH = Horizontal Detail (Low-High)", 
                (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA)
    cv2.putText(footer, "HL = Vertical Detail (High-Low) | HH = Diagonal Detail (High-High)", 
                (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA)
    
    final = np.vstack((combined, footer))
    
    # Save
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUT_DIR, f"{filename}_decomposition.png")
    cv2.imwrite(out_path, final)
    print(f"[Saved] Decomposition: {out_path}")


# =============================================================================
# GUI Display Functions
# =============================================================================

def create_header_cell(img, text):
    """
    Create image cell with header text.
    
    Args:
        img: Input BGR image
        text: Header text
    
    Returns:
        Image with header
    """
    h, w, c = img.shape
    header_h = 45
    canvas = np.zeros((h + header_h, w, 3), dtype=np.uint8)
    canvas[header_h:, :] = img
    cv2.putText(canvas, text, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return canvas


def create_footer(total_w, w_ct, w_mri):
    """
    Create footer with balance info and legend.
    
    Args:
        total_w: Total width of the display
        w_ct: CT weight (0-1)
        w_mri: MRI weight (0-1)
    
    Returns:
        Footer image
    """
    footer_h = 110
    footer = np.zeros((footer_h, total_w, 3), dtype=np.uint8)
    
    # Balance text
    ratio_str = f"Balance | CT: {int(w_ct*100)}% <---> MRI: {int(w_mri*100)}%"
    (tw, _), _ = cv2.getTextSize(ratio_str, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
    cv2.putText(footer, ratio_str, ((total_w - tw)//2, 40), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
    
    # Legend
    legend_start_x = total_w // 2 - 200
    y_box = 65
    box_size = 20
    
    # CT legend (orange/red)
    cv2.rectangle(footer, (legend_start_x, y_box), 
                  (legend_start_x + box_size, y_box + box_size), (0, 200, 255), -1)
    cv2.putText(footer, "= Bone (CT)", (legend_start_x + 30, y_box + 16), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    
    # MRI legend (cyan/blue)
    legend_start_x2 = legend_start_x + 200
    cv2.rectangle(footer, (legend_start_x2, y_box), 
                  (legend_start_x2 + box_size, y_box + box_size), (255, 200, 0), -1)
    cv2.putText(footer, "= Brain (MRI)", (legend_start_x2 + 30, y_box + 16), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    
    return footer


def resize_to_display(img_gray, display_size):
    """
    Resize grayscale image to display size and convert to BGR.
    
    Args:
        img_gray: Grayscale image
        display_size: (width, height) tuple
    
    Returns:
        Resized BGR image
    """
    resized = cv2.resize(img_gray, display_size, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)
