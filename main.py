"""
main.py - Medical Image Fusion System
Entry point with GUI for interactive CT/MRI fusion

Usage:
    python main.py

Controls:
    - Click/drag on Balance bar: Adjust CT/MRI weight ratio
    - Click/drag on Image bar: Switch between different image pairs
    - ESC: Exit
"""

import os
import cv2
import numpy as np

from config import (
    INPUT_DIR_CT, INPUT_DIR_MRI, OUTPUT_DIR,
    WINDOW_NAME, DISPLAY_SIZE, WAVELET, DECOMP_LEVEL,
    DEFAULT_IMAGE, DEFAULT_BALANCE
)
from preprocessing import preprocess_images, apply_mask
from fusion import (
    wavelet_decompose, fuse_images, create_color_fusion,
    fuse_coefficients, wavelet_reconstruct
)
from visualization import (
    save_decomposition_image, save_spectrum_image,
    create_header_cell, create_footer, resize_to_display
)


# =============================================================================
# Global State
# =============================================================================
class AppState:
    """Global application state container"""
    coeffs_ct = None
    coeffs_mri = None
    mask = None
    ct_norm = None
    mri_enhanced = None
    ct_vis = None
    mri_vis = None
    available_images = []
    
    # Trackbar state
    balance = DEFAULT_BALANCE
    image_idx = 0
    dragging = None  # 'balance' or 'image' or None


state = AppState()


# =============================================================================
# Custom Trackbar
# =============================================================================

# Trackbar layout constants
TRACKBAR_HEIGHT = 60
TRACKBAR_MARGIN = 20
TRACKBAR_BAR_HEIGHT = 8
SLIDER_RADIUS = 10

def draw_custom_trackbar(width):
    """
    Draw custom dark-themed trackbar panel.
    
    Args:
        width: Total width of the panel
    
    Returns:
        Trackbar panel image, bar_y positions for hit detection
    """
    panel = np.zeros((TRACKBAR_HEIGHT, width, 3), dtype=np.uint8)
    panel[:] = (30, 30, 30)  # Dark gray background
    
    bar_left = TRACKBAR_MARGIN + 80
    bar_right = width - TRACKBAR_MARGIN
    bar_width = bar_right - bar_left
    
    # Balance trackbar (y = 18)
    balance_y = 18
    # Label
    cv2.putText(panel, "Balance:", (TRACKBAR_MARGIN, balance_y + 5), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
    # Bar background
    cv2.rectangle(panel, (bar_left, balance_y - TRACKBAR_BAR_HEIGHT//2), 
                  (bar_right, balance_y + TRACKBAR_BAR_HEIGHT//2), (80, 80, 80), -1)
    # Slider position
    balance_x = bar_left + int((state.balance / 100.0) * bar_width)
    cv2.circle(panel, (balance_x, balance_y), SLIDER_RADIUS, (255, 255, 255), -1)
    cv2.circle(panel, (balance_x, balance_y), SLIDER_RADIUS, (255, 255, 255), 1)
    # Value text
    cv2.putText(panel, str(state.balance), (bar_right + 10, balance_y + 5), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
    
    # Image trackbar (y = 42)
    image_y = 42
    max_idx = max(len(state.available_images) - 1, 1)
    # Label
    cv2.putText(panel, "Image:", (TRACKBAR_MARGIN, image_y + 5), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
    # Bar background
    cv2.rectangle(panel, (bar_left, image_y - TRACKBAR_BAR_HEIGHT//2), 
                  (bar_right, image_y + TRACKBAR_BAR_HEIGHT//2), (80, 80, 80), -1)
    # Slider position
    image_x = bar_left + int((state.image_idx / max_idx) * bar_width)
    cv2.circle(panel, (image_x, image_y), SLIDER_RADIUS, (255, 255, 255), -1)
    cv2.circle(panel, (image_x, image_y), SLIDER_RADIUS, (255, 255, 255), 1)
    # Value text (show image name)
    img_name = state.available_images[state.image_idx] if state.available_images else "0"
    cv2.putText(panel, img_name, (bar_right + 10, image_y + 5), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
    
    return panel, (balance_y, image_y, bar_left, bar_right)


def handle_mouse(event, x, y, flags, param):
    """
    Mouse callback for custom trackbar interaction.
    """
    bar_info = param  # (balance_y, image_y, bar_left, bar_right)
    if bar_info is None:
        return
    
    balance_y, image_y, bar_left, bar_right = bar_info
    bar_width = bar_right - bar_left
    
    if event == cv2.EVENT_LBUTTONDOWN:
        # Check which bar was clicked
        if abs(y - balance_y) < 15:
            state.dragging = 'balance'
        elif abs(y - image_y) < 15:
            state.dragging = 'image'
    
    elif event == cv2.EVENT_LBUTTONUP:
        state.dragging = None
    
    elif event == cv2.EVENT_MOUSEMOVE and state.dragging:
        # Calculate new value based on x position
        ratio = (x - bar_left) / bar_width
        ratio = max(0, min(1, ratio))
        
        if state.dragging == 'balance':
            new_val = int(ratio * 100)
            if new_val != state.balance:
                state.balance = new_val
                update_display()
        
        elif state.dragging == 'image':
            max_idx = len(state.available_images) - 1
            new_idx = int(ratio * max_idx + 0.5)
            new_idx = max(0, min(max_idx, new_idx))
            if new_idx != state.image_idx:
                state.image_idx = new_idx
                load_image(new_idx)
                update_display()


# =============================================================================
# Image Loading
# =============================================================================

def scan_available_images():
    """
    Scan input directory for available image pairs.
    
    Returns:
        List of image base names (sorted)
    """
    images = []
    if os.path.exists(INPUT_DIR_CT):
        for f in os.listdir(INPUT_DIR_CT):
            if f.endswith(('.jpg', '.png')):
                images.append(os.path.splitext(f)[0])
    
    # Sort numerically if possible
    return sorted(images, key=lambda x: int(x) if x.isdigit() else x)


def load_image(idx):
    """
    Load and preprocess image pair at given index.
    
    Args:
        idx: Index into available_images list
    
    Returns:
        True if successful, False otherwise
    """
    base_name = state.available_images[idx]
    
    # Determine file extension
    if os.path.exists(os.path.join(INPUT_DIR_CT, f"{base_name}.jpg")):
        filename = f"{base_name}.jpg"
    else:
        filename = f"{base_name}.png"
    
    path_ct = os.path.join(INPUT_DIR_CT, filename)
    path_mri = os.path.join(INPUT_DIR_MRI, filename)
    
    print(f"Loading: {filename}")
    
    # Read images
    img_ct = cv2.imread(path_ct, 0)
    img_mri = cv2.imread(path_mri, 0)
    
    if img_ct is None or img_mri is None:
        print(f"Error: Cannot read {filename}")
        return False
    
    # Preprocess
    ct_norm, mri_enhanced, mask = preprocess_images(img_ct, img_mri)
    
    # Store in state
    state.mask = mask
    state.ct_norm = ct_norm
    state.mri_enhanced = mri_enhanced
    state.ct_vis = apply_mask(ct_norm, mask)
    state.mri_vis = apply_mask(mri_enhanced, mask)
    
    # Wavelet decomposition
    state.coeffs_ct = wavelet_decompose(ct_norm, WAVELET, DECOMP_LEVEL)
    state.coeffs_mri = wavelet_decompose(mri_enhanced, WAVELET, DECOMP_LEVEL)
    
    # Save decomposition visualization
    save_decomposition_image(state.coeffs_ct, state.coeffs_mri, base_name)
    
    # Compute default fusion and save spectrum
    fused_coeffs = fuse_coefficients(state.coeffs_ct, state.coeffs_mri, 1.0, 1.0)
    fused_img = wavelet_reconstruct(fused_coeffs)
    fused_img = np.clip(fused_img * mask, 0, 1)
    save_spectrum_image(ct_norm, mri_enhanced, fused_img, base_name)
    
    return True


# =============================================================================
# Display Update
# =============================================================================

def update_display():
    """
    Update the main display with current state.
    """
    # Compute fusion
    fused_gray, w_ct, w_mri = fuse_images(
        state.coeffs_ct, state.coeffs_mri, state.mask, state.balance
    )
    
    # Create display images
    view_ct = resize_to_display(state.ct_vis, DISPLAY_SIZE)
    view_mri = resize_to_display(state.mri_vis, DISPLAY_SIZE)
    
    fused_uint8 = (fused_gray * 255).astype(np.uint8)
    view_gray = resize_to_display(fused_uint8, DISPLAY_SIZE)
    
    # Color fusion
    color_img = create_color_fusion(
        fused_gray, state.ct_norm, state.mri_enhanced,
        state.mask, w_ct, w_mri
    )
    view_color = cv2.resize(color_img, DISPLAY_SIZE, interpolation=cv2.INTER_AREA)
    
    # Add headers
    cell_ct = create_header_cell(view_ct, "Source: CT (Bone)")
    cell_mri = create_header_cell(view_mri, "Source: MRI (Brain)")
    cell_gray = create_header_cell(view_gray, "Result: Gray Fusion")
    cell_color = create_header_cell(view_color, "Result: Color Fusion")
    
    # Arrange in 2x2 grid
    top_row = np.hstack((cell_ct, cell_mri))
    bot_row = np.hstack((cell_gray, cell_color))
    grid_view = np.vstack((top_row, bot_row))
    
    # Add footer
    footer = create_footer(grid_view.shape[1], w_ct, w_mri)
    content = np.vstack((grid_view, footer))
    
    # Add custom trackbar at top
    trackbar_panel, bar_info = draw_custom_trackbar(content.shape[1])
    final_display = np.vstack((trackbar_panel, content))
    
    # Update mouse callback with bar positions (offset by trackbar height)
    adjusted_bar_info = (bar_info[0], bar_info[1], bar_info[2], bar_info[3])
    cv2.setMouseCallback(WINDOW_NAME, handle_mouse, adjusted_bar_info)
    
    cv2.imshow(WINDOW_NAME, final_display)


# =============================================================================
# Main Entry Point
# =============================================================================

def main():
    """Main application entry point"""
    print("=" * 50)
    print("  Medical Image Fusion System v2.0")
    print("  Using Discrete Wavelet Transform (DWT)")
    print("=" * 50)
    
    # Scan for available images
    state.available_images = scan_available_images()
    
    if not state.available_images:
        print("Error: No images found in", INPUT_DIR_CT)
        return
    
    print(f"Found {len(state.available_images)} images: {state.available_images}")
    
    # Find default image index
    if DEFAULT_IMAGE in state.available_images:
        state.image_idx = state.available_images.index(DEFAULT_IMAGE)
    else:
        state.image_idx = 0
    
    # Initial load
    if not load_image(state.image_idx):
        return
    
    # Create window
    cv2.namedWindow(WINDOW_NAME)
    
    # Initial display
    update_display()
    
    print("\nControls:")
    print("  - Drag Balance slider: Adjust CT/MRI weight")
    print("  - Drag Image slider: Switch image pair")
    print("  - ESC: Exit")
    print(f"\nOutputs saved to: {OUTPUT_DIR}/")
    
    # Main loop
    while True:
        key = cv2.waitKey(10) & 0xFF
        if key == 27:  # ESC key
            break
    
    cv2.destroyAllWindows()
    print("\nExited.")


if __name__ == "__main__":
    main()