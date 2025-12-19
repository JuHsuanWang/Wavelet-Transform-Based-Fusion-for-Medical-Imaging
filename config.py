"""
config.py - Configuration settings and constants for medical image fusion system
"""

import os

# =============================================================================
# Directory Settings
# =============================================================================
INPUT_DIR_CT = os.path.join('images', 'CT')
INPUT_DIR_MRI = os.path.join('images', 'MRI')
OUTPUT_DIR = 'output'

# =============================================================================
# Display Settings
# =============================================================================
WINDOW_NAME = 'Medical Fusion System'
DISPLAY_SIZE = (256, 256)  # (width, height) for unified display

# =============================================================================
# Wavelet Settings
# =============================================================================
WAVELET = 'db2'
DECOMP_LEVEL = 2

# =============================================================================
# Default Values
# =============================================================================
DEFAULT_IMAGE = '20'
DEFAULT_BALANCE = 50
