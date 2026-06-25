import cv2
import numpy as np
from PIL import Image as PILImage
import os

def extract_features(filepath):
    # --- 1. BASIC FEATURES (Using Pillow) ---
    file_size_kb = os.path.getsize(filepath) / 1024.0
    img_pil = PILImage.open(filepath)
    width, height = img_pil.size
    
    if img_pil.mode != 'RGB':
        img_pil = img_pil.convert('RGB')
        
    # Average Color & Brightness
    img_small = img_pil.resize((1, 1))
    avg_r, avg_g, avg_b = img_small.getpixel((0, 0))
    avg_brightness = (avg_r + avg_g + avg_b) / 3.0

    # --- 2. ADVANCED FEATURES (Using OpenCV & NumPy - CENTER CROPPED) ---
    img_cv = cv2.imread(filepath)
    
    # Fallback if OpenCV fails to read the image
    if img_cv is None:
        return file_size_kb, width, height, avg_r, avg_g, avg_b, avg_brightness, 0.0, 0.0, 0.0

    h, w = img_cv.shape[:2]
    
    # Crop the center 60% of the image to ignore background (cars, streets)
    crop_h, crop_w = int(h * 0.6), int(w * 0.6)
    start_h = (h - crop_h) // 2
    start_w = (w - crop_w) // 2
    center_crop = img_cv[start_h:start_h+crop_h, start_w:start_w+crop_w]
    
    # Convert to grayscale for analysis
    gray = cv2.cvtColor(center_crop, cv2.COLOR_BGR2GRAY)
    
    # Contrast: Difference between 95th and 5th percentile (ignores extreme noise)
    min_val = np.percentile(gray, 5)
    max_val = np.percentile(gray, 95)
    contrast = max_val - min_val
    
    # Edge Density: Percentage of the image that contains sharp edges (Canny detector)
    edges = cv2.Canny(gray, 100, 200)
    edge_density = (np.count_nonzero(edges) * 100.0) / edges.size
    
    # Color Variance: Standard deviation of pixel intensities (measures texture/complexity)
    color_variance = np.std(gray)

    return (file_size_kb, width, height, avg_r, avg_g, avg_b, 
            avg_brightness, contrast, edge_density, color_variance)