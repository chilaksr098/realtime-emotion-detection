"""
Face preprocessing utilities for improved emotion detection accuracy.
Includes face alignment, normalization, and quality assessment.
"""

import cv2
import numpy as np
from typing import Tuple, Optional


def align_face(face_roi: np.ndarray, landmarks: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Align face to improve emotion detection accuracy.
    Uses eye position estimation if landmarks not provided.
    
    Args:
        face_roi: Face region image (BGR or grayscale)
        landmarks: Optional facial landmarks (if available)
    
    Returns:
        Aligned face image
    """
    # Convert to grayscale if needed
    if len(face_roi.shape) == 3:
        gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
    else:
        gray = face_roi.copy()
    
    # Simple alignment: detect eyes and align
    # Use Haar cascade for eye detection
    try:
        eye_cascade_path = cv2.data.haarcascades + 'haarcascade_eye.xml'
        eye_cascade = cv2.CascadeClassifier(eye_cascade_path)
        if eye_cascade.empty():
            # Try alternative path
            eye_cascade = cv2.CascadeClassifier('haarcascade/haarcascade_eye.xml')
    except:
        # If eye cascade not available, skip alignment
        return gray
    
    if eye_cascade.empty():
        return gray
    
    eyes = eye_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(20, 20))
    
    if len(eyes) >= 2:
        # Sort eyes by x-coordinate (left to right)
        eyes = sorted(eyes, key=lambda x: x[0])
        
        # Get eye centers
        left_eye = (eyes[0][0] + eyes[0][2] // 2, eyes[0][1] + eyes[0][3] // 2)
        right_eye = (eyes[1][0] + eyes[1][2] // 2, eyes[1][1] + eyes[1][3] // 2)
        
        # Calculate angle
        dy = right_eye[1] - left_eye[1]
        dx = right_eye[0] - left_eye[0]
        angle = np.degrees(np.arctan2(dy, dx))
        
        # Rotate to align eyes horizontally
        if abs(angle) > 2:  # Only rotate if angle is significant
            center = (gray.shape[1] // 2, gray.shape[0] // 2)
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            gray = cv2.warpAffine(gray, M, (gray.shape[1], gray.shape[0]), 
                                 flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    
    return gray


def enhance_face_quality(face_roi: np.ndarray) -> np.ndarray:
    """
    Enhance face image quality for better emotion detection.
    Applies histogram equalization and contrast enhancement.
    
    Args:
        face_roi: Face region image (BGR or grayscale)
    
    Returns:
        Enhanced face image
    """
    # Convert to grayscale if needed
    if len(face_roi.shape) == 3:
        gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
    else:
        gray = face_roi.copy()
    
    # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    
    # Optional: Apply bilateral filter to reduce noise while keeping edges
    enhanced = cv2.bilateralFilter(enhanced, 5, 50, 50)
    
    return enhanced


def crop_face_square(face_roi: np.ndarray, padding: float = 0.2) -> np.ndarray:
    """
    Crop face to square with padding for better aspect ratio.
    
    Args:
        face_roi: Face region image
        padding: Padding factor (0.2 = 20% padding)
    
    Returns:
        Square cropped face
    """
    h, w = face_roi.shape[:2]
    
    # Make it square by taking the larger dimension
    size = max(h, w)
    
    # Add padding
    padded_size = int(size * (1 + padding))
    
    # Create square canvas
    if len(face_roi.shape) == 3:
        square = np.zeros((padded_size, padded_size, 3), dtype=face_roi.dtype)
    else:
        square = np.zeros((padded_size, padded_size), dtype=face_roi.dtype)
    
    # Center the face
    y_offset = (padded_size - h) // 2
    x_offset = (padded_size - w) // 2
    
    square[y_offset:y_offset+h, x_offset:x_offset+w] = face_roi
    
    return square


def assess_face_quality(face_roi: np.ndarray) -> Tuple[float, bool]:
    """
    Assess face image quality.
    
    Args:
        face_roi: Face region image
    
    Returns:
        Tuple of (quality_score, is_good_quality)
        quality_score: 0-1, higher is better
        is_good_quality: True if quality is acceptable
    """
    # Convert to grayscale if needed
    if len(face_roi.shape) == 3:
        gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
    else:
        gray = face_roi
    
    # Check image size
    h, w = gray.shape
    if h < 40 or w < 40:
        return 0.0, False
    
    # Check brightness (should be in reasonable range)
    mean_brightness = np.mean(gray)
    if mean_brightness < 30 or mean_brightness > 225:
        return 0.3, False
    
    # Check contrast (using standard deviation)
    contrast = np.std(gray)
    if contrast < 20:  # Low contrast = poor quality
        return 0.4, False
    
    # Check blur (using Laplacian variance)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    if laplacian_var < 50:  # Low variance = blurry
        return 0.5, False
    
    # Calculate quality score (0-1)
    brightness_score = 1.0 - abs(mean_brightness - 128) / 128
    contrast_score = min(contrast / 50, 1.0)
    sharpness_score = min(laplacian_var / 200, 1.0)
    
    quality_score = (brightness_score * 0.3 + contrast_score * 0.3 + sharpness_score * 0.4)
    
    is_good = quality_score > 0.5
    
    return quality_score, is_good


def preprocess_face_for_emotion(face_roi: np.ndarray, 
                                target_size: Tuple[int, int] = (224, 224),
                                apply_alignment: bool = True,
                                apply_enhancement: bool = True,
                                apply_square_crop: bool = True) -> Tuple[np.ndarray, float]:
    """
    Complete face preprocessing pipeline for emotion detection.
    
    Args:
        face_roi: Face region image (BGR format)
        target_size: Target image size (height, width)
        apply_alignment: Whether to align face
        apply_enhancement: Whether to enhance image quality
        apply_square_crop: Whether to crop to square
    
    Returns:
        Tuple of (preprocessed_image, quality_score)
    """
    # Assess quality first
    quality_score, is_good = assess_face_quality(face_roi)
    
    # Process face
    processed = face_roi.copy()
    
    # Apply square crop if requested
    if apply_square_crop:
        processed = crop_face_square(processed, padding=0.15)
    
    # Apply alignment if requested and quality is good
    if apply_alignment and is_good:
        try:
            processed = align_face(processed)
        except:
            pass  # If alignment fails, continue without it
    
    # Apply enhancement
    if apply_enhancement:
        processed = enhance_face_quality(processed)
    
    # Resize to target size with high-quality interpolation
    processed = cv2.resize(processed, target_size, interpolation=cv2.INTER_CUBIC)
    
    # Normalize to [0, 1]
    processed = processed.astype('float32') / 255.0
    
    # Add channel dimension if grayscale
    if len(processed.shape) == 2:
        processed = np.expand_dims(processed, axis=-1)
    
    return processed, quality_score

