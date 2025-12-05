"""
Preprocessing utilities for emotion detection.
Handles data loading, normalization, and augmentation.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
import cv2
from tqdm import tqdm
import os

# Import dataset utility for automatic download
try:
    from .dataset import ensure_fer2013_dataset, load_fer2013_dataframe
except ImportError:
    try:
        from utils.dataset import ensure_fer2013_dataset, load_fer2013_dataframe
    except ImportError:
        # If dataset module not available, ensure_fer2013_dataset will be called directly
        ensure_fer2013_dataset = None
        load_fer2013_dataframe = None


def load_fer2013_data(csv_path: str = None, img_size: tuple = (224, 224), data_dir: str = "data", auto_download: bool = True) -> tuple:
    """
    Load and preprocess FER2013 dataset from CSV file.
    Automatically downloads dataset if missing and auto_download is True.
    
    Args:
        csv_path: Path to fer2013.csv file (if None, will auto-detect or download)
        img_size: Target image size (height, width) - default (224, 224) for MobileNetV2
        data_dir: Directory where dataset is stored (used if csv_path is None)
        auto_download: If True, automatically download dataset if missing
    
    Returns:
        Tuple of (X_train, X_val, X_test, y_train, y_val, y_test)
    """
    # Auto-download if csv_path not provided or file doesn't exist
    if csv_path is None or not os.path.exists(csv_path):
        if auto_download:
            if ensure_fer2013_dataset is None:
                raise ImportError(
                    "Dataset download utility not available. "
                    "Please install required packages: pip install requests tqdm kaggle"
                )
            print("Dataset path not provided or file not found. Attempting automatic download...")
            csv_path = ensure_fer2013_dataset(data_dir, use_kaggle=True)
        else:
            csv_path = csv_path or os.path.join(data_dir, "fer2013.csv")
            if not os.path.exists(csv_path):
                raise FileNotFoundError(
                    f"FER2013 dataset not found at {csv_path}.\n"
                    "Set auto_download=True or download manually using utils.dataset.ensure_fer2013_dataset()"
                )
    
    print(f"\nLoading FER2013 dataset from {csv_path}...")
    df = pd.read_csv(csv_path)
    
    print(f"Processing {len(df)} samples...")
    print(f"Original image size: 48x48 (FER2013 standard)")
    print(f"Target image size: {img_size[0]}x{img_size[1]} (for MobileNetV2)")
    
    # FER2013 images are stored as 48x48=2304 pixel strings
    original_size = (48, 48)
    
    # Parse pixel strings and process images
    X = []
    print("Converting pixel strings to images and resizing...")
    
    for idx, pixel_str in enumerate(tqdm(df['pixels'], desc="Processing images")):
        # Parse pixel string to array
        pixel_array = np.array(pixel_str.split(' ')).astype('float32')
        
        # Reshape to original 48x48 grayscale image
        img_48x48 = pixel_array.reshape(original_size)
        
        # Resize to target size using cv2 (interpolation for upscaling)
        if img_size != original_size:
            img_resized = cv2.resize(img_48x48, (img_size[1], img_size[0]), interpolation=cv2.INTER_CUBIC)
        else:
            img_resized = img_48x48
        
        # Normalize pixel values to [0, 1]
        img_normalized = img_resized / 255.0
        
        X.append(img_normalized)
    
    # Convert to numpy array
    X = np.array(X)
    
    # Add channel dimension for grayscale (height, width, 1)
    X = X.reshape(X.shape + (1,))
    
    print(f"✓ Image shape: {X.shape}")
    print(f"✓ Pixel range: [{X.min():.3f}, {X.max():.3f}] (normalized)")
    
    # Get labels and one-hot encode
    y = df['emotion'].values
    y_onehot = to_categorical(y, num_classes=7)
    
    print(f"✓ Number of classes: {y_onehot.shape[1]}")
    print(f"✓ Label distribution:")
    unique, counts = np.unique(y, return_counts=True)
    for emotion_id, count in zip(unique, counts):
        print(f"  - Class {emotion_id}: {count} samples")
    
    # Split data based on Usage column
    train_mask = df['Usage'] == 'Training'
    val_mask = df['Usage'] == 'PublicTest'
    test_mask = df['Usage'] == 'PrivateTest'
    
    X_train = X[train_mask]
    X_val = X[val_mask]
    X_test = X[test_mask]
    
    y_train = y_onehot[train_mask]
    y_val = y_onehot[val_mask]
    y_test = y_onehot[test_mask]
    
    print(f"\n✓ Dataset split:")
    print(f"  - Training: {X_train.shape[0]} samples")
    print(f"  - Validation: {X_val.shape[0]} samples")
    print(f"  - Test: {X_test.shape[0]} samples")
    
    return X_train, X_val, X_test, y_train, y_val, y_test


def preprocess_image(image: np.ndarray, img_size: tuple = (224, 224)) -> np.ndarray:
    """
    Preprocess a single image for emotion detection with MobileNetV2.
    
    Steps:
    1. Convert to grayscale (if color image)
    2. Resize to 224×224
    3. Normalize pixel values to [0, 1]
    4. Convert grayscale to RGB (repeat channel 3 times)
    5. Expand dimensions for batch (1, 224, 224, 3)
    
    Args:
        image: Input image (BGR format from OpenCV or grayscale)
        img_size: Target image size (width, height) - default (224, 224) for MobileNetV2
    
    Returns:
        Preprocessed image array ready for MobileNetV2: shape (1, 224, 224, 3)
    """
    # Convert BGR to grayscale if color image
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    
    # Resize to target size (224×224)
    resized = cv2.resize(gray, img_size, interpolation=cv2.INTER_CUBIC)
    
    # Normalize pixel values to [0, 1]
    normalized = resized.astype('float32') / 255.0
    
    # Convert grayscale to RGB by repeating the channel 3 times
    # MobileNetV2 expects 3 channels
    rgb = np.stack([normalized] * 3, axis=-1)
    
    # Expand dimensions for batch: (224, 224, 3) -> (1, 224, 224, 3)
    processed = np.expand_dims(rgb, axis=0)
    
    return processed


def preprocess_for_mobilenet(image: np.ndarray, img_size: tuple = (224, 224)) -> np.ndarray:
    """
    Preprocess image specifically for MobileNetV2 model.
    Alias for preprocess_image() for clarity.
    
    Args:
        image: Input image (BGR format from OpenCV or grayscale)
        img_size: Target image size (width, height) - default (224, 224)
    
    Returns:
        Preprocessed image array: shape (1, 224, 224, 3) ready for MobileNetV2
    """
    return preprocess_image(image, img_size)


def augment_data(X: np.ndarray, y: np.ndarray) -> tuple:
    """
    Apply data augmentation to training data.
    
    Args:
        X: Image data
        y: Labels
    
    Returns:
        Augmented (X, y) tuple
    """
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    
    datagen = ImageDataGenerator(
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        zoom_range=0.1
    )
    
    X_aug = []
    y_aug = []
    
    for i in range(len(X)):
        X_aug.append(X[i])
        y_aug.append(y[i])
        
        # Generate augmented samples
        img = X[i].reshape(1, X[i].shape[0], X[i].shape[1], 1)
        aug_iter = datagen.flow(img, batch_size=1)
        aug_img = next(aug_iter)[0]
        X_aug.append(aug_img)
        y_aug.append(y[i])
    
    return np.array(X_aug), np.array(y_aug)

