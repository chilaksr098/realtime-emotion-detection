"""
Example script demonstrating automatic FER2013 dataset download and loading.
"""

import sys
import os

# Add utils to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.preprocess import load_fer2013_data
from utils.labels import get_all_labels

def main():
    """
    Example: Load FER2013 dataset with automatic download.
    """
    print("="*70)
    print("FER2013 Dataset Loading Example")
    print("="*70)
    
    # Load dataset - will auto-download if missing
    # Images will be resized to 224x224 for MobileNetV2
    X_train, X_val, X_test, y_train, y_val, y_test = load_fer2013_data(
        csv_path=None,  # Auto-detect or download
        img_size=(224, 224),  # MobileNetV2 input size
        data_dir="data",
        auto_download=True
    )
    
    print("\n" + "="*70)
    print("Dataset Summary")
    print("="*70)
    print(f"\nTraining set:")
    print(f"  - Samples: {X_train.shape[0]}")
    print(f"  - Image shape: {X_train.shape[1:]}")
    print(f"  - Labels shape: {y_train.shape}")
    
    print(f"\nValidation set:")
    print(f"  - Samples: {X_val.shape[0]}")
    print(f"  - Image shape: {X_val.shape[1:]}")
    
    print(f"\nTest set:")
    print(f"  - Samples: {X_test.shape[0]}")
    print(f"  - Image shape: {X_test.shape[1:]}")
    
    print(f"\nEmotion classes: {get_all_labels()}")
    print("\n✓ Dataset loaded successfully!")
    print("="*70)

if __name__ == "__main__":
    main()

