"""
Convert FER2013 image dataset to CSV format.
This script processes the image-based FER2013 dataset and converts it to CSV format.
"""

import os
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
import zipfile
import tempfile
import shutil

# Emotion mapping
emotion_map = {
    'angry': 0,
    'disgust': 1,
    'fear': 2,
    'happy': 3,
    'sad': 4,
    'surprise': 5,
    'neutral': 6
}

# Usage mapping
usage_map = {
    'train': 'Training',
    'test': 'PrivateTest',
    'valid': 'PublicTest'
}

def extract_and_convert(zip_path, output_csv='data/fer2013.csv'):
    """Extract zip and convert images to CSV format."""
    
    print("="*70)
    print("Converting FER2013 Images to CSV Format")
    print("="*70)
    
    # Create temp directory
    temp_dir = tempfile.mkdtemp()
    print(f"\nExtracting to temporary directory: {temp_dir}")
    
    try:
        # Extract zip
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(temp_dir)
        
        print("✓ Extraction complete")
        
        # Collect all images
        data = []
        
        # Process each usage folder (train, test, valid)
        for usage_folder in ['train', 'test', 'valid']:
            usage_path = os.path.join(temp_dir, usage_folder)
            if not os.path.exists(usage_path):
                # Try alternative names
                if usage_folder == 'valid':
                    usage_path = os.path.join(temp_dir, 'validation')
                if not os.path.exists(usage_path):
                    continue
            
            print(f"\nProcessing {usage_folder} folder...")
            
            # Process each emotion folder
            for emotion_name, emotion_id in emotion_map.items():
                emotion_path = os.path.join(usage_path, emotion_name)
                if not os.path.exists(emotion_path):
                    continue
                
                # Get all images
                image_files = [f for f in os.listdir(emotion_path) 
                             if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                
                print(f"  {emotion_name}: {len(image_files)} images")
                
                # Process each image
                for img_file in tqdm(image_files, desc=f"  Processing {emotion_name}", leave=False):
                    img_path = os.path.join(emotion_path, img_file)
                    
                    # Read image
                    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                    if img is None:
                        continue
                    
                    # Resize to 48x48 (FER2013 standard)
                    img = cv2.resize(img, (48, 48))
                    
                    # Flatten to pixel string
                    pixels = ' '.join(map(str, img.flatten()))
                    
                    # Determine usage
                    usage = usage_map.get(usage_folder, 'Training')
                    
                    # Add to data
                    data.append({
                        'emotion': emotion_id,
                        'pixels': pixels,
                        'Usage': usage
                    })
        
        print(f"\n✓ Processed {len(data)} images")
        
        # Create DataFrame
        df = pd.DataFrame(data)
        
        # Save to CSV
        os.makedirs(os.path.dirname(output_csv), exist_ok=True)
        df.to_csv(output_csv, index=False)
        
        print(f"\n✓ CSV saved to: {output_csv}")
        print(f"  Total samples: {len(df)}")
        print(f"  Usage distribution:")
        print(df['Usage'].value_counts().to_string())
        print(f"  Emotion distribution:")
        print(df['emotion'].value_counts().sort_index().to_string())
        
        return output_csv
        
    finally:
        # Cleanup
        shutil.rmtree(temp_dir)
        print(f"\n✓ Cleaned up temporary files")

if __name__ == "__main__":
    zip_path = os.path.expanduser("~/Desktop/archive.zip")
    
    if not os.path.exists(zip_path):
        print(f"❌ Zip file not found at: {zip_path}")
        print("Please provide the path to your FER2013 zip file")
    else:
        extract_and_convert(zip_path)

