"""
Dataset handling utilities for FER2013.
Automatically downloads and extracts the dataset if missing.
"""

import os
import zipfile
import requests
from pathlib import Path
from tqdm import tqdm
import pandas as pd


def download_file(url: str, destination: str, chunk_size: int = 8192) -> None:
    """
    Download a file from URL with progress bar.
    
    Args:
        url: URL to download from
        destination: Local file path to save to
        chunk_size: Size of chunks to download at a time
    """
    response = requests.get(url, stream=True)
    response.raise_for_status()
    
    total_size = int(response.headers.get('content-length', 0))
    
    os.makedirs(os.path.dirname(destination), exist_ok=True)
    
    with open(destination, 'wb') as file, tqdm(
        desc=f"Downloading {os.path.basename(destination)}",
        total=total_size,
        unit='B',
        unit_scale=True,
        unit_divisor=1024,
    ) as progress_bar:
        for chunk in response.iter_content(chunk_size=chunk_size):
            if chunk:
                file.write(chunk)
                progress_bar.update(len(chunk))


def download_fer2013_kaggle(data_dir: str = "data") -> str:
    """
    Download FER2013 dataset using Kaggle API.
    Requires kaggle package and API credentials.
    
    Args:
        data_dir: Directory to save the dataset
        
    Returns:
        Path to the downloaded CSV file
    """
    try:
        import kaggle
    except ImportError:
        raise ImportError(
            "Kaggle package not installed. Install with: pip install kaggle\n"
            "Then set up Kaggle API credentials: https://www.kaggle.com/docs/api"
        )
    
    os.makedirs(data_dir, exist_ok=True)
    
    # Download dataset using Kaggle API
    kaggle.api.dataset_download_files(
        'msambare/fer2013',
        path=data_dir,
        unzip=True
    )
    
    csv_path = os.path.join(data_dir, "fer2013.csv")
    
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Downloaded dataset but {csv_path} not found")
    
    return csv_path


def download_fer2013_public(data_dir: str = "data") -> str:
    """
    Download FER2013 dataset from a public mirror.
    Falls back to manual download instructions if public source unavailable.
    
    Args:
        data_dir: Directory to save the dataset
        
    Returns:
        Path to the downloaded CSV file
    """
    os.makedirs(data_dir, exist_ok=True)
    csv_path = os.path.join(data_dir, "fer2013.csv")
    
    # Try public download sources (these may change, so we'll try multiple approaches)
    public_urls = [
        # Add known public mirrors here if available
        # Note: FER2013 is typically only available via Kaggle
    ]
    
    # For now, provide instructions for manual download
    print("\n" + "="*70)
    print("FER2013 Dataset Download")
    print("="*70)
    print("\nThe FER2013 dataset is available on Kaggle.")
    print("Please download it using one of these methods:\n")
    print("Option 1: Using Kaggle API (Recommended)")
    print("  1. Install: pip install kaggle")
    print("  2. Set up credentials: https://www.kaggle.com/docs/api")
    print("  3. Run: kaggle datasets download -d msambare/fer2013 -p data/")
    print("  4. Unzip: unzip data/fer2013.zip -d data/")
    print("\nOption 2: Manual Download")
    print("  1. Visit: https://www.kaggle.com/datasets/msambare/fer2013")
    print("  2. Download the dataset")
    print("  3. Extract fer2013.csv to the data/ directory")
    print("\n" + "="*70 + "\n")
    
    raise FileNotFoundError(
        f"FER2013 dataset not found at {csv_path}.\n"
        "Please download it manually or use Kaggle API (see instructions above)."
    )


def ensure_fer2013_dataset(data_dir: str = "data", use_kaggle: bool = True) -> str:
    """
    Ensure FER2013 dataset is available, download if missing.
    
    Args:
        data_dir: Directory where dataset should be stored
        use_kaggle: If True, try to use Kaggle API for download
        
    Returns:
        Path to the fer2013.csv file
    """
    csv_path = os.path.join(data_dir, "fer2013.csv")
    
    # Check if CSV already exists
    if os.path.exists(csv_path):
        print(f"✓ FER2013 dataset found at {csv_path}")
        # Verify it's a valid CSV
        try:
            df = pd.read_csv(csv_path, nrows=1)
            if 'pixels' in df.columns and 'emotion' in df.columns:
                print(f"✓ Dataset validated successfully")
                return csv_path
            else:
                print("⚠ Dataset file exists but doesn't have expected columns")
        except Exception as e:
            print(f"⚠ Error reading dataset: {e}")
    
    # Dataset not found, attempt download
    print(f"\nFER2013 dataset not found at {csv_path}")
    print("Attempting to download...\n")
    
    if use_kaggle:
        try:
            return download_fer2013_kaggle(data_dir)
        except ImportError:
            print("⚠ Kaggle package not available, trying alternative methods...")
        except Exception as e:
            print(f"⚠ Kaggle download failed: {e}")
            print("Trying alternative methods...")
    
    # Fallback to public download or manual instructions
    try:
        return download_fer2013_public(data_dir)
    except FileNotFoundError as e:
        # Re-raise with helpful message
        raise FileNotFoundError(str(e))


def load_fer2013_dataframe(data_dir: str = "data", use_kaggle: bool = True) -> pd.DataFrame:
    """
    Load FER2013 dataset as a Pandas DataFrame.
    Automatically downloads if missing.
    
    Args:
        data_dir: Directory where dataset is stored
        use_kaggle: If True, try to use Kaggle API for download
        
    Returns:
        Pandas DataFrame with FER2013 data
    """
    csv_path = ensure_fer2013_dataset(data_dir, use_kaggle)
    print(f"\nLoading dataset from {csv_path}...")
    
    df = pd.read_csv(csv_path)
    print(f"✓ Loaded {len(df)} samples")
    print(f"✓ Columns: {list(df.columns)}")
    print(f"✓ Usage distribution:")
    print(df['Usage'].value_counts().to_string())
    
    return df

