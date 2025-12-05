#!/bin/bash
# Script to download FER2013 dataset

echo "FER2013 Dataset Download Helper"
echo "================================"
echo ""
echo "Option 1: Using Kaggle API (if you have credentials)"
echo "  kaggle datasets download -d msambare/fer2013 -p data/"
echo "  unzip data/fer2013.zip -d data/"
echo ""
echo "Option 2: Manual Download"
echo "  1. Visit: https://www.kaggle.com/datasets/msambare/fer2013"
echo "  2. Click 'Download' (requires Kaggle account)"
echo "  3. Extract fer2013.csv to data/ directory"
echo ""
echo "Once downloaded, run:"
echo "  python train_automated.py"
