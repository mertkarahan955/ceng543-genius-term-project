#!/bin/bash
# Open-I (IU Chest X-Ray) Dataset Download Script

set -e

echo "========================================"
echo "Open-I Dataset Download Script"
echo "========================================"

# Create directory structure
mkdir -p src/data/raw/openi/images
mkdir -p src/data/raw/openi/reports_xml

cd src/data/raw/openi

echo "Downloading Open-I dataset..."
echo ""
echo "Note: The Open-I dataset is available from:"
echo "1. Official OpenI site: https://openi.nlm.nih.gov/"
echo "2. Kaggle: https://www.kaggle.com/datasets/raddar/chest-xrays-indiana-university"
echo "3. PhysioNet (if available)"
echo ""
echo "For this script, we'll use a common mirror/source."
echo ""

# Option 1: Download from Kaggle (requires Kaggle API)
if command -v kaggle &> /dev/null; then
    echo "Kaggle CLI found. Attempting to download from Kaggle..."
    kaggle datasets download -d raddar/chest-xrays-indiana-university
    unzip -q chest-xrays-indiana-university.zip
    echo "Download complete from Kaggle"
else
    echo "Kaggle CLI not found. Please download manually from:"
    echo "https://openi.nlm.nih.gov/imgs/collections/NLMCXR_png.tgz"
    echo ""
    echo "Or use wget:"
    echo "wget https://openi.nlm.nih.gov/imgs/collections/NLMCXR_png.tgz"
    echo "tar -xzf NLMCXR_png.tgz"
    echo ""
    echo "Alternative: Download from Kaggle manually"
    echo "https://www.kaggle.com/datasets/raddar/chest-xrays-indiana-university"
fi

echo ""
echo "After manual download, please organize files as:"
echo "  src/data/raw/openi/images/      <- PNG images"
echo "  src/data/raw/openi/reports_xml/ <- XML report files"
echo ""
