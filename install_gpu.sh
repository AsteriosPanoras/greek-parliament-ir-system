#!/bin/bash
# Installation script για GPU dependencies (CUDA + RAPIDS)

echo "=========================================="
echo "GPU Acceleration Setup για IR Project"
echo "=========================================="
echo ""

# Έλεγχος CUDA
echo "🔍 Έλεγχος CUDA installation..."
if command -v nvcc &> /dev/null; then
    echo "✅ CUDA detected:"
    nvcc --version | grep "release"
else
    echo "❌ CUDA not found!"
    echo "   Εγκατάστησε CUDA Toolkit από: https://developer.nvidia.com/cuda-downloads"
    exit 1
fi

echo ""
echo "🔍 Έλεγχος NVIDIA GPU..."
if command -v nvidia-smi &> /dev/null; then
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
else
    echo "❌ nvidia-smi not found!"
    echo "   Εγκατάστησε NVIDIA drivers"
    exit 1
fi

echo ""
echo "📦 Installing GPU dependencies..."
echo ""

# Εγκατάσταση CuPy (CUDA arrays)
echo "Installing CuPy..."
pip install cupy-cuda12x

# Εγκατάσταση RAPIDS cuML (GPU ML)
echo ""
echo "Installing RAPIDS cuML..."
pip install cuml-cu12 --extra-index-url=https://pypi.nvidia.com

echo ""
echo "=========================================="
echo "✅ GPU Setup Complete!"
echo "=========================================="
echo ""
echo "Test με:"
echo "  python extract_keywords_gpu.py"
echo ""
