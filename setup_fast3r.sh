#!/bin/bash
# Fast3R Setup Script for NVIDIA Titan XP (12GB)
# =============================================
# This script sets up the Fast3R environment for multi-view 3D reconstruction.

set -e

echo "========================================"
echo "⚡ Fast3R Setup for NVIDIA Titan XP ⚡"
echo "========================================"

# Check if conda is available
if ! command -v conda &> /dev/null; then
    echo "❌ Conda not found! Please install Miniconda or Anaconda first."
    echo "   Download from: https://docs.conda.io/en/latest/miniconda.html"
    exit 1
fi

# Create conda environment
echo ""
echo "📦 Creating conda environment 'fast3r' with Python 3.11..."
conda create -n fast3r python=3.11 cmake=3.14.0 -y

# Activate environment
echo ""
echo "🔄 Activating environment..."
source $(conda info --base)/etc/profile.d/conda.sh
conda activate fast3r

# Detect CUDA version
echo ""
echo "🔍 Detecting CUDA version..."
if command -v nvcc &> /dev/null; then
    CUDA_VERSION=$(nvcc --version | grep "release" | awk '{print $6}' | cut -d',' -f1)
    echo "   Found CUDA: $CUDA_VERSION"
else
    echo "   NVCC not found, will try to detect from nvidia-smi..."
    CUDA_VERSION="12.4"  # Default to 12.4
fi

# Install PyTorch with CUDA support
echo ""
echo "📥 Installing PyTorch with CUDA support..."
echo "   (This may take several minutes)"

# Try CUDA 12.4 first (most compatible with recent systems)
conda install pytorch torchvision torchaudio pytorch-cuda=12.4 \
    -c pytorch -c nvidia -y || {
    echo "   CUDA 12.4 failed, trying CUDA 11.8..."
    conda install pytorch torchvision torchaudio pytorch-cuda=11.8 \
        -c pytorch -c nvidia -y
}

# Install requirements
echo ""
echo "📥 Installing Python requirements..."
pip install -r requirements.txt

# Install Fast3R as editable package
echo ""
echo "📥 Installing Fast3R package..."
pip install -e .

# Verify installation
echo ""
echo "✅ Verifying installation..."
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
python -c "import torch; print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"

echo ""
echo "========================================"
echo "✅ Fast3R setup complete!"
echo "========================================"
echo ""
echo "To activate the environment, run:"
echo "  conda activate fast3r"
echo ""
echo "To run on your custom dataset:"
echo "  python run_custom_dataset.py --images_dir /path/to/your/images --output_dir ./output --save_ply"
echo ""
echo "For the interactive demo:"
echo "  python fast3r/viz/demo.py"
echo ""
echo "⚠️ Memory Tips for Titan XP (12GB):"
echo "  - Use --image_size 224 for more images (saves memory)"
echo "  - Use --max_images 20 to limit batch size"
echo "  - Use --dtype float16 for faster inference"
echo ""
