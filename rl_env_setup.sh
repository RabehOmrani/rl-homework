#!/bin/bash
# Conda Environment Setup Script for RL Homework (GPU-ready)
# This script creates a conda environment with all necessary dependencies

echo "Creating conda environment: rl-homework"
echo "========================================"

# Create conda environment with Python 3.10
conda create -n rl-homework python=3.10 -y

# Activate the environment
echo ""
echo "Activating environment..."
source $(conda info --base)/etc/profile.d/conda.sh
conda activate rl-homework

# Upgrade pip, setuptools, wheel
echo ""
echo "Upgrading pip, setuptools, wheel..."
pip install --upgrade pip setuptools wheel

# Install PyTorch with CUDA 12.1 (compatible with CUDA 12.2 driver)
echo ""
echo "Installing PyTorch with CUDA support..."
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install Gymnasium with Box2D and Atari support
echo ""
echo "Installing Gymnasium with Box2D and Atari..."
pip install gymnasium[box2d,atari,accept-rom-license]
pip install ale-py
pip install Box2D
# Install additional dependencies
echo ""
echo "Installing additional packages..."
pip install matplotlib numpy pandas seaborn opencv-python

# Install Jupyter for notebooks
echo ""
echo "Installing Jupyter..."
pip install jupyter ipykernel

# Add kernel to Jupyter
echo ""
echo "Adding kernel to Jupyter..."
python -m ipykernel install --user --name=rl-homework --display-name="Python (rl-homework)"

# Verify installations
echo ""
echo "========================================"
echo "Verifying installations..."
echo "========================================"
python -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}')"
python -c "import gymnasium; print(f'Gymnasium version: {gymnasium.__version__}')"
python -c "import numpy; print(f'NumPy version: {numpy.__version__}')"
python -c "import matplotlib; print(f'Matplotlib version: {matplotlib.__version__}')"
python -c "import pandas; print(f'Pandas version: {pandas.__version__}')"

echo ""
echo "========================================"
echo "Setup complete!"
echo "========================================"
echo ""
echo "To activate the environment, run:"
echo "    conda activate rl-homework"
echo ""
echo "To start Jupyter Notebook, run:"
echo "    jupyter notebook"
echo ""
echo "Then select the 'Python (rl-homework)' kernel in your notebooks."
echo ""
echo "To deactivate the environment, run:"
echo "    conda deactivate"
