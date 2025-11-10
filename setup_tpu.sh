#!/bin/bash

# Quick TPU Setup Script for NanoChat
# Run this on all TPU host VMs to prepare the environment

set -e  # Exit on error

echo "=========================================="
echo "NanoChat TPU v4-32 Setup"
echo "=========================================="
echo ""

# Check if we're on a TPU VM
if ! command -v gcloud &> /dev/null; then
    echo "Warning: gcloud not found. Are you running on a TPU VM?"
fi

# Update system
echo "Step 1/6: Updating system packages..."
sudo apt-get update -qq
sudo apt-get install -y -qq python3-pip python3-venv git curl build-essential

# Create virtual environment
echo "Step 2/6: Setting up Python virtual environment..."
if [ ! -d ".venv" ]; then
    python3 -m venv .venv
fi
source .venv/bin/activate

# Install PyTorch with TPU support
echo "Step 3/6: Installing PyTorch and TPU dependencies..."
pip install --upgrade pip --quiet
pip install -e ".[tpu]" --quiet

# Install Rust for tokenizer
echo "Step 4/6: Installing Rust compiler..."
if ! command -v cargo &> /dev/null; then
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
    source "$HOME/.cargo/env"
fi

# Build tokenizer
echo "Step 5/6: Building Rust tokenizer..."
pip install maturin --quiet
maturin develop --release --manifest-path rustbpe/Cargo.toml --quiet

# Verify TPU
echo "Step 6/6: Verifying TPU installation..."
python3 << EOF
try:
    import torch
    import torch_xla
    import torch_xla.core.xla_model as xm
    device = xm.xla_device()
    world_size = xm.xrt_world_size()
    ordinal = xm.get_ordinal()
    print(f"✓ TPU device: {device}")
    print(f"✓ World size: {world_size}")
    print(f"✓ Current ordinal: {ordinal}")
    print("")
    print("TPU setup complete!")
except Exception as e:
    print(f"✗ Error verifying TPU: {e}")
    print("Please check TPU_SETUP.md for troubleshooting")
    exit(1)
EOF

echo ""
echo "=========================================="
echo "Setup Complete!"
echo "=========================================="
echo ""
echo "Next steps:"
echo "  1. Activate the virtual environment:"
echo "     source .venv/bin/activate"
echo ""
echo "  2. Run the training pipeline:"
echo "     bash tpu_speedrun.sh"
echo ""
echo "  3. Or run individual training steps (see TPU_SETUP.md)"
echo ""
echo "For detailed instructions, see TPU_SETUP.md"
echo ""
