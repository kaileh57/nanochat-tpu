#!/bin/bash

# TPU v4-32 Training Script for NanoChat
# This script is designed to run on a TPU v4-32 pod slice (4 hosts, 16 chips)
#
# TPU v4-32 Configuration:
#   - 4 host VMs
#   - 4 TPU chips per host (8 TensorCores per host)
#   - Total: 16 chips (32 TensorCores)
#   - Topology: 2x2x4
#
# Launch this script on all 4 TPU hosts. It will automatically coordinate
# multi-host training using torch_xla.

# 1) Example launch (simplest):
# bash tpu_speedrun.sh
# 2) Example launch in a screen session:
# screen -L -Logfile tpu_speedrun.log -S tpu_speedrun bash tpu_speedrun.sh
# 3) Example launch with wandb logging:
# WANDB_RUN=tpu_speedrun screen -L -Logfile tpu_speedrun.log -S tpu_speedrun bash tpu_speedrun.sh

# Default intermediate artifacts directory
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="$HOME/.cache/nanochat"
mkdir -p $NANOCHAT_BASE_DIR

# -----------------------------------------------------------------------------
# Python environment setup

# Install pip if needed
command -v pip &> /dev/null || curl https://bootstrap.pypa.io/get-pip.py -o get-pip.py && python3 get-pip.py

# Create virtual environment
[ -d ".venv" ] || python3 -m venv .venv
source .venv/bin/activate

# Install dependencies with TPU support
pip install --upgrade pip
pip install -e ".[tpu]"

# -----------------------------------------------------------------------------
# wandb setup
if [ -z "$WANDB_RUN" ]; then
    WANDB_RUN=dummy
fi

# -----------------------------------------------------------------------------
# Generate report header
python -m nanochat.report reset

# -----------------------------------------------------------------------------
# Tokenizer

# Install Rust / Cargo
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
source "$HOME/.cargo/env"

# Build the rustbpe Tokenizer
pip install maturin
maturin develop --release --manifest-path rustbpe/Cargo.toml

# Download the first ~2B characters of pretraining dataset
python -m nanochat.dataset -n 8
# Download more shards in background
python -m nanochat.dataset -n 240 &
DATASET_DOWNLOAD_PID=$!

# Train the tokenizer
python -m scripts.tok_train --max_chars=2000000000
python -m scripts.tok_eval

# -----------------------------------------------------------------------------
# Base model (pretraining)

echo "Waiting for dataset download to complete..."
wait $DATASET_DOWNLOAD_PID

# For TPU v4-32: 16 chips total across 4 hosts
# Each host will run the training script, and torch_xla will handle coordination
# The --device_type=tpu flag tells the training script to use TPU

echo "Starting TPU training on v4-32 (16 devices)..."
python -m torch_xla.distributed.xla_dist \
    --tpu=${TPU_NAME:-local} \
    -- python -m scripts.base_train \
    --depth=20 \
    --device_type=tpu \
    --run=$WANDB_RUN

# Evaluate the model
python -m torch_xla.distributed.xla_dist \
    --tpu=${TPU_NAME:-local} \
    -- python -m scripts.base_loss \
    --device_type=tpu

python -m torch_xla.distributed.xla_dist \
    --tpu=${TPU_NAME:-local} \
    -- python -m scripts.base_eval \
    --device_type=tpu

# -----------------------------------------------------------------------------
# Midtraining

curl -L -o $NANOCHAT_BASE_DIR/identity_conversations.jsonl https://karpathy-public.s3.us-west-2.amazonaws.com/identity_conversations.jsonl

python -m torch_xla.distributed.xla_dist \
    --tpu=${TPU_NAME:-local} \
    -- python -m scripts.mid_train \
    --device_type=tpu \
    --run=$WANDB_RUN

python -m torch_xla.distributed.xla_dist \
    --tpu=${TPU_NAME:-local} \
    -- python -m scripts.chat_eval \
    --device_type=tpu \
    -i mid

# -----------------------------------------------------------------------------
# Supervised Finetuning

python -m torch_xla.distributed.xla_dist \
    --tpu=${TPU_NAME:-local} \
    -- python -m scripts.chat_sft \
    --device_type=tpu \
    --run=$WANDB_RUN

python -m torch_xla.distributed.xla_dist \
    --tpu=${TPU_NAME:-local} \
    -- python -m scripts.chat_eval \
    --device_type=tpu \
    -i sft

# -----------------------------------------------------------------------------
# Generate the full report
python -m nanochat.report generate

echo "TPU training complete!"
echo "You can now chat with your model:"
echo "  python -m scripts.chat_cli -p \"Why is the sky blue?\""
echo "  python -m scripts.chat_web"
