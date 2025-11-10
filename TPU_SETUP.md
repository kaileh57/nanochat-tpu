# NanoChat TPU v4-32 Setup Guide

This guide will help you set up and run NanoChat on a Google Cloud TPU v4-32 pod slice.

## Table of Contents
1. [TPU v4-32 Configuration](#tpu-v4-32-configuration)
2. [Prerequisites](#prerequisites)
3. [Quick Start](#quick-start)
4. [Detailed Setup](#detailed-setup)
5. [Training on TPU](#training-on-tpu)
6. [Troubleshooting](#troubleshooting)
7. [Performance Notes](#performance-notes)

## TPU v4-32 Configuration

### Hardware Specifications
- **Total TensorCores**: 32
- **Total Chips**: 16 (2 TensorCores per chip)
- **Host VMs**: 4 VMs
- **Chips per Host**: 4 chips per VM
- **Topology**: 2x2x4
- **Memory per Chip**: 32 GiB HBM
- **Total Memory**: 512 GiB HBM

### Architecture
Each TPU v4 chip contains:
- 2 TensorCores
- 4 Matrix Multiply Units (MXUs) per TensorCore
- Vector Processing Units (VPUs)
- 32 GiB unified HBM memory per chip

## Prerequisites

### 1. Create TPU v4-32 on Google Cloud

```bash
# Set your project and zone
export PROJECT_ID=your-project-id
export ZONE=us-central2-b
export TPU_NAME=nanochat-tpu-v4-32

# Create TPU v4-32 pod slice
gcloud compute tpus tpu-vm create $TPU_NAME \
  --zone=$ZONE \
  --accelerator-type=v4-32 \
  --version=tpu-ubuntu2204-base
```

### 2. SSH into TPU VM

```bash
# SSH to the first worker (worker 0)
gcloud compute tpus tpu-vm ssh $TPU_NAME --zone=$ZONE --worker=0

# To run commands on all workers:
gcloud compute tpus tpu-vm ssh $TPU_NAME --zone=$ZONE --worker=all --command="your command here"
```

## Quick Start

The easiest way to get started is to use the provided `tpu_speedrun.sh` script:

```bash
# Clone the repository
git clone https://github.com/kaileh57/nanochat-tpu.git
cd nanochat-tpu

# Run the complete training pipeline
bash tpu_speedrun.sh
```

This will:
1. Set up the Python environment with TPU support
2. Install dependencies
3. Train the tokenizer
4. Run pretraining on TPU v4-32
5. Run midtraining and fine-tuning
6. Generate evaluation reports

### With W&B Logging

```bash
# First login to wandb (run once)
wandb login

# Then run with wandb logging enabled
WANDB_RUN=nanochat_tpu bash tpu_speedrun.sh
```

## Detailed Setup

### 1. Environment Setup

On **all TPU host VMs**, run:

```bash
# Update system packages
sudo apt-get update
sudo apt-get install -y python3-pip python3-venv git curl

# Clone repository
git clone https://github.com/kaileh57/nanochat-tpu.git
cd nanochat-tpu

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install PyTorch with TPU support
pip install --upgrade pip
pip install -e ".[tpu]"
```

### 2. Verify TPU Installation

```python
import torch
import torch_xla
import torch_xla.core.xla_model as xm

# Check TPU devices
device = xm.xla_device()
print(f"TPU device: {device}")
print(f"Number of devices: {xm.xrt_world_size()}")
print(f"Current device ordinal: {xm.get_ordinal()}")
```

Expected output:
```
TPU device: xla:0
Number of devices: 16
Current device ordinal: 0
```

### 3. Build Tokenizer

```bash
# Install Rust (required for tokenizer)
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
source "$HOME/.cargo/env"

# Build the Rust tokenizer
pip install maturin
maturin develop --release --manifest-path rustbpe/Cargo.toml
```

### 4. Download Dataset

```bash
# Download first batch for tokenizer training
python -m nanochat.dataset -n 8

# Download full dataset for training (in background)
python -m nanochat.dataset -n 240 &
```

## Training on TPU

### Using the Automated Script

The `tpu_speedrun.sh` script handles everything automatically:

```bash
bash tpu_speedrun.sh
```

### Manual Training (Advanced)

If you want more control, you can run individual training stages:

#### 1. Train Tokenizer
```bash
python -m scripts.tok_train --max_chars=2000000000
python -m scripts.tok_eval
```

#### 2. Base Pretraining
```bash
python -m torch_xla.distributed.xla_dist \
    --tpu=${TPU_NAME:-local} \
    -- python -m scripts.base_train \
    --depth=20 \
    --device_type=tpu \
    --run=my_run_name
```

#### 3. Evaluation
```bash
python -m torch_xla.distributed.xla_dist \
    --tpu=${TPU_NAME:-local} \
    -- python -m scripts.base_eval \
    --device_type=tpu
```

#### 4. Midtraining
```bash
python -m torch_xla.distributed.xla_dist \
    --tpu=${TPU_NAME:-local} \
    -- python -m scripts.mid_train \
    --device_type=tpu
```

#### 5. Supervised Fine-tuning
```bash
python -m torch_xla.distributed.xla_dist \
    --tpu=${TPU_NAME:-local} \
    -- python -m scripts.chat_sft \
    --device_type=tpu
```

### Key Command-Line Arguments

- `--device_type=tpu`: Use TPU devices (auto-detected if omitted)
- `--depth=20`: Model depth (d20 = 561M params, d32 = 1.9B params)
- `--device_batch_size=32`: Batch size per TPU chip
- `--total_batch_size=524288`: Total batch size in tokens
- `--run=name`: W&B run name (use "dummy" to disable W&B)

## Troubleshooting

### Common Issues

#### 1. TPU Not Detected
```bash
# Check if TPU is available
python -c "import torch_xla.core.xla_model as xm; print(xm.xla_device())"

# If this fails, reinstall torch_xla
pip uninstall torch_xla -y
pip install torch_xla[tpu]>=2.8.0 -f https://storage.googleapis.com/libtpu-releases/index.html
```

#### 2. Out of Memory (OOM)
Reduce batch size:
```bash
python -m torch_xla.distributed.xla_dist \
    --tpu=local \
    -- python -m scripts.base_train \
    --device_type=tpu \
    --device_batch_size=16  # Reduced from 32
```

#### 3. Slow Training
- Ensure you're using the correct topology (2x2x4)
- Check that all 16 devices are being utilized
- Monitor with: `watch -n 1 'python -c "import torch_xla.core.xla_model as xm; print(xm.get_memory_info(xm.xla_device()))"'`

#### 4. Multi-host Coordination Issues
Make sure all TPU hosts can communicate:
```bash
# Test connectivity from worker 0
gcloud compute tpus tpu-vm ssh $TPU_NAME --zone=$ZONE --worker=all \
    --command="python -c 'import torch_xla.core.xla_model as xm; xm.rendezvous(\"test\"); print(f\"Worker {xm.get_ordinal()} OK\")'"
```

### Debugging Tips

1. **Check device placement:**
```python
import torch_xla.core.xla_model as xm
print(f"Ordinal: {xm.get_ordinal()}")
print(f"World size: {xm.xrt_world_size()}")
print(f"Local ordinal: {xm.get_local_ordinal()}")
```

2. **Monitor TPU metrics:**
```python
import torch_xla.core.xla_model as xm
print(xm.metrics_report())
```

3. **Check for graph compilation:**
```bash
# Enable XLA debug logging
export XLA_IR_DEBUG=1
export XLA_HLO_DEBUG=1
```

## Performance Notes

### Expected Performance

For TPU v4-32 training d20 (561M params):
- **Training time**: ~3-4 hours for full pipeline
- **Tokens/sec**: ~2-3M tokens/sec across all devices
- **Memory usage**: ~12-16 GiB per chip
- **MFU (Model FLOPs Utilization)**: ~45-55%

### Optimization Tips

1. **Batch Size Tuning**: Start with `device_batch_size=32` and adjust based on memory
2. **Gradient Accumulation**: Automatically calculated to reach `total_batch_size`
3. **Compilation**: First few steps will be slow due to XLA graph compilation
4. **Data Loading**: Ensure dataset is downloaded before training starts

### Cost Estimates

TPU v4-32 pricing (as of 2025):
- **On-demand**: ~$8-12 per hour
- **Preemptible**: ~$2-3 per hour (recommended for development)

Training costs:
- **d20 (speedrun)**: ~$30-50 for full pipeline (4 hours)
- **d32 (run1000)**: ~$300-500 for full pipeline (42 hours)

### Comparison with GPU Training

| Metric | 8x H100 (GPU) | TPU v4-32 |
|--------|---------------|-----------|
| Devices | 8 | 16 chips (32 cores) |
| Memory/Device | 80 GiB | 32 GiB |
| Total Memory | 640 GiB | 512 GiB |
| FP16/BF16 TFLOPs | ~1,000 | ~600-800 |
| Cost/Hour (on-demand) | ~$24-32 | ~$8-12 |
| Best For | Large models | Medium models, cost efficiency |

## Advanced Configuration

### Custom Model Sizes

```bash
# d26 model (~900M params)
python -m torch_xla.distributed.xla_dist --tpu=local \
    -- python -m scripts.base_train --device_type=tpu --depth=26

# d32 model (~1.9B params)
python -m torch_xla.distributed.xla_dist --tpu=local \
    -- python -m scripts.base_train --device_type=tpu --depth=32
```

### Multi-host Training

For TPU v4-32, the `xla_dist` launcher automatically handles multi-host coordination.
Each of the 4 hosts will run 4 processes (one per chip), for a total of 16 processes.

### Checkpointing

Checkpoints are automatically saved to `~/.cache/nanochat/checkpoints/` on the master node (rank 0).

To resume from a checkpoint:
```bash
# Checkpoints are automatically loaded if they exist
# To start fresh, remove the checkpoint directory:
rm -rf ~/.cache/nanochat/checkpoints/base_d20/
```

## Additional Resources

- [PyTorch XLA Documentation](https://pytorch.org/xla/release/2.8/index.html)
- [Google Cloud TPU Documentation](https://cloud.google.com/tpu/docs/v4)
- [NanoChat Original Repository](https://github.com/karpathy/nanochat)
- [TPU v4 Paper](https://arxiv.org/abs/2304.01433)

## Support

For issues specific to this TPU conversion:
- Open an issue on GitHub: https://github.com/kaileh57/nanochat-tpu/issues

For general NanoChat questions:
- See the main README.md
- Visit the original repository: https://github.com/karpathy/nanochat

---

**Happy TPU Training! 🚀**
