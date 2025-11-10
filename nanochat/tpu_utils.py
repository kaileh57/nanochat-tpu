"""
Utilities for TPU training with torch_xla.
"""

try:
    import torch_xla.core.xla_model as xm
    TORCH_XLA_AVAILABLE = True
except ImportError:
    TORCH_XLA_AVAILABLE = False
    xm = None


def is_tpu_available():
    """Check if TPU is available."""
    return TORCH_XLA_AVAILABLE and xm is not None


def mark_step():
    """
    Mark a step in the XLA graph for compilation/execution.
    This should be called after optimizer.step() and zero_grad() on TPU.
    On non-TPU devices, this is a no-op.
    """
    if is_tpu_available():
        xm.mark_step()


def optimizer_step(optimizer):
    """
    Wrapper for optimizer.step() that handles XLA synchronization.
    For TPU: calls optimizer.step() then xm.mark_step()
    For non-TPU: just calls optimizer.step()
    """
    optimizer.step()
    if is_tpu_available():
        xm.mark_step()


def get_device_type(device):
    """
    Get the device type string from a device object.
    Returns 'tpu' for XLA devices, otherwise returns the device type.
    """
    if hasattr(device, 'type'):
        if device.type == 'xla':
            return 'tpu'
        return device.type
    return str(device)


def print_tpu_metrics():
    """Print TPU-specific metrics if available."""
    if is_tpu_available():
        try:
            metrics = xm.metrics_report()
            if metrics:
                print(metrics)
        except:
            pass
