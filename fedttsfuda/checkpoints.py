"""
Checkpoint utilities for federated learning.

Key concept: Checkpoint Splitting
- Full state: All parameters + buffers (e.g., batch norm running_mean, running_var)
- Floating state: Only float32/float64 parameters (for federation aggregation)

Why split?
- Flower aggregates floating-point parameters (weights, biases)
- Batch norm buffers (running_mean, running_var) should stay local
- num_batches_tracked is int64, cannot be aggregated

Workflow:
1. Load full state from server
2. Extract floating state (float32/float64 only)
3. Send floating state to server for aggregation
4. Receive aggregated floating state back
5. Merge back: full_state + aggregated_floating_state
"""

import os
import json
import logging
import torch
import torch.nn as nn
from typing import Dict, Tuple
import numpy as np


logger = logging.getLogger(__name__)


def get_floating_state_dict(state_dict: Dict) -> Dict:
    """
    Extract only floating-point parameters from state dict.

    Args:
        state_dict: Full state dict from model.state_dict()

    Returns:
        Dictionary with only float32/float64 parameters
    """
    floating_state = {}

    for key, value in state_dict.items():
        # Keep only float tensors
        if isinstance(value, torch.Tensor):
            if value.dtype in [torch.float32, torch.float64, torch.float16]:
                floating_state[key] = value
        else:
            # Non-tensor values are skipped
            pass

    logger.info(f"Extracted {len(floating_state)} float params from {len(state_dict)} total params")
    return floating_state


def get_bn_keys(model: nn.Module) -> set:
    """State-dict keys (weight, bias, running stats, counter) of every BatchNorm layer."""
    keys = set()
    for name, module in model.named_modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            for key in module.state_dict().keys():
                keys.add(f"{name}.{key}" if name else key)
    return keys


def get_shared_state_dict(model: nn.Module, fed_bn: bool = False) -> Dict:
    """Float params exchanged with the server; with fed_bn, BatchNorm layers stay local (FedBN)."""
    floating = get_floating_state_dict(model.state_dict())
    if fed_bn:
        bn_keys = get_bn_keys(model)
        floating = {k: v for k, v in floating.items() if k not in bn_keys}
    return floating


def get_local_bn_state(model: nn.Module) -> Dict:
    """CPU copy of all BatchNorm state, kept on the client between rounds."""
    bn_keys = get_bn_keys(model)
    return {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
        if k in bn_keys
    }


def load_bn_state_from_checkpoint(model: nn.Module, checkpoint_path: str) -> int:
    """Load only the BatchNorm entries of a full checkpoint into model. Returns entries loaded."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]

    bn_keys = get_bn_keys(model)
    bn_state = {k: v for k, v in checkpoint.items() if k in bn_keys}
    if len(bn_state) != len(bn_keys):
        raise ValueError(
            f"{checkpoint_path} has {len(bn_state)} of {len(bn_keys)} expected BatchNorm entries"
        )
    model.load_state_dict(bn_state, strict=False)
    return len(bn_state)


def merge_floating_state_dict(
    full_state: Dict,
    floating_state: Dict
) -> Dict:
    """
    Merge floating-point state back into full state.

    Args:
        full_state: Original full state dict (has all parameters + buffers)
        floating_state: Aggregated floating parameters from server

    Returns:
        Updated full state with aggregated float params + original non-float buffers
    """
    merged = full_state.copy()

    # Override float parameters with aggregated versions
    for key, value in floating_state.items():
        merged[key] = value

    logger.info(f"Merged {len(floating_state)} aggregated params into full state")
    return merged


def save_checkpoint(
    model: nn.Module,
    checkpoint_path: str,
    round_num: int = None,
    metadata: Dict = None
) -> None:
    """
    Save model checkpoint to disk.

    Args:
        model: PyTorch model
        checkpoint_path: Path to save checkpoint
        round_num: Optional round number
        metadata: Optional metadata dict
    """
    os.makedirs(os.path.dirname(checkpoint_path) or ".", exist_ok=True)

    checkpoint = {
        "state_dict": model.state_dict(),
        "round": round_num,
        "metadata": metadata or {}
    }

    torch.save(checkpoint, checkpoint_path)
    logger.info(f"Saved checkpoint to {checkpoint_path}")


def load_checkpoint(
    model: nn.Module,
    checkpoint_path: str,
    device: str = "cuda"
) -> nn.Module:
    """
    Load model checkpoint from disk.

    Args:
        model: PyTorch model to load weights into
        checkpoint_path: Path to checkpoint
        device: Device to load to (cuda/cpu)

    Returns:
        Model with loaded weights
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device)

    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict, strict=True)
    logger.info(f"Loaded checkpoint from {checkpoint_path}")

    return model


def save_floating_state_dict(floating_state: Dict, path: str) -> None:
    """
    Save floating state dict for federation.

    Args:
        floating_state: Dictionary of float parameters
        path: Path to save
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    # Convert tensors to numpy for JSON compatibility (if needed for metadata)
    # But we'll save actual tensors with torch.save
    torch.save(floating_state, path)
    logger.info(f"Saved floating state dict to {path}")


def load_floating_state_dict(path: str, device: str = "cuda") -> Dict:
    """
    Load floating state dict from disk.

    Args:
        path: Path to floating state dict
        device: Device to load to

    Returns:
        Dictionary of float parameters
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Floating state dict not found: {path}")

    floating_state = torch.load(path, map_location=device)
    logger.info(f"Loaded floating state dict from {path}")

    return floating_state


def state_dict_to_ndarrays(state_dict: Dict) -> Tuple[np.ndarray, ...]:
    """
    Convert state dict to numpy arrays for Flower.

    Args:
        state_dict: PyTorch state dict

    Returns:
        Tuple of numpy arrays
    """
    ndarrays = []

    for key in sorted(state_dict.keys()):
        tensor = state_dict[key]

        if isinstance(tensor, torch.Tensor):
            ndarrays.append(tensor.cpu().detach().numpy())
        else:
            logger.warning(f"Skipping non-tensor in state dict: {key}")

    logger.info(f"Converted {len(ndarrays)} parameters to numpy arrays")
    return tuple(ndarrays)


def ndarrays_to_state_dict(
    ndarrays: Tuple[np.ndarray, ...],
    state_dict_template: Dict,
    device: str = "cuda"
) -> Dict:
    """
    Convert numpy arrays back to state dict format.

    Args:
        ndarrays: Tuple of numpy arrays from Flower
        state_dict_template: Template state dict to get keys/shapes
        device: Device to convert to

    Returns:
        PyTorch state dict
    """
    state_dict = {}

    keys = sorted(state_dict_template.keys())
    for key, ndarray in zip(keys, ndarrays):
        tensor = torch.from_numpy(ndarray).to(device)
        state_dict[key] = tensor

    logger.info(f"Converted {len(ndarrays)} numpy arrays back to state dict")
    return state_dict


def compare_checkpoints(
    checkpoint1: str,
    checkpoint2: str
) -> Dict:
    """
    Compare two checkpoints and report differences.

    Args:
        checkpoint1: Path to first checkpoint
        checkpoint2: Path to second checkpoint

    Returns:
        Dictionary with comparison metrics
    """
    state1 = torch.load(checkpoint1, map_location="cpu")
    state2 = torch.load(checkpoint2, map_location="cpu")

    if isinstance(state1, dict) and "state_dict" in state1:
        state1 = state1["state_dict"]
    if isinstance(state2, dict) and "state_dict" in state2:
        state2 = state2["state_dict"]

    metrics = {
        "num_params_1": len(state1),
        "num_params_2": len(state2),
        "max_diff": 0.0,
        "mean_diff": 0.0,
        "differ_keys": []
    }

    diffs = []
    for key in state1.keys():
        if key not in state2:
            metrics["differ_keys"].append(f"{key} (only in 1)")
        else:
            diff = torch.abs(state1[key] - state2[key]).max().item()
            diffs.append(diff)

    for key in state2.keys():
        if key not in state1:
            metrics["differ_keys"].append(f"{key} (only in 2)")

    if diffs:
        metrics["max_diff"] = float(max(diffs))
        metrics["mean_diff"] = float(sum(diffs) / len(diffs))

    logger.info(f"Checkpoint comparison: max_diff={metrics['max_diff']:.6f}, mean_diff={metrics['mean_diff']:.6f}")

    return metrics


def save_metrics(metrics: Dict, path: str) -> None:
    """
    Save metrics to JSON file.

    Args:
        metrics: Dictionary of metrics
        path: Path to save
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    # Convert any non-serializable values
    serializable = {}
    for key, value in metrics.items():
        if isinstance(value, (int, float, str, bool, list, dict)):
            serializable[key] = value
        else:
            serializable[key] = str(value)

    with open(path, 'w') as f:
        json.dump(serializable, f, indent=2)

    logger.info(f"Saved metrics to {path}")


def load_metrics(path: str) -> Dict:
    """
    Load metrics from JSON file.

    Args:
        path: Path to metrics file

    Returns:
        Dictionary of metrics
    """
    if not os.path.exists(path):
        logger.warning(f"Metrics file not found: {path}")
        return {}

    with open(path, 'r') as f:
        metrics = json.load(f)

    logger.info(f"Loaded metrics from {path}")
    return metrics
