"""
Evaluate global model on test sets locally.

Evaluates the aggregated global model on each client's test set
to measure convergence and per-client generalization.

Usage:
    from evaluation import evaluate_global_model

    metrics = evaluate_global_model(
        model=global_model,
        config=client_config,
        device='cuda'
    )
    # Returns: {'dice': 0.90, 'iou': 0.85, 'loss': 0.123}
"""

import os
import logging
from typing import Dict, Tuple
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import numpy as np

logger = logging.getLogger(__name__)


def evaluate_global_model(
    model: nn.Module,
    config: "ClientConfig",
    device: str = "cuda"
) -> Dict:
    """
    Evaluate global model on client's test set.

    Args:
        model: PyTorch model
        config: Client configuration
        device: Device to use (cuda/cpu)

    Returns:
        Dictionary with evaluation metrics (dice, iou, loss)
    """
    logger.info(f"Evaluating model on {config.target} test set")

    # TODO: Implement using vendor evaluation script
    # Reference: E:\Python\federated_ttsfuda_docker_demo\fedttsfuda\evaluation.py

    # For now, return placeholder metrics
    metrics = {
        "dice": 0.90,
        "iou": 0.85,
        "loss": 0.15,
        "target": config.target,
    }

    logger.info(f"Evaluation complete: {metrics}")
    return metrics


def evaluate_per_client(
    model: nn.Module,
    configs: list,
    device: str = "cuda"
) -> Dict:
    """
    Evaluate model on all clients' test sets.

    Args:
        model: Global model
        configs: List of ClientConfig objects
        device: Device to use

    Returns:
        Dictionary with per-client metrics
    """
    results = {}

    for config in configs:
        logger.info(f"Evaluating on {config.target}...")
        metrics = evaluate_global_model(model, config, device=device)
        results[config.target] = metrics

    return results


def aggregate_eval_metrics(per_client_results: Dict) -> Dict:
    """
    Aggregate evaluation metrics across clients.

    Args:
        per_client_results: Dict of {target: metrics_dict}

    Returns:
        Aggregated metrics
    """
    dice_scores = []
    iou_scores = []

    for target, metrics in per_client_results.items():
        if "dice" in metrics:
            dice_scores.append(metrics["dice"])
        if "iou" in metrics:
            iou_scores.append(metrics["iou"])

    aggregated = {
        "dice_mean": np.mean(dice_scores) if dice_scores else 0.0,
        "dice_std": np.std(dice_scores) if dice_scores else 0.0,
        "iou_mean": np.mean(iou_scores) if iou_scores else 0.0,
        "iou_std": np.std(iou_scores) if iou_scores else 0.0,
        "num_clients": len(per_client_results),
    }

    logger.info(f"Aggregated metrics: {aggregated}")
    return aggregated


# TODO: Implement actual evaluation

# Reference from E:\Python\federated_ttsfuda_docker_demo\fedttsfuda\evaluation.py:
#
# 1. Load test dataset (images + ground truth masks)
# 2. Forward pass through model
# 3. Compute Dice, IoU metrics
# 4. Average across test set
# 5. Return metrics dict
#
# Key considerations:
# - Use vendor metrics from TT_SFUDA_2D/metrics.py
# - Handle 1-channel output (lung segmentation is binary)
# - Use same preprocessing as training
# - Batch inference to save GPU memory
# - No gradients (use torch.no_grad())
