"""
Flower ServerApp for federated TT-SFUDA.

Responsibilities:
1. Load source model from checkpoint
2. Initialize FedAvg aggregation strategy
3. Manage federation rounds (send model, aggregate results)
4. Save aggregated global model each round
5. Evaluate global model on test sets (optional)

Example pyproject.toml configuration:
    [tool.flwr.app]
    serverapp = "fedttsfuda.server_app:app"

Example invocation:
    flower-server-app-driver \
        --app fedttsfuda.server_app:app \
        --config-path configs/server.yaml
"""

import os
import logging
from typing import Dict, List, Tuple
import torch
import torch.nn as nn
from flwr.server import ServerApp, ServerConfig
from flwr.server.strategy import FedAvg, FedProx
from flwr.common import Metrics, Context

from .config import ServerConfig as ServerConfigClass, load_server_config
from .checkpoints import load_checkpoint, save_checkpoint, merge_floating_state_dict


logger = logging.getLogger(__name__)


# Global model for serialization
_global_model: nn.Module = None
_server_config: ServerConfigClass = None


def load_server_config_from_context(context: Context) -> ServerConfigClass:
    """Load server config from Flower context."""
    # Config path passed via command line or pyproject.toml
    config_path = context.state.config_dict.get("config_path", "configs/server.yaml")

    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Server config not found: {config_path}")

    config = load_server_config(config_path)
    logger.info(f"Loaded server config from {config_path}")

    return config


def initialize_global_model(config: ServerConfigClass, device: str = "cuda") -> nn.Module:
    """
    Load source model from checkpoint.

    Args:
        config: Server configuration
        device: Device to load to (cuda/cpu)

    Returns:
        Initialized global model
    """
    if not os.path.exists(config.model_checkpoint):
        raise FileNotFoundError(f"Model checkpoint not found: {config.model_checkpoint}")

    # Import UNet architecture from vendor
    import sys
    sys.path.insert(0, os.path.join(os.getcwd(), "vendor", "TT_SFUDA_2D"))
    from archs import UNet

    # Initialize model
    model = UNet(num_classes=1, input_channels=3)

    # Load pre-trained weights
    model = load_checkpoint(model, config.model_checkpoint, device=device)

    logger.info(f"Initialized global model from: {config.model_checkpoint}")
    logger.info(f"Model device: {device}")

    return model


def weighted_average(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    """
    Aggregate metrics from clients using weighted average.

    Args:
        metrics: List of (num_examples, metrics_dict) tuples from clients

    Returns:
        Aggregated metrics
    """
    if not metrics:
        return {}

    # Weighted average of Dice scores
    total_examples = sum(num_examples for num_examples, _ in metrics)
    dice_avg = sum(
        m["dice"] * num_examples
        for num_examples, m in metrics
        if "dice" in m
    ) / total_examples if total_examples > 0 else 0.0

    delta_avg = sum(
        m.get("delta", 0.0) * num_examples
        for num_examples, m in metrics
    ) / total_examples if total_examples > 0 else 0.0

    aggregated = {
        "dice": dice_avg,
        "delta": delta_avg,
        "num_clients": len(metrics),
    }

    logger.info(f"Aggregated metrics: dice={dice_avg:.4f}, delta={delta_avg:.4f}")

    return aggregated


def fit_config(server_round: int) -> Dict:
    """
    Create config dict sent to each client at start of training round.

    Args:
        server_round: Current round number (1-indexed)

    Returns:
        Configuration dict for clients
    """
    config = {
        "server_round": server_round,
    }

    logger.info(f"Sending fit config for round {server_round}: {config}")

    return config


def evaluate_config(server_round: int) -> Dict:
    """
    Create config dict sent to each client for evaluation.

    Args:
        server_round: Current round number

    Returns:
        Configuration dict for evaluation
    """
    config = {
        "server_round": server_round,
    }

    logger.info(f"Sending evaluate config for round {server_round}: {config}")

    return config


def on_fit_config_fn(server_round: int) -> Dict:
    """Callback before each round of training."""
    logger.info(f"=" * 70)
    logger.info(f"Starting federated round {server_round}")
    logger.info(f"=" * 70)
    return fit_config(server_round)


def on_evaluate_config_fn(server_round: int) -> Dict:
    """Callback before evaluation."""
    logger.info(f"Starting evaluation round {server_round}")
    return evaluate_config(server_round)


def on_aggregate_fn(
    server_round: int,
    results,
    failures,
) -> bool:
    """
    Callback after aggregation in each round.

    This is called after FedAvg aggregation completes.
    Can be used to save checkpoints, log metrics, etc.

    Args:
        server_round: Current round
        results: Aggregation results
        failures: Any failures that occurred

    Returns:
        Whether to continue federation (True) or stop (False)
    """
    logger.info(f"Aggregation completed for round {server_round}")

    if failures:
        logger.error(f"Aggregation failures: {failures}")

    # Save global model checkpoint
    if _server_config and _global_model:
        round_dir = _server_config.get_round_dir(server_round)
        os.makedirs(round_dir, exist_ok=True)

        checkpoint_path = os.path.join(round_dir, "global_model.pth")
        save_checkpoint(_global_model, checkpoint_path, round_num=server_round)

        logger.info(f"Saved global model checkpoint: {checkpoint_path}")

    return True


# Create Flower ServerApp
app = ServerApp()


@app.main()
def main(context: Context) -> None:
    """
    Main entry point for Flower server.

    Context provides:
    - context.state: Flower state management
    - context.run_ctx: Runtime context (config, etc)
    """
    global _global_model, _server_config

    # Load configuration
    _server_config = load_server_config_from_context(context)

    # Determine device
    device = _server_config.eval_device
    if device == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA not available, falling back to CPU")
        device = "cpu"

    logger.info(f"Using device: {device}")

    # Initialize global model
    _global_model = initialize_global_model(_server_config, device=device)

    # Create aggregation strategy
    logger.info(f"Creating {_server_config.aggregation_method.upper()} strategy")
    logger.info(f"  Rounds: {_server_config.num_rounds}")
    logger.info(f"  Clients per round: {_server_config.num_clients_per_round}")
    logger.info(f"  Aggregation weights: {_server_config.aggregation_weights}")

    if _server_config.aggregation_method.lower() == "fedavg":
        strategy = FedAvg(
            fraction_fit=_server_config.fraction_fit,
            fraction_evaluate=1.0,
            min_fit_clients=_server_config.min_available_clients,
            min_evaluate_clients=_server_config.min_available_clients,
            min_available_clients=_server_config.min_available_clients,
            on_fit_config_fn=on_fit_config_fn,
            on_evaluate_config_fn=on_evaluate_config_fn,
            on_aggregate_fn=on_aggregate_fn,
            evaluate_metrics_aggregation_fn=weighted_average,
        )
    elif _server_config.aggregation_method.lower() == "fedprox":
        strategy = FedProx(
            fraction_fit=_server_config.fraction_fit,
            fraction_evaluate=1.0,
            min_fit_clients=_server_config.min_available_clients,
            min_evaluate_clients=_server_config.min_available_clients,
            min_available_clients=_server_config.min_available_clients,
            on_fit_config_fn=on_fit_config_fn,
            on_evaluate_config_fn=on_evaluate_config_fn,
            on_aggregate_fn=on_aggregate_fn,
            evaluate_metrics_aggregation_fn=weighted_average,
        )
    else:
        raise ValueError(f"Unknown aggregation method: {_server_config.aggregation_method}")

    # Configure server
    config = ServerConfig(
        num_rounds=_server_config.num_rounds,
        round_timeout=_server_config.timeout_seconds,
    )

    # Run server
    logger.info("=" * 70)
    logger.info("Starting Flower federation server")
    logger.info("=" * 70)

    return ServerAppCallable(config=config, strategy=strategy)


# For Flower's internal use
@app.server_app()
def serverapp(context: Context):
    """Flower server app callable."""
    return main(context)
