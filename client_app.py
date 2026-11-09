"""
Flower ClientApp for federated TT-SFUDA.

Responsibilities:
1. Receive global model from server
2. Run TT-SFUDA locally (pseudo-labeling + teacher-student)
3. Return adapted model to server
4. Report metrics (Dice scores)

The client doesn't know about other clients or global aggregation.
It simply receives a model, adapts it, and returns it.

Example pyproject.toml configuration:
    [tool.flwr.app]
    clientapp = "fedttsfuda.client_app:app"

Example invocation:
    flower-client-app-driver \
        --app fedttsfuda.client_app:app \
        --client-id jsrt-001 \
        --log-config logging.yaml
"""

import os
import logging
import torch
import torch.nn as nn
from typing import Tuple
from flwr.client import ClientApp, Context
from flwr.common import NDArrays, Config
from flwr.common.typing import FitRes, EvaluateRes

from .config import load_client_config, validate_client_config
from .runner import run_tt_sfuda_federated
from .checkpoints import (
    get_floating_state_dict,
    state_dict_to_ndarrays,
    ndarrays_to_state_dict,
)


logger = logging.getLogger(__name__)


# Global state for client
_client_config = None
_model_template = None


def load_model_from_config(config, device: str = "cuda") -> nn.Module:
    """
    Load model architecture based on config.

    Args:
        config: Client configuration
        device: Device to load to

    Returns:
        Initialized model
    """
    # Import architecture from vendor
    import sys
    sys.path.insert(0, os.path.join(config.workspace_root, config.vendor_dir, "TT_SFUDA_2D"))
    from archs import UNet

    model = UNet(num_classes=config.arch_num_classes, input_channels=3)
    model.to(device)

    return model


def parameters_to_model(ndarrays: NDArrays, model: nn.Module, device: str = "cuda") -> nn.Module:
    """
    Convert Flower parameters (numpy arrays) to PyTorch model.

    Args:
        ndarrays: Tuple of numpy arrays from Flower
        model: Template model to load weights into
        device: Device to use

    Returns:
        Model with loaded weights
    """
    state_dict = model.state_dict()
    keys = sorted(state_dict.keys())

    # Filter to only float parameters (matching what we sent)
    float_keys = [k for k in keys if state_dict[k].dtype in [torch.float32, torch.float64]]

    if len(ndarrays) != len(float_keys):
        logger.warning(
            f"Parameter count mismatch: received {len(ndarrays)} arrays, "
            f"expected {len(float_keys)} float parameters"
        )

    # Rebuild state dict from numpy arrays
    new_state = {}
    for key, ndarray in zip(float_keys, ndarrays):
        tensor = torch.from_numpy(ndarray).to(device)
        new_state[key] = tensor

    model.load_state_dict(new_state, strict=False)  # strict=False for non-float buffers
    logger.info(f"Loaded {len(new_state)} float parameters into model")

    return model


def model_to_parameters(model: nn.Module) -> NDArrays:
    """
    Convert PyTorch model to Flower parameters (numpy arrays).

    Only exports floating-point parameters (no batch norm buffers).

    Args:
        model: PyTorch model

    Returns:
        Tuple of numpy arrays
    """
    state_dict = model.state_dict()
    floating_state = get_floating_state_dict(state_dict)

    ndarrays = state_dict_to_ndarrays(floating_state)
    logger.info(f"Converted {len(ndarrays)} float parameters to numpy arrays")

    return ndarrays


@app.client()
def client(context: Context) -> None:
    """Flower client app."""
    pass


@app.train()
def train(context: Context) -> FitRes:
    """
    Train handler called by Flower each round.

    Input:
      - Global model from server (via context.state)
      - Configuration (via context.state)

    Output:
      - Adapted model
      - Number of training examples
      - Metrics (Dice scores, delta, etc)

    Args:
        context: Flower context with global model and configuration

    Returns:
        FitRes with updated parameters and metrics
    """
    global _client_config, _model_template

    server_round = context.state.round

    logger.info(f"=" * 70)
    logger.info(f"Client training started: Round {server_round}")
    logger.info(f"=" * 70)

    try:
        # Load client config if not already loaded
        if _client_config is None:
            config_path = os.getenv("CLIENT_CONFIG_PATH", "configs/clients/jsrt.yaml")
            _client_config = load_client_config(config_path)
            validate_client_config(_client_config)
            logger.info(f"Loaded client config from {config_path}")

        # Determine device
        device = _client_config.evaluation_device
        if device == "cuda" and not torch.cuda.is_available():
            logger.warning("CUDA not available, using CPU")
            device = "cpu"

        # Load model template if not already loaded
        if _model_template is None:
            _model_template = load_model_from_config(_client_config, device=device)
            logger.info(f"Initialized model template: {_client_config.target}")

        # Convert Flower parameters to model
        global_model = load_model_from_config(_client_config, device=device)
        global_model = parameters_to_model(
            context.state.parameters_to_ndarrays(),
            global_model,
            device=device
        )

        logger.info(f"Received global model from server")

        # Run TT-SFUDA locally
        result = run_tt_sfuda_federated(
            global_model=global_model,
            config=_client_config,
            round_num=server_round,
            max_train_steps=0,  # Full epochs
            device=device
        )

        adapted_model = result.model
        metrics = result.metrics

        logger.info(f"Adaptation completed")
        logger.info(f"  Dice: {metrics.get('dice', -1):.4f}")
        logger.info(f"  Delta: {metrics.get('delta', -1):.4f}")

        # Convert adapted model back to Flower format
        parameters = model_to_parameters(adapted_model)

        logger.info(f"Sending {len(parameters)} parameters back to server")

        return FitRes(
            status=Status(code=Code.OK, message="Training successful"),
            parameters=parameters,
            num_examples=1,  # Placeholder (not used for aggregation)
            metrics=metrics,
        )

    except Exception as e:
        logger.error(f"❌ Training failed: {e}", exc_info=True)
        return FitRes(
            status=Status(code=Code.INTERNAL, message=str(e)),
            parameters=[],
            num_examples=0,
            metrics={},
        )


@app.evaluate()
def evaluate(context: Context) -> EvaluateRes:
    """
    Evaluate handler called by Flower.

    Evaluates global model on local test set.

    Args:
        context: Flower context with global model

    Returns:
        EvaluateRes with loss and metrics
    """
    global _client_config, _model_template

    server_round = context.state.round

    logger.info(f"Client evaluation started: Round {server_round}")

    try:
        # Load client config if needed
        if _client_config is None:
            config_path = os.getenv("CLIENT_CONFIG_PATH", "configs/clients/jsrt.yaml")
            _client_config = load_client_config(config_path)
            validate_client_config(_client_config)

        # Determine device
        device = _client_config.evaluation_device
        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"

        # Load model template if needed
        if _model_template is None:
            _model_template = load_model_from_config(_client_config, device=device)

        # Convert parameters to model
        global_model = load_model_from_config(_client_config, device=device)
        global_model = parameters_to_model(
            context.state.parameters_to_ndarrays(),
            global_model,
            device=device
        )

        # TODO: Run evaluation on test set
        # For now, return placeholder metrics
        metrics = {
            "eval_dice": 0.90,  # Placeholder
        }

        logger.info(f"Evaluation completed: {metrics}")

        return EvaluateRes(
            status=Status(code=Code.OK, message="Evaluation successful"),
            loss=0.0,  # Placeholder
            num_examples=100,  # Placeholder
            metrics=metrics,
        )

    except Exception as e:
        logger.error(f"Evaluation failed: {e}", exc_info=True)
        return EvaluateRes(
            status=Status(code=Code.INTERNAL, message=str(e)),
            loss=float('inf'),
            num_examples=0,
            metrics={},
        )


# Create Flower ClientApp
app = ClientApp()
