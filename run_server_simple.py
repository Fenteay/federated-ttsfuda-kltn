#!/usr/bin/env python
"""
Simple Flower Server for Federated Lung TT-SFUDA (Flower 1.30.0).

Works around initial parameters issue by providing them upfront.
"""

import os
import sys
import logging
import torch
import numpy as np

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Add current directory to path
sys.path.insert(0, os.path.dirname(__file__))

from flwr.server import start_server, ServerConfig
from flwr.server.strategy import FedAvg, FedProx
from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays

from fedttsfuda.config import load_server_config
from fedttsfuda.server_app import initialize_global_model, weighted_average, on_fit_config_fn, on_evaluate_config_fn
from fedttsfuda.checkpoints import get_shared_state_dict, state_dict_to_ndarrays


def main():
    logger.info("=" * 70)
    logger.info("Starting Federated Lung TT-SFUDA Server (Flower 1.30.0)")
    logger.info("=" * 70)

    # Load configuration
    config_path = "configs/server.yaml"
    server_config = load_server_config(config_path)

    logger.info(f"Server config:")
    logger.info(f"  Rounds: {server_config.num_rounds}")
    logger.info(f"  Clients per round: {server_config.num_clients_per_round}")
    logger.info(f"  Aggregation: {server_config.aggregation_method.upper()}")
    logger.info(f"  Timeout: {server_config.timeout_seconds}s")
    logger.info("")

    # Initialize global model
    logger.info("Initializing global model...")
    global_model = initialize_global_model(server_config, device="cuda")

    # Extract initial parameters
    logger.info("Extracting initial parameters from source model...")
    floating_state = get_shared_state_dict(global_model, fed_bn=server_config.fed_bn)
    logger.info(f"  FedBN: {server_config.fed_bn} ({len(floating_state)} shared arrays)")
    initial_parameters = ndarrays_to_parameters(state_dict_to_ndarrays(floating_state))

    strategy_kwargs = dict(
        fraction_fit=server_config.fraction_fit,
        fraction_evaluate=1.0,
        min_fit_clients=server_config.min_available_clients,
        min_evaluate_clients=server_config.min_available_clients,
        min_available_clients=server_config.min_available_clients,
        initial_parameters=initial_parameters,
        on_fit_config_fn=on_fit_config_fn,
        on_evaluate_config_fn=on_evaluate_config_fn,
        evaluate_metrics_aggregation_fn=weighted_average,
    )
    method = server_config.aggregation_method.lower()
    if method == "fedprox":
        # FedProx aggregates like FedAvg and sends proximal_mu to clients in the fit config.
        logger.info(f"Creating FedProx strategy (proximal_mu={server_config.proximal_mu})...")
        strategy = FedProx(proximal_mu=server_config.proximal_mu, **strategy_kwargs)
    elif method == "fedavg":
        logger.info("Creating FedAvg strategy...")
        strategy = FedAvg(**strategy_kwargs)
    else:
        raise ValueError(f"Unknown aggregation_method: {server_config.aggregation_method}")

    logger.info("")
    logger.info("=" * 70)
    logger.info("🚀 Starting Flower Server on 0.0.0.0:8080")
    logger.info("=" * 70)
    logger.info("Waiting for clients to connect...")
    logger.info("")

    # Create ServerConfig
    fl_config = ServerConfig(
        num_rounds=server_config.num_rounds,
        round_timeout=server_config.timeout_seconds,
    )

    # Start the server
    try:
        start_server(
            server_address="0.0.0.0:8080",
            config=fl_config,
            strategy=strategy,
            grpc_max_message_length=536870912,  # 512MB (UNet float params ~31MB)
        )
    except Exception as e:
        logger.error(f"Server error: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
