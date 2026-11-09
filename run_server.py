#!/usr/bin/env python
"""
Simple script to run Flower server locally for federated learning.

Usage:
    python run_server.py
"""

import os
import sys
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Add current directory to path
sys.path.insert(0, os.path.dirname(__file__))

from fedttsfuda.server_app import app as server_app
from flwr.server import start_server, ServerConfig

if __name__ == "__main__":
    logger.info("=" * 70)
    logger.info("Starting Federated Lung TT-SFUDA Server")
    logger.info("=" * 70)

    # Start the server
    # The app object contains the ServerApp with configured strategy
    from fedttsfuda.config import load_server_config

    config_path = "configs/server.yaml"
    config = load_server_config(config_path)

    logger.info(f"Server config:")
    logger.info(f"  Rounds: {config.num_rounds}")
    logger.info(f"  Clients per round: {config.num_clients_per_round}")
    logger.info(f"  Aggregation: {config.aggregation_method.upper()}")
    logger.info(f"  Timeout: {config.timeout_seconds}s")
    logger.info("")

    # For Flower 1.30.0, we need to use the classic approach
    # Initialize the strategy from server_app
    from flwr.server.strategy import FedAvg
    from fedttsfuda.server_app import initialize_global_model, weighted_average, on_fit_config_fn, on_evaluate_config_fn

    logger.info("Initializing global model...")
    global_model = initialize_global_model(config, device="cuda")

    logger.info("Creating FedAvg strategy...")
    strategy = FedAvg(
        fraction_fit=config.fraction_fit,
        fraction_evaluate=1.0,
        min_fit_clients=config.min_available_clients,
        min_evaluate_clients=config.min_available_clients,
        min_available_clients=config.min_available_clients,
        on_fit_config_fn=on_fit_config_fn,
        on_evaluate_config_fn=on_evaluate_config_fn,
        evaluate_metrics_aggregation_fn=weighted_average,
    )

    logger.info("")
    logger.info("=" * 70)
    logger.info("🚀 Starting Flower Server - Waiting for clients...")
    logger.info("=" * 70)
    logger.info("")

    # Start the server
    server_config = ServerConfig(
        num_rounds=config.num_rounds,
        round_timeout=config.timeout_seconds,
    )

    start_server(
        server_address="0.0.0.0:8080",
        config=server_config,
        strategy=strategy,
        grpc_max_message_length=8388608,  # 8MB
    )
