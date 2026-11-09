#!/usr/bin/env python
"""
Flower Server for Federated Lung TT-SFUDA (Flower 1.30.0).

Uses SuperLink for proper client-server communication.

Usage:
    Terminal 1: python run_server_fixed.py
    Terminal 2: python run_client_v1.py --client-id jsrt-001 ...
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

from flwr.server.superlink.fleet.grpc_bidi.grpc_adapter import GrpcAdapter
from flwr.server.superlink.parameter_server import ParameterServer
from flwr.server import ServerApp, ServerConfig, Context
from flwr.server.strategy import FedAvg

if __name__ == "__main__":
    logger.info("=" * 70)
    logger.info("Starting Federated Lung TT-SFUDA Server (Flower 1.30.0)")
    logger.info("=" * 70)

    # Load configuration
    from fedttsfuda.config import load_server_config

    config_path = "configs/server.yaml"
    server_config = load_server_config(config_path)

    logger.info(f"Server config:")
    logger.info(f"  Rounds: {server_config.num_rounds}")
    logger.info(f"  Clients per round: {server_config.num_clients_per_round}")
    logger.info(f"  Aggregation: {server_config.aggregation_method.upper()}")
    logger.info(f"  Timeout: {server_config.timeout_seconds}s")
    logger.info("")

    # Initialize global model
    from fedttsfuda.server_app import initialize_global_model
    from fedttsfuda.server_app import weighted_average, on_fit_config_fn, on_evaluate_config_fn

    logger.info("Initializing global model...")
    global_model = initialize_global_model(server_config, device="cuda")

    # Create FedAvg strategy
    logger.info("Creating FedAvg strategy...")
    strategy = FedAvg(
        fraction_fit=server_config.fraction_fit,
        fraction_evaluate=1.0,
        min_fit_clients=server_config.min_available_clients,
        min_evaluate_clients=server_config.min_available_clients,
        min_available_clients=server_config.min_available_clients,
        on_fit_config_fn=on_fit_config_fn,
        on_evaluate_config_fn=on_evaluate_config_fn,
        evaluate_metrics_aggregation_fn=weighted_average,
    )

    logger.info("")
    logger.info("=" * 70)
    logger.info("🚀 Starting Flower Server on 0.0.0.0:8080")
    logger.info("=" * 70)
    logger.info("Waiting for clients to connect...")
    logger.info("")

    # Create and configure ServerApp for Flower 1.30.0
    app = ServerApp(
        config=ServerConfig(
            num_rounds=server_config.num_rounds,
            round_timeout=server_config.timeout_seconds,
        ),
        strategy=strategy,
    )

    # Start the server using ServerApp context
    from flwr.server import run_superlink

    try:
        logger.info("Using SuperLink architecture for proper client coordination...")

        # Run SuperLink which manages client connections
        run_superlink(
            server_address="0.0.0.0:8080",
            insecure=True,
            num_threads=100,
        )
    except Exception as e:
        logger.error(f"Server error: {e}", exc_info=True)
        sys.exit(1)
