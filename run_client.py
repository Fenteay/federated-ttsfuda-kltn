#!/usr/bin/env python
"""
Run a Flower client for federated lung TT-SFUDA.

Usage:
    python run_client.py --client-id jsrt-001 --server-address 127.0.0.1:8080

Note: Set CLIENT_CONFIG_PATH environment variable to specify config file.
"""

import os
import sys
import logging
import argparse

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Add current directory to path
sys.path.insert(0, os.path.dirname(__file__))

from flwr.client import start_client
from fedttsfuda.client_app import app as client_app


def main():
    parser = argparse.ArgumentParser(description="Run Flower client for federated learning")
    parser.add_argument("--client-id", required=True, help="Client ID (e.g., jsrt-001)")
    parser.add_argument("--server-address", default="127.0.0.1:8080", help="Server address")
    parser.add_argument("--config", help="Client config path (overrides CLIENT_CONFIG_PATH env var)")

    args = parser.parse_args()

    # Get config path
    config_path = args.config or os.getenv("CLIENT_CONFIG_PATH", "configs/clients/jsrt.yaml")

    if not os.path.exists(config_path):
        logger.error(f"❌ Config file not found: {config_path}")
        sys.exit(1)

    logger.info("=" * 70)
    logger.info(f"Starting Federated Client: {args.client_id}")
    logger.info("=" * 70)
    logger.info(f"Server: {args.server_address}")
    logger.info(f"Config: {config_path}")
    logger.info("")

    # Start the client
    start_client(
        server_address=args.server_address,
        client=client_app,
        grpc_max_message_length=8388608,  # 8MB
    )


if __name__ == "__main__":
    main()
