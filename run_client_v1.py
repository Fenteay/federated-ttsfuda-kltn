#!/usr/bin/env python
"""
Run a Flower client for federated lung TT-SFUDA (Flower 1.30.0 compatible).

Uses the legacy NumPyClient interface for compatibility with start_client().

Usage:
    python run_client_v1.py --client-id jsrt-001 --server-address 127.0.0.1:8080
"""

import os
import sys
import logging
import argparse
from typing import Dict, Tuple

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Add current directory to path
sys.path.insert(0, os.path.dirname(__file__))

import torch
import torch.nn as nn
import numpy as np
from flwr.client import NumPyClient, start_client

from fedttsfuda.config import load_client_config, validate_client_config
from fedttsfuda.runner import run_tt_sfuda_federated
from fedttsfuda.checkpoints import (
    get_shared_state_dict,
    get_local_bn_state,
    load_bn_state_from_checkpoint,
    save_metrics,
    state_dict_to_ndarrays,
)


class LungSegmentationClient(NumPyClient):
    """Flower client for federated lung TT-SFUDA."""

    def __init__(self, config, device="cuda"):
        self.config = config
        self.device = device
        self.model_template = None
        self._guard_images = None
        self.round = 0

        logger.info(f"Initialized client: {config.client_id}")
        logger.info(f"  Target: {config.target}")
        logger.info(f"  Device: {device}")

    def _load_model_template(self) -> nn.Module:
        """Load model architecture."""
        if self.model_template is not None:
            return self.model_template

        import sys

        sys.path.insert(
            0,
            os.path.join(self.config.workspace_root, self.config.vendor_dir, "TT_SFUDA_2D"),
        )
        from archs import UNet

        model = UNet(num_classes=self.config.arch_num_classes, input_channels=3)
        model.to(self.device)
        self.model_template = model

        return model

    def _local_bn_path(self) -> str:
        return os.path.join(self.config.output_dir, self.config.target, "fedbn_local_bn.pth")

    def _restore_local_bn(self, model: nn.Module) -> None:
        """FedBN: put this client's own BatchNorm state back into the model."""
        path = self._local_bn_path()
        if os.path.exists(path):
            model.load_state_dict(torch.load(path, map_location=self.device), strict=False)
            logger.info(f"FedBN: restored local BatchNorm state from {path}")
        else:
            init = self.config.fedbn_init_checkpoint or self.config.source_checkpoint
            n = load_bn_state_from_checkpoint(model, init)
            model.to(self.device)
            logger.info(f"FedBN: first round, initialised {n} BatchNorm entries from {init}")

    def _save_local_bn(self, model: nn.Module) -> None:
        path = self._local_bn_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        torch.save(get_local_bn_state(model), tmp)
        os.replace(tmp, path)
        logger.info(f"FedBN: saved local BatchNorm state to {path}")

    def _run_guard(self, incoming: nn.Module, adapted: nn.Module) -> Dict:
        """Label-free check of the adapted model on this client's unlabeled images (GPU lock held)."""
        from fedttsfuda import guard
        from fedttsfuda.runner import acquire_gpu_lock

        if self._guard_images is None:
            self._guard_images = guard.load_unlabeled_subset(
                self.config.train_images, self.config.guard_n_images
            )
        lock = acquire_gpu_lock(self.config.gpu_lock_path, timeout=64800)
        try:
            decision = guard.decide(incoming, adapted, self._guard_images, self.device,
                                    tau=self.config.guard_tau)
        finally:
            lock.release()
            torch.cuda.empty_cache()
        logger.info(
            f"Guard: top2_ratio {decision['proxy_before']:.4f} -> {decision['proxy_after']:.4f} "
            f"(tau={self.config.guard_tau}) => {'ACCEPT adapted model' if decision['accepted'] else 'REJECT, returning received model'}"
        )
        return decision

    def get_parameters(self, config: Dict) -> Tuple:
        """Send model parameters to server."""
        logger.info("get_parameters: Extracting model parameters")

        model = self._load_model_template()
        floating_state = get_shared_state_dict(model, fed_bn=self.config.fed_bn)
        ndarrays = list(state_dict_to_ndarrays(floating_state))

        logger.info(f"Sending {len(ndarrays)} parameters to server")
        return ndarrays

    def fit(self, parameters: Tuple, config: Dict) -> Tuple:
        """Train locally with TT-SFUDA."""
        self.round += 1
        server_round = config.get("server_round", self.round)

        logger.info("=" * 70)
        logger.info(f"Client training started: Round {server_round}")
        logger.info("=" * 70)

        try:
            # Load or create model
            model = self._load_model_template()

            # Load parameters from server
            fed_bn = self.config.fed_bn
            shared_keys = sorted(get_shared_state_dict(model, fed_bn=fed_bn).keys())
            if len(parameters) != len(shared_keys):
                raise ValueError(
                    f"Server sent {len(parameters)} arrays, client expects {len(shared_keys)} "
                    f"(fed_bn={fed_bn}); server and client fed_bn settings must match"
                )

            new_state = {}
            for key, ndarray in zip(shared_keys, parameters):
                tensor = torch.from_numpy(ndarray).to(self.device)
                new_state[key] = tensor

            model.load_state_dict(new_state, strict=False)
            logger.info(f"Loaded {len(new_state)} parameters from server")

            if fed_bn:
                self._restore_local_bn(model)

            # Run TT-SFUDA locally
            prox_mu = float(config.get("proximal_mu", 0.0))  # sent by Flower's FedProx strategy
            logger.info(f"Running TT-SFUDA on {self.config.target} (proximal_mu={prox_mu})...")
            result = run_tt_sfuda_federated(
                global_model=model,
                config=self.config,
                round_num=server_round,
                max_train_steps=0,
                device=self.device,
                prox_mu=prox_mu,
            )

            adapted_model = result.model
            metrics = result.metrics

            logger.info(f"Adaptation completed")
            logger.info(f"  Dice: {metrics.get('dice', -1):.4f}")
            logger.info(f"  Delta: {metrics.get('delta', -1):.4f}")

            returned_model = adapted_model
            if self.config.guard:
                decision = self._run_guard(model, adapted_model)
                if not decision["accepted"]:
                    returned_model = model  # send back the model we received
                metrics.update(
                    guard_accepted=decision["accepted"],
                    proxy_before=decision["proxy_before"],
                    proxy_after=decision["proxy_after"],
                    # test Dice of the model actually returned to the server
                    returned_dice=metrics["dice"] if decision["accepted"] else metrics["source_dice"],
                )
                save_metrics(
                    metrics,
                    os.path.join(os.path.abspath(self.config.get_round_dir(server_round)),
                                 "adaptation_metrics.json"),
                )

            if fed_bn and returned_model is adapted_model:
                self._save_local_bn(adapted_model)

            floating_state = get_shared_state_dict(returned_model, fed_bn=fed_bn)
            ndarrays = list(state_dict_to_ndarrays(floating_state))

            return ndarrays, len(ndarrays), metrics

        except Exception as e:
            logger.error(f"Training failed: {e}", exc_info=True)
            raise

    def evaluate(self, parameters: Tuple, config: Dict) -> Tuple:
        """Evaluate model on test set."""
        logger.info("Evaluation started")

        # Placeholder evaluation
        loss = 0.0
        metrics = {"eval_dice": 0.90}
        num_examples = 100

        return loss, num_examples, metrics


def main():
    parser = argparse.ArgumentParser(description="Run Flower client for federated learning")
    parser.add_argument("--client-id", required=True, help="Client ID (e.g., jsrt-001)")
    parser.add_argument(
        "--server-address", default="127.0.0.1:8080", help="Server address"
    )
    parser.add_argument("--config", help="Client config path")

    args = parser.parse_args()

    # Get config path
    config_path = args.config or os.getenv("FEDTTSFUDA_CLIENT_CONFIG", "configs/clients/jsrt.yaml")

    if not os.path.exists(config_path):
        logger.error(f"Config file not found: {config_path}")
        sys.exit(1)

    # Load and validate config
    config = load_client_config(config_path)
    if not config.workspace_root:
        config.workspace_root = os.getcwd()  # Only default if not set by YAML

    try:
        validate_client_config(config)
    except ValueError as e:
        logger.error(f"Config validation failed: {e}")
        sys.exit(1)

    logger.info("=" * 70)
    logger.info(f"Starting Federated Client: {args.client_id}")
    logger.info("=" * 70)
    logger.info(f"Server: {args.server_address}")
    logger.info(f"Config: {config_path}")
    logger.info(f"Target: {config.target}")
    logger.info("")

    # Create and start client
    device = "cuda" if torch.cuda.is_available() else "cpu"
    client = LungSegmentationClient(config, device=device)

    start_client(
        server_address=args.server_address,
        client=client,
        grpc_max_message_length=536870912,  # 512MB (UNet float params ~31MB)
    )


if __name__ == "__main__":
    main()
