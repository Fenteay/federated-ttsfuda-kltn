"""
Configuration loading for federated clients and server.

Client Config (YAML):
  client_id: jsrt-001
  target: jsrt
  train_enabled: true
  aggregation_weight: 0.33
  train_images: data/jsrt/train/images
  train_masks: data/jsrt/train/masks
  test_images: data/jsrt/test/images
  test_masks: data/jsrt/test/masks
  source_checkpoint: checkpoints/shenzhen_unet_model.pth
  num_epochs: 20
  batch_size: 4
  lr: 0.0001

Server Config (YAML):
  num_rounds: 5
  num_clients_per_round: 3
  aggregation_method: fedavg
  aggregation_weights: [0.33, 0.33, 0.34]
  model_checkpoint: checkpoints/shenzhen_unet_model.pth
"""

import os
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional
import yaml


@dataclass
class ClientConfig:
    """Configuration for a federated client."""

    # Identity
    client_id: str
    target: str  # jsrt, montgomery, shenzhen

    # Training
    train_enabled: bool = True
    aggregation_weight: float = 0.33

    # Data paths
    train_images: str = ""
    train_masks: str = ""
    test_images: str = ""
    test_masks: str = ""

    # Model
    source_checkpoint: str = ""
    output_dir: str = "runtime"

    # TT-SFUDA hyperparameters
    num_epochs: int = 20
    batch_size: int = 4
    lr: float = 0.0001
    weight_decay: float = 0.0001
    stage1: int = 15  # Pseudo-labeling epochs
    stage2: int = 15  # Teacher-student epochs
    num_classes: int = 1  # Number of output classes (lung segmentation)
    arch_num_classes: int = 1  # Architecture output size (same as num_classes)

    # GPU
    gpu_lock_path: str = "shared/gpu_lock/ttsfuda.lock"
    evaluation_device: str = "cuda"
    num_workers: int = 0

    # FedBN: keep BatchNorm layers local instead of averaging them on the server
    fed_bn: bool = False
    fedbn_init_checkpoint: str = ""  # BN init for round 1; defaults to source_checkpoint

    # Label-free guard: reject the adapted model if top2_ratio on unlabeled images drops by more than tau
    guard: bool = False
    guard_tau: float = 0.0
    guard_n_images: int = 60

    # Reproducibility: seed passed to the TT-SFUDA subprocess (python/numpy/torch)
    seed: int = 0

    # Advanced
    vendor_dir: str = "vendor"
    workspace_root: str = ""

    @classmethod
    def from_yaml(cls, yaml_path: str) -> "ClientConfig":
        """Load config from YAML file."""
        with open(yaml_path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)

        if data is None:
            raise ValueError(f"Empty YAML file: {yaml_path}")

        return cls(**data)

    def to_dict(self) -> Dict:
        """Convert to dictionary for serialization."""
        return asdict(self)

    def get_round_dir(self, round_num: int) -> str:
        """Get runtime directory for a specific round."""
        return os.path.join(
            self.output_dir,
            self.target,
            f"round_{round_num:03d}"
        )

    def get_latest_dir(self) -> str:
        """Get latest symlink directory."""
        return os.path.join(self.output_dir, self.target, "latest")


@dataclass
class ServerConfig:
    """Configuration for Flower server."""

    # Federation
    num_rounds: int = 5
    num_clients_per_round: int = 3
    min_available_clients: int = 3

    # Aggregation
    aggregation_method: str = "fedavg"  # fedavg, fedprox
    aggregation_weights: List[float] = None

    # Strategy
    fraction_fit: float = 1.0  # Fraction of clients to train each round
    fed_bn: bool = False  # Exclude BatchNorm layers from aggregation (must match clients)
    proximal_mu: float = 0.0  # FedProx proximal weight (used when aggregation_method is fedprox)

    # Model
    model_checkpoint: str = ""
    output_dir: str = "runtime/server"

    # Timeout
    timeout_seconds: int = 7200  # 2 hours per round

    # Evaluation
    eval_device: str = "cpu"
    eval_batch_size: int = 1

    @classmethod
    def from_yaml(cls, yaml_path: str) -> "ServerConfig":
        """Load config from YAML file."""
        with open(yaml_path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)

        if data is None:
            raise ValueError(f"Empty YAML file: {yaml_path}")

        config = cls(**data)

        # Default weights if not provided
        if config.aggregation_weights is None:
            config.aggregation_weights = [1.0 / config.num_clients_per_round] * config.num_clients_per_round

        return config

    def to_dict(self) -> Dict:
        """Convert to dictionary for serialization."""
        return asdict(self)

    def get_round_dir(self, round_num: int) -> str:
        """Get output directory for a specific round."""
        return os.path.join(self.output_dir, f"round_{round_num:03d}")


def load_client_config(yaml_path: str) -> ClientConfig:
    """Load client config from YAML."""
    return ClientConfig.from_yaml(yaml_path)


def load_server_config(yaml_path: str) -> ServerConfig:
    """Load server config from YAML."""
    return ServerConfig.from_yaml(yaml_path)


def validate_client_config(config: ClientConfig) -> None:
    """Validate client config."""
    errors = []

    if not config.client_id:
        errors.append("client_id not specified")

    if not config.target:
        errors.append("target not specified")

    if not config.source_checkpoint:
        errors.append("source_checkpoint not specified")

    if not os.path.exists(config.source_checkpoint):
        errors.append(f"source_checkpoint not found: {config.source_checkpoint}")

    if not config.train_images or not os.path.exists(config.train_images):
        errors.append(f"train_images path invalid: {config.train_images}")

    if not config.test_images or not os.path.exists(config.test_images):
        errors.append(f"test_images path invalid: {config.test_images}")

    if errors:
        raise ValueError("Config validation failed:\n" + "\n".join(f"- {e}" for e in errors))


def validate_server_config(config: ServerConfig) -> None:
    """Validate server config."""
    errors = []

    if config.num_rounds <= 0:
        errors.append("num_rounds must be > 0")

    if config.num_clients_per_round <= 0:
        errors.append("num_clients_per_round must be > 0")

    if not config.model_checkpoint:
        errors.append("model_checkpoint not specified")

    if not os.path.exists(config.model_checkpoint):
        errors.append(f"model_checkpoint not found: {config.model_checkpoint}")

    if len(config.aggregation_weights) != config.num_clients_per_round:
        errors.append(
            f"aggregation_weights length ({len(config.aggregation_weights)}) "
            f"must match num_clients_per_round ({config.num_clients_per_round})"
        )

    if errors:
        raise ValueError("Config validation failed:\n" + "\n".join(f"- {e}" for e in errors))
