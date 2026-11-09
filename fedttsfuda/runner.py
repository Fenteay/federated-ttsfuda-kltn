"""
Runner for TT-SFUDA adaptation in federated learning context.

Responsibilities:
1. Copy vendor/TT_SFUDA_2D to isolated round directory
2. Materialize config files with checkpoint paths
3. Acquire GPU lock (serialize access)
4. Run TT-SFUDA as subprocess
5. Parse metrics from stdout
6. Load adapted model
7. Release GPU lock

Example:
    adapted_model, metrics = run_tt_sfuda_federated(
        global_model=model,
        target='jsrt',
        round_num=1,
        config=client_config
    )
"""

import os
import sys
import json
import shutil
import logging
import subprocess
import re
from pathlib import Path
from typing import Tuple, Dict, Optional
import torch
import torch.nn as nn
from filelock import FileLock
import time

from .config import ClientConfig
from .checkpoints import save_checkpoint, load_checkpoint, save_floating_state_dict, save_metrics


logger = logging.getLogger(__name__)


class AdaptationResult:
    """Result of TT-SFUDA adaptation."""

    def __init__(self, model: nn.Module, metrics: Dict, log: str = ""):
        self.model = model
        self.metrics = metrics
        self.log = log

    def __repr__(self):
        return (
            f"AdaptationResult(dice={self.metrics.get('dice', -1):.3f}, "
            f"delta={self.metrics.get('delta', -1):.4f})"
        )


def setup_round_directory(config: ClientConfig, round_num: int) -> str:
    """
    Create isolated directory for this adaptation round.

    Args:
        config: Client configuration
        round_num: Round number (1-indexed)

    Returns:
        Path to round directory
    """
    round_dir = os.path.abspath(config.get_round_dir(round_num))
    os.makedirs(round_dir, exist_ok=True)

    logger.info(f"Setup round directory: {round_dir}")
    return round_dir


def copy_vendor_code(config: ClientConfig, round_dir: str) -> str:
    """
    Copy vendor/TT_SFUDA_2D to isolated round directory.

    Args:
        config: Client configuration
        round_dir: Target round directory

    Returns:
        Path to copied vendor code
    """
    src = os.path.join(config.workspace_root, config.vendor_dir, "TT_SFUDA_2D")
    dst = os.path.join(round_dir, "TT_SFUDA_2D")

    if not os.path.exists(src):
        raise FileNotFoundError(f"Vendor code not found: {src}")

    if os.path.exists(dst):
        shutil.rmtree(dst)

    shutil.copytree(src, dst)
    logger.info(f"Copied vendor code from {src} to {dst}")

    return dst


def link_dataset(config: ClientConfig, vendor_dir: str) -> str:
    """
    Make dataset available at the relative path tt_sfuda_2d.py expects:
    inputs/inputs/{target}/{train,test}/{images,masks}, relative to vendor_dir.

    Args:
        config: Client configuration
        vendor_dir: Copied vendor code directory (round_dir/TT_SFUDA_2D)

    Returns:
        Path to the dataset link/copy
    """
    train_images = config.train_images
    if not os.path.isabs(train_images):
        train_images = os.path.join(config.workspace_root, train_images)

    dataset_root = os.path.dirname(os.path.dirname(os.path.normpath(train_images)))

    if not os.path.exists(dataset_root):
        raise FileNotFoundError(f"Dataset root not found: {dataset_root}")

    inputs_dir = os.path.join(vendor_dir, "inputs", "inputs")
    os.makedirs(inputs_dir, exist_ok=True)

    link_path = os.path.join(inputs_dir, config.target)
    if os.path.islink(link_path) or os.path.exists(link_path):
        if os.path.islink(link_path) or os.path.isfile(link_path):
            os.remove(link_path)
        else:
            shutil.rmtree(link_path)

    try:
        os.symlink(dataset_root, link_path, target_is_directory=True)
        logger.info(f"Linked dataset {dataset_root} -> {link_path}")
    except OSError:
        shutil.copytree(dataset_root, link_path)
        logger.info(f"Copied dataset {dataset_root} -> {link_path} (symlink unavailable)")

    return link_path


def materialize_config(config: ClientConfig, round_dir: str, round_num: int, prox_mu: float = 0.0) -> str:
    """
    Create TT-SFUDA config file with checkpoint paths for this round.

    Args:
        config: Client configuration
        round_dir: Round directory
        round_num: Round number

    Returns:
        Path to materialized config file
    """
    vendor_dir = os.path.join(round_dir, "TT_SFUDA_2D")

    # Create models folder if not exists
    models_dir = os.path.join(vendor_dir, "models", "fl_global")
    os.makedirs(models_dir, exist_ok=True)

    # Paths relative to vendor directory
    incoming_checkpoint = os.path.join(round_dir, "incoming_global_full.pth")
    output_checkpoint = os.path.join(round_dir, "adapted_student.pth")

    # Create config YAML content
    config_content = f"""arch: UNet
num_classes: 1
input_channels: 3
deep_supervision: false
name: fl_global
img_ext: .png
mask_ext: .png
input_h: 512
input_w: 512
num_workers: {config.num_workers}
use_amp: true
lr: {config.lr:.10f}
weight_decay: {config.weight_decay:.10f}
loss: BCEDiceLoss
stage1: {config.stage1}
stage2: {config.stage2}
prox_mu: {prox_mu:.10f}
seed: {int(config.seed)}
"""

    config_file = os.path.join(models_dir, f"config_{config.target}.yml")
    with open(config_file, 'w') as f:
        f.write(config_content)

    logger.info(f"Materialized config: {config_file}")
    logger.info(f"  Incoming checkpoint: {incoming_checkpoint}")
    logger.info(f"  Output checkpoint: {output_checkpoint}")

    return config_file


def save_incoming_model(model: nn.Module, path: str) -> None:
    """
    Save global model for TT-SFUDA to load.

    Args:
        model: PyTorch model
        path: Path to save
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(model.state_dict(), path)
    logger.info(f"Saved incoming model: {path}")


def acquire_gpu_lock(lock_path: str, timeout: int = 64800) -> FileLock:
    """
    Acquire GPU lock for TT-SFUDA subprocess.

    Args:
        lock_path: Path to lock file
        timeout: Max seconds to wait

    Returns:
        Acquired FileLock object
    """
    os.makedirs(os.path.dirname(lock_path) or ".", exist_ok=True)

    lock = FileLock(lock_path, timeout=timeout)

    logger.info(f"Acquiring GPU lock ({timeout}s timeout): {lock_path}")
    start_time = time.time()

    lock.acquire()

    elapsed = time.time() - start_time
    logger.info(f"GPU lock acquired after {elapsed:.1f}s")

    return lock


def run_tt_sfuda_subprocess(
    config: ClientConfig,
    round_dir: str,
    round_num: int,
    max_train_steps: int = 0
) -> Tuple[str, str]:
    """
    Execute TT-SFUDA as subprocess.

    Args:
        config: Client configuration
        round_dir: Round directory
        round_num: Round number
        max_train_steps: Max training steps (0 = full epoch)

    Returns:
        Tuple of (stdout, stderr)
    """
    vendor_dir = os.path.join(round_dir, "TT_SFUDA_2D")
    tt_sfuda_script = os.path.join(vendor_dir, "tt_sfuda_2d.py")

    if not os.path.exists(tt_sfuda_script):
        raise FileNotFoundError(f"TT-SFUDA script not found: {tt_sfuda_script}")

    # Paths for subprocess
    incoming_checkpoint = os.path.join(round_dir, "incoming_global_full.pth")
    output_checkpoint = os.path.join(round_dir, "adapted_student.pth")

    # Build command
    cmd = [
        sys.executable,  # Use current Python interpreter
        tt_sfuda_script,
        "--source", "fl_global",
        "--target", config.target,
        "--input-checkpoint", incoming_checkpoint,
        "--output-checkpoint", output_checkpoint,
    ]

    if max_train_steps > 0:
        cmd.extend(["--max-train-steps", str(max_train_steps)])

    logger.info(f"Running TT-SFUDA subprocess from: {vendor_dir}")
    logger.info(f"Command: {' '.join(cmd)}")

    # Change to vendor directory for execution
    original_cwd = os.getcwd()
    try:
        os.chdir(vendor_dir)

        subprocess_env = os.environ.copy()
        subprocess_env["PYTHONIOENCODING"] = "utf-8"

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=subprocess_env,
            timeout=43200  # 12 hour timeout (Shenzhen's 529 imgs measured >4h in practice; wide margin)
        )

        return result.stdout, result.stderr

    finally:
        os.chdir(original_cwd)


def parse_dice_score(stdout: str) -> float:
    """
    Extract Dice score from TT-SFUDA stdout.

    Args:
        stdout: Subprocess stdout

    Returns:
        Dice score (0-1)
    """
    # Pattern: "Adapted target model dice: 0.904"
    match = re.search(r"Adapted target model dice: ([\d.]+)", stdout)

    if match:
        dice = float(match.group(1))
        logger.info(f"Parsed Dice score: {dice:.4f}")
        return dice
    else:
        logger.warning("Could not find Dice score in TT-SFUDA output")
        logger.debug(f"Stdout:\n{stdout}")
        return -1.0


def parse_source_dice_score(stdout: str) -> float:
    """
    Extract source model Dice score from TT-SFUDA stdout.

    Args:
        stdout: Subprocess stdout

    Returns:
        Source model Dice score (0-1)
    """
    # Pattern: "Source_only dice: 0.850"
    match = re.search(r"Source_only dice: ([\d.]+)", stdout)

    if match:
        dice = float(match.group(1))
        logger.info(f"Parsed source Dice score: {dice:.4f}")
        return dice
    else:
        logger.debug("Could not find source Dice score in TT-SFUDA output")
        return -1.0


def run_tt_sfuda_federated(
    global_model: nn.Module,
    config: ClientConfig,
    round_num: int = 1,
    max_train_steps: int = 0,
    device: str = "cuda",
    prox_mu: float = 0.0
) -> AdaptationResult:
    """
    Run TT-SFUDA locally with global model.

    Main orchestration function. Handles:
    1. Setup round directory
    2. Copy vendor code
    3. Materialize config
    4. Save incoming model
    5. Acquire GPU lock
    6. Run TT-SFUDA subprocess
    7. Parse metrics
    8. Load adapted model
    9. Release GPU lock

    Args:
        global_model: Model from server (nn.Module)
        config: Client configuration
        round_num: Federation round number (1-indexed)
        max_train_steps: Max training steps for TT-SFUDA (0=full epoch)
        device: Device to use (cuda/cpu)

    Returns:
        AdaptationResult with adapted model and metrics

    Raises:
        FileNotFoundError: If required files missing
        subprocess.TimeoutExpired: If subprocess times out
        torch.cuda.OutOfMemoryError: If GPU memory insufficient
    """
    logger.info(f"=" * 70)
    logger.info(f"Starting TT-SFUDA adaptation (Round {round_num})")
    logger.info(f"  Target: {config.target}")
    logger.info(f"  Client ID: {config.client_id}")
    logger.info(f"=" * 70)

    try:
        # Step 1: Setup round directory
        round_dir = setup_round_directory(config, round_num)

        # Step 2: Copy vendor code
        vendor_dir = copy_vendor_code(config, round_dir)

        # Step 2b: Link dataset into the layout tt_sfuda_2d.py expects
        link_dataset(config, vendor_dir)

        # Step 3: Materialize config
        config_file = materialize_config(config, round_dir, round_num, prox_mu=prox_mu)

        # Step 4: Save incoming model
        save_incoming_model(global_model, os.path.join(round_dir, "incoming_global_full.pth"))

        # Step 5: Acquire GPU lock
        lock = acquire_gpu_lock(config.gpu_lock_path, timeout=64800)

        try:
            # Step 6: Run TT-SFUDA subprocess
            stdout, stderr = run_tt_sfuda_subprocess(
                config,
                round_dir,
                round_num,
                max_train_steps
            )

            # Step 7: Parse metrics
            adapted_dice = parse_dice_score(stdout)
            source_dice = parse_source_dice_score(stdout)
            delta = adapted_dice - source_dice if source_dice > 0 else 0.0

            metrics = {
                "dice": float(adapted_dice),
                "source_dice": float(source_dice),
                "delta": float(delta),
                "round": round_num,
                "target": config.target,
                "client_id": config.client_id
            }

            # Log stdout/stderr for debugging
            log_path = os.path.join(round_dir, "tt_sfuda.log")
            with open(log_path, 'w', encoding='utf-8') as f:
                f.write("=== STDOUT ===\n")
                f.write(stdout)
                f.write("\n=== STDERR ===\n")
                f.write(stderr)

            logger.info(f"TT-SFUDA subprocess completed")
            logger.info(f"  Adapted Dice: {adapted_dice:.4f}")
            logger.info(f"  Source Dice: {source_dice:.4f}")
            logger.info(f"  Delta: {delta:.4f}")

            # Step 8: Load adapted model
            output_checkpoint = os.path.join(round_dir, "adapted_student.pth")
            if not os.path.exists(output_checkpoint):
                logger.error(f"Output checkpoint not created: {output_checkpoint}")
                raise FileNotFoundError(f"Output checkpoint not found: {output_checkpoint}")

            # Import UNet from vendor code
            sys.path.insert(0, os.path.join(config.workspace_root, config.vendor_dir, "TT_SFUDA_2D"))
            from archs import UNet

            adapted_model = UNet(num_classes=config.arch_num_classes, input_channels=3)
            adapted_model = load_checkpoint(adapted_model, output_checkpoint, device=device)

            # Save metrics to JSON
            metrics_path = os.path.join(round_dir, "adaptation_metrics.json")
            save_metrics(metrics, metrics_path)

            logger.info(f"=" * 70)
            logger.info(f"✅ TT-SFUDA adaptation completed successfully")
            logger.info(f"=" * 70)

            return AdaptationResult(
                model=adapted_model,
                metrics=metrics,
                log=stdout
            )

        finally:
            # Step 9: Release GPU lock
            lock.release()
            logger.info("GPU lock released")

    except Exception as e:
        logger.error(f"❌ TT-SFUDA adaptation failed: {e}", exc_info=True)
        raise


def evaluate_on_test_set(
    model: nn.Module,
    config: ClientConfig,
    round_num: int,
    device: str = "cuda"
) -> Dict:
    """
    Evaluate model on test set locally.

    Args:
        model: Adapted model
        config: Client configuration
        round_num: Round number
        device: Device to use

    Returns:
        Evaluation metrics dict
    """
    # TODO: Implement using vendor_evaluate.py pattern
    logger.warning("evaluate_on_test_set not yet implemented")
    return {}
