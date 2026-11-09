#!/usr/bin/env python
"""
Local testing of single client TT-SFUDA without Flower federation.

Useful for:
- Debugging client-side issues
- Testing configuration
- Understanding TT-SFUDA behavior on single domain
- Verifying GPU lock mechanism

Usage:
    python local_run.py \
        --config configs/clients/jsrt.yaml \
        --round 1 \
        --max-steps 0
"""

import os
import sys
import argparse
import logging
import torch

from fedttsfuda.config import load_client_config, validate_client_config
from fedttsfuda.runner import run_tt_sfuda_federated


logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] [%(levelname)s] %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Run TT-SFUDA locally for a single client (no Flower)"
    )
    parser.add_argument('--config', type=str, required=True,
                       help='Path to client config YAML')
    parser.add_argument('--round', type=int, default=1,
                       help='Round number (for directory naming)')
    parser.add_argument('--max-steps', type=int, default=0,
                       help='Max training steps (0=full epoch)')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use (cuda/cpu)')

    args = parser.parse_args()

    # Validate arguments
    if not os.path.exists(args.config):
        logger.error(f"Config file not found: {args.config}")
        sys.exit(1)

    # Load config
    logger.info(f"Loading config from: {args.config}")
    try:
        config = load_client_config(args.config)
        validate_client_config(config)
    except Exception as e:
        logger.error(f"Config validation failed: {e}")
        sys.exit(1)

    # Set workspace root if not set
    if not config.workspace_root:
        config.workspace_root = os.getcwd()

    logger.info(f"Workspace root: {config.workspace_root}")
    logger.info(f"Target: {config.target}")
    logger.info(f"Client ID: {config.client_id}")
    logger.info(f"Round: {args.round}")
    logger.info(f"Max steps: {args.max_steps}")

    # Check device
    if args.device == 'cuda' and not torch.cuda.is_available():
        logger.warning("CUDA not available, using CPU")
        device = 'cpu'
    else:
        device = args.device

    logger.info(f"Using device: {device}")

    # Load source model
    logger.info(f"Loading source model from: {config.source_checkpoint}")
    try:
        import sys
        sys.path.insert(0, os.path.join(config.workspace_root, config.vendor_dir, "TT_SFUDA_2D"))
        from archs import UNet

        source_model = UNet(num_classes=config.arch_num_classes, input_channels=3)
        source_model.to(device)

        checkpoint = torch.load(config.source_checkpoint, map_location=device)
        source_model.load_state_dict(checkpoint)
        logger.info("✅ Source model loaded")

    except Exception as e:
        logger.error(f"Failed to load source model: {e}", exc_info=True)
        sys.exit(1)

    # Run TT-SFUDA locally
    logger.info("=" * 70)
    logger.info("Starting local TT-SFUDA adaptation")
    logger.info("=" * 70)

    try:
        result = run_tt_sfuda_federated(
            global_model=source_model,
            config=config,
            round_num=args.round,
            max_train_steps=args.max_steps,
            device=device
        )

        logger.info("=" * 70)
        logger.info("✅ TT-SFUDA adaptation completed successfully")
        logger.info("=" * 70)
        logger.info(f"Metrics: {result.metrics}")

        # Print summary
        print("\n" + "=" * 70)
        print("📊 RESULTS")
        print("=" * 70)
        print(f"Target:        {config.target}")
        print(f"Client ID:     {config.client_id}")
        print(f"Round:         {args.round}")
        print(f"Adapted Dice:  {result.metrics.get('dice', -1):.4f}")
        print(f"Source Dice:   {result.metrics.get('source_dice', -1):.4f}")
        print(f"Delta:         {result.metrics.get('delta', -1):.4f}")
        print("=" * 70)

        # Output directory
        round_dir = config.get_round_dir(args.round)
        print(f"\n📁 Outputs saved to: {round_dir}")
        print(f"  - adapted_student.pth (model weights)")
        print(f"  - adaptation_metrics.json (metrics)")
        print(f"  - tt_sfuda.log (training log)")

        return 0

    except Exception as e:
        logger.error(f"❌ TT-SFUDA adaptation failed: {e}", exc_info=True)
        return 1


if __name__ == '__main__':
    sys.exit(main())
