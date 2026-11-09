#!/usr/bin/env python
"""
Patch official TT-SFUDA to add checkpoint I/O for federated learning.

Changes:
1. Add --input-checkpoint argument to load global model from server
2. Add --output-checkpoint argument to save adapted model for server
3. Preserve all original functionality (Stage I, Stage II, voting, etc.)

Usage:
    python patch_official_ttsfuda.py \
        --file vendor/TT_SFUDA_2D/tt_sfuda_2d.py \
        --backup
"""

import os
import sys
import argparse
import logging


logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)


def patch_tt_sfuda(file_path: str, backup: bool = True) -> bool:
    """
    Patch tt_sfuda_2d.py to add checkpoint arguments.

    Args:
        file_path: Path to tt_sfuda_2d.py
        backup: Create backup before patching

    Returns:
        True if patched successfully, False otherwise
    """
    if not os.path.exists(file_path):
        logger.error(f"File not found: {file_path}")
        return False

    logger.info(f"Patching: {file_path}")

    # Read original file
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # Check if already patched
    if '--input-checkpoint' in content:
        logger.warning("File appears to be already patched (--input-checkpoint found)")
        return False

    # Backup original
    if backup:
        backup_path = file_path + '.bak'
        with open(backup_path, 'w', encoding='utf-8') as f:
            f.write(content)
        logger.info(f"Backup created: {backup_path}")

    # PATCH 1: Add checkpoint arguments to argparse
    # Find: parser.add_argument('--max-train-steps', ...)
    # Add before: checkpoint arguments

    checkpoint_args = """    parser.add_argument('--input-checkpoint', type=str, default=None,
                        help='Load global model from server (federated)')
    parser.add_argument('--output-checkpoint', type=str, default=None,
                        help='Save adapted model for server (federated)')
"""

    # Find insertion point (after max-train-steps argument)
    if '--max-train-steps' in content:
        # Insert after max-train-steps line
        max_steps_idx = content.find("--max-train-steps")
        max_steps_line_end = content.find('\n', max_steps_idx) + 1

        # Check for help string on next line
        next_quote_idx = content.find("'", max_steps_line_end)
        next_newline_after_help = content.find('\n', next_quote_idx) + 1

        # Insert checkpoint args after max-train-steps block
        content = content[:next_newline_after_help] + checkpoint_args + content[next_newline_after_help:]
        logger.info("✅ Added checkpoint arguments to argparse")
    else:
        logger.warning("Could not find --max-train-steps marker")
        return False

    # PATCH 2: Load input checkpoint if provided
    # Find: Load source model
    # Add: Load input checkpoint if provided

    load_checkpoint_code = """
    # [FEDERATED] Load global model from server if provided
    if args.input_checkpoint:
        logger.info(f"Loading global model from federated server: {args.input_checkpoint}")
        if os.path.exists(args.input_checkpoint):
            checkpoint = torch.load(args.input_checkpoint, map_location=device)
            msrc_model.load_state_dict(checkpoint, strict=True)
            logger.info("✅ Global model loaded successfully")
        else:
            logger.error(f"Input checkpoint not found: {args.input_checkpoint}")
            sys.exit(1)
"""

    # Find: "msrc_model = archs.__dict__[config['arch']]("
    # After loading source model, add checkpoint loading
    if "msrc_model.load_state_dict(" in content and "model.pth" in content:
        # Find the load_state_dict line for source model
        load_idx = content.find("msrc_model.load_state_dict(")
        load_line_end = content.find('\n', load_idx) + 1

        # Insert checkpoint loading after source model loading
        content = content[:load_line_end] + load_checkpoint_code + content[load_line_end:]
        logger.info("✅ Added input checkpoint loading code")
    else:
        logger.warning("Could not find source model loading marker")
        # Still continue - the code might be structured differently

    # PATCH 3: Save output checkpoint before final save
    # Find: adapted_target_model_{target}.pth
    # Add: Save to output_checkpoint if provided

    save_checkpoint_code = """
    # [FEDERATED] Save adapted model for server if provided
    if args.output_checkpoint:
        logger.info(f"Saving adapted model for federated server: {args.output_checkpoint}")
        os.makedirs(os.path.dirname(args.output_checkpoint) or ".", exist_ok=True)
        torch.save(tgt_model.state_dict(), args.output_checkpoint)
        logger.info("✅ Adapted model saved successfully")
"""

    # Find the line where adapted model is saved (adapted_target_model_{target}.pth)
    if "torch.save" in content and "adapted" in content:
        # Find last torch.save for adapted model
        last_save_idx = content.rfind("torch.save")
        save_line_end = content.find('\n', last_save_idx) + 1

        # Insert output checkpoint save after adapted model save
        content = content[:save_line_end] + save_checkpoint_code + content[save_line_end:]
        logger.info("✅ Added output checkpoint saving code")
    else:
        logger.warning("Could not find adapted model save marker")

    # Write patched file
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(content)

    logger.info(f"✅ File patched successfully: {file_path}")
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Patch TT-SFUDA for federated learning checkpoint I/O"
    )
    parser.add_argument('--file', type=str, required=True,
                       help='Path to tt_sfuda_2d.py')
    parser.add_argument('--backup', action='store_true', default=True,
                       help='Create backup before patching')
    parser.add_argument('--no-backup', dest='backup', action='store_false',
                       help='Do not create backup')

    args = parser.parse_args()

    success = patch_tt_sfuda(args.file, backup=args.backup)
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
