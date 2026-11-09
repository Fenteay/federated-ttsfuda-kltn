"""
Two-client TT-SFUDA with FedAvg aggregation between rounds (no Flower).

Each round, JSRT and Montgomery adapt the current global model with
run_tt_sfuda_federated, then the floating-point weights are averaged with
equal weights (K = 2) to form the next global model. Rounds whose outputs
already exist are reloaded instead of retrained, so an interrupted run resumes.

Usage:
    python run_fedavg_2client.py --rounds 5 --device cuda
"""

import os
import sys
import json
import argparse
import logging

import torch

from fedttsfuda.config import load_client_config, validate_client_config
from fedttsfuda.runner import run_tt_sfuda_federated, load_checkpoint

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("fedavg_2client")

CLIENT_CONFIGS = [
    "configs/clients/jsrt_pilot_e3.yaml",
    "configs/clients/montgomery_pilot_e3.yaml",
]
OUTPUT_DIR = "runtime_pilot_fedavg"


def fedavg(states):
    avg = {}
    for key, value in states[0].items():
        if value.is_floating_point():
            avg[key] = sum(s[key] for s in states) / len(states)
        else:
            avg[key] = value.clone()
    return avg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    args = parser.parse_args()
    output_dir = args.output_dir

    cwd = os.getcwd()
    sys.path.insert(0, os.path.join(cwd, "vendor", "TT_SFUDA_2D"))
    from archs import UNet

    configs = []
    for path in CLIENT_CONFIGS:
        cfg = load_client_config(path)
        cfg.workspace_root = cwd
        cfg.output_dir = output_dir
        validate_client_config(cfg)
        configs.append(cfg)

    source_ckpt = configs[0].source_checkpoint
    assert all(c.source_checkpoint == source_ckpt for c in configs), "clients must share the source model"

    def new_unet():
        return UNet(num_classes=configs[0].arch_num_classes, input_channels=3).to(args.device)

    global_model = new_unet()
    global_model.load_state_dict(torch.load(source_ckpt, map_location=args.device))
    os.makedirs(output_dir, exist_ok=True)

    summary = []
    for rnd in range(1, args.rounds + 1):
        log.info("=" * 70)
        log.info(f"FedAvg round {rnd}/{args.rounds}")
        log.info("=" * 70)

        states, metrics = [], []
        for cfg in configs:
            round_dir = cfg.get_round_dir(rnd)
            ckpt = os.path.join(round_dir, "adapted_student.pth")
            mjson = os.path.join(round_dir, "adaptation_metrics.json")

            if os.path.exists(ckpt) and os.path.exists(mjson):
                log.info(f"Reusing existing outputs for {cfg.target} round {rnd}")
                model = load_checkpoint(new_unet(), ckpt, device=args.device)
                with open(mjson, encoding="utf-8") as f:
                    m = json.load(f)
            else:
                res = run_tt_sfuda_federated(
                    global_model=global_model,
                    config=cfg,
                    round_num=rnd,
                    max_train_steps=0,
                    device=args.device,
                )
                model, m = res.model, res.metrics

            states.append({k: v.detach().cpu() for k, v in model.state_dict().items()})
            metrics.append(m)
            log.info(f"{cfg.target} round {rnd}: dice={m['dice']:.4f} source={m['source_dice']:.4f}")

        global_model.load_state_dict(fedavg(states))
        torch.save(global_model.state_dict(), os.path.join(output_dir, f"global_round_{rnd:03d}.pth"))

        row = {
            "round": rnd,
            "clients": {m["target"]: {"dice": m["dice"], "source_dice": m["source_dice"], "delta": m["delta"]} for m in metrics},
            "mean_dice": sum(m["dice"] for m in metrics) / len(metrics),
        }
        summary.append(row)
        with open(os.path.join(output_dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        log.info(f"Round {rnd} mean dice: {row['mean_dice']:.4f}")

    log.info("Done. Summary written to " + os.path.join(output_dir, "summary.json"))


if __name__ == "__main__":
    main()
