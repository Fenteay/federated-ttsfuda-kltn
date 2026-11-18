"""Two-client (JSRT + Montgomery) federated TT-SFUDA with E2 / E4 / E5 aggregation, fixed seed.

  --method fedavg  E2: plain n_k-weighted FedAvg
  --method hard    E4: label-free guard (rho_k = top2 ratio) + hard reject, no renormalisation (kappa<1)
  --method soft    E5: label-free guard + continuous weights g_soft, renormalised

Shenzhen is NOT a client; its test split is only used to measure source forgetting F.
Rounds whose client outputs already exist are reloaded, so an interrupted run resumes.

Usage: python run_fl_2client.py --method soft --seed 0 --rounds 5
Output: runtime_kltn/<method>_seed<seed>/{rounds.json, summary.json, global_round_NNN.pth, <client>/round_NNN/...}
"""
import argparse
import json
import logging
import os
import random
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "vendor", "TT_SFUDA_2D"))

from fedttsfuda import aggregation, guard  # noqa: E402
from fedttsfuda.config import load_client_config, validate_client_config  # noqa: E402
from fedttsfuda.runner import load_checkpoint, run_tt_sfuda_federated  # noqa: E402
import fl_evaluation  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("fl2")

CLIENT_CONFIGS = ["configs/clients/jsrt_pilot_e3.yaml", "configs/clients/montgomery_pilot_e3.yaml"]
EVAL_DOMAINS = ["jsrt", "montgomery", "shenzhen"]  # shenzhen = forgetting F only
N_TRAIN = {"jsrt": 197, "montgomery": 110}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def free_gpu(*models):
    """The TT-SFUDA subprocess needs almost all of the 4 GB GPU: park models on CPU and release cached VRAM."""
    for m in models:
        m.cpu()
    torch.cuda.empty_cache()


def top2_on_gpu(model, images, device):
    model.to(device)
    try:
        return guard.top2_ratio(model, images, device)
    finally:
        free_gpu(model)


def eval_state(model, state, device):
    model.load_state_dict(state)
    model.to(device)
    try:
        return {d: fl_evaluation.evaluate_domain(model, d, device) for d in EVAL_DOMAINS}
    finally:
        free_gpu(model)


class Paused(SystemExit):
    pass


def check_pause(out_root, where):
    """Graceful pause: `scripts/pause_kltn.ps1` creates <output_root>/PAUSE; we stop at the next safe point
    (before a client's TT-SFUDA run / before a round). Everything finished so far is already on disk."""
    if os.path.exists(os.path.join(out_root, "PAUSE")):
        log.warning(f"PAUSE file found -> stopping before {where}. Re-run the same command to resume.")
        raise Paused(3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=aggregation.METHODS, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--rho0", type=float, default=0.98)
    ap.add_argument("--rho-min", type=float, default=0.90)
    ap.add_argument("--n-guard-images", type=int, default=60)
    ap.add_argument("--influence", action="store_true",
                    help="compute I_k (leave-one-out; uses test labels, analysis only)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--output-root", default="runtime_kltn")
    a = ap.parse_args()

    out = os.path.join(a.output_root, f"{a.method}_seed{a.seed}")
    os.makedirs(out, exist_ok=True)
    set_seed(a.seed)

    cfgs = []
    for p in CLIENT_CONFIGS:
        c = load_client_config(p)
        c.workspace_root, c.output_dir, c.seed, c.num_workers = ROOT, out, a.seed, 0
        validate_client_config(c)
        cfgs.append(c)
    n = [N_TRAIN[c.target] for c in cfgs]
    guard_imgs = {c.target: guard.load_unlabeled_subset(c.train_images, a.n_guard_images, seed=a.seed) for c in cfgs}

    from archs import UNet

    def new_unet():
        return UNet(num_classes=cfgs[0].arch_num_classes, input_channels=3)

    glob_model = new_unet()
    glob_model.load_state_dict(torch.load(cfgs[0].source_checkpoint, map_location="cpu"))
    rounds_path = os.path.join(out, "rounds.json")
    history = json.load(open(rounds_path)) if os.path.exists(rounds_path) else []
    if history:  # resume from the last aggregated global model
        glob_model.load_state_dict(
            torch.load(os.path.join(out, f"global_round_{len(history):03d}.pth"), map_location="cpu"))

    meta = dict(method=a.method, seed=a.seed, rho0=a.rho0, rho_min=a.rho_min, n=n)
    for rnd in range(len(history) + 1, a.rounds + 1):
        check_pause(a.output_root, f"round {rnd}")
        log.info(f"{a.method} seed={a.seed} round {rnd}/{a.rounds}")
        theta_t = cpu_state(glob_model)
        incoming_top2 = {c.target: top2_on_gpu(glob_model, guard_imgs[c.target], a.device) for c in cfgs}
        states, rho, cm = [], [], {}
        for c in cfgs:
            rd = c.get_round_dir(rnd)
            ck = os.path.join(rd, "adapted_student.pth")
            mj = os.path.join(rd, "adaptation_metrics.json")
            if os.path.exists(ck) and os.path.exists(mj):
                model = load_checkpoint(new_unet(), ck, device="cpu")
                m = json.load(open(mj, encoding="utf-8"))
            else:
                check_pause(a.output_root, f"{c.target} round {rnd}")
                free_gpu(glob_model)
                res = run_tt_sfuda_federated(global_model=glob_model, config=c, round_num=rnd,
                                             max_train_steps=0, device=a.device)
                model, m = res.model, res.metrics
            t2 = top2_on_gpu(model, guard_imgs[c.target], a.device)
            r = aggregation.quality_ratio(t2, incoming_top2[c.target])
            states.append(cpu_state(model))
            rho.append(r)
            cm[c.target] = dict(dice_adapted=m["dice"], dice_incoming=m["source_dice"],
                                top2_incoming=incoming_top2[c.target], top2_adapted=t2, rho=r)
            log.info(f"{c.target}: dice {m['source_dice']:.4f}->{m['dice']:.4f} "
                     f"top2 {incoming_top2[c.target]:.3f}->{t2:.3f} rho={r:.3f}")
        new_state, w, kappa = aggregation.aggregate(a.method, theta_t, states, n, rho, a.rho0, a.rho_min)
        for c, wk in zip(cfgs, w):
            cm[c.target]["weight"] = wk
        dice = eval_state(new_unet(), new_state, a.device)
        row = dict(round=rnd, kappa=kappa, clients=cm, global_dice=dice,
                   mean_target=(dice["jsrt"] + dice["montgomery"]) / 2,
                   worst_target=min(dice["jsrt"], dice["montgomery"]),
                   gap_target=abs(dice["jsrt"] - dice["montgomery"]))
        if a.influence:
            infl = {}
            for k, c in enumerate(cfgs):
                keep = [i for i in range(len(cfgs)) if i != k]
                st, _, _ = aggregation.aggregate(a.method, theta_t, [states[i] for i in keep],
                                                 [n[i] for i in keep], [rho[i] for i in keep], a.rho0, a.rho_min)
                d_wo = eval_state(new_unet(), st, a.device)
                # I_k > 0: removing client k raises Dice, i.e. client k hurts
                infl[c.target] = (d_wo["jsrt"] + d_wo["montgomery"]) / 2 - row["mean_target"]
            row["influence_I"] = infl
        history.append(row)
        glob_model.load_state_dict(new_state)
        torch.save(new_state, os.path.join(out, f"global_round_{rnd:03d}.pth"))
        json.dump(history, open(rounds_path, "w"), indent=1)
        json.dump(dict(meta=meta, rounds=history), open(os.path.join(out, "summary.json"), "w"), indent=1)
        log.info(f"round {rnd}: kappa={kappa:.3f} w={[round(x, 3) for x in w]} "
                 f"global={ {k: round(v, 4) for k, v in dice.items()} } mean_target={row['mean_target']:.4f}")
    log.info("done " + out)


if __name__ == "__main__":
    main()
