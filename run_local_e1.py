"""E1: TT-SFUDA on each client separately (no aggregation), same rounds/budget/seed as run_fl_2client.py.
Each client keeps its OWN model across rounds (round r starts from its round r-1 adapted model).
Output: runtime_kltn_v2/local_seed<seed>/{summary.json, <client>/round_NNN/...}; resumable at client/round level.
Usage: python run_local_e1.py --seed 0 --rounds 5"""
import argparse, json, logging, os, sys
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "vendor", "TT_SFUDA_2D"))
from fedttsfuda.config import load_client_config, validate_client_config  # noqa: E402
from fedttsfuda.runner import load_checkpoint, run_tt_sfuda_federated  # noqa: E402
import fl_evaluation  # noqa: E402
import run_fl_2client as R  # noqa: E402  (reuse helpers; main() is guarded)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("e1")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--output-root", default="runtime_kltn_v2")
    a = ap.parse_args()
    out = os.path.join(a.output_root, f"local_seed{a.seed}")
    os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(a.output_root, "PAUSE")):
        raise SystemExit(3)
    R.set_seed(a.seed)
    cfgs = []
    for p in R.CLIENT_CONFIGS:
        c = load_client_config(p)
        c.workspace_root, c.output_dir, c.seed, c.num_workers = ROOT, out, a.seed, 0
        validate_client_config(c)
        cfgs.append(c)
    from archs import UNet

    def new_unet():
        return UNet(num_classes=cfgs[0].arch_num_classes, input_channels=3)

    src = torch.load(cfgs[0].source_checkpoint, map_location="cpu")
    models = {}
    for c in cfgs:
        m = new_unet(); m.load_state_dict(src); models[c.target] = m
    rows = []
    for rnd in range(1, a.rounds + 1):
        dice = {}
        for c in cfgs:
            if os.path.exists(os.path.join(a.output_root, "PAUSE")):
                log.warning("PAUSE file found -> stopping"); raise SystemExit(3)
            rd = c.get_round_dir(rnd)
            ck = os.path.join(rd, "adapted_student.pth")
            if os.path.exists(ck) and os.path.exists(os.path.join(rd, "adaptation_metrics.json")):
                model = load_checkpoint(new_unet(), ck, device="cpu")
            else:
                R.free_gpu(models[c.target])
                model = run_tt_sfuda_federated(global_model=models[c.target], config=c, round_num=rnd,
                                               max_train_steps=0, device=a.device).model
            models[c.target] = model
            model.to(a.device)
            try:
                d = {t: fl_evaluation.evaluate_domain(model, t, a.device) for t in ("jsrt", "montgomery", "shenzhen")}
            finally:
                R.free_gpu(model)
            dice[c.target] = d
            log.info(f"local {c.target} round {rnd}: {d}")
        own = {t: dice[t][t] for t in dice}
        row = dict(round=rnd, kappa=1.0, per_client=dice,
                   global_dice=dict(jsrt=own["jsrt"], montgomery=own["montgomery"],
                                    shenzhen=sum(dice[t]["shenzhen"] for t in dice) / len(dice)),
                   mean_target=(own["jsrt"] + own["montgomery"]) / 2,
                   worst_target=min(own.values()), gap_target=abs(own["jsrt"] - own["montgomery"]),
                   clients={t: dict(rho=1.0, weight=1.0) for t in dice})
        rows.append(row)
        json.dump(dict(meta=dict(method="local", seed=a.seed), rounds=rows),
                  open(os.path.join(out, "summary.json"), "w"), indent=1)
    log.info("done " + out)


if __name__ == "__main__":
    main()
