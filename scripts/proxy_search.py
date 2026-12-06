"""Offline search for a better label-free proxy than top2 (H2).
For every client update (run, round, client) of E2/E4/E5 compute label-free features of
(incoming global model, adapted client model) on the client's unlabeled guard images, then correlate with
  delta = Dice_adapted - Dice_incoming on the client's own test set   (labels: analysis only)
  I_k   = leave-one-out influence from summary.json                    (labels: analysis only)
Output: runtime_kltn_v2/proxy_features.csv (resumable)  -- analyse with scripts/proxy_report.py
Usage: python scripts/proxy_search.py"""
import csv, json, os, sys
import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "vendor", "TT_SFUDA_2D"))
from fedttsfuda import guard  # noqa: E402
from fedttsfuda.config import load_client_config  # noqa: E402
from fedttsfuda.runner import load_checkpoint  # noqa: E402
from archs import UNet  # noqa: E402

DEV = "cuda"
OUT = os.path.join(ROOT, "runtime_kltn_v2", "proxy_features.csv")
CFG = {"jsrt": "configs/clients/jsrt_pilot_e3.yaml", "montgomery": "configs/clients/montgomery_pilot_e3.yaml"}
cfgs = {t: load_client_config(os.path.join(ROOT, p)) for t, p in CFG.items()}
SRC = cfgs["jsrt"].source_checkpoint
if not os.path.isabs(SRC): SRC = os.path.join(ROOT, SRC)
FIELDS = ["method", "seed", "round", "client", "rho", "weight", "delta_dice", "I_k", "dice_incoming", "dice_adapted",
          "top2_in", "top2_ad", "area_ratio", "ent_in", "ent_ad", "ent_ratio", "agree", "conf_in", "conf_ad",
          "ncomp_in", "ncomp_ad", "hole_in", "hole_ad", "fg_in", "fg_ad"]


def net(sd=None):
    m = UNet(num_classes=cfgs["jsrt"].arch_num_classes, input_channels=3)
    if sd is not None: m.load_state_dict(sd)
    return m


@torch.no_grad()
def probs(model, imgs, bs=4):
    model.to(DEV).eval(); out = []
    for i in range(0, len(imgs), bs):
        out.append(torch.sigmoid(model(imgs[i:i + bs].to(DEV))).cpu())
    model.cpu(); torch.cuda.empty_cache()
    return torch.cat(out)[:, 0].numpy()


def feats(p):
    import cv2
    m = p > 0.5; t2, nc, hole = [], [], []
    for x in m:
        n, _, st, _ = cv2.connectedComponentsWithStats(x.astype(np.uint8), connectivity=8)
        a = sorted((int(v) for v in st[1:, cv2.CC_STAT_AREA]), reverse=True)
        t2.append(sum(a[:2]) / sum(a) if a else 0.0); nc.append(len(a))
        # holes: background components fully enclosed (fill-holes area / fg area)
        inv = (~x).astype(np.uint8)
        n2, lab, st2, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
        border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])))
        enc = sum(int(st2[i, cv2.CC_STAT_AREA]) for i in range(1, n2) if i not in border)
        hole.append(enc / max(1, int(x.sum())))
    eps = 1e-6
    ent = float(np.mean(-(p * np.log(p + eps) + (1 - p) * np.log(1 - p + eps))))
    return dict(top2=float(np.mean(t2)), ncomp=float(np.mean(nc)), hole=float(np.mean(hole)), ent=ent,
                conf=float(np.mean(np.abs(p - 0.5))), fg=float(m.mean()), mask=m)


def main():
    done = set()
    if os.path.exists(OUT):
        for r in csv.DictReader(open(OUT)): done.add((r["method"], r["seed"], r["round"], r["client"]))
    new = not os.path.exists(OUT)
    fh = open(OUT, "a", newline=""); w = csv.DictWriter(fh, FIELDS)
    if new: w.writeheader()
    src = torch.load(SRC, map_location="cpu")
    for seed in range(5):
        imgs = {t: guard.load_unlabeled_subset(c.train_images, 60, seed=seed) for t, c in cfgs.items()}
        for method in ("fedavg", "hard", "soft"):
            d = os.path.join(ROOT, "runtime_kltn_v2", f"{method}_seed{seed}")
            S = json.load(open(os.path.join(d, "summary.json")))["rounds"]
            for rd in S:
                r = rd["round"]
                gin = src if r == 1 else torch.load(os.path.join(d, f"global_round_{r-1:03d}.pth"), map_location="cpu")
                for t in cfgs:
                    if (method, str(seed), str(r), t) in done: continue
                    ad = load_checkpoint(net(), os.path.join(d, t, f"round_{r:03d}", "adapted_student.pth"), device="cpu")
                    fi, fa = feats(probs(net(gin), imgs[t])), feats(probs(ad, imgs[t]))
                    inter = (fi["mask"] & fa["mask"]).sum(); s = fi["mask"].sum() + fa["mask"].sum()
                    c = rd["clients"][t]
                    w.writerow(dict(method=method, seed=seed, round=r, client=t, rho=c["rho"], weight=c["weight"],
                                    delta_dice=c["dice_adapted"] - c["dice_incoming"], I_k=rd["influence_I"][t],
                                    dice_incoming=c["dice_incoming"], dice_adapted=c["dice_adapted"],
                                    top2_in=fi["top2"], top2_ad=fa["top2"], area_ratio=fa["fg"] / max(fi["fg"], 1e-9),
                                    ent_in=fi["ent"], ent_ad=fa["ent"], ent_ratio=fa["ent"] / max(fi["ent"], 1e-9),
                                    agree=float(2 * inter / s) if s else 1.0, conf_in=fi["conf"], conf_ad=fa["conf"],
                                    ncomp_in=fi["ncomp"], ncomp_ad=fa["ncomp"], hole_in=fi["hole"], hole_ad=fa["hole"],
                                    fg_in=fi["fg"], fg_ad=fa["fg"]))
                    fh.flush()
                    print(method, seed, r, t, flush=True)
    fh.close()


if __name__ == "__main__":
    main()
