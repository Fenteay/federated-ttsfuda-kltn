"""E6 oracle: centralized supervised fine-tuning on the pooled train splits of all three domains.

Uses the vendor Dataset/UNet/loss and the same per-image Dice as tt_sfuda_2d.validate.
Epoch count is fixed in advance; only the final-epoch test Dice is the reported result.
"""
import argparse
import json
import os
import random
import sys
import time
from glob import glob

import albumentations as A
import numpy as np
import torch
import torch.optim as optim

ROOT = os.path.dirname(os.path.abspath(__file__))
VENDOR = os.path.join(ROOT, "vendor", "TT_SFUDA_2D")
sys.path.insert(0, VENDOR)

import archs  # noqa: E402
import losses  # noqa: E402
from dataset import Dataset  # noqa: E402
from metrics import iou_score  # noqa: E402

DOMAINS = ["jsrt", "montgomery", "shenzhen"]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def split_ids(domain, split):
    d = os.path.join(ROOT, "data", domain, split, "images")
    return [os.path.splitext(os.path.basename(p))[0] for p in sorted(glob(os.path.join(d, "*.png")))]


def make_dataset(domain, split, transform):
    return Dataset(
        img_ids=split_ids(domain, split),
        img_dir=os.path.join(ROOT, "data", domain, split, "images"),
        mask_dir=os.path.join(ROOT, "data", domain, split, "masks"),
        img_ext=".png", mask_ext=".png", num_classes=1, transform=transform)


@torch.no_grad()
def evaluate(model, loaders):
    model.eval()
    res = {}
    for dom, loader in loaders.items():
        dices = []
        for x, y, _ in loader:
            out = model(x.to(device))
            dices.append(float(iou_score(out, y.to(device))[1]))
        res[dom] = float(np.mean(dices))
    res["mean"] = float(np.mean([res[d] for d in DOMAINS]))
    res["worst"] = float(min(res[d] for d in DOMAINS))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--init", default=os.path.join(ROOT, "checkpoints", "shenzhen_unet_model.pth"))
    ap.add_argument("--out", default=os.path.join(ROOT, "runtime_pilot", "e6"))
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    os.makedirs(a.out, exist_ok=True)

    train_tf = A.Compose([A.RandomRotate90(), A.HorizontalFlip(p=0.5), A.Resize(512, 512), A.Normalize()])
    val_tf = A.Compose([A.Resize(512, 512), A.Normalize()])

    train_ds = torch.utils.data.ConcatDataset([make_dataset(d, "train", train_tf) for d in DOMAINS])
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=a.batch_size, shuffle=True,
                                               num_workers=0, drop_last=True)
    val_loaders = {d: torch.utils.data.DataLoader(make_dataset(d, "test", val_tf), batch_size=1,
                                                  shuffle=False, num_workers=0) for d in DOMAINS}

    model = archs.UNet(1, 3, False)
    model.load_state_dict(torch.load(a.init, map_location=device))
    model.to(device)
    criterion = losses.BCEDiceLoss().to(device)
    opt = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)

    log = {"seed": a.seed, "epochs": a.epochs, "n_train": len(train_ds), "init": a.init, "curve": []}
    t0 = time.time()
    r = evaluate(model, val_loaders)
    log["curve"].append({"epoch": 0, "t_s": round(time.time() - t0, 1), **r})
    print("epoch 0 (init)", r, flush=True)

    for ep in range(1, a.epochs + 1):
        model.train()
        losses_ep = []
        for x, y, _ in train_loader:
            opt.zero_grad()
            loss = criterion(model(x.to(device)), y.to(device))
            loss.backward()
            opt.step()
            losses_ep.append(loss.item())
        r = evaluate(model, val_loaders)
        log["curve"].append({"epoch": ep, "t_s": round(time.time() - t0, 1),
                             "train_loss": float(np.mean(losses_ep)), **r})
        print(f"epoch {ep} loss {np.mean(losses_ep):.4f}", r, f"{time.time() - t0:.0f}s", flush=True)
        json.dump(log, open(os.path.join(a.out, f"e6_seed{a.seed}.json"), "w"), indent=1)

    log["final"] = log["curve"][-1]
    log["peak_vram_mib"] = int(torch.cuda.max_memory_allocated() / 2**20)
    json.dump(log, open(os.path.join(a.out, f"e6_seed{a.seed}.json"), "w"), indent=1)
    print("FINAL", log["final"], "peak_alloc_MiB", log["peak_vram_mib"], flush=True)


if __name__ == "__main__":
    main()
