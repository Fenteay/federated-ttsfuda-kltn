#!/usr/bin/env python
"""
Label-free proxies for detecting harmful local adaptation, and failure-mode analysis.

  python proxy_analysis.py proxies    # proxies on unlabeled train images vs real test Dice
  python proxy_analysis.py collapse   # what the collapsed Shenzhen model actually predicts

proxies : every saved checkpoint (adapted_student.pth and incoming_global_full.pth of every run/
          round/client) is scored on a fixed subset of its client's UNLABELED train images with
          proxies that need no ground truth, then compared with its real test-set Dice
          (a) by rank correlation, (b) as a detector of "adaptation made the model worse".
collapse: per-image over/under-segmentation statistics and example masks for the Shenzhen model
          that collapsed under FedAvg, against the source and round-3 models.

Outputs go to runtime/fl_evaluation/.
"""

import argparse
import csv
import hashlib
import os
import random
import sys

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "vendor", "TT_SFUDA_2D"))

from fl_evaluation import CLIENTS, OUT_DIR, discover_runs  # noqa: E402

N_UNLABELED = 60          # unlabeled train images per client used for proxies
HARM_DELTA = -0.01        # adaptation counts as harmful if test Dice drops by more than this
MIN_COMPONENT_FRAC = 5e-4  # ignore connected components smaller than this fraction of the image

# proxy name -> sign such that a HIGHER value should mean a BETTER model (used for the harm score)
PROXIES = {
    "entropy": -1,
    "uncertain_frac": -1,
    "consistency": +1,
    "top2_ratio": +1,
    "area_dev": -1,
}


# ----------------------------------------------------------------------------- data / models

def load_images(domain, split, n=None, seed=0, with_masks=False):
    import albumentations as A
    from dataset import Dataset

    img_dir = os.path.join(ROOT, "data", domain, split, "images")
    mask_dir = os.path.join(ROOT, "data", domain, split, "masks")
    ids = sorted(os.path.splitext(f)[0] for f in os.listdir(img_dir) if f.endswith(".png"))
    if n and len(ids) > n:
        ids = sorted(random.Random(seed).sample(ids, n))
    ds = Dataset(ids, img_dir, mask_dir, ".png", ".png", 1,
                 transform=A.Compose([A.Resize(512, 512), A.Normalize()]),
                 missing_mask_strategy="zeros")
    import torch
    xs, ys = [], []
    for i in range(len(ds)):
        x, y, _ = ds[i]
        xs.append(torch.from_numpy(x))
        if with_masks:
            ys.append(torch.from_numpy(y))
    X = torch.stack(xs)
    return (X, torch.stack(ys), ids) if with_masks else (X, ids)


def load_model(path, device):
    from archs import UNet
    from fedttsfuda.checkpoints import load_checkpoint
    return load_checkpoint(UNet(num_classes=1, input_channels=3), path, device=device).to(device).eval()


def content_hash(path):
    """Hash of the float tensors only, so identical weights dedupe regardless of counters."""
    import torch
    sd = torch.load(path, map_location="cpu")
    h = hashlib.sha1()
    for k in sorted(sd):
        if sd[k].dtype.is_floating_point:
            h.update(sd[k].numpy().tobytes())
    return h.hexdigest()


def collect_models():
    """Unique checkpoints: dict hash -> {client, labels:[...], path}. Also run/round pairs."""
    entries, pairs = {}, []
    for run, rounds in discover_runs().items():
        for rnd, dirs in rounds.items():
            for client, d in dirs.items():
                paths = {k: os.path.join(d, f) for k, f in
                         (("adapted", "adapted_student.pth"), ("incoming", "incoming_global_full.pth"))
                         if os.path.exists(os.path.join(d, f))}
                hashes = {}
                for kind, p in paths.items():
                    hashes[kind] = content_hash(p)
                    e = entries.setdefault((client, hashes[kind]), {"client": client, "path": p, "labels": []})
                    e["labels"].append(f"{run}/r{rnd}/{kind}")
                if len(hashes) == 2:
                    pairs.append({"client": client, "run": run, "round": rnd,
                                  "adapted": (client, hashes["adapted"]),
                                  "incoming": (client, hashes["incoming"])})
    return entries, pairs


# ----------------------------------------------------------------------------- scoring

def dice_per_image(pred, gt, eps=1e-5):
    """Same formula as metrics.iou_score, per image. pred/gt: bool tensors [B,1,H,W]."""
    inter = (pred & gt).flatten(1).sum(1).float()
    union = (pred | gt).flatten(1).sum(1).float()
    iou = (inter + eps) / (union + eps)
    return 2 * iou / (iou + 1)


def component_stats(mask_np):
    import cv2
    from fedttsfuda.guard import mask_top2_ratio  # same definition the live guard uses
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask_np.astype(np.uint8), connectivity=8)
    areas = [int(a) for a in stats[1:, cv2.CC_STAT_AREA]]
    big = [a for a in areas if a >= MIN_COMPONENT_FRAC * mask_np.size]
    return len(big), mask_top2_ratio(mask_np)


def predict_masks(model, X, device, bs=4):
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(torch.sigmoid(model(X[i:i + bs].to(device))).cpu())
    return torch.cat(out)


def test_dice(model, X, Y, device):
    P = predict_masks(model, X, device) > 0.5
    return float(dice_per_image(P, Y > 0.5).mean())


def unlabeled_proxies(model, X, device, area_prior, bs=4):
    """Label-free proxies on unlabeled images. Returns (dict of per-model means, bool masks)."""
    import torch
    rows, masks = [], []
    gen = torch.Generator(device=device).manual_seed(0)
    with torch.no_grad():
        for i in range(0, len(X), bs):
            x = X[i:i + bs].to(device)
            p = torch.sigmoid(model(x))
            m = p > 0.5
            ent = -(p * torch.log(p + 1e-8) + (1 - p) * torch.log(1 - p + 1e-8)).flatten(1).mean(1)
            unc = ((p > 0.1) & (p < 0.9)).flatten(1).float().mean(1)
            area = m.flatten(1).float().mean(1)

            sd = x.flatten(1).std(1).view(-1, 1, 1, 1)
            augs = [
                (lambda t: torch.flip(t, dims=[3]), lambda o: torch.flip(o, dims=[3])),
                (lambda t: t * 0.85, lambda o: o),
                (lambda t: t + 0.2 * sd, lambda o: o),
                (lambda t: t + 0.1 * sd * torch.randn(t.shape, device=t.device, generator=gen), lambda o: o),
            ]
            cons = torch.stack([
                dice_per_image(undo(torch.sigmoid(model(aug(x)))) > 0.5, m) for aug, undo in augs
            ]).mean(0)

            for j in range(len(x)):
                ncomp, top2 = component_stats(m[j, 0].cpu().numpy())
                rows.append({"entropy": float(ent[j]), "uncertain_frac": float(unc[j]),
                             "consistency": float(cons[j]), "top2_ratio": top2,
                             "n_components": ncomp, "area": float(area[j]),
                             "area_dev": abs(float(area[j]) - area_prior)})
            masks.append(m.cpu())
    mean = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    return mean, torch.cat(masks)


def gt_area_fraction(domain):
    _, Y, _ = load_images(domain, "test", with_masks=True)
    return float((Y > 0.5).float().mean())


# ----------------------------------------------------------------------------- statistics

def spearman(x, y):
    from scipy.stats import spearmanr
    if len(x) < 4 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(spearmanr(x, y).statistic)


def auc(score, positive):
    """P(score of a random positive > score of a random negative); ties count 1/2."""
    from scipy.stats import mannwhitneyu
    score, positive = np.asarray(score, float), np.asarray(positive, bool)
    if positive.sum() == 0 or (~positive).sum() == 0:
        return float("nan")
    return float(mannwhitneyu(score[positive], score[~positive]).statistic / (positive.sum() * (~positive).sum()))


def md_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows])


def f(v, nd=3):
    return "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{nd}f}"


# ----------------------------------------------------------------------------- commands

def cmd_proxies(args):
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(OUT_DIR, exist_ok=True)

    entries, pairs = collect_models()
    print(f"{len(entries)} unique checkpoints, {len(pairs)} adapted/incoming pairs", flush=True)

    areas = {c: gt_area_fraction(c) for c in CLIENTS}
    prior = {c: float(np.mean([areas[o] for o in CLIENTS if o != c])) for c in CLIENTS}
    print("GT lung-area fraction per domain:", {c: round(v, 3) for c, v in areas.items()})
    print("leave-one-client-out area prior :", {c: round(v, 3) for c, v in prior.items()}, flush=True)

    data = {c: {"unl": load_images(c, "train", n=N_UNLABELED)[0],
                "test": load_images(c, "test", with_masks=True)[:2]} for c in CLIENTS}

    table, masks = {}, {}
    for i, (key, e) in enumerate(sorted(entries.items(), key=lambda kv: (kv[1]["client"], kv[1]["labels"][0]))):
        client = e["client"]
        model = load_model(e["path"], device)
        td = test_dice(model, *data[client]["test"], device)
        prox, m = unlabeled_proxies(model, data[client]["unl"], device, prior[client])
        table[key] = {"client": client, "test_dice": td, "labels": ";".join(e["labels"]), **prox}
        masks[key] = m
        del model
        torch.cuda.empty_cache()
        print(f"[{i + 1}/{len(entries)}] {client:10s} dice={td:.4f} cons={prox['consistency']:.3f} "
              f"ent={prox['entropy']:.4f} top2={prox['top2_ratio']:.3f}  {e['labels'][0]}", flush=True)

    with open(os.path.join(OUT_DIR, "proxy_table.csv"), "w", newline="", encoding="utf-8") as fh:
        cols = ["client", "test_dice", *PROXIES, "n_components", "area", "labels"]
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(table.values())

    # (a) rank correlation between each proxy and real test Dice
    lines = ["## (a) Spearman correlation: label-free proxy vs real test Dice\n"]
    rows = []
    for name, sign in PROXIES.items():
        row = [name, "higher=worse" if sign < 0 else "higher=better"]
        for scope in (*CLIENTS, "pooled"):
            sel = [v for v in table.values() if scope == "pooled" or v["client"] == scope]
            row.append(f"{f(spearman([v[name] for v in sel], [v['test_dice'] for v in sel]))} (n={len(sel)})")
        rows.append(row)
    lines.append(md_table(["proxy", "expected", *CLIENTS, "pooled"], rows))
    lines.append("\nA useful proxy has the expected sign (negative for higher=worse) and |rho| well above 0.\n")

    # (b) can proxies detect that adaptation made the model worse?
    recs = []
    for p in pairs:
        a, i = table[p["adapted"]], table[p["incoming"]]
        if p["adapted"] == p["incoming"]:
            continue
        agree = float(dice_per_image(masks[p["adapted"]], masks[p["incoming"]]).mean())
        rec = {"client": p["client"], "run": p["run"], "round": p["round"],
               "delta_dice": a["test_dice"] - i["test_dice"], "agreement": agree}
        for name, sign in PROXIES.items():
            rec[name] = sign * (a[name] - i[name])  # >0 means the proxy says "adapted is better"
        recs.append(rec)
    harmful = [r["delta_dice"] < HARM_DELTA for r in recs]
    lines.append(f"## (b) Detecting harmful adaptation (n={len(recs)} pairs, "
                 f"{sum(harmful)} harmful: test Dice drop > {abs(HARM_DELTA)})\n")
    rows = []
    for name in PROXIES:
        harm_score = [-r[name] for r in recs]  # higher = proxy thinks adaptation hurt
        rows.append([name, f(auc(harm_score, harmful)),
                     f(spearman([r[name] for r in recs], [r["delta_dice"] for r in recs]))])
    rows.append(["agreement_with_incoming", f(auc([-r["agreement"] for r in recs], harmful)),
                 f(spearman([r["agreement"] for r in recs], [r["delta_dice"] for r in recs]))])
    lines.append(md_table(["proxy change (adapted - incoming)", "AUC for 'harmful'", "Spearman vs delta Dice"], rows))
    lines.append("\nAUC 0.5 = no better than chance; values near 1 mean the proxy flags harmful adaptation. "
                 "agreement_with_incoming = Dice between the adapted and the received model's masks "
                 "on the unlabeled images (low = the model moved a lot).\n")

    with open(os.path.join(OUT_DIR, "proxy_pairs.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(recs[0].keys()))
        w.writeheader()
        w.writerows(recs)

    report = "\n".join(lines)
    with open(os.path.join(OUT_DIR, "proxy_report.md"), "w", encoding="utf-8") as fh:
        fh.write(report)
    print("\n" + report)
    print(f"Files: {OUT_DIR}\\proxy_table.csv, proxy_pairs.csv, proxy_report.md")
    print(f"Caveat: {len(entries)} checkpoints from single-seed runs with overlapping lineage; "
          "treat correlations as exploratory.")
    return 0


def cmd_collapse(args):
    import cv2
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(OUT_DIR, exist_ok=True)

    X, Y, ids = load_images("shenzhen", "test", with_masks=True)
    G = Y > 0.5
    ck = os.path.join(ROOT, "checkpoints")
    models = {
        "source": os.path.join(ck, "shenzhen_unet_model.pth"),
        "round3_global": os.path.join(ck, "round3_global_model.pth"),
        "fedavg_r5_collapsed": os.path.join(ROOT, "runtime", "shenzhen", "shenzhen", "round_002", "adapted_student.pth"),
    }
    preds, rows = {}, []
    for name, path in models.items():
        model = load_model(path, device)
        P = predict_masks(model, X, device) > 0.5
        preds[name] = P
        d = dice_per_image(P, G)
        gt_area = G.flatten(1).float().mean(1)
        area = P.flatten(1).float().mean(1)
        tp = (P & G).flatten(1).sum(1).float()
        fp = (P & ~G).flatten(1).sum(1).float()
        fn = (~P & G).flatten(1).sum(1).float()
        comps = [component_stats(P[j, 0].numpy()) for j in range(len(P))]
        rows.append([name, f(float(d.mean()), 4), f(float(area.mean()), 3), f(float(gt_area.mean()), 3),
                     f(float((area / gt_area.clamp(min=1e-6)).median()), 2),
                     f(float(tp.sum() / (tp.sum() + fp.sum())), 3), f(float(tp.sum() / (tp.sum() + fn.sum())), 3),
                     f(float(np.mean([c[0] for c in comps])), 2), f(float(np.mean([c[1] for c in comps])), 3),
                     f(float((d < 0.5).float().mean()), 3)])
        del model
        torch.cuda.empty_cache()

    headers = ["model", "dice", "pred_area", "gt_area", "median area ratio", "precision", "recall",
               "mean #components", "top2_ratio", "frac images dice<0.5"]
    print("## Shenzhen test: how the collapsed model fails\n")
    print(md_table(headers, rows))
    print("\narea ratio >1 means over-segmentation, <1 under-segmentation; precision low = false positives, "
          "recall low = missed lung.\n")

    d_src = dice_per_image(preds["source"], G)
    d_col = dice_per_image(preds["fedavg_r5_collapsed"], G)
    worst = torch.argsort(d_col - d_src)[:4].tolist()
    tiles = []
    for j in worst:
        img = X[j].numpy().transpose(1, 2, 0)
        img = (img - img.min()) / (np.ptp(img) + 1e-8)
        base = (img * 255).astype(np.uint8)
        panels = [base]
        for m in (G[j, 0], preds["source"][j, 0], preds["fedavg_r5_collapsed"][j, 0]):
            panel = base.copy()
            overlay = np.zeros_like(panel)
            overlay[..., 1] = m.numpy().astype(np.uint8) * 255
            panels.append(cv2.addWeighted(panel, 0.6, overlay, 0.4, 0))
        tile = np.hstack([cv2.resize(p, (256, 256)) for p in panels])
        cv2.putText(tile, f"{ids[j]}  src={float(d_src[j]):.2f}  collapsed={float(d_col[j]):.2f}",
                    (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        tiles.append(tile)
    out = os.path.join(OUT_DIR, "collapse_examples.png")
    cv2.imwrite(out, np.vstack(tiles))
    print(f"Examples (columns: image | ground truth | source model | collapsed model): {out}")
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("proxies").set_defaults(fn=cmd_proxies)
    sub.add_parser("collapse").set_defaults(fn=cmd_collapse)
    args = p.parse_args()
    sys.exit(args.fn(args))


if __name__ == "__main__":
    main()
