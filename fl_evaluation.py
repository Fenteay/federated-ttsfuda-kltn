#!/usr/bin/env python
"""
Federated-learning evaluation for the lung TT-SFUDA experiments.

  python fl_evaluation.py report       # per-round FL metrics across runs (offline, no GPU)
  python fl_evaluation.py cross-eval   # every model evaluated on every client's test set

report     : mean / worst-client Dice, fairness gap, std, harmful-adaptation count,
             global-model drift (source_dice), round wall-clock, communication volume.
cross-eval : cross-domain generalisation matrix (models x test domains). Dice is the mean of
             per-image Dice at 512x512, identical to validate() in vendor/TT_SFUDA_2D.

Outputs go to runtime/fl_evaluation/.
"""

import argparse
import csv
import glob
import json
import os
import statistics
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
RUNTIME = os.path.join(ROOT, "runtime")
OUT_DIR = os.path.join(RUNTIME, "fl_evaluation")
CLIENTS = ["jsrt", "montgomery", "shenzhen"]

# The FedAvg baseline was paused and resumed from the round-3 aggregate, so its
# resumed directories (runtime/<c>/<c>/round_00N) are experiment rounds N + 3.
# Every FedBN variant also starts from that same aggregate.
RESUME_OFFSET = 3
HARMFUL_DELTA = -0.01  # adaptation counts as harmful if it lowers Dice by more than this

RUN_LABELS = {
    "fedavg": "FedAvg baseline",
    "fedbn": "FedBN",
    "fedbn2": "FedBN + Shenzhen lr/epochs reduced",
    "fedbn3": "FedBN + Shenzhen eval-only",
    "fedprox": "FedBN + FedProx (mu=0.1) + Shenzhen eval-only",
    "guard": "FedAvg + label-free guard (top2_ratio, tau=0)",
    "guard_src": "FedAvg + guard, started from the source model",
}
# Runs that start from the source model are numbered from 1; the others continue from round 3.
# guard_src_r2 is the resumed second part of guard_src (rounds 2-3) and is merged into it.
START_OFFSET = {"guard_src": 0, "guard_src_r2": 1}
RUN_ALIAS = {"guard_src_r2": "guard_src"}
FED_BN_RUNS = {"fedbn", "fedbn2", "fedbn3", "fedprox"}


def discover_runs():
    """run -> {experiment_round: {client: round_dir}}"""
    runs = {name: {} for name in RUN_LABELS}
    for c in CLIENTS:
        base = os.path.join(RUNTIME, c)
        for d in sorted(glob.glob(os.path.join(base, f"{c}_rounds1-4_archive", "round_*"))):
            n = int(os.path.basename(d).split("_")[1])
            runs["fedavg"].setdefault(n, {})[c] = d
        for d in sorted(glob.glob(os.path.join(base, c, "round_*"))):
            n = int(os.path.basename(d).split("_")[1]) + RESUME_OFFSET
            runs["fedavg"].setdefault(n, {})[c] = d
        for run in ("fedbn", "fedbn2", "fedbn3", "fedprox", "guard", "guard_src", "guard_src_r2"):
            for d in sorted(glob.glob(os.path.join(base, run, c, "round_*"))):
                n = int(os.path.basename(d).split("_")[1]) + START_OFFSET.get(run, RESUME_OFFSET)
                runs[RUN_ALIAS.get(run, run)].setdefault(n, {})[c] = d
    return runs


def read_metrics(round_dir):
    path = os.path.join(round_dir, "adaptation_metrics.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def payload_mb(fed_bn):
    """MB a client sends (or receives) per round: the float tensors the server aggregates."""
    try:
        sys.path.insert(0, ROOT)
        sys.path.insert(0, os.path.join(ROOT, "vendor", "TT_SFUDA_2D"))
        from archs import UNet
        from fedttsfuda.checkpoints import get_shared_state_dict

        shared = get_shared_state_dict(UNet(num_classes=1, input_channels=3), fed_bn=fed_bn)
        return sum(v.numel() * v.element_size() for v in shared.values()) / 1e6
    except Exception:
        return None


def round_stats(run, rnd, dirs, comm):
    metrics = {c: read_metrics(dirs[c]) for c in CLIENTS if c in dirs}
    if len(metrics) != len(CLIENTS) or any(m is None or m["dice"] < 0 for m in metrics.values()):
        return None  # incomplete round (a client missing or failed)

    # With the guard, the model sent back may be the received one: use the Dice of what was returned.
    dice = [metrics[c].get("returned_dice", metrics[c]["dice"]) for c in CLIENTS]
    source = [metrics[c]["source_dice"] for c in CLIENTS]
    delta = [d - s for d, s in zip(dice, source)]
    guarded = [metrics[c]["guard_accepted"] for c in CLIENTS if "guard_accepted" in metrics[c]]

    starts = [os.path.getmtime(os.path.join(dirs[c], "incoming_global_full.pth"))
              for c in CLIENTS if os.path.exists(os.path.join(dirs[c], "incoming_global_full.pth"))]
    ends = [os.path.getmtime(os.path.join(dirs[c], "adaptation_metrics.json")) for c in CLIENTS]
    span_h = (max(ends) - min(starts)) / 3600 if starts else None

    row = {"run": run, "round": rnd}
    for c, d, s in zip(CLIENTS, dice, source):
        row[f"dice_{c}"] = d
        row[f"source_{c}"] = s
    row.update({
        "mean_dice": statistics.fmean(dice),
        "worst_client_dice": min(dice),
        "gap_max_min": max(dice) - min(dice),
        "std": statistics.pstdev(dice),
        "mean_source_dice": statistics.fmean(source),
        "mean_delta": statistics.fmean(delta),
        "harmful_clients": sum(d < HARMFUL_DELTA for d in delta),
        "guard_accepted": f"{sum(guarded)}/{len(guarded)}" if guarded else "-",
        "round_span_h": span_h,
        "comm_mb_round": comm,
    })
    return row


def fmt(v, nd=4):
    if v is None:
        return "n/a"
    return f"{v:.{nd}f}" if isinstance(v, float) else str(v)


def md_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def cmd_report(args):
    runs = discover_runs()
    comm_cache = {}
    all_rows = []
    for run, rounds in runs.items():
        fed_bn = run in FED_BN_RUNS
        if fed_bn not in comm_cache:
            p = payload_mb(fed_bn)
            comm_cache[fed_bn] = None if p is None else 2 * len(CLIENTS) * p
        for rnd in sorted(rounds):
            row = round_stats(run, rnd, rounds[rnd], comm_cache[fed_bn])
            if row:
                all_rows.append(row)

    if not all_rows:
        print("No complete rounds found under", RUNTIME)
        return 1

    os.makedirs(OUT_DIR, exist_ok=True)
    csv_path = os.path.join(OUT_DIR, "summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    print("## Per-round metrics (Dice on each client's test set)\n")
    headers = ["run", "round", "jsrt", "montgomery", "shenzhen", "mean", "worst", "gap",
               "std", f"harmful(d<{HARMFUL_DELTA})", "guard_ok", "span_h", "comm_MB"]
    rows = [[r["run"], str(r["round"]), fmt(r["dice_jsrt"]), fmt(r["dice_montgomery"]),
             fmt(r["dice_shenzhen"]), fmt(r["mean_dice"]), fmt(r["worst_client_dice"]),
             fmt(r["gap_max_min"]), fmt(r["std"]), str(r["harmful_clients"]), r["guard_accepted"],
             fmt(r["round_span_h"], 2), fmt(r["comm_mb_round"], 1)] for r in all_rows]
    print(md_table(headers, rows))

    print("\n## Global-model drift: source_dice = Dice of the model each client received\n")
    print(md_table(
        ["run", "round", "jsrt", "montgomery", "shenzhen", "mean_source", "mean_delta"],
        [[r["run"], str(r["round"]), fmt(r["source_jsrt"]), fmt(r["source_montgomery"]),
          fmt(r["source_shenzhen"]), fmt(r["mean_source_dice"]), fmt(r["mean_delta"])]
         for r in all_rows]))

    print(f"\n## Comparison over the shared window (rounds {RESUME_OFFSET + 1}-{RESUME_OFFSET + 2})\n")
    summary = []
    for run in RUN_LABELS:
        rr = {r["round"]: r for r in all_rows if r["run"] == run}
        first, last = rr.get(RESUME_OFFSET + 1), rr.get(RESUME_OFFSET + 2)
        if not first or not last:
            continue
        summary.append([
            run, RUN_LABELS[run], fmt(last["mean_dice"]), fmt(last["worst_client_dice"]),
            fmt(last["gap_max_min"]), fmt(last["mean_dice"] - first["mean_dice"]),
            fmt(last["worst_client_dice"] - first["worst_client_dice"]),
            fmt(last["mean_source_dice"] - first["mean_source_dice"])])
    print(md_table(["run", "description", "final_mean", "final_worst", "final_gap",
                    "mean_change", "worst_change", "source_change"], summary))

    print(f"\nCSV: {csv_path}")
    print("Note: test sets are small (Shenzhen 133, JSRT 50, Montgomery 28 images); "
          "differences below ~0.01 are within noise. Each run is a single seed.")
    print("Note: in fedbn3 Shenzhen does no adaptation, so its Dice is the Dice of the model it received.")
    return 0


# --------------------------------------------------------------------------- cross-eval

def default_checkpoints():
    cks = {}
    src = os.path.join(ROOT, "checkpoints", "shenzhen_unet_model.pth")
    r3 = os.path.join(ROOT, "checkpoints", "round3_global_model.pth")
    if os.path.exists(src):
        cks["source_model"] = (src, None)
    if os.path.exists(r3):
        cks["round3_global"] = (r3, None)
    for run, rounds in discover_runs().items():
        if not rounds:
            continue
        last = max(rounds)
        for c, d in rounds[last].items():
            m = read_metrics(d) or {}
            returned = "incoming_global_full.pth" if m.get("guard_accepted") is False else "adapted_student.pth"
            p = os.path.join(d, returned)
            if os.path.exists(p):
                cks[f"{run}/{c}@r{last}"] = (p, c)
    return cks


def evaluate_domain(model, domain, device):
    import cv2  # noqa: F401  (dataset.py needs it)
    import albumentations as A
    import torch
    from dataset import Dataset
    from metrics import iou_score

    img_dir = os.path.join(ROOT, "data", domain, "test", "images")
    mask_dir = os.path.join(ROOT, "data", domain, "test", "masks")
    ids = sorted(os.path.splitext(f)[0] for f in os.listdir(img_dir) if f.endswith(".png"))
    ds = Dataset(ids, img_dir, mask_dir, ".png", ".png", 1,
                 transform=A.Compose([A.Resize(512, 512), A.Normalize()]))

    dices = []
    model.eval()
    with torch.no_grad():
        for i in range(len(ds)):
            x, y, _ = ds[i]
            out = model(torch.from_numpy(x)[None].to(device))
            _, d = iou_score(out, torch.from_numpy(y)[None].to(device))
            dices.append(float(d))
    return statistics.fmean(dices)


def cmd_cross_eval(args):
    import torch

    sys.path.insert(0, ROOT)
    sys.path.insert(0, os.path.join(ROOT, "vendor", "TT_SFUDA_2D"))
    from archs import UNet
    from fedttsfuda.checkpoints import load_checkpoint

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not args.force:
        free, total = torch.cuda.mem_get_info()
        if (total - free) > 1e9:
            print(f"GPU already uses {(total - free) / 1e9:.1f} GB (an experiment may be running).\n"
                  "Re-run with --device cpu, or --force to use the GPU anyway.")
            return 1

    cks = {} if args.no_default else default_checkpoints()
    for spec in args.ckpt or []:
        name, _, path = spec.partition("=")
        cks[name] = (path, None)

    results = []
    for name, (path, own) in cks.items():
        model = load_checkpoint(UNet(num_classes=1, input_channels=3), path, device=device).to(device)
        scores = {d: evaluate_domain(model, d, device) for d in CLIENTS}
        row = {"model": name, **scores, "mean": statistics.fmean(scores.values()),
               "worst": min(scores.values())}
        if own:
            others = [v for d, v in scores.items() if d != own]
            row["in_domain"] = scores[own]
            row["out_of_domain"] = statistics.fmean(others)
            row["generalisation_gap"] = scores[own] - statistics.fmean(others)
        results.append(row)
        print(f"{name}: " + "  ".join(f"{d}={v:.4f}" for d, v in scores.items()), flush=True)

    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, "cross_eval.csv")
    fields = ["model", *CLIENTS, "mean", "worst", "in_domain", "out_of_domain", "generalisation_gap"]
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(results)

    print("\n## Cross-domain Dice (rows = model, columns = test domain)\n")
    print(md_table(["model", *CLIENTS, "mean", "worst", "in_domain", "out_of_domain", "gap"],
                   [[r["model"], *[fmt(r[d]) for d in CLIENTS], fmt(r["mean"]), fmt(r["worst"]),
                     fmt(r.get("in_domain")), fmt(r.get("out_of_domain")),
                     fmt(r.get("generalisation_gap"))] for r in results]))
    print(f"\nCSV: {out}")
    print("generalisation_gap = Dice on the client's own domain minus mean Dice on the other two.")
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("report", help="per-round FL metrics across runs").set_defaults(fn=cmd_report)

    ce = sub.add_parser("cross-eval", help="evaluate models on every client's test set")
    ce.add_argument("--ckpt", action="append", metavar="NAME=PATH", help="extra checkpoint (repeatable)")
    ce.add_argument("--no-default", action="store_true", help="only evaluate --ckpt models")
    ce.add_argument("--device", choices=["cuda", "cpu"])
    ce.add_argument("--force", action="store_true", help="use the GPU even if it looks busy")
    ce.set_defaults(fn=cmd_cross_eval)

    args = p.parse_args()
    sys.exit(args.fn(args))


if __name__ == "__main__":
    main()
