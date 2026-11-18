"""Aggregate runtime_kltn_v2 (E2=fedavg, E4=hard, E5=soft): mean +- 95% CI over seeds, paired diffs, H1-H3, G, F.
Usage: python scripts/analyze_kltn.py [--root runtime_kltn_v2] [--out docs/results_v2.md]"""
import argparse, glob, json, math, os
import numpy as np
from scipy import stats

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="runtime_kltn_v2")
ap.add_argument("--out", default="docs/results_v2.md")
a = ap.parse_args()
ROOT = os.path.join(os.path.dirname(__file__), "..")
NAMES = {"local": "E1 local", "fedavg": "E2 FedAvg", "hard": "E4 hard", "soft": "E5 soft"}
E0 = dict(jsrt=0.8430, montgomery=0.6212, shenzhen=0.9246)       # source model, fl_evaluation cross-eval
e6 = json.load(open(os.path.join(ROOT, "runtime_pilot/e6/e6_seed0.json")))["curve"][-1]
E0m, E6m = (E0["jsrt"] + E0["montgomery"]) / 2, (e6["jsrt"] + e6["montgomery"]) / 2

runs = {}
for f in sorted(glob.glob(os.path.join(ROOT, a.root, "*", "summary.json"))):
    s = json.load(open(f))
    if len(s["rounds"]) >= 5:
        runs.setdefault(s["meta"]["method"], {})[s["meta"]["seed"]] = s


def ci(x):
    x = np.asarray(x, float); n = len(x)
    if n < 2: return float(x.mean()), float("nan")
    return float(x.mean()), float(stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / math.sqrt(n))


def fmt(x, scale=100):
    m, h = ci(x); return f"{m*scale:.1f} ± {h*scale:.1f}" if h == h else f"{m*scale:.1f}"


def final(m, key):
    return {sd: (r["rounds"][-1][key] if key in r["rounds"][-1] else r["rounds"][-1]["global_dice"][key]) for sd, r in runs[m].items()}


L = ["# Kết quả KLTN v2 (2 client JSRT + Montgomery, 5 vòng, seed tất định)", "",
     f"Điểm (Dice × 100) = mean ± nửa độ rộng CI95 (t, n−1). E0={E0m*100:.1f}, E6={E6m*100:.1f} (1 seed). "
     "Test set 50/28 ảnh; CI chỉ phản ánh phương sai giữa seed.", "",
     "| Cấu hình | n seed | Dice TB V5 | Dice thấp nhất V5 | Chênh JSRT–Mont | Shenzhen V5 | F = E0−Shenzhen | G | κ TB | client bị loại |",
     "|---|---|---|---|---|---|---|---|---|---|"]
for m in ("local", "fedavg", "hard", "soft"):
    if m not in runs: continue
    mt, wt, gp, sh = (list(final(m, k).values()) for k in ("mean_target", "worst_target", "gap_target", "shenzhen"))
    G = (np.mean(mt) - E0m) / (E6m - E0m)
    kap = np.mean([x["kappa"] for r in runs[m].values() for x in r["rounds"]])
    rej = sum(c["weight"] == 0 for r in runs[m].values() for x in r["rounds"] for c in x["clients"].values())
    tot = sum(len(x["clients"]) for r in runs[m].values() for x in r["rounds"])
    L.append(f"| {NAMES[m]} | {len(mt)} | {fmt(mt)} | {fmt(wt)} | {fmt(gp)} | {fmt(sh)} | {fmt([E0['shenzhen']-v for v in sh])} | {G:.2f} | {kap:.2f} | {rej}/{tot} |")

L += ["", "## Chênh lệch ghép cặp theo seed (điểm Dice TB V5)", "", "| So sánh | n | chênh TB ± CI95 | CI loại 0? |", "|---|---|---|---|"]
for x, y in (("fedavg", "local"), ("hard", "local"), ("soft", "local"), ("hard", "fedavg"), ("soft", "fedavg"), ("soft", "hard")):
    if x in runs and y in runs:
        sds = sorted(set(runs[x]) & set(runs[y]))
        d = [final(x, "mean_target")[s] - final(y, "mean_target")[s] for s in sds]
        mm, h = ci(d)
        L.append(f"| {NAMES[x]} − {NAMES[y]} | {len(d)} | {mm*100:+.1f} ± {h*100:.1f} | {'có' if h==h and abs(mm)>h else 'không'} |")

L += ["", "## H1 – E2 giảm Dice theo vòng (điểm, TB trên seed)", ""]
if "fedavg" in runs:
    r1 = [r["rounds"][0]["mean_target"] for r in runs["fedavg"].values()]
    pk = [max(x["mean_target"] for x in r["rounds"]) for r in runs["fedavg"].values()]
    r5 = [r["rounds"][-1]["mean_target"] for r in runs["fedavg"].values()]
    d1 = [p - q for p, q in zip(pk, r5)]
    L += [f"- Đỉnh → V5: {fmt(d1)} (H1 đạt nếu ≥2 và CI loại 0: "
          f"{'ĐẠT' if ci(d1)[0]>=0.02 and ci(d1)[0]>ci(d1)[1] else 'CHƯA ĐẠT'})",
          f"- V1 → V5: {fmt([p-q for p,q in zip(r1,r5)])}"]
    if "local" in runs:
        sds = sorted(set(runs["fedavg"]) & set(runs["local"]))
        d = [final("local", "mean_target")[q] - final("fedavg", "mean_target")[q] for q in sds]
        dw = [final("local", "worst_target")[q] - final("fedavg", "worst_target")[q] for q in sds]
        L += [f"- E1 − E2 (Dice TB V5, ghép cặp theo seed): {fmt(d)} (n={len(d)}; H1 theo nghĩa 'FedAvg kém cục bộ ≥2 điểm, CI loại 0': "
              f"{'ĐẠT' if ci(d)[0]>=0.02 and ci(d)[0]>ci(d)[1] else 'CHƯA ĐẠT'})",
              f"- E1 − E2 (Dice thấp nhất V5): {fmt(dw)}"]
else:
    L.append("- chưa có E2 tất định")

L += ["", "## H2 – ρ_k có dự đoán client gây hại? (I_k>0 = bỏ client k làm Dice tăng)", ""]
for lab, rmin in (("mọi vòng", 1), ("vòng ≥2", 2)):
    rho, I = [], []
    for m in runs:
        for r in runs[m].values():
            for x in r["rounds"]:
                if x["round"] < rmin or "influence_I" not in x: continue
                for t, c in x["clients"].items():
                    rho.append(c["rho"]); I.append(x["influence_I"][t])
    if len(rho) > 3:
        rs, p = stats.spearmanr(rho, I)
        flag = np.array(rho) < 1.0; harm = np.array(I) > 0
        acc = float((flag == harm).mean())
        L.append(f"- {lab}: n={len(rho)}, Spearman(ρ, I)={rs:+.2f} (p={p:.3f}; H2 mong đợi ≤ −0,5), "
                 f"độ chính xác quyết định (ρ<1 ⇔ I>0)={acc:.2f} (mong đợi ≥0,8)")

L += ["", "## H3", ""]
if all(m in runs for m in ("fedavg", "hard", "soft")):
    e = {m: np.mean(list(final(m, "mean_target").values())) for m in runs}
    L.append(f"- E5 − E2 = {(e['soft']-e['fedavg'])*100:+.1f}, E5 − E4 = {(e['soft']-e['hard'])*100:+.1f} điểm (H3 cần ≥ +2 so với cả hai) và "
             f"G(E5) = {(e['soft']-E0m)/(E6m-E0m):.2f} (cần ≥0,7)")

txt = "\n".join(L) + "\n"
open(os.path.join(ROOT, a.out), "w", encoding="utf-8").write(txt)
print(txt)
