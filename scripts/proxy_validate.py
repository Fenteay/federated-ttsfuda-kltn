"""Honest validation of the proxy search: choose the proxy on training seeds, evaluate on held-out seeds.
(a) fixed split: select on seeds 0-2, test on seeds 3-4;  (b) leave-one-seed-out over 5 seeds.
Target 1: harmful local update (delta_dice < 0).  Target 2: harmful for the global model (I_k > 0).  Rounds >= 2 only.
Usage: python scripts/proxy_validate.py -> docs/proxy_validation.md"""
import csv, os
import numpy as np
from scipy import stats

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
rows = [r for r in csv.DictReader(open(os.path.join(ROOT, "runtime_kltn_v2", "proxy_features.csv"))) if int(r["round"]) >= 2]
col = lambda k: np.array([float(r[k]) for r in rows])
seed = np.array([int(r["seed"]) for r in rows])
F = {"rho": col("rho"), "agree": col("agree"), "area_ratio": col("area_ratio"), "abs_log_area": np.abs(np.log(col("area_ratio"))),
     "ent_ratio": col("ent_ratio"), "conf_gain": col("conf_ad") - col("conf_in"),
     "hole_ad": col("hole_ad"), "hole_gain": col("hole_ad") - col("hole_in"), "ncomp_ad": col("ncomp_ad"), "top2_ad": col("top2_ad")}
Y = {"local_harm (delta<0)": col("delta_dice") < 0, "global_harm (I_k>0)": col("I_k") > 0}
rng = np.random.default_rng(0)


def auc(s, bad):
    p, n = s[bad], s[~bad]
    if len(p) == 0 or len(n) == 0: return float("nan")
    return float(((p[:, None] > n[None]) + 0.5 * (p[:, None] == n[None])).mean())


def best_signed(idx, y):
    """feature + sign maximizing AUC on the training rows."""
    best = (-1, None, 0)
    for k, x in F.items():
        for sg in (1, -1):
            a = auc(sg * x[idx], y[idx])
            if a == a and a > best[0]: best = (a, k, sg)
    return best


def boot(s, y, n=2000):
    v = []
    for _ in range(n):
        i = rng.integers(0, len(s), len(s)); a = auc(s[i], y[i])
        if a == a: v.append(a)
    return np.percentile(v, [2.5, 97.5])


L = ["# Kiểm chứng chọn proxy bằng chia seed (tránh chọn lọc sau khi xem kết quả)", "",
     "Chỉ dùng vòng ≥2. AUC = P(điểm nghi ngờ của cập nhật hại > cập nhật không hại); 0,5 = ngẫu nhiên. ρ được cố định làm đối chứng (dấu −: ρ thấp = đáng nghi).", ""]
for name, y in Y.items():
    L += [f"## Mục tiêu: {name}", ""]
    tr, te = np.isin(seed, [0, 1, 2]), np.isin(seed, [3, 4])
    a, k, sg = best_signed(tr, y)
    L.append(f"**Chia cố định** (chọn trên seed 0–2, n={tr.sum()}; thử trên seed 3–4, n={te.sum()}, hại={int(y[te].sum())}):")
    L.append(f"- Chọn trên train: `{k}` dấu {'+' if sg>0 else '−'}, AUC train = {a:.2f}")
    s = sg * F[k][te]; at = auc(s, y[te]); lo, hi = boot(s, y[te])
    L.append(f"- Held-out AUC của proxy đã chọn = {at:.2f} (CI95 bootstrap {lo:.2f}–{hi:.2f})")
    s = -F["rho"][te]; ar = auc(s, y[te]); lo, hi = boot(s, y[te])
    L.append(f"- Held-out AUC của ρ = {ar:.2f} (CI95 {lo:.2f}–{hi:.2f})")
    L.append("")
    sel, pooled, pooled_rho, ys = [], [], [], []
    for h in range(5):
        trm, tem = seed != h, seed == h
        a, k, sg = best_signed(trm, y); sel.append((k, sg))
        pooled.append(sg * F[k][tem]); pooled_rho.append(-F["rho"][tem]); ys.append(y[tem])
    # AUC per held-out seed averaged (scores are not comparable across folds if features differ)
    per = [auc(p, yy) for p, yy in zip(pooled, ys)]; per_r = [auc(p, yy) for p, yy in zip(pooled_rho, ys)]
    L.append("**Leave-one-seed-out (5 vòng chọn lại)**:")
    L.append(f"- Proxy được chọn mỗi vòng: " + ", ".join(f"{k}{'+' if s>0 else '−'}" for k, s in sel))
    L.append(f"- AUC held-out trung bình theo seed: proxy chọn = {np.nanmean(per):.2f} (từng seed {', '.join(f'{p:.2f}' for p in per)}); ρ = {np.nanmean(per_r):.2f} ({', '.join(f'{p:.2f}' for p in per_r)})")
    L.append("")
L.append("## Tương quan Spearman trên toàn bộ dữ liệu (vòng ≥2), để tham khảo")
L += ["", "| Proxy | ρ_s với delta | ρ_s với I_k |", "|---|---|---|"]
for k, x in F.items():
    L.append(f"| {k} | {stats.spearmanr(x, col('delta_dice'))[0]:+.2f} | {stats.spearmanr(x, col('I_k'))[0]:+.2f} |")
txt = "\n".join(L) + "\n"
open(os.path.join(ROOT, "docs", "proxy_validation.md"), "w", encoding="utf-8").write(txt)
print(txt)
