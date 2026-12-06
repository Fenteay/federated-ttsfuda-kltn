"""Rank label-free proxies against (a) delta_dice of the client update and (b) leave-one-out influence I_k.
Usage: python scripts/proxy_report.py  -> docs/proxy_search.md"""
import csv, os
import numpy as np
from scipy import stats

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
rows = list(csv.DictReader(open(os.path.join(ROOT, "runtime_kltn_v2", "proxy_features.csv"))))
F = lambda k: np.array([float(r[k]) for r in rows])
n = len(rows)
feat = {
    "rho = top2_ad/top2_in (hiện tại)": F("rho"),
    "top2_ad (tuyệt đối)": F("top2_ad"),
    "top2_ad − top2_in": F("top2_ad") - F("top2_in"),
    "agree (Dice mặt nạ incoming vs adapted)": F("agree"),
    "area_ratio (vùng fg adapted/incoming)": F("area_ratio"),
    "|log area_ratio|": np.abs(np.log(F("area_ratio"))),
    "ent_ratio (entropy adapted/incoming)": F("ent_ratio"),
    "ent_ad (entropy adapted)": F("ent_ad"),
    "conf_ad (|p−0.5| adapted)": F("conf_ad"),
    "conf_ad − conf_in": F("conf_ad") - F("conf_in"),
    "ncomp_ad": F("ncomp_ad"),
    "hole_ad (tỉ lệ lỗ trong mặt nạ)": F("hole_ad"),
    "hole_ad − hole_in": F("hole_ad") - F("hole_in"),
}
delta, Ik = F("delta_dice"), F("I_k")
rnd = F("round")


def sp(x, y):
    r, p = stats.spearmanr(x, y); return r, p


def auc(score, bad):
    """P(score of harmful update > score of beneficial one); 0.5 = chance."""
    pos, neg = score[bad], score[~bad]
    if len(pos) == 0 or len(neg) == 0: return float("nan")
    return float(np.mean([(a > b) + 0.5 * (a == b) for a in pos for b in neg]))


L = ["# Tìm proxy không cần nhãn tốt hơn top2 (H2)", "",
     f"Dữ liệu: {n} cập nhật client (E2/E4/E5 × 5 seed × 5 vòng × 2 client). delta = Dice(adapted) − Dice(incoming) trên test của chính client; "
     "I_k = ảnh hưởng leave-one-out lên Dice TB toàn cục (cả hai chỉ dùng nhãn để PHÂN TÍCH). Proxy tính trên 60 ảnh train không nhãn.", "",
     "Kỳ vọng: proxy 'tốt' của một cập nhật tốt => delta cao; proxy báo hại => tương quan âm với I_k (I_k>0 = client gây hại).", "",
     "## Tương quan Spearman (tất cả vòng | vòng ≥2)", "",
     "| Proxy | ρ_s với delta (mọi vòng) | ρ_s với delta (vòng≥2) | ρ_s với I_k (mọi vòng) | ρ_s với I_k (vòng≥2) |", "|---|---|---|---|---|"]
res = []
for name, x in feat.items():
    a = sp(x, delta); b = sp(x[rnd >= 2], delta[rnd >= 2]); c = sp(x, Ik); d = sp(x[rnd >= 2], Ik[rnd >= 2])
    res.append((name, a, b, c, d))
    L.append(f"| {name} | {a[0]:+.2f} (p={a[1]:.3f}) | {b[0]:+.2f} (p={b[1]:.3f}) | {c[0]:+.2f} (p={c[1]:.3f}) | {d[0]:+.2f} (p={d[1]:.3f}) |")

m2 = rnd >= 2
L += ["", f"## Phát hiện cập nhật có hại (delta<0), vòng ≥2: n={int(m2.sum())}, hại={int((delta[m2]<0).sum())}", "",
      "AUC = xác suất điểm 'nghi ngờ' của cập nhật hại cao hơn cập nhật có lợi (0,5 = ngẫu nhiên; điểm nghi ngờ = −proxy nếu proxy cao là tốt).", "",
      "| Proxy (điểm nghi ngờ) | AUC | AUC theo I_k>0 |", "|---|---|---|"]
bad, badI = delta[m2] < 0, Ik[m2] > 0
for name, x in feat.items():
    xs = x[m2]
    best = max((auc(xs, bad), "+"), (auc(-xs, bad), "−"))
    bi = max(auc(xs, badI), auc(-xs, badI))
    L.append(f"| {name} (dấu {best[1]}) | {best[0]:.2f} | {bi:.2f} |")

L += ["", "## Giá trị trung bình theo vòng (mọi cấu hình, 2 client)", "", "| Vòng | delta TB | rho TB | agree TB | |area_ratio−1| TB |", "|---|---|---|---|---|"]
for r in range(1, 6):
    k = rnd == r
    L.append(f"| {r} | {delta[k].mean()*100:+.2f} | {F('rho')[k].mean():.3f} | {F('agree')[k].mean():.3f} | {np.abs(F('area_ratio')[k]-1).mean():.3f} |")
txt = "\n".join(L) + "\n"
open(os.path.join(ROOT, "docs", "proxy_search.md"), "w", encoding="utf-8").write(txt)
print(txt)
