# Tìm proxy không cần nhãn tốt hơn top2 (H2)

Dữ liệu: 150 cập nhật client (E2/E4/E5 × 5 seed × 5 vòng × 2 client). delta = Dice(adapted) − Dice(incoming) trên test của chính client; I_k = ảnh hưởng leave-one-out lên Dice TB toàn cục (cả hai chỉ dùng nhãn để PHÂN TÍCH). Proxy tính trên 60 ảnh train không nhãn.

Kỳ vọng: proxy 'tốt' của một cập nhật tốt => delta cao; proxy báo hại => tương quan âm với I_k (I_k>0 = client gây hại).

## Tương quan Spearman (tất cả vòng | vòng ≥2)

| Proxy | ρ_s với delta (mọi vòng) | ρ_s với delta (vòng≥2) | ρ_s với I_k (mọi vòng) | ρ_s với I_k (vòng≥2) |
|---|---|---|---|---|
| rho = top2_ad/top2_in (hiện tại) | +0.80 (p=0.000) | +0.61 (p=0.000) | -0.31 (p=0.000) | -0.33 (p=0.000) |
| top2_ad (tuyệt đối) | -0.08 (p=0.319) | -0.15 (p=0.102) | -0.17 (p=0.039) | +0.15 (p=0.107) |
| top2_ad − top2_in | +0.80 (p=0.000) | +0.61 (p=0.000) | -0.31 (p=0.000) | -0.33 (p=0.000) |
| agree (Dice mặt nạ incoming vs adapted) | -0.36 (p=0.000) | +0.25 (p=0.006) | +0.03 (p=0.737) | -0.14 (p=0.127) |
| area_ratio (vùng fg adapted/incoming) | +0.61 (p=0.000) | +0.25 (p=0.007) | -0.24 (p=0.003) | -0.21 (p=0.022) |
| |log area_ratio| | +0.35 (p=0.000) | -0.26 (p=0.004) | +0.03 (p=0.676) | +0.24 (p=0.008) |
| ent_ratio (entropy adapted/incoming) | -0.68 (p=0.000) | -0.40 (p=0.000) | +0.24 (p=0.003) | +0.14 (p=0.122) |
| ent_ad (entropy adapted) | +0.21 (p=0.010) | -0.25 (p=0.007) | +0.02 (p=0.817) | +0.09 (p=0.303) |
| conf_ad (|p−0.5| adapted) | -0.20 (p=0.013) | +0.27 (p=0.003) | -0.02 (p=0.781) | -0.11 (p=0.213) |
| conf_ad − conf_in | +0.70 (p=0.000) | +0.42 (p=0.000) | -0.20 (p=0.012) | -0.15 (p=0.097) |
| ncomp_ad | +0.03 (p=0.758) | -0.04 (p=0.668) | +0.22 (p=0.008) | -0.09 (p=0.314) |
| hole_ad (tỉ lệ lỗ trong mặt nạ) | -0.34 (p=0.000) | -0.54 (p=0.000) | +0.40 (p=0.000) | +0.35 (p=0.000) |
| hole_ad − hole_in | -0.73 (p=0.000) | -0.47 (p=0.000) | +0.30 (p=0.000) | +0.29 (p=0.001) |

## Phát hiện cập nhật có hại (delta<0), vòng ≥2: n=120, hại=66

AUC = xác suất điểm 'nghi ngờ' của cập nhật hại cao hơn cập nhật có lợi (0,5 = ngẫu nhiên; điểm nghi ngờ = −proxy nếu proxy cao là tốt).

| Proxy (điểm nghi ngờ) | AUC | AUC theo I_k>0 |
|---|---|---|
| rho = top2_ad/top2_in (hiện tại) (dấu −) | 0.76 | 0.57 |
| top2_ad (tuyệt đối) (dấu +) | 0.54 | 0.55 |
| top2_ad − top2_in (dấu −) | 0.76 | 0.57 |
| agree (Dice mặt nạ incoming vs adapted) (dấu −) | 0.60 | 0.57 |
| area_ratio (vùng fg adapted/incoming) (dấu −) | 0.64 | 0.65 |
| |log area_ratio| (dấu +) | 0.61 | 0.63 |
| ent_ratio (entropy adapted/incoming) (dấu +) | 0.70 | 0.60 |
| ent_ad (entropy adapted) (dấu +) | 0.55 | 0.52 |
| conf_ad (|p−0.5| adapted) (dấu −) | 0.57 | 0.53 |
| conf_ad − conf_in (dấu −) | 0.71 | 0.60 |
| ncomp_ad (dấu +) | 0.51 | 0.54 |
| hole_ad (tỉ lệ lỗ trong mặt nạ) (dấu +) | 0.74 | 0.70 |
| hole_ad − hole_in (dấu +) | 0.71 | 0.69 |

## Giá trị trung bình theo vòng (mọi cấu hình, 2 client)

| Vòng | delta TB | rho TB | agree TB | |area_ratio−1| TB |
|---|---|---|---|---|
| 1 | +15.69 | 1.126 | 0.794 | 0.368 |
| 2 | +0.15 | 1.003 | 0.964 | 0.035 |
| 3 | -0.33 | 1.006 | 0.966 | 0.046 |
| 4 | -0.94 | 1.002 | 0.966 | 0.043 |
| 5 | -0.98 | 1.000 | 0.967 | 0.046 |
