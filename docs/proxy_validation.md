# Kiểm chứng chọn proxy bằng chia seed (tránh chọn lọc sau khi xem kết quả)

Chỉ dùng vòng ≥2. AUC = P(điểm nghi ngờ của cập nhật hại > cập nhật không hại); 0,5 = ngẫu nhiên. ρ được cố định làm đối chứng (dấu −: ρ thấp = đáng nghi).

## Mục tiêu: local_harm (delta<0)

**Chia cố định** (chọn trên seed 0–2, n=72; thử trên seed 3–4, n=48, hại=24):
- Chọn trên train: `conf_gain` dấu −, AUC train = 0.73
- Held-out AUC của proxy đã chọn = 0.70 (CI95 bootstrap 0.54–0.85)
- Held-out AUC của ρ = 0.85 (CI95 0.73–0.95)

**Leave-one-seed-out (5 vòng chọn lại)**:
- Proxy được chọn mỗi vòng: hole_ad+, rho−, rho−, rho−, rho−
- AUC held-out trung bình theo seed: proxy chọn = 0.75 (từng seed 0.53, 0.68, 0.80, 0.81, 0.92); ρ = 0.78 (0.70, 0.68, 0.80, 0.81, 0.92)

## Mục tiêu: global_harm (I_k>0)

**Chia cố định** (chọn trên seed 0–2, n=72; thử trên seed 3–4, n=48, hại=20):
- Chọn trên train: `hole_ad` dấu +, AUC train = 0.68
- Held-out AUC của proxy đã chọn = 0.73 (CI95 bootstrap 0.57–0.86)
- Held-out AUC của ρ = 0.69 (CI95 0.53–0.84)

**Leave-one-seed-out (5 vòng chọn lại)**:
- Proxy được chọn mỗi vòng: hole_ad+, area_ratio−, hole_gain+, hole_ad+, hole_ad+
- AUC held-out trung bình theo seed: proxy chọn = 0.61 (từng seed 0.61, 0.39, 0.56, 0.59, 0.89); ρ = 0.56 (0.46, 0.53, 0.42, 0.53, 0.88)

## Tương quan Spearman trên toàn bộ dữ liệu (vòng ≥2), để tham khảo

| Proxy | ρ_s với delta | ρ_s với I_k |
|---|---|---|
| rho | +0.61 | -0.33 |
| agree | +0.25 | -0.14 |
| area_ratio | +0.25 | -0.21 |
| abs_log_area | -0.26 | +0.24 |
| ent_ratio | -0.40 | +0.14 |
| conf_gain | +0.42 | -0.15 |
| hole_ad | -0.54 | +0.35 |
| hole_gain | -0.47 | +0.29 |
| ncomp_ad | -0.04 | -0.09 |
| top2_ad | -0.15 | +0.15 |
