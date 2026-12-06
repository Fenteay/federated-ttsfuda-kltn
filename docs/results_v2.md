# Kết quả KLTN v2 — bộ so sánh 5 vòng và cập nhật H1 15 vòng

Các bảng E1/E2/E4/E5 dưới đây là bộ so sánh ban đầu (2 client JSRT + Montgomery, 5 vòng, 5 seed). Điểm Dice × 100 = mean ± nửa độ rộng CI95 (t, n−1). E0=73.2, E6=94.5 (1 seed). Test set 50/28 ảnh; CI chỉ phản ánh phương sai giữa seed. H1 đã được mở rộng riêng cho E2 đến 15 vòng × 10 seed; xem phần cuối.

| Cấu hình | n seed | Dice TB V5 | Dice thấp nhất V5 | Chênh JSRT–Mont | Shenzhen V5 | F = E0−Shenzhen | G | κ TB | client bị loại |
|---|---|---|---|---|---|---|---|---|---|
| E1 local | 5 | 85.8 ± 5.1 | 80.4 ± 9.1 | 10.8 ± 8.3 | 65.8 ± 6.1 | 26.6 ± 6.1 | 0.59 | 1.00 | 0/50 |
| E2 FedAvg | 5 | 85.2 ± 2.5 | 82.6 ± 1.6 | 5.2 ± 3.7 | 71.9 ± 6.3 | 20.5 ± 6.3 | 0.56 | 1.00 | 0/50 |
| E4 hard | 5 | 88.2 ± 1.0 | 86.6 ± 1.8 | 3.3 ± 2.2 | 72.3 ± 3.9 | 20.1 ± 3.9 | 0.71 | 0.74 | 12/50 |
| E5 soft | 5 | 85.4 ± 4.7 | 82.8 ± 5.0 | 5.2 ± 4.9 | 69.8 ± 11.1 | 22.7 ± 11.1 | 0.57 | 1.00 | 0/50 |

## Chênh lệch ghép cặp theo seed (điểm Dice TB V5)

| So sánh | n | chênh TB ± CI95 | CI loại 0? |
|---|---|---|---|
| E2 FedAvg − E1 local | 5 | -0.7 ± 4.6 | không |
| E4 hard − E1 local | 5 | +2.4 ± 4.6 | không |
| E5 soft − E1 local | 5 | -0.4 ± 6.5 | không |
| E4 hard − E2 FedAvg | 5 | +3.1 ± 2.7 | có |
| E5 soft − E2 FedAvg | 5 | +0.3 ± 2.7 | không |
| E5 soft − E4 hard | 5 | -2.8 ± 4.9 | không |

## H1 – E2 giảm Dice theo vòng (điểm, TB trên seed)

- Đỉnh → V5: 4.8 ± 1.8 (H1 đạt nếu ≥2 và CI loại 0: ĐẠT)
- V1 → V5: 4.7 ± 1.9
- E1 − E2 (Dice TB V5, ghép cặp theo seed): 0.7 ± 4.6 (n=5; H1 theo nghĩa 'FedAvg kém cục bộ ≥2 điểm, CI loại 0': CHƯA ĐẠT)
- E1 − E2 (Dice thấp nhất V5): -2.2 ± 9.1

## H2 – ρ_k có dự đoán client gây hại? (I_k>0 = bỏ client k làm Dice tăng)

- mọi vòng: n=150, Spearman(ρ, I)=-0.31 (p=0.000; H2 mong đợi ≤ −0,5), độ chính xác quyết định (ρ<1 ⇔ I>0)=0.57 (mong đợi ≥0,8)
- vòng ≥2: n=120, Spearman(ρ, I)=-0.33 (p=0.000; H2 mong đợi ≤ −0,5), độ chính xác quyết định (ρ<1 ⇔ I>0)=0.55 (mong đợi ≥0,8)

## H3

- E5 − E2 = +0.3, E5 − E4 = -2.8 điểm (H3 cần ≥ +2 so với cả hai) và G(E5) = 0.57 (cần ≥0,7)

## H1 mở rộng — E2 FedAvg, 15 vòng, 10 seed (cập nhật 2026-12-01)

Chỉ E2 được mở rộng trong đợt này; không gộp kết quả 15 vòng vào bảng so sánh E1/E2/E4/E5 5 vòng phía trên.

- Kết quả: đủ **15/15 vòng cho từng seed 0–9** (150/150 vòng).
- Kết cục chính: với mỗi seed, `max(mean_target rounds 1..15) − mean_target round 15`.
- Trung bình đỉnh: 90.20; Dice V15: 78.49; mức giảm: **11.70 ± 7.79 điểm** (mean ± SD giữa seed).
- KTC 95% t-based trên 10 mức giảm ghép theo seed (df=9): **[6.13, 17.27] điểm**.
- Phân tích nhạy cảm V1−V15: **11.66 điểm**, KTC 95% **[6.08, 17.25]**.
- Theo ngưỡng H1 vận hành (mức giảm ≥2 điểm, CI95 loại 0), **H1 được ủng hộ cho E2 trong cấu hình này**. Không thể suy ra FedAvg gây giảm so với local adaptation vì E1 chưa có đối chứng matched 15 vòng.

| Seed | Vòng đỉnh | Dice đỉnh | Dice V15 | Giảm (điểm) |
|---:|---:|---:|---:|---:|
| 0 | 1 | 90.96 | 86.89 | 4.07 |
| 1 | 2 | 90.34 | 85.14 | 5.20 |
| 2 | 1 | 89.75 | 66.06 | 23.69 |
| 3 | 2 | 89.91 | 80.52 | 9.40 |
| 4 | 1 | 88.86 | 67.65 | 21.21 |
| 5 | 1 | 90.79 | 76.68 | 14.11 |
| 6 | 1 | 89.91 | 84.80 | 5.11 |
| 7 | 1 | 90.12 | 81.28 | 8.84 |
| 8 | 1 | 90.66 | 69.41 | 21.26 |
| 9 | 2 | 90.68 | 86.52 | 4.15 |

CI là bất định giữa seed; chưa phản ánh bất định lấy mẫu bệnh nhân. Đỉnh được chọn trong 15 vòng nên có thể lạc quan; V1−V15 cho cùng kết luận định tính. Kết quả và các giới hạn được giải thích trong `docs/bao_cao_tien_do_lan_2.md`.
