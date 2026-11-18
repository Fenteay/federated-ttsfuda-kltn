# Kết quả KLTN v2 (2 client JSRT + Montgomery, 5 vòng, seed tất định)

Điểm (Dice × 100) = mean ± nửa độ rộng CI95 (t, n−1). E0=73.2, E6=94.5 (1 seed). Test set 50/28 ảnh; CI chỉ phản ánh phương sai giữa seed.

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
