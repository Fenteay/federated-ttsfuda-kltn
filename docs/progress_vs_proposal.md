# Tiến độ so với đề cương (cập nhật 2026-11-14, ~tuần 7/35, Giai đoạn 2 → 3)

| Hạng mục đề cương | Trạng thái | Bằng chứng trong repo |
|---|---|---|
| Dữ liệu Shenzhen/JSRT/Montgomery | Xong | `data/` (ignore), `prepare_lung_data.py` (ở repo Master) |
| E0 nguồn: 0.925 / 0.843 / 0.621 | Xong, khớp đề cương | `fl_evaluation.py cross-eval` |
| E6 oracle: 0.958 / 0.932 / 0.927 | Xong (1 seed) | `train_oracle_e6.py`, `runtime_pilot/e6/e6_seed0.json` |
| Flower 1.30 legacy + Docker + FileLock | Xong | `run_server_simple.py`, `docker-compose.yml`, `runner.py` |
| Log Dice/comm/GPU mem/thời gian vòng | Xong | `fl_evaluation.py report` |
| Cấu hình đúng đề cương: 2 client (JSRT+Montgomery), Shenzhen chỉ đo quên F | **Xong** | `run_fl_2client.py` |
| Cố định seed | **Xong** (random/numpy/torch + `cudnn.deterministic`) | `run_fl_2client.py`, vendor `tt_sfuda_2d.py` |
| Chỉ số top2 + guard | Xong | `fedttsfuda/guard.py`, `proxy_analysis.py` |
| E1 local (không liên kết), 5 seed x 5 vòng | **Xong** | `run_local_e1.py`, `runtime_kltn_v2/local_seed*` |
| E2 FedAvg, 5 seed x 5 vòng | **Xong** | `runtime_kltn_v2/fedavg_seed{0,1,2}` |
| E4 từ chối cứng (công thức 6, kappa<1), 5 seed x 5 vòng | **Xong** | `fedttsfuda/aggregation.py`, `runtime_kltn_v2/hard_seed*` |
| E5 g_soft, rho_k, w_k (công thức 7-8), 5 seed x 5 vòng | **Xong** | `fedttsfuda/aggregation.py`, `runtime_kltn_v2/soft_seed*` |
| Unit test công thức top2/trọng số | **Xong** (14 test) | `tests/test_aggregation.py` |
| I_k leave-one-out (công thức 9), H2 | **Xong** | `scripts/analyze_kltn.py` → `docs/results_v2.md` |
| 5 seed, CI 95%, chỉ số G | **Xong** (n=5, t-CI) | `scripts/analyze_kltn.py` → `docs/results_v2.md` |
| E3 FedProx (quét mu) | Một phần: mu=0.1, dừng ở vòng 2 (pilot 3 client) | `configs/experiments/fedprox` |
| Tái lập bit-by-bit giữa các lần chạy | Chưa kiểm chứng | — |

## Kết quả chính (Dice x100, vòng 5, trung bình ± CI95 trên **5 seed**; chi tiết `docs/results_v2.md`)

| | E1 local | E2 FedAvg | E4 hard | E5 soft |
|---|---|---|---|---|
| Dice TB (JSRT, Mont.) | 85.8 ± 5.1 | 85.2 ± 2.5 | **88.2 ± 1.0** | 85.4 ± 4.7 |
| Dice thấp nhất | 80.4 ± 9.1 | 82.6 ± 1.6 | **86.6 ± 1.8** | 82.8 ± 5.0 |
| Shenzhen (F = E0 − Shenzhen) | 65.8 (26.6) | 71.9 (20.5) | 72.3 (20.1) | 69.8 (22.7) |
| G = (E−E0)/(E6−E0) | 0.59 | 0.56 | 0.71 | 0.57 |
| Client bị loại | 0/50 | 0/50 | 12/50 | 0/50 |

Ngưỡng guard v2: rho0 = 1.0, rho_min = 0.95 (v1 với 0.98/0.90 không bao giờ kích hoạt). Chạy tất định (cudnn.deterministic).

Chênh lệch ghép cặp theo seed (điểm): E4−E2 = +3.1 ± 2.7 (**CI loại 0**), E4−E1 = +2.4 ± 4.6, E2−E1 = −0.7 ± 4.6, E5−E2 = +0.3 ± 2.7, E5−E4 = −2.8 ± 4.9.

| Giả thuyết | Kết quả | Kết luận |
|---|---|---|
| H1: E2 giảm >=2 điểm, CI loại 0 | Theo vòng (đỉnh→V5): 4.8 ± 1.8. So với E1 (FedAvg kém cục bộ): E1−E2 = +0.7 ± 4.6 | **Đạt theo vòng; chưa đạt theo nghĩa "kém E1"** (cần chốt định nghĩa với GVHD) |
| H2: Spearman(rho, I_k) <= −0.5, độ chính xác quyết định >=0.8 | −0.31 (p<0.001), 0.57; từ vòng 2: −0.33, 0.55 | **Không đạt** (có tương quan yếu cùng chiều) |
| H3: E5 hơn E2/E4 >=2 điểm, G >=0.7 | E5−E2 = +0.3 ± 2.7; E5−E4 = −2.8 ± 4.9; G = 0.57 | **Không đạt** |

Điểm cần nói thẳng với GVHD:
1. Dice giảm theo vòng cũng xảy ra ở E1 (cục bộ, seed 3–4 chỉ 82.5 và 80.4): nguyên nhân chính là TT-SFUDA lặp 5 vòng, FedAvg chưa gây thêm tổn hại đo được so với E1.
2. Proxy top2 (rho ≈ 1.0 từ vòng 2) không dự đoán được client gây hại; E5 gần như bằng E2 (trọng số hầu như không đổi). E5 rất biến động giữa seed (81.3–90.0).
3. E4 là cấu hình tốt nhất và là so sánh duy nhất có CI loại 0 (so với E2), nhưng cơ chế là "dừng sớm" (kappa<1 kéo mô hình về θ_t) hơn là lọc chất lượng; ngưỡng rho0 = 1.0 sát nhiễu.
4. Mọi cấu hình quên miền nguồn: Shenzhen 0.92 → ~0.66–0.72 (F ≈ 20–27 điểm). F của E1 là trung bình hai mô hình cục bộ, chỉ so sánh tham khảo.
5. Chỉ 5 seed, test set 50/28 ảnh; E6 chỉ 1 seed (G dùng E6 này).

## Lệch so với đề cương (cần chốt với GVHD)
1. Ngưỡng rho0 = 1.0 / rho_min = 0.95 là lựa chọn tạm của tôi sau khi v1 không kích hoạt; chưa chốt.
2. E6 chỉ 1 seed; E1/E2/E4/E5 chạy 5 vòng (chưa 15); E3 chưa quét mu. Smart App Control đã tắt trên máy để torchvision chạy được.
3. Thời gian ~28 phút/vòng (2 client, RTX 3050 Ti 4 GB), ~2h25 mỗi lượt 5 vòng.
4. Pilot cũ (3 client, không seed) chỉ còn là tham khảo; `runtime_kltn` (v1, không tất định) không dùng cho kết luận.

## Việc tiếp theo
1. Chốt với GVHD: hướng xử lý khi H2/H3 không đạt (ngưỡng theo phân vị, proxy khác ngoài top2, hoặc báo cáo kết quả âm).
2. E3 (quét mu FedProx) trên cấu hình 2 client, 5 seed.
3. Tăng số vòng (15) cho cấu hình chọn; chạy nhiều seed hơn để thu hẹp CI.
