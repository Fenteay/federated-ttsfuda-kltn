# Tiến độ so với đề cương (kiểm tra 2026-11-09, ~tuần 6/35, đang ở Giai đoạn 2)

| Hạng mục đề cương | Trạng thái | Bằng chứng trong repo |
|---|---|---|
| Dữ liệu Shenzhen/JSRT/Montgomery | Xong | `data/` (ignore), `prepare_lung_data.py` (ở repo Master) |
| E0 nguồn: 0.925 / 0.843 / 0.621 | Xong, khớp đề cương | `fl_evaluation.py cross-eval` |
| E6 oracle: 0.958 / 0.932 / 0.927 | Xong (1 seed) | `train_oracle_e6.py`, `runtime_pilot/e6/e6_seed0.json` |
| Flower 1.30 legacy + Docker + FileLock | Xong | `run_server_simple.py`, `docker-compose.yml`, `runner.py` |
| Log Dice/comm/GPU mem/thời gian vòng | Xong | `fl_evaluation.py report` |
| Pilot FedAvg+TT-SFUDA 2 client x3 lần | Có thư mục chạy, chưa cố định seed | `runtime_pilot_fedavg{,_rep2,_rep3}` |
| E3 FedProx (quét mu) | Một phần: mu=0.1, dừng ở vòng 2 | `configs/experiments/fedprox` |
| Chỉ số top2 + guard | Xong phía client | `fedttsfuda/guard.py`, `proxy_analysis.py` |
| E4 từ chối cứng (đúng công thức 6, kappa) | Chưa: guard chỉ trả lại mô hình cũ => vẫn chiếm trọng số (dilution) | — |
| E5 trọng số thích ứng g_soft, rho_k, w_k (công thức 7-8) | **Chưa làm** (lõi đóng góp) | — |
| I_k leave-one-out (công thức 9), H2 với 2 client | Chưa; mới có Spearman trong client 0.88-0.97 | `runtime/fl_evaluation/proxy_report.md` |
| E1 TT-SFUDA cục bộ không liên kết | Chưa rõ/chưa chạy riêng | — |
| 3 seed, CI 95%, kiểm định, chỉ số G | Chưa; mọi run đơn seed | — |
| Unit test công thức top2/trọng số | Chưa có thư mục tests | — |

## Lệch so với đề cương (cần chốt với GVHD)
1. Thí nghiệm chính đang chạy **3 client** (Shenzhen vẫn tham gia và tự thích nghi), đề cương nói **2 client**, Shenzhen rút sau E0.
2. Guard chạy trên 60 ảnh train không nhãn, tau=0, từ chối = gửi lại mô hình nhận được. Đề cương: tỉ lệ rho và trọng số liên tục.
3. Mỗi vòng 3 client ~3.5 h (đề cương ước 25 phút/vòng với 2 client).
4. Container Montgomery chết nhiều lần (nghi OOM Docker VM 7.76 GiB): luôn kiểm tra đủ metrics từng client.
5. Server `evaluate` luôn trả dice=0 (chưa gỡ lỗi).

## Việc tiếp theo (Giai đoạn 3, đến 20/01/2027)
1. Cấu hình 2 client đúng đề cương, cố định seed.
2. Cài `rho_k`, g_hard/g_soft và `w_k` ở phía server (E4, E5) + unit test.
3. Tính I_k và H2; chạy E1,E2,E4,E5 x 3 seed; CI + G.
