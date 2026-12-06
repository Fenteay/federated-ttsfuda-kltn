# HANDOFF – Fed-TTSFUDA-Drift-Aware (KLTN, UIT)

Tài liệu bàn giao để mở chat mới và làm tiếp. Cập nhật 2026-11-20. Đọc hết file này trước khi làm gì.
Cách dùng ở chat mới: dán "Prompt mở đầu" ở cuối file, kèm đường dẫn file này.

## 1. Đề tài và ràng buộc
- Sinh viên: Huỳnh Phi Long (UIT). Đề tài: federated test-time source-free UDA (TT-SFUDA) cho phân vùng phổi X-quang.
- Thiết lập đề cương: 2 client (JSRT + Montgomery) thích nghi không nhãn; Shenzhen chỉ dùng đo quên miền nguồn (F). E0 = mô hình nguồn.
- Thư mục gốc: `E:\Python\.Master\federated_lung_ttsfuda`. Venv: `E:\Python\.venv`. Repo: https://github.com/Fenteay/federated-ttsfuda-kltn (private), nhánh `main`.
- Máy: Windows 11, RTX 3050 Ti 4 GB. Một run 5 vòng ≈ 2h25 (~28 phút/vòng). GPU dùng chung qua FileLock; không chạy hai run song song.
- Smart App Control đã được người dùng tự tắt (không bật lại, không tìm cách vượt chính sách máy).

## 2. Quy tắc làm việc với người dùng (quan trọng)
- Người dùng nói tiếng Việt, muốn làm từng bước và có báo cáo ngắn.
- Hay "tạm dừng" / "tiếp tục": pause/resume phải luôn chạy được. "Dừng an toàn" = file PAUSE; "dừng ngay" = `-Now`.
- KHÔNG push GitHub nếu người dùng chưa nói. (Commit/push H1 đã được yêu cầu và làm xong.)
- Báo cáo trung thực: kết quả âm vẫn báo âm. Không chỉnh ngưỡng theo Dice trên tập test.
- Windows console: chạy Python in tiếng Việt với `PYTHONIOENCODING=utf-8`.
- Commit kèm dòng `Co-Authored-By` theo hướng dẫn của harness nếu có.

## 3. Cấu hình thí nghiệm
| Mã | Mô tả | Trạng thái |
|---|---|---|
| E0 | Mô hình nguồn, không thích nghi (TB 73.2) | xong |
| E1 | Local TT-SFUDA, không liên kết | 5 seed xong |
| E2 | FedAvg | 5 seed xong |
| E3 | FedProx (quét mu) | CHƯA (chỉ pilot 3 client mu=0.1) |
| E4 | Từ chối cứng (kappa<1) | 5 seed xong |
| E5 | Trọng số mềm theo g_soft(rho) | v2 xong (ngưỡng xấu); **v3 đang dở** |
| E6 | Oracle có nhãn (94.5) | 1 seed |

Công thức: rho_k = top2(adapted)/top2(incoming) trên 60 ảnh guard không nhãn; g_hard = 1[rho≥rho0]; g_soft = clip((rho−rho_min)/(rho0−rho_min),0,1); w_k = n_k·g/Σ n_j·g; hard: base + Σ w_k(s−base) (kappa<1); soft: chuẩn hoá lại. I_k = ảnh hưởng leave-one-out (dùng nhãn, chỉ để phân tích). G=(E5−E0)/(E6−E0); F = E0_Shenzhen − Shenzhen_final.

Giả thuyết: H1 (E2 giảm ≥2 điểm, CI95 loại 0), H2 (Spearman(rho,I_k) ≤ −0.5 và độ chính xác quyết định ≥0.8), H3 (E5 hơn E2/E4 ≥2 điểm, G ≥0.7).

## 4. Kết quả đã có (vòng 5, Dice×100, TB ± CI95, n=5 seed, t=2.776)
| | E1 | E2 | E4 | E5 (v2) |
|---|---|---|---|---|
| Dice TB | 85.8±5.1 | 85.2±2.5 | **88.2±1.0** | 85.4±4.7 |
| Dice thấp nhất | 80.4±9.1 | 82.6±1.6 | 86.6±1.8 | 82.8±5.0 |
| F | 26.6 | 20.5 | 20.1 | 22.7 |
| G | 0.59 | 0.56 | 0.71 | 0.57 |
| Client bị loại | 0/50 | 0/50 | 12/50 | 0/50 |

Chênh ghép cặp: E4−E2 +3.1±2.7 (CI loại 0, duy nhất), E4−E1 +2.4±4.6, E2−E1 −0.7±4.6, E5−E2 +0.3±2.7, E5−E4 −2.8±4.9.

- **H1**: đạt theo vòng (E2 giảm đỉnh→V5 4.8±1.8); KHÔNG đạt nếu hiểu là "FedAvg kém local" (E1−E2 = +0.7±4.6). Dice giảm theo vòng cũng xảy ra ở E1 → nguyên nhân chính là TT-SFUDA lặp. Cần chốt định nghĩa H1 với GVHD.
- **H2**: theo I_k không đạt (Spearman −0.31, độ chính xác 0.57). Theo tác động cục bộ (delta Dice của chính client) khá tốt: Spearman +0.61 (từ vòng 2), AUC phát hiện cập nhật hại 0.76; held-out seed 3–4: 0.85; leave-one-seed-out: 0.78.
- **H3**: không đạt ở v2 (E5−E2 +0.3, G 0.57). Nguyên nhân chính: rho_min=0.95 xa phân phối thực của rho (≈0.98–1.01) → g_soft≈1, trọng số gần như không đổi.
- Proxy khác (13 đặc trưng): chỉ `hole_ad` có tín hiệu với I_k (AUC 0.70) nhưng leave-one-seed-out chỉ 0.61 (0.39–0.89 theo seed) → KHÔNG xác thực, không dùng. Đây là kết quả trung thực có thể đưa vào báo cáo (cảnh báo đa so sánh/chọn lọc dữ liệu).
- E4 hiệu quả chủ yếu nhờ "dừng sớm" (kappa<1 kéo về θ_t), không hẳn lọc chất lượng; ngưỡng rho0=1.0 sát nhiễu.
- Mọi cấu hình đều quên miền nguồn: Shenzhen 0.92 → ~0.66–0.72 (F ≈ 20–27).
- Hạn chế: n=5 seed, test 50/28 ảnh, E6 1 seed, mới 5 vòng (đề cương 15).

## 5. Việc đang dở: E5 v3 (ngưỡng theo phân vị, không dùng nhãn)
- Ngưỡng: rho0=1.0 (≈ trung vị rho của E2), rho_min=0.989 (≈ phân vị 10 của rho E2 seed 0–2 từ vòng 2). Chọn không dựa vào Dice.
- Chạy: `scripts/run_queue_e5_v3.ps1` → `runtime_kltn_v3/soft_seed{0..4}`, 5 vòng, `--influence`. Khoảng 12h cho 5 seed.
- Trạng thái lúc bàn giao: **đã dừng bằng `-Now`**; còn file `runtime_kltn_v3/PAUSE`. Seed 0 có vòng 1–3 hoàn chỉnh (Dice TB 91.5 → 91.1 → 90.7; kappa=1; chưa có so sánh E2/E4 cùng vòng); phần client dở của vòng 4 chạy lại từ đầu. Seed 1–4 chưa chạy.
- Chạy tiếp: xóa `runtime_kltn_v3\PAUSE` rồi chạy `scripts\run_queue_e5_v3.ps1`. **Đừng dùng `resume_kltn.ps1`** (nó chạy lại hàng đợi v2).
- Dừng: `scripts\pause_kltn.ps1 -OutputRoot runtime_kltn_v3` (an toàn) hoặc thêm `-Now` (kill ngay). Phải truyền `-OutputRoot` vì mặc định là v2.
- Sau khi xong: `scripts/analyze_kltn.py` hiện đọc `runtime_kltn_v2` → cần thêm hỗ trợ root v3 (so E5-v3 với E2/E4/E1 từ v2, ghép cặp theo seed, CI95, G, kappa, độ phân tán trọng số), rồi cập nhật H3 trong `docs/progress_vs_proposal.md` và `docs/results_v2.md`.

## 6. Bản đồ mã nguồn
- `fedttsfuda/aggregation.py` (hard/soft/fedavg, `quality_ratio`, `client_weights`, `aggregate`), `fedttsfuda/guard.py` (top2_ratio, guard), `tests/test_aggregation.py` (14 test).
- `run_fl_2client.py`: runner 2 client, resume theo client/vòng, `--method {fedavg,hard,soft} --seed --rounds --rho0 --rho-min --n-guard-images --influence --output-root`; kiểm tra file PAUSE trước mỗi vòng/client (thoát mã 3); ghi `rounds.json`, `summary.json`, `global_round_NNN.pth`.
- `run_local_e1.py`: E1. `vendor/TT_SFUDA_2D/tt_sfuda_2d.py`: đã thêm seed + cudnn.deterministic (file CRLF – sửa theo byte index).
- `scripts/`: `run_queue_*.ps1`, `pause_kltn.ps1`, `resume_kltn.ps1`, `status_kltn.py`, `analyze_kltn.py` (→ `docs/results_v2.md`), `proxy_search.py` / `proxy_report.py` / `proxy_validate.py` (→ `runtime_kltn_v2/proxy_features.csv`, `docs/proxy_search.md`, `docs/proxy_validation.md`).
- Dữ liệu chạy (gitignored): `runtime_kltn` (v1, KHÔNG dùng), `runtime_kltn_v2` (E1/E2/E4/E5 × 5 seed), `runtime_kltn_v3` (E5 đang dở). Skill dự án: `.claude/skills/kltn-workflow`.
- Cảnh báo "can't open image data/montgomery/train/images\0\..." là vô hại.

## 7. Git
- Commit hiện có: `e912818` (kết quả H1), `27df824`, `e2c2e4e`. Đã push tới e912818.
- **Chưa commit**: `scripts/proxy_search.py`, `proxy_report.py`, `proxy_validate.py`, `scripts/run_queue_e5_v3.ps1`, `docs/proxy_search.md`, `docs/proxy_validation.md`, `docs/progress_vs_proposal.md` (đã viết lại dòng H2 và mục lệch đề cương), `docs/HANDOFF.md`. Hỏi người dùng trước khi push.

## 8. Việc còn lại (theo thứ tự đề xuất)
1. Chạy xong E5 v3 → phân tích → kết luận H3 (báo cả kết quả âm).
2. Chốt với GVHD: định nghĩa H1 ("giảm theo vòng" vs "kém E1"), định nghĩa H2 (I_k vs tác động cục bộ), ngưỡng rho0/rho_min, hướng xử lý nếu H3 không đạt.
3. Tuỳ chọn: E4 với ngưỡng theo phân vị để so công bằng với E5-v3; E3 FedProx (quét mu) 2 client × 5 seed; 15 vòng cho cấu hình được chọn; thêm seed E6.
4. Đề xuất từ bài giảng "Week 6 performance metrics" (người dùng chưa trả lời, chưa làm): Dice theo ảnh p5/p10 và tỷ lệ <0.8, chỉ số Jain giữa client, năng lượng/EDP (nvidia-smi), byte truyền mỗi vòng, tỷ lệ client bị loại, SLO scorecard thêm vào `docs/results_v2.md`.
5. Viết báo cáo KLTN: nhấn mạnh phát hiện trung thực (H1 chỉ theo vòng; ρ dự đoán hại cục bộ nhưng yếu với I_k; E4 tốt nhất nhờ dừng sớm; cảnh báo chọn proxy sau khi xem dữ liệu).

## Prompt mở đầu cho chat mới
> Đọc `E:\Python\.Master\federated_lung_ttsfuda\docs\HANDOFF.md`, rồi `docs/progress_vs_proposal.md` và `docs/results_v2.md`. Tiếp tục KLTN từ mục "Việc đang dở" (E5 v3). Làm từng bước, báo cáo ngắn bằng tiếng Việt, không push khi chưa hỏi.
